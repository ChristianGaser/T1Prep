"""What CAT_VolView reads: volumes, the space they lie in, and surfaces.

Reading is done by VTK, with the failures put into words (see
:class:`ImageReadError`).
"""

from __future__ import annotations

import math
import os
import re
from typing import List, Optional, Tuple

from vtkmodules.util.misc import calldata_type
from vtkmodules.vtkCommonCore import VTK_STRING, vtkCommand
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkIOGeometry import vtkOBJReader, vtkSTLReader
from vtkmodules.vtkIOImage import vtkImageReader2Factory, vtkNIFTIImageReader
from vtkmodules.vtkIOLegacy import vtkPolyDataReader
from vtkmodules.vtkIOMINC import vtkMINCImageReader
from vtkmodules.vtkIOPLY import vtkPLYReader
from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
from vtkmodules.vtkImagingCore import vtkImageExtractComponents, vtkImageShiftScale

from .surf_data import read_gifti_mesh
from .viewer_common import VOLUME_SUFFIXES


#: The panes of the viewer, by the direction they are cut along
VIEW_AXIAL, VIEW_SAGITTAL, VIEW_CORONAL = range(3)


# ---------- Files that cannot be opened ----------
class ImageReadError(ValueError, RuntimeError):
    """A file the viewer cannot show, with the reason in plain words.

    Raised instead of letting VTK print its error dump and fail later on an
    empty image: a missing file, a folder, a damaged header and a volume
    number the file does not have all end here.  It is a ValueError for the
    callers of :meth:`CatImageViewer.set_overlay` and
    :meth:`CatImageViewer.add_contour` and a RuntimeError for those of
    :meth:`CatImageViewer.load_image`, which is what each documented before.
    """


#: ``T1.nii,2``: SPM's way of naming one volume of a 4D file
_VOLUME_NUMBER = re.compile(r"^(.+),([0-9]+)$")


def split_volume_suffix(path: str) -> Tuple[str, Optional[int]]:
    """Split SPM's volume number off a file name: ``T1.nii,2`` -> ``T1.nii``, 1.

    The number in the name counts from one, as in SPM; the index returned
    counts from zero (``,0`` gives -1, which the reader refuses with a reason).
    A path that exists as written is left alone, so a file whose name really
    ends in a comma and digits still opens.

    Returns:
        The file name and the volume index, or None when no volume is named.
    """
    text = str(path)
    match = _VOLUME_NUMBER.match(text)
    if match is None or os.path.exists(text):
        return text, None
    return match.group(1), int(match.group(2)) - 1


def _similar_files(path: str) -> List[str]:
    """Files next to *path* whose names differ from it only in the suffix.

    A doubled or missing suffix (``T1.nii.gz.nii``, ``T1.nii`` for
    ``T1.nii.gz``) is the usual reason a file "does not exist" -- tab
    completion and copied names produce both.
    """
    folder, name = os.path.split(str(path))
    suffixes = sorted(set(VOLUME_SUFFIXES) | {".gz"}, key=len, reverse=True)
    stem = name
    stripped = True
    while stripped:
        stripped = False
        for suffix in suffixes:
            if stem.lower().endswith(suffix) and len(stem) > len(suffix):
                stem = stem[:-len(suffix)]
                stripped = True
                break
    if stem == name:
        return []
    found = []
    for suffix in VOLUME_SUFFIXES:
        candidate = stem + suffix
        if candidate != name and os.path.isfile(os.path.join(folder or ".", candidate)):
            found.append(candidate)
    return found


def file_problem(path: str) -> Optional[str]:
    """Why *path* cannot be opened, in words, or None when it looks readable.

    Only what the file system can tell -- existence, folder, permission, size;
    whether the content is an image is VTK's to say (see :func:`_read_image`).
    Asking first is what gives a typo a sentence instead of VTK's error dump.
    """
    path = str(path)
    if not os.path.exists(path):
        similar = _similar_files(path)
        hint = f" Did you mean {' or '.join(similar)}?" if similar else ""
        return f"the file does not exist.{hint}"
    if os.path.isdir(path):
        return "it is a folder, not an image file"
    if not os.access(path, os.R_OK):
        return "no permission to read it"
    if os.path.getsize(path) == 0:
        return "the file is empty"
    return None


def _vtk_error_text(message: str) -> str:
    """The sentence of a VTK error message, without file, line and address."""
    lines = [line.strip() for line in str(message).splitlines() if line.strip()]
    for line in lines:
        match = re.match(r"^\w+ \(0x[0-9a-fA-F]+\): (.+)$", line)
        if match:
            return match.group(1)
    return lines[-1] if lines else ""


# ---------- Volumes ----------
def _guess_image_reader(image_path: str):
    ext = os.path.splitext(image_path)[1].lower()
    # NIfTI as one file or as a .hdr/.img pair, and Analyze 7.5
    if (ext in (".nii", ".gz", ".hdr", ".img")
            or image_path.lower().endswith(".nii.gz")):
        reader = vtkNIFTIImageReader()
        reader.SetFileName(image_path)
        return reader
    if ext == ".mnc":
        reader = vtkMINCImageReader()
        reader.SetFileName(image_path)
        return reader
    # Fallback to factory (MHA/MHD and others)
    factory = vtkImageReader2Factory()
    reader = factory.CreateImageReader2(image_path)
    if reader is None:
        raise RuntimeError("this type of image is not supported (NIfTI, Analyze, MINC "
                           "and MetaImage are)")
    reader.SetFileName(image_path)
    return reader


def _read_image(path: str):
    """Read *path* with all its volumes: the reader and the image.

    The file system is asked first (:func:`file_problem`).  VTK's own
    complaints are then caught on the reader and on its executive instead of
    being printed, and the reader's becomes the reason given.  A NIfTI time
    series -- or vector, like a deformation field -- arrives with one scalar
    component per volume; :func:`_volume_of` takes one out.

    Raises:
        ImageReadError: when the file cannot be read.
    """
    path = str(path)
    problem = file_problem(path)
    if problem:
        raise ImageReadError(f"Cannot open {path}: {problem}")
    try:
        reader = _guess_image_reader(path)
    except RuntimeError as exc:
        raise ImageReadError(f"Cannot open {path}: {exc}") from None
    if isinstance(reader, vtkNIFTIImageReader):
        # Every volume, not only the first one VTK delivers by default
        reader.TimeAsVectorOn()

    messages: List[str] = []

    @calldata_type(VTK_STRING)
    def _collect(_caller, _event, message):
        messages.append(_vtk_error_text(message))

    watched = [reader, reader.GetExecutive()]
    tags = [(obj, obj.AddObserver(vtkCommand.ErrorEvent, _collect)) for obj in watched]
    try:
        reader.Update()
    finally:
        for obj, tag in tags:
            obj.RemoveObserver(tag)
    image = reader.GetOutput()
    dims = image.GetDimensions() if image is not None else (0, 0, 0)
    if messages or min(dims) < 1:
        reason = messages[0] if messages else "it holds no image data"
        raise ImageReadError(f"Cannot read {path}: {reason}")
    return reader, image


def _volume_count(image) -> int:
    """How many volumes an image from :func:`_read_image` holds."""
    return max(1, int(image.GetNumberOfScalarComponents()))


def _volume_of(image, index: int):
    """Volume *index* (from zero) of an image; the image itself if it has one."""
    if _volume_count(image) == 1:
        return image
    extract = vtkImageExtractComponents()
    extract.SetInputData(image)
    extract.SetComponents(int(index))
    extract.Update()
    return extract.GetOutput()


def _finite_range(array, component: int = 0) -> Optional[Tuple[float, float]]:
    """Lowest and highest finite value of one component of a VTK array.

    None when there is none -- an image of NaN only, or no array at all.
    """
    if array is None:
        return None
    get = getattr(array, "GetFiniteRange", None) or array.GetRange
    low, high = (float(v) for v in get(component))
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        return None
    return (low, high)


def _check_volume_index(path: str, index: int, count: int):
    """Refuse a volume number *path* does not have, saying which it has."""
    if not 0 <= index < count:
        which = "1" if count == 1 else f"1 to {count}"
        raise ImageReadError(
            f"Cannot open {path},{index + 1}: the file has {count} "
            f"volume{'s' if count > 1 else ''} (numbered {which})")


def _read_volume(path: str):
    """One volume of *path*: the reader, the image, its index and the count.

    *path* may name the volume SPM's way (``T1.nii,2``); the first one is
    taken otherwise.  The image carries the values as stored -- apply
    :func:`_rescale_factors` for the real ones.

    Raises:
        ImageReadError: when the file cannot be read or lacks the volume.
    """
    filename, index = split_volume_suffix(path)
    reader, image = _read_image(filename)
    count = _volume_count(image)
    index = 0 if index is None else index
    _check_volume_index(filename, index, count)
    return reader, _volume_of(image, index), index, count


def _volume_label(path: str, index: int, count: int) -> str:
    """The name a volume is shown with: ``file.nii,2`` for a 4D file."""
    name = os.path.basename(split_volume_suffix(path)[0])
    return f"{name},{index + 1}" if count > 1 else name


# ---------- Their space and their values ----------
def _header_matrix(reader) -> Optional[List[List[float]]]:
    """The sform/qform a NIfTI reader exposes, or None when unset.

    VTK reports it normalized: it maps *data* coordinates (voxel index times
    spacing) to world, which is what the image actors need.
    """
    for getter in ("GetSFormMatrix", "GetQFormMatrix"):
        try:
            m = getattr(reader, getter)()
        except Exception:
            m = None
        if m is None:
            continue
        M = [[float(m.GetElement(r, c)) for c in range(4)] for r in range(4)]
        if all(abs(M[r][c]) < 1e-12 for r in range(3) for c in range(3)):
            continue  # unset form
        return M
    return None


def _voxel_to_world_matrix(reader, image) -> Tuple[List[List[float]], bool]:
    """Voxel index to world (mm) transform, and whether it came from the header.

    NIfTI keeps the anatomical mapping in the sform/qform, which VTK reports
    separately instead of baking it into the image.  Taking it from there is
    what puts slices, crosshair, surfaces and any linked window into the same
    millimetre space; the spacing has to be folded in because the reported
    matrix expects data coordinates, not voxel indices.
    """
    header = _header_matrix(reader)
    if header is not None:
        spacing = image.GetSpacing()
        return ([[header[r][c] * spacing[c] for c in range(3)] + [header[r][3]]
                 for r in range(4)], True)

    # No usable header transform: use the geometry VTK applied to the image
    ox, oy, oz = image.GetOrigin()
    sx, sy, sz = image.GetSpacing()
    try:
        dm = image.GetDirectionMatrix()
        D = [[dm.GetElement(r, c) for c in range(3)] for r in range(3)]
    except Exception:
        D = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return ([
        [D[0][0] * sx, D[0][1] * sy, D[0][2] * sz, ox],
        [D[1][0] * sx, D[1][1] * sy, D[1][2] * sz, oy],
        [D[2][0] * sx, D[2][1] * sy, D[2][2] * sz, oz],
        [0.0, 0.0, 0.0, 1.0],
    ], False)


def _rescale_factors(reader) -> Tuple[float, float]:
    """The ``scl_slope`` and ``scl_inter`` of a file, or (1, 0) without them."""
    try:
        slope = float(reader.GetRescaleSlope())
        intercept = float(reader.GetRescaleIntercept())
    except Exception:
        return (1.0, 0.0)
    # A MINC reader may have applied them already
    if getattr(reader, "GetRescaleRealValues", None) and reader.GetRescaleRealValues():
        return (1.0, 0.0)
    if slope == 0.0:            # NIfTI: no scaling
        return (1.0, 0.0)
    return (slope, intercept)


def _rescaled_image(reader, image) -> Tuple[object, Tuple[float, float]]:
    """The image in real intensities, and the factors that were applied.

    NIfTI stores intensities as ``value * scl_slope + scl_inter``, and VTK
    hands out the numbers as they sit in the file, reporting the two factors
    separately.  A scaled volume — int16 with a slope, which is how many
    scanners and most statistical maps are written — would otherwise be
    displayed, windowed and reported in storage units.
    """
    slope, intercept = _rescale_factors(reader)
    return _apply_rescale(image, slope, intercept), (slope, intercept)


def _apply_rescale(image, slope: float, intercept: float):
    """*image* times *slope* plus *intercept*, as float; untouched for (1, 0)."""
    if (slope, intercept) == (1.0, 0.0):
        return image
    shift = vtkImageShiftScale()
    shift.SetInputData(image)
    # VTK computes (value + shift) * scale
    shift.SetShift(intercept / slope)
    shift.SetScale(slope)
    shift.SetOutputScalarTypeToFloat()
    shift.ClampOverflowOff()
    shift.Update()
    return shift.GetOutput()


# ---------- Surfaces ----------

#: Files that hold a surface rather than a volume
SURFACE_SUFFIXES = ('.gii', '.vtk', '.vtp', '.obj', '.stl', '.ply')


def _load_surface(surface_path: str) -> vtkPolyData:
    """Load a surface file into vtkPolyData using appropriate reader by extension."""
    ext = os.path.splitext(surface_path)[1].lower()

    if ext == ".gii":
        return read_gifti_mesh(surface_path)

    if ext == ".vtp":
        r = vtkXMLPolyDataReader()
        r.SetFileName(surface_path)
        r.Update()
        return r.GetOutput()

    if ext == ".vtk":
        r = vtkPolyDataReader()
        r.SetFileName(surface_path)
        r.Update()
        return r.GetOutput()

    if ext == ".stl":
        r = vtkSTLReader()
        r.SetFileName(surface_path)
        r.Update()
        return r.GetOutput()

    if ext == ".obj":
        r = vtkOBJReader()
        r.SetFileName(surface_path)
        r.Update()
        return r.GetOutput()

    if ext == ".ply":
        r = vtkPLYReader()
        r.SetFileName(surface_path)
        r.Update()
        return r.GetOutput()

    raise RuntimeError(f"Unsupported surface type or reader unavailable: {surface_path}")


def _mirror_polydata_x(poly: vtkPolyData) -> vtkPolyData:
    t = vtkTransform()
    t.Scale(-1.0, 1.0, 1.0)
    f = vtkTransformPolyDataFilter()
    f.SetInputData(poly)
    f.SetTransform(t)
    f.Update()
    return f.GetOutput()
