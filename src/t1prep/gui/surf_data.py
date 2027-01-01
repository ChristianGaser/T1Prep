"""What surface files hold, and what is computed from it.

Reading meshes, per-vertex values and annotations, the area and the normals of
a mesh, clusters and region borders on it, and a volume sampled at its
vertices.  Which file belongs to which is the topic of :mod:`surf_files`.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals

from .viewer_common import note


# ---------- Reading surfaces and values ----------
def _nib_load_gifti(filename: str):
    """Load a ``.gii`` file with nibabel, repairing a stale external-file
    reference if needed.

    CAT12/CAT-Surface write large GIFTI arrays with ``Encoding=
    "ExternalFileBinary"``, storing the actual bytes in a sibling ``.dat``
    file that the ``.gii`` XML references by name (``ExternalFileName``).
    By convention that ``.dat`` file shares the exact basename of the
    ``.gii`` file.  If the pair gets renamed after the fact (e.g. a subject
    ID gets appended to both filenames by a batch-rename step) without the
    XML being regenerated, the internal reference points at a filename that
    no longer exists — even though the correctly-named ``.dat`` sits right
    next to the ``.gii``.  nibabel then raises ``GiftiParseError: Cannot
    locate external file ...``.

    Detect that case and retry against a patched copy of the XML that
    points ``ExternalFileName`` at ``<gii-basename>.dat`` instead.
    """
    try:
        return nib.load(filename)
    except Exception as e:
        if 'external file' not in str(e).lower():
            raise
        gii_path = Path(filename)
        actual_dat = gii_path.with_suffix('.dat')
        if not actual_dat.exists():
            raise
        try:
            text = gii_path.read_text(encoding='utf-8', errors='replace')
        except Exception:
            raise e
        patched, n = re.subn(
            r'ExternalFileName="[^"]*"',
            f'ExternalFileName="{actual_dat.resolve()}"',
            text,
        )
        if n == 0:
            raise e
            tmp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', suffix='.gii', delete=False, encoding='utf-8'
            ) as tf:
                tf.write(patched)
                tmp_name = tf.name
            return nib.load(tmp_name)
        except Exception:
            raise e
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except Exception:
                    pass


def _polydata_from_arrays(coords, faces, single: bool = False) -> vtkPolyData:
    """A triangle mesh from an (n, 3) vertex and an (m, 3) face array.

    Args:
        single: Keep the points in single precision, VTK's default for points.
    """
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(
        coords, dtype=np.float32 if single else np.float64), deep=True))
    faces = np.asarray(faces, dtype=np.int64)
    cells = vtkCellArray()
    offsets = np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtk(offsets, deep=True),
                  numpy_to_vtk(np.ascontiguousarray(faces.ravel()), deep=True))
    poly = vtkPolyData(); poly.SetPoints(pts); poly.SetPolys(cells)
    return poly


def _is_freesurfer_geometry(filename: str) -> bool:
    """Return True when the file starts with the FreeSurfer triangle-surface
    magic (``lh.pial``, ``lh.white``, ``lh.inflated``, …)."""
    try:
        with open(filename, 'rb') as f:
            return f.read(3) == b'\xff\xff\xfe'
    except Exception:
        return False


def read_freesurfer_mesh(filename: str) -> vtkPolyData:
    """Read a FreeSurfer binary surface (``lh.pial``, ``lh.white``, …).

    The vertices stay in FreeSurfer's tkregister space, centred on the brain,
    as CAT12's reader leaves them; the ``cras`` offset to scanner space is
    not applied.
    """
    coords, faces = nib.freesurfer.io.read_geometry(filename)
    return _polydata_from_arrays(coords, faces)


def read_gifti_mesh(filename: str) -> vtkPolyData:
    """Read a surface mesh from a GIFTI or FreeSurfer surface file.

    FreeSurfer binary surfaces (``lh.pial``, …) are recognised by their magic
    number and read with nibabel.

    Raises:
        RuntimeError: when the file holds no POINTSET/TRIANGLE arrays.
    """
    if _is_freesurfer_geometry(filename):
        return read_freesurfer_mesh(filename)
    g = _nib_load_gifti(filename)
    coords = None; faces = None
    for d in g.darrays:
        code = int(getattr(d, 'intent', getattr(d, 'intent_code', -1)) or -1)
        if code == 1008 and coords is None:  # POINTSET
            coords = d.data.astype(float)
        elif code == 1009 and faces is None:  # TRIANGLE
            faces = d.data.astype(np.int64)
    if coords is None or faces is None:
        # Heuristics
        for d in g.darrays:
            if coords is None and d.data.ndim == 2 and d.data.shape[1] == 3 and d.data.dtype.kind in 'fc':
                coords = d.data.astype(float)
            if faces is None and d.data.ndim == 2 and d.data.shape[1] == 3 and d.data.dtype.kind in 'iu':
                faces = d.data.astype(np.int64)
    if coords is None or faces is None:
        raise RuntimeError(f"Could not find POINTSET/TRIANGLE arrays in {filename}")
    # Handed over as arrays.  (A loop over the vertices and one over the
    # triangles took a third of a second per hemisphere, and a surface is
    # read more than once on the way to the window.)  Single precision, as
    # the points of the loop were.
    return _polydata_from_arrays(coords, faces, single=True)


def is_gifti_mesh_file(filename: str) -> bool:
    """Return True if the file holds a surface mesh: a .gii with
    POINTSET/TRIANGLE arrays or a FreeSurfer binary surface."""
    if _is_freesurfer_geometry(str(filename)):
        return True
    if not str(filename).lower().endswith('.gii'):
        return False
    try:
        poly = read_gifti_mesh(str(filename))
    except Exception:       # values, or nothing that can be read
        return False
    return poly.GetNumberOfPoints() > 0 and poly.GetNumberOfPolys() > 0


@lru_cache(maxsize=64)
def _gifti_point_count(filename: str) -> int:
    """Return the number of vertices of a GIFTI surface (0 when unreadable)."""
    try:
        return int(read_gifti_mesh(filename).GetNumberOfPoints())
    except Exception:
        return 0


@lru_cache(maxsize=64)
def _gifti_scalar_count(filename: str) -> int:
    """Return the number of scalar values in a ``.gii`` overlay.

    Returns 0 for surfaces (they hold geometry only) and for unreadable files.
    The array dimensions are taken from the XML header, so the companion
    ``.dat`` of an ExternalFileBinary pair does not have to be read.
    """
    if not str(filename).lower().endswith('.gii'):
        return 0
    try:
        g = _nib_load_gifti(filename)
    except Exception:
        return 0
    for d in getattr(g, 'darrays', []):
        code = int(getattr(d, 'intent', getattr(d, 'intent_code', -1)) or -1)
        if code in (1008, 1009):  # POINTSET / TRIANGLE – geometry, not values
            continue
        try:
            dims = [int(v) for v in getattr(d, 'dims', []) if int(v) > 0]
            if dims:
                return int(np.prod(dims))
            return int(np.asarray(d.data).size)
        except Exception:
            continue
    return 0


def _is_scalars_only_gifti(filename: str) -> bool:
    """True for an existing ``.gii`` that holds values but no surface.

    Such a file can only be an overlay, whatever it is called.  CAT12/TFCE
    statistic results (``TFCE_log_pFWE_0001.gii`` plus its ``.dat``) are the
    common case: the name follows no convention, and the ``SPM.mat`` that
    would otherwise mark the directory is not always kept next to them.
    """
    if not str(filename).lower().endswith('.gii') or not Path(filename).exists():
        return False
    return _gifti_point_count(str(filename)) <= 0 and _gifti_scalar_count(str(filename)) > 0


def _double_array(values) -> vtkDoubleArray:
    """One value per vertex as the array VTK takes them in.

    Handed over whole.  Setting the values one by one in a loop took 50 ms
    for the 150 000 vertices of a hemisphere, on every overlay that is read.
    """
    return numpy_to_vtk(np.ascontiguousarray(values, dtype=np.float64), deep=True)


def _split_scalars(arr: vtkDoubleArray, n_left: int, n_right: int) -> Tuple[vtkDoubleArray, vtkDoubleArray]:
    """Split a concatenated LH+RH scalar array into per-hemisphere arrays."""
    values = vtk_to_numpy(arr)
    return (_double_array(values[:n_left]),
            _double_array(values[n_left:n_left + n_right]))


def _gifti_values(filename: str) -> vtkDoubleArray:
    """The first array of a ``.gii`` that holds one value per vertex.

    Read with nibabel, which also follows the reference of SPM's results to
    their ``.dat`` file.
    """
    for d in _nib_load_gifti(filename).darrays:
        code = int(getattr(d, 'intent', getattr(d, 'intent_code', -1)) or -1)
        if code in (1008, 1009):  # POINTSET / TRIANGLE – skip geometry
            continue
        if d.data.ndim == 1 or (d.data.ndim == 2 and 1 in d.data.shape):
            return _double_array(np.nan_to_num(d.data.reshape(-1).astype(float), nan=0.0))
    raise RuntimeError(f"No scalar data array found in {filename}")


def _is_freesurfer_morph(filename: str) -> bool:
    """Return True when the file starts with the FreeSurfer curv magic.

    ``nibabel.freesurfer.read_morph_data`` also accepts the legacy format,
    which has no magic number, so it silently returns nonsense for text or
    other binary files.  Requiring the magic keeps plain-text overlays
    (which frequently have no file extension either) on the text path.
    """
    try:
        with open(filename, 'rb') as f:
            return f.read(3) == b'\xff\xff\xff'
    except Exception:
        return False


def read_scalars(filename: str) -> vtkDoubleArray:
    """Read one value per vertex from an overlay file.

    Handles GIFTI (including SPM's ``.gii`` + ``.dat`` pair), FreeSurfer morph
    data such as thickness or curv, and plain text with one value per line.
    FreeSurfer annotations hold regions rather than values; the viewer shows
    them as an atlas (Viewer.set_atlas).
    """
    ext = Path(filename).suffix.lower()
    if ext == ".annot":
        raise RuntimeError(f"{Path(filename).name} is an annotation: it holds regions, "
                           "not values, and is shown as an atlas")

    if ext == ".gii":
        return _gifti_values(filename)

    # FreeSurfer morph data (thickness/curv/sulc, with or without extension).
    # Only when the file really carries the curv magic: nibabel happily
    # misreads other content as the legacy format and returns garbage counts.
    if _is_freesurfer_morph(filename):
        try:
            values = nib.freesurfer.io.read_morph_data(filename)
            return _double_array(np.nan_to_num(values.astype(float), nan=0.0))
        except Exception as exc:
            note(f"{Path(filename).name} does not read as FreeSurfer morph "
                 f"data ({exc}); trying the remaining formats")

    # Plain text, one value per line; other lines, such as a header, are left
    # out, and so is what their characters are in another encoding
    data: List[float] = []
    with open(filename, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                data.append(float(line.split()[0]))
            except (IndexError, ValueError):
                continue
    if not data:
        raise RuntimeError(f"Unsupported overlay format for {filename}. Use GIFTI, FreeSurfer morph, or text.")
    return _double_array(np.nan_to_num(np.array(data, dtype=float), nan=0.0))


def read_annotation(path: str) -> Tuple["np.ndarray", List[str]]:
    """Vertex labels and region names of a FreeSurfer ``.annot`` file.

    Returns:
        The label of every vertex as an index into the returned names, and the
        names themselves.  Unlabelled vertices carry -1.

    Raises:
        RuntimeError: when the file cannot be read.
    """
    try:
        labels, _ctab, names = nib.freesurfer.io.read_annot(str(path))
    except Exception as exc:
        raise RuntimeError(f"cannot read {os.path.basename(str(path))}: {exc}")
    # Region names are not guaranteed to be UTF-8: annots written by CAT's
    # own writer before cat-surf 1.0.29 could carry heap bytes after the name.
    decoded = [n.decode(errors="replace") if isinstance(n, bytes) else str(n)
               for n in names]
    return np.asarray(labels), [n.strip() for n in decoded]


def read_annotation_colours(path: str) -> "np.ndarray":
    """The colour of every region of an ``.annot`` file, as (regions, 3) in 0..1.

    In the order of the names read_annotation() returns, so a vertex label
    indexes it directly.
    """
    try:
        _labels, ctab, _names = nib.freesurfer.io.read_annot(str(path))
    except Exception as exc:
        raise RuntimeError(f"cannot read {os.path.basename(str(path))}: {exc}")
    return np.asarray(ctab, dtype=float)[:, :3] / 255.0


# ---------- The mesh ----------
def _triangles(poly) -> "np.ndarray":
    """The triangles of *poly*, as an (n, 3) index array of its own.

    Read from the cell array's connectivity, not from ``GetPolys().GetData()``:
    since VTK 9.6 that call exports the legacy layout into one internal buffer
    each time, so a view taken earlier points into freed memory once anything
    asks again (garbage vertex indices, seen on Linux).

    Raises:
        ValueError: when the surface holds anything but triangles.
    """
    cells = poly.GetPolys()
    offsets = vtk_to_numpy(cells.GetOffsetsArray())
    if np.any(np.diff(offsets) != 3):
        raise ValueError("the surface is not made of triangles")
    return vtk_to_numpy(cells.GetConnectivityArray()).astype(np.int64).reshape(-1, 3)


def surface_arrays(poly: vtkPolyData) -> Tuple["np.ndarray", "np.ndarray"]:
    """Vertices and triangles of *poly*, as the arrays cat_surf works on.

    Raises:
        ValueError: when the surface holds anything but triangles.
    """
    points = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    return points, _triangles(poly)


def split_combined_mesh(
    poly: vtkPolyData,
    n_left: int,
) -> Tuple[vtkPolyData, vtkPolyData]:
    """Split a combined LH+RH mesh into separate left and right polydata.

    The first *n_left* vertices are the left hemisphere, the rest the right.
    Each half keeps the triangles that lie in it as a whole.

    Args:
        poly: The surface, the vertices of both hemispheres one after the other.
        n_left: Number of vertices of the left hemisphere.

    Returns:
        (poly_l, poly_r): Separate vtkPolyData objects.
    """
    points, faces = surface_arrays(poly)

    def half(start: int, end: int) -> vtkPolyData:
        inside = np.all((faces >= start) & (faces < end), axis=1)
        return _polydata_from_arrays(points[start:end], faces[inside] - start, single=True)

    return half(0, n_left), half(n_left, len(points))


def add_point_normals(poly: Optional[vtkPolyData]) -> Optional[vtkPolyData]:
    """Store smooth vertex normals on a mesh, in place.

    Without normals VTK lights every triangle on its own, which makes a folded
    surface look grainy.  Points, cells and the other arrays are left as they
    are, so the mesh stays the same object for everything that refers to it.
    """
    if poly is None or poly.GetNumberOfPolys() == 0:
        return poly
    normals = vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.SplittingOff()           # a cortex has no hard edges
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOff()   # flat patches are open; meshes already face outwards
    normals.Update()
    result = normals.GetOutput().GetPointData().GetNormals()
    if result is not None and result.GetNumberOfTuples() == poly.GetNumberOfPoints():
        poly.GetPointData().SetNormals(result)
    return poly


def smooth_on_mesh(values, poly: vtkPolyData, iterations: int) -> "np.ndarray":
    """Average per-vertex values with their neighbours, *iterations* times.

    Values outside the 1st to 99th percentile are clipped first: curvature
    computed on the mesh has spikes at nearly degenerate triangles, and the
    averaging would otherwise spread them over their neighbourhood.
    """
    values = np.asarray(values, dtype=float)
    polys = poly.GetPolys()
    cells = vtk_to_numpy(polys.GetConnectivityArray())
    finite = np.isfinite(values)
    if (iterations <= 0 or not finite.any() or len(values) != poly.GetNumberOfPoints()
            or polys.GetMaxCellSize() != 3 or cells.size != 3 * polys.GetNumberOfCells()):
        return values
    low, high = np.percentile(values[finite], [1, 99])
    smoothed = np.clip(np.where(finite, values, 0.5 * (low + high)), low, high)
    triangles = cells.reshape(-1, 3)
    first, second = triangles.ravel(), triangles[:, [1, 2, 0]].ravel()   # every edge, once per triangle
    n = len(smoothed)
    count = np.maximum(np.bincount(first, minlength=n) + np.bincount(second, minlength=n), 1)
    for _ in range(iterations):
        neighbours = (np.bincount(first, weights=smoothed[second], minlength=n)
                      + np.bincount(second, weights=smoothed[first], minlength=n))
        smoothed = 0.5 * smoothed + 0.5 * neighbours / count
    return smoothed


def vertex_areas(poly) -> "np.ndarray":
    """Surface area belonging to each vertex (a third of its triangles).

    Cluster sizes are reported in mm2 rather than in vertices: a 32k mesh has
    vertices of unequal size, and a count means nothing across resolutions.
    """
    points = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    triangles = _triangles(poly)
    areas = np.zeros(len(points), dtype=float)
    if triangles.size == 0:
        return areas
    a, b, c = (points[triangles[:, 0]], points[triangles[:, 1]],
               points[triangles[:, 2]])
    face = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    for column in range(3):
        np.add.at(areas, triangles[:, column], face / 3.0)
    return areas


# ---------- What is found on it ----------
def default_overlay_range(values, threshold: float = 0.0,
                          logp: bool = False) -> Optional[Tuple[float, float]]:
    """The value range an overlay is coloured over, as cat_surf_results picks it.

    Three rules, taken from ``cat_surf_results.m``:

    * data with negative values is scaled symmetrically, so the two tails get
      the same amount of colour;
    * a -log10(p) map is rounded outwards to whole numbers;
    * when nothing lies below the negative threshold, the range *starts* at
      the threshold — otherwise the lower part of the colormap is spent on
      values that are hidden anyway.

    Args:
        values: The overlay values (both hemispheres together).
        threshold: Where the map is thresholded, i.e. the upper edge of the
            clip window; 0 for an unthresholded map.
        logp: True for a -log10(p) map.

    Returns:
        (low, high), or None when there is nothing to scale.
    """
    data = np.asarray(values, dtype=float).ravel()
    data = data[np.isfinite(data)]
    if data.size == 0:
        return None
    low, high = float(data.min()), float(data.max())
    if low < 0:
        edge = max(abs(low), abs(high))
        low, high = -edge, edge
    if logp:
        low, high = float(math.floor(low)), float(math.ceil(high))
    threshold = abs(float(threshold))
    if threshold > 0 and float(data.min()) > -threshold:
        # One-sided: the colours start where the map does
        low = threshold
    if not high > low:
        return None
    return (low, high)


def find_surface_clusters(poly, values, threshold: float,
                          min_area: float = 0.0) -> List[dict]:
    """Connected regions of a surface where |values| exceeds *threshold*.

    Both tails are searched, and a cluster never mixes them: neighbouring
    vertices only join when they have the same sign, so a positive and a
    negative blob that touch stay two findings.

    Args:
        poly: The hemisphere the values belong to.
        values: One value per vertex.
        threshold: Vertices with ``|value| > threshold`` take part.
        min_area: Drop clusters smaller than this (mm2).

    Returns:
        One dict per cluster with its peak value, peak vertex, area in mm2 and
        number of vertices, ordered by descending peak.
    """
    values = np.asarray(values, dtype=float)
    triangles = _triangles(poly)
    if triangles.size == 0 or values.size == 0:
        return []
    areas = vertex_areas(poly)

    above = np.abs(values) > float(threshold)
    if not above.any():
        return []
    # Edges of the mesh, kept only where both ends are in the same tail
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]],
                       triangles[:, [2, 0]]])
    keep = (above[edges[:, 0]] & above[edges[:, 1]]
            & (np.sign(values[edges[:, 0]]) == np.sign(values[edges[:, 1]])))
    edges = edges[keep]

    count = len(values)
    graph = sparse.coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    number, labels = csgraph.connected_components(graph, directed=False)
    labels = np.where(above, labels, -1)

    clusters = []
    for label in range(number):
        members = np.flatnonzero(labels == label)
        if members.size == 0:
            continue
        area = float(areas[members].sum())
        if area < min_area:
            continue
        peak = int(members[np.argmax(np.abs(values[members]))])
        clusters.append({
            'peak_value': float(values[peak]),
            'peak_vertex': peak,
            'vertices': int(members.size),
            'area': area,
        })
    clusters.sort(key=lambda c: abs(c['peak_value']), reverse=True)
    return clusters


def atlas_border_lines(poly, labels) -> vtkPolyData:
    """The boundaries between atlas regions, as line segments on the surface.

    cat_surf_results draws the 0.5-isocontour of every region in turn; the
    same lines come out of one pass over the triangles, taking the segment
    between the midpoints of the edges whose ends belong to different regions
    (a triangle with three different regions is closed through its centre).

    Args:
        poly: The surface the labels belong to.
        labels: One region number per vertex.

    Returns:
        Polydata holding the border segments; empty when there is nothing to
        draw.
    """
    border = vtkPolyData()
    points = vtkPoints()
    lines = vtkCellArray()
    border.SetPoints(points)
    border.SetLines(lines)
    if poly is None or labels is None or poly.GetNumberOfPoints() != len(labels):
        return border
    coordinates = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    triangles = _triangles(poly)
    if triangles.size == 0:
        return border
    labels = np.asarray(labels)
    corners = labels[triangles]

    midpoints = {}
    for first, second in ((0, 1), (1, 2), (2, 0)):
        midpoints[(first, second)] = 0.5 * (coordinates[triangles[:, first]]
                                            + coordinates[triangles[:, second]])
    centres = coordinates[triangles].mean(axis=1)

    segments = []
    differs = {pair: corners[:, pair[0]] != corners[:, pair[1]]
               for pair in ((0, 1), (1, 2), (2, 0))}
    crossings = sum(differs.values())          # 0, 2 or 3 edges per triangle
    two = crossings == 2
    if two.any():
        cut = [pair for pair in differs]
        for i, first in enumerate(cut):
            for second in cut[i + 1:]:
                both = two & differs[first] & differs[second]
                if both.any():
                    segments.append((midpoints[first][both],
                                     midpoints[second][both]))
    three = crossings == 3
    if three.any():
        for pair in differs:
            segments.append((midpoints[pair][three], centres[three]))

    if not segments:
        return border
    starts = np.vstack([start for start, _ in segments])
    ends = np.vstack([end for _, end in segments])
    coords = np.empty((2 * len(starts), 3), dtype=float)
    coords[0::2] = starts
    coords[1::2] = ends
    points.SetData(numpy_to_vtk(coords, deep=True))
    for index in range(len(starts)):
        lines.InsertNextCell(2)
        lines.InsertCellPoint(2 * index)
        lines.InsertCellPoint(2 * index + 1)
    return border


# ---------- Mapping a volume onto it ----------

#: How a volume is read along the surface normal, as the CAT_Vol2Surf
#: arguments (menu label, -start, -end, -steps).  Both keep its default
#: mapping function, the value of largest magnitude, which for the single
#: sample at the crossing is simply that sample; 'band' is CAT_Vol2Surf
#: with no arguments at all.
VOL2SURF_SAMPLING = {
    'crossing': ("At the crossing", 0.0, 0.0, 1),
    'band': ("Largest in ±0.5 mm (7 steps)", -0.5, 0.5, 7),
}


def load_volume_for_mapping(path: str) -> Tuple["np.ndarray", "np.ndarray"]:
    """A NIfTI volume as the ``(array, affine)`` pair cat_surf samples.

    Read once, so that several surfaces and both hemispheres do not read the
    file again each.  The header scaling is applied, so the values are the
    intensities the volume window shows.
    """
    image = nib.load(str(path))
    data = image.get_fdata(dtype=np.float32)
    if data.ndim < 3:
        raise ValueError(f"{Path(path).name} is not a 3D volume")
    return data, image.affine


def map_volume_to_surface(volume, poly: vtkPolyData,
                          sampling: str = 'crossing') -> "np.ndarray":
    """The intensity of *volume* at every vertex of *poly*.

    What ``CAT_Vol2Surf -start S -end E -steps N`` writes for the
    :data:`VOL2SURF_SAMPLING` entry *sampling*.  'crossing' takes a single
    sample where the surface passes through the volume and none along the
    normal, so the value belongs to this surface and not to its neighbours;
    'band' takes the largest of seven over ±0.5 mm.  It is computed
    in-process by the CAT-Surface binding the pipeline uses for its own
    ``intensity_*`` maps, which gives the same values without a temporary
    file.

    Args:
        volume: NIfTI path, or what :func:`load_volume_for_mapping` returns.
        poly: The surface, in the millimetre space of the volume.
        sampling: A key of :data:`VOL2SURF_SAMPLING`.

    Returns:
        One value per vertex, with NaN turned into 0 as for overlay files.
    """
    import cat_surf
    _label, start, end, steps = VOL2SURF_SAMPLING[sampling]
    vertices, faces = surface_arrays(poly)
    values, _grid = cat_surf.vol2surf(
        volume, vertices, faces,
        grid_start=start, grid_end=end, grid_steps=steps, map_func="maxabs")
    return np.nan_to_num(np.asarray(values, dtype=np.float64).ravel(), nan=0.0)
