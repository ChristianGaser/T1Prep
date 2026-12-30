"""Reading and writing registration transforms.

- ITK/ANTs plain-text affines (``#Insight Transform File V1.0``), the format
  fMRIPrep uses for its rigid and affine transforms;
- ITK ``CompositeTransform`` HDF5 files (``*_xfm.h5``) and SPM12 deformation
  fields (``y_*.nii``).

Kept apart from :mod:`t1prep.segment`: the module itself needs only numpy,
nibabel and scipy (plus h5py for the composite writer), not the segmentation
models.
"""

from __future__ import annotations

import platform

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

__all__ = [
    "save_affine_itk_txt",
    "save_affines_itk_txt",
    "load_affine_itk_txt",
    "save_deformation_spm",
    "save_deformation_h5",
]


# ---------------------------------------------------------------------------
# Plain-text affines
# ---------------------------------------------------------------------------


def save_affine_itk_txt(affine_ras: np.ndarray, out_path: str) -> None:
    """Save a 4x4 RAS affine matrix as an ITK/ANTs plain-text transform file.

    Writes the ``#Insight Transform File V1.0`` format used by ANTs, ITK,
    and fMRIPrep.  Handles the RAS→LPS coordinate-system conversion: the
    3x3 rotation/scaling block and the translation vector are both negated
    on their x and y components before writing.

    Args:
        affine_ras: 4x4 affine matrix in RAS coordinates.
        out_path: Output file path (should end with ``.txt``).
    """
    save_affines_itk_txt([affine_ras], out_path)


def save_affines_itk_txt(affines_ras, out_path: str) -> None:
    """Save several 4x4 RAS affines as one ITK/ANTs plain-text transform file.

    The transforms follow one another, numbered from 0, as in the per-volume
    head-motion transforms fMRIPrep writes and reads.  Each is converted as
    in :func:`save_affine_itk_txt`.

    Args:
        affines_ras: Sequence of 4x4 affine matrices in RAS coordinates.
        out_path: Output file path (should end with ``.txt``).
    """
    ras2lps = np.diag([-1.0, -1.0, 1.0])
    with open(out_path, "w") as fh:
        fh.write("#Insight Transform File V1.0\n")
        for index, affine_ras in enumerate(affines_ras):
            affine_ras = np.asarray(affine_ras, dtype=np.float64)
            M_lps = ras2lps @ affine_ras[:3, :3] @ ras2lps
            T_lps = ras2lps @ affine_ras[:3, 3]
            params = np.concatenate([M_lps.ravel(order="C"), T_lps])
            if index:
                fh.write("\n")
            fh.write(f"#Transform {index}\n")
            fh.write("Transform: AffineTransform_float_3_3\n")
            fh.write("Parameters: " + " ".join(f"{v:.10g}" for v in params) + "\n")
            fh.write("FixedParameters: 0 0 0\n")


def load_affine_itk_txt(path: str) -> np.ndarray:
    """Read an ITK plain-text affine back into a 4x4 RAS matrix.

    Args:
        path: An ``#Insight Transform File V1.0`` file holding a single
            affine or rigid transform.

    Returns:
        The 4x4 transform in RAS coordinates.

    Raises:
        ValueError: If the file carries no ``Parameters:`` line.
    """
    parameters = center = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("Parameters:"):
                parameters = np.array(line.split(":", 1)[1].split(), dtype=np.float64)
            elif line.startswith("FixedParameters:"):
                center = np.array(line.split(":", 1)[1].split(), dtype=np.float64)
    if parameters is None:
        raise ValueError(f"No 'Parameters:' line in {path}")

    matrix, translation = parameters[:9].reshape(3, 3), parameters[9:12]
    center = np.zeros(3) if center is None or center.size < 3 else center[:3]
    ras2lps = np.diag([-1.0, -1.0, 1.0])
    out = np.eye(4)
    out[:3, :3] = ras2lps @ matrix @ ras2lps
    # ITK rotates about `center`; fold that back into a plain translation.
    out[:3, 3] = ras2lps @ (center + translation - matrix @ center)
    return out


# ---------------------------------------------------------------------------
# Deformation fields
# ---------------------------------------------------------------------------


#: Reference grid the displacement fields are written on: the grid of
#: ``tpl-MNI152NLin2009cAsym_res-01``, which is what ANTs uses for the warp
#: it stores in fMRIPrep's ``*_mode-image_xfm.h5``.  T1Prep's own warp lives on
#: the smaller 1.5 mm ``Template_4_GS`` grid; resampling it onto the full MNI
#: field of view matters because ITK returns a *zero* displacement for points
#: outside a displacement field's buffer, which would tear the transform at the
#: template edge when fMRIPrep normalises whole-head BOLD data.
MNI152NLIN2009CASYM_SHAPE = (193, 229, 193)
MNI152NLIN2009CASYM_AFFINE = np.array(
    [
        [1.0, 0.0, 0.0, -96.0],
        [0.0, 1.0, 0.0, -132.0],
        [0.0, 0.0, 1.0, -78.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

#: RAS (NIfTI) to LPS (ITK/ANTs) axis flip.
_RAS2LPS = np.diag([-1.0, -1.0, 1.0])


def save_deformation_spm(mm: np.ndarray, affine: np.ndarray, out_path: str) -> None:
    """Save a deformation as an SPM12-compatible field (``y_*.nii``).

    SPM reads a 5-D array ``[X, Y, Z, 1, 3]``; given a 4-D one it fails with
    "Index exceeds the number of array elements".  The grid is that of the
    templates: ``Normalise: Write`` derives its default bounding box from it.

    Args:
        mm: ``(X, Y, Z, 3)``, for every voxel of the templates the position in
            the scan it pulls from, in RAS millimetres.
        affine: Voxel-to-world matrix of the templates.
        out_path: Output ``.nii`` path.
    """
    field = nib.Nifti1Image(mm[:, :, :, None, :].astype(np.float32), affine)
    nib.save(nib.as_closest_canonical(field), out_path)


def _resample_displacement(
    displacement: np.ndarray,
    affine: np.ndarray,
    out_shape,
    out_affine: np.ndarray,
    pre_displacement=None,
    post_displacement=None,
) -> np.ndarray:
    """Interpolate an RAS displacement field onto another grid.

    Extrapolates by edge replication rather than with zeros, so the field stays
    continuous where the output grid reaches past T1Prep's template.

    Args:
        displacement: ``(x, y, z, 3)`` RAS displacement.
        affine: Voxel-to-world matrix of its grid.
        out_shape: Target grid shape.
        out_affine: Target grid RAS affine.
        pre_displacement: RAS displacement field applied to each output point
            *before* T1Prep's warp is looked up.  Used to retarget the
            composite at another template by stepping through the fixed
            template-to-template warp first.
        post_displacement: RAS displacement field applied to the mapped point
            *after* T1Prep's warp, for the opposite direction.

    Returns:
        The displacement resampled to ``(*out_shape, 3)``.
    """

    def field(image):
        """The displacements of an image, and the matrix from RAS to its voxels."""
        image = nib.as_closest_canonical(image)
        data = np.asarray(image.dataobj, dtype=np.float64)
        return data[:, :, :, 0, :] if data.ndim == 5 else data, np.linalg.inv(image.affine)

    def sample(data, to_voxel, ras):
        """Look an RAS displacement field up at RAS points."""
        vox = np.einsum("ij,jxyz->ixyz", to_voxel[:3, :3], ras) + to_voxel[:3, 3, None, None, None]
        return np.stack(
            [map_coordinates(data[..., c], vox, order=1, mode="nearest") for c in range(3)]
        )

    warp = displacement, np.linalg.inv(affine)
    before = field(pre_displacement) if pre_displacement is not None else None
    after = field(post_displacement) if post_displacement is not None else None
    out = np.empty((*out_shape, 3), dtype=np.float32)

    # One slab at a time: the coordinate arrays for the full 193x229x193 grid
    # would be several hundred megabytes on their own.
    for i in range(out_shape[0]):
        index = np.indices((1, *out_shape[1:]), dtype=np.float64)
        index[0] += i
        ras = np.einsum("ij,jxyz->ixyz", out_affine[:3, :3], index) + out_affine[:3, 3, None, None, None]
        # Step into the space T1Prep's warp is defined on before looking it up,
        # so the stored displacement spans both hops.
        move = sample(*before, ras) if before else 0.0
        move = move + sample(*warp, ras + move)
        if after:
            move = move + sample(*after, ras + move)
        out[i] = np.moveaxis(move, 0, -1)[0]
    return out


def _itk_affine(affine_ras: np.ndarray):
    """Build the ITK datasets for an ``AffineTransform_float_3_3``.

    Args:
        affine_ras: 4×4 affine in RAS millimetres.

    Returns:
        Tuple ``(transform_type, fixed_parameters, parameters)``.
    """
    matrix = _RAS2LPS @ affine_ras[:3, :3] @ _RAS2LPS
    translation = _RAS2LPS @ affine_ras[:3, 3]
    return (
        "AffineTransform_float_3_3",
        np.zeros(3),  # centre of rotation
        np.concatenate([matrix.ravel(order="C"), translation]),
    )


def _itk_displacement_field(displacement: np.ndarray, affine: np.ndarray):
    """Build the ITK datasets for a ``DisplacementFieldTransform_float_3_3``.

    Args:
        displacement: ``(x, y, z, 3)`` RAS displacement field.
        affine: RAS affine of the field's grid.

    Returns:
        Tuple ``(transform_type, fixed_parameters, parameters)``.
    """
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    direction = (_RAS2LPS @ affine[:3, :3]) / spacing
    origin = _RAS2LPS @ affine[:3, 3]
    fixed = np.concatenate(
        [
            np.array(displacement.shape[:3], dtype=np.float64),
            origin,
            spacing,
            direction.ravel(order="C"),
        ]
    )
    # ITK buffers vector images component-fastest, then x, then y, then z.
    # ``ravel`` already copies, so flip x and y to LPS on its result rather than
    # on a second full-size copy of the field.
    parameters = np.moveaxis(displacement, -1, 0).ravel(order="F")
    parameters[0::3] *= -1.0
    parameters[1::3] *= -1.0
    return "DisplacementFieldTransform_float_3_3", fixed, parameters


def _write_itk_composite(out_path: str, transforms) -> None:
    """Write an ITK ``CompositeTransform`` HDF5 file.

    Mirrors the layout ITK 5.x writes from ANTs: variable-length ASCII
    type strings, ``float64`` fixed parameters, gzip-compressed ``float32``
    parameters, and a group ``0`` that carries only the composite's type.

    Args:
        out_path: Destination ``.h5`` path.
        transforms: ``(type, fixed_parameters, parameters)`` tuples in ITK queue
            order.  ITK applies the queue back to front, so the transform that
            acts *first* is written last.

    Raises:
        ImportError: If ``h5py`` is not installed.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required to save deformation fields as HDF5. "
            "Install it with: pip install h5py"
        ) from exc

    string_dtype = h5py.string_dtype(encoding="ascii")

    def write_string(parent, name, value):
        dataset = parent.create_dataset(name, (1,), dtype=string_dtype)
        dataset[0] = value

    with h5py.File(out_path, "w") as hf:
        write_string(hf, "HDFVersion", h5py.version.hdf5_version)
        # Declares the format generation, not a library T1Prep links against;
        # ITK and nitransforms record it but do not check it on read.
        write_string(hf, "ITKVersion", "5.4.0")
        write_string(hf, "OSName", platform.system())
        write_string(hf, "OSVersion", platform.release())
        group = hf.create_group("TransformGroup")
        write_string(group.create_group("0"), "TransformType",
                     "CompositeTransform_float_3_3")
        for i, (transform_type, fixed, parameters) in enumerate(transforms, start=1):
            sub = group.create_group(str(i))
            write_string(sub, "TransformType", transform_type)
            sub.create_dataset(
                "TransformFixedParameters", data=np.asarray(fixed, dtype=np.float64)
            )
            parameters = np.asarray(parameters, dtype=np.float32)
            sub.create_dataset(
                "TransformParameters",
                data=parameters,
                chunks=(min(parameters.size, 1048576),),
                compression="gzip",
                compression_opts=5,
            )


def save_deformation_h5(
    mm: np.ndarray,
    affine: np.ndarray,
    linear: np.ndarray,
    out_path: str,
    inverse: bool = False,
    ref_shape=MNI152NLIN2009CASYM_SHAPE,
    ref_affine: np.ndarray = MNI152NLIN2009CASYM_AFFINE,
    template_displacement=None,
) -> None:
    """Save T1Prep's registration as an ANTs/ITK-compatible composite HDF5 file.

    The file holds a linear and a non-linear stage, as ANTs splits them: the
    two-element ITK ``CompositeTransform`` that ``antsApplyTransforms`` and
    fMRIPrep consume.

    Following ITK, the stored transforms map points from the *output* image's
    space back to the *input* image's space, which is the opposite of the
    direction the BIDS ``from-``/``to-`` filename entities name.  So the default
    (``inverse=False``) writes the ``from-T1w_to-MNI152NLin2009cAsym`` file, the
    one that resamples T1w *images* into MNI.

    Args:
        mm: ``(X, Y, Z, 3)`` in RAS millimetres: for every voxel of the
            templates the position in the scan it pulls from, or with
            ``inverse`` for every voxel of the affinely registered scan its
            position in the templates.
        affine: Voxel-to-world matrix of that grid, in the space of the
            templates.
        linear: 4x4 affine registration from the millimetres of the templates
            to those of the scan.
        out_path: Output file path (should end with ``.h5``).
        inverse: Write the ``from-MNI152NLin2009cAsym_to-T1w`` composite.
        ref_shape: Grid shape for the stored displacement field.
        ref_affine: RAS affine of the grid for the stored displacement field.
        template_displacement: A fixed template-to-template RAS displacement
            field, to retarget the composite at a second template.  It is
            applied before T1Prep's warp in the forward direction and after it
            in the inverse one, so the same field serves both -- pass the one
            whose direction matches ``inverse``.
    """
    to_templates = np.linalg.inv(linear)
    target = mm if inverse else mm @ to_templates[:3, :3].T + to_templates[:3, 3]
    index = np.moveaxis(np.indices(mm.shape[:3], dtype=np.float64), 0, -1)
    field = _itk_displacement_field(
        _resample_displacement(
            target - (index @ affine[:3, :3].T + affine[:3, 3]),
            affine,
            ref_shape,
            ref_affine,
            pre_displacement=None if inverse else template_displacement,
            post_displacement=template_displacement if inverse else None,
        ),
        np.asarray(ref_affine, dtype=np.float64),
    )
    if inverse:
        # Points run native -> linear -> non-linear, so the affine is applied
        # first and therefore written last.
        _write_itk_composite(out_path, [field, _itk_affine(to_templates)])
    else:
        _write_itk_composite(out_path, [_itk_affine(linear), field])
