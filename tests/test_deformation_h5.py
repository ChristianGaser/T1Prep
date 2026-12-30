"""Tests for the ANTs/ITK composite writer in :mod:`t1prep.transforms`.

The oracle for the file layout is a plain-NumPy reader written from the ITK
``CompositeTransform`` spec rather than from the writer under test.
"""

import numpy as np
import nibabel as nib
import pytest

h5py = pytest.importorskip("h5py")

# Allow running tests without installing the package (repo checkout / editable dev)
import sys as _sys
from pathlib import Path as _Path
_SRC = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))

from t1prep.transforms import save_deformation_h5

RAS2LPS = np.diag([-1.0, -1.0, 1.0])


# ---------------------------------------------------------------------------
# Independent ITK reader
# ---------------------------------------------------------------------------
def _read_composite(path):
    """Return ``[(type, fixed, params), ...]`` in ITK queue order."""
    out = []
    with h5py.File(path, "r") as hf:
        group = hf["TransformGroup"]
        for key in sorted(group, key=int):
            ttype = group[key]["TransformType"][0]
            ttype = ttype.decode() if isinstance(ttype, bytes) else ttype
            if ttype.startswith("Composite"):
                continue
            out.append(
                (
                    ttype,
                    np.asarray(group[key]["TransformFixedParameters"], dtype=np.float64),
                    np.asarray(group[key]["TransformParameters"], dtype=np.float64),
                )
            )
    return out


def _apply_composite(path, points_ras):
    """Map RAS points through the composite, following the ITK spec."""
    from scipy.ndimage import map_coordinates

    stages = []
    for ttype, fixed, params in _read_composite(path):
        if "Affine" in ttype:
            matrix, translation, centre = params[:9].reshape(3, 3), params[9:12], fixed[:3]

            def stage(p, m=matrix, t=translation, c=centre):
                return (p - c) @ m.T + c + t

        else:
            size = fixed[:3].astype(int)
            origin, spacing = fixed[3:6], fixed[6:9]
            direction = fixed[9:18].reshape(3, 3)
            # ITK buffers vector images component-fastest, then x, then y, then z.
            field = params.reshape(size[2], size[1], size[0], 3).transpose(2, 1, 0, 3)
            inverse = np.linalg.inv(direction * spacing)

            def stage(p, f=field, o=origin, inv=inverse):
                index = (p - o) @ inv.T
                shift = np.stack(
                    [map_coordinates(f[..., c], index.T, order=1, mode="nearest")
                     for c in range(3)],
                    axis=-1,
                )
                return p + shift

        stages.append(stage)

    points = points_ras @ RAS2LPS.T
    for stage in reversed(stages):          # ITK applies the queue back to front
        points = stage(points)
    return points @ RAS2LPS.T


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
WARP_SHAPE = (9, 11, 13)
WARP_AFFINE = np.array(
    [[2.0, 0.0, 0.0, -8.0], [0.0, 2.0, 0.0, -10.0], [0.0, 0.0, 2.0, -12.0], [0, 0, 0, 1.0]]
)
REF_SHAPE = (11, 12, 13)
REF_AFFINE = np.array(
    [[1.5, 0.0, 0.0, -7.5], [0.0, 1.5, 0.0, -8.0], [0.0, 0.0, 1.5, -9.0], [0, 0, 0, 1.0]]
)

#: From the millimetres of the templates to those of the scan
LINEAR = np.array(
    [
        [0.92, 0.05, -0.03, 1.6],
        [-0.04, 0.88, 0.07, -2.5],
        [0.02, -0.06, 0.95, 0.4],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _grid_mm(shape, affine):
    """The RAS millimetres of every voxel of a grid."""
    index = np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1)
    return nib.affines.apply_affine(affine, index)


def _ref_points():
    """Interior points of the reference grid, in RAS mm."""
    index = np.indices(REF_SHAPE, dtype=np.float64)
    ras = np.einsum("ij,jxyz->xyzi", REF_AFFINE[:3, :3], index) + REF_AFFINE[:3, 3]
    return ras[2:-2, 2:-2, 2:-2].reshape(-1, 3)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_forward_goes_where_the_deformation_says(tmp_path):
    rng = np.random.default_rng(0)
    own = _grid_mm(WARP_SHAPE, WARP_AFFINE)
    in_scan = nib.affines.apply_affine(LINEAR, own + rng.standard_normal(own.shape))
    path = tmp_path / "fwd.h5"
    save_deformation_h5(
        in_scan, WARP_AFFINE, LINEAR, str(path), ref_shape=WARP_SHAPE, ref_affine=WARP_AFFINE
    )
    # At the voxels of the field, where nothing is interpolated
    got = _apply_composite(str(path), own.reshape(-1, 3))
    np.testing.assert_allclose(got, in_scan.reshape(-1, 3), atol=1e-3)


def test_no_deformation_gives_the_affine_alone(tmp_path):
    """Also for a field stored with its first axis from left to right flipped."""
    points = _ref_points()
    flipped = WARP_AFFINE @ np.diag([-1.0, 1, 1, 1])
    flipped[0, 3] = WARP_AFFINE[0, 3] + 2.0 * (WARP_SHAPE[0] - 1)
    for affine in (WARP_AFFINE, flipped):
        path = tmp_path / "aff.h5"
        in_scan = nib.affines.apply_affine(LINEAR, _grid_mm(WARP_SHAPE, affine))
        save_deformation_h5(
            in_scan, affine, LINEAR, str(path), ref_shape=REF_SHAPE, ref_affine=REF_AFFINE
        )
        np.testing.assert_allclose(
            _apply_composite(str(path), points), nib.affines.apply_affine(LINEAR, points), atol=1e-3
        )


def test_inverse_round_trip(tmp_path):
    """forward then inverse returns the original points.

    A constant shift is used, because its exact inverse is the opposite shift:
    any error in the queue order or in inverting the linear stage shows up.
    """
    shift = np.array([0.8, -0.5, 1.1])
    own = _grid_mm(WARP_SHAPE, WARP_AFFINE)
    fwd, inv = tmp_path / "f.h5", tmp_path / "i.h5"
    grid = dict(ref_shape=REF_SHAPE, ref_affine=REF_AFFINE)
    save_deformation_h5(
        nib.affines.apply_affine(LINEAR, own + shift), WARP_AFFINE, LINEAR, str(fwd), **grid
    )
    save_deformation_h5(own - shift, WARP_AFFINE, LINEAR, str(inv), inverse=True, **grid)

    points = _ref_points()
    np.testing.assert_allclose(
        _apply_composite(str(inv), _apply_composite(str(fwd), points)), points, atol=1e-3
    )


def test_queue_order(tmp_path):
    """ANTs writes affine-then-field forward and field-then-affine inverse."""
    field = _grid_mm(WARP_SHAPE, WARP_AFFINE)
    kwargs = dict(ref_shape=REF_SHAPE, ref_affine=REF_AFFINE)
    fwd, inv = tmp_path / "f.h5", tmp_path / "i.h5"
    save_deformation_h5(field, WARP_AFFINE, LINEAR, str(fwd), **kwargs)
    save_deformation_h5(field, WARP_AFFINE, LINEAR, str(inv), inverse=True, **kwargs)

    assert [t[0] for t in _read_composite(str(fwd))] == [
        "AffineTransform_float_3_3", "DisplacementFieldTransform_float_3_3"
    ]
    assert [t[0] for t in _read_composite(str(inv))] == [
        "DisplacementFieldTransform_float_3_3", "AffineTransform_float_3_3"
    ]


def test_file_layout_matches_itk(tmp_path):
    """Datasets, dtypes and string types match what ITK 5.x writes."""
    path = tmp_path / "x.h5"
    save_deformation_h5(_grid_mm(WARP_SHAPE, WARP_AFFINE), WARP_AFFINE, LINEAR, str(path),
                        ref_shape=REF_SHAPE, ref_affine=REF_AFFINE)

    with h5py.File(path, "r") as hf:
        assert set(hf) == {"HDFVersion", "ITKVersion", "OSName", "OSVersion", "TransformGroup"}
        # The composite header carries only its type, as ITK writes it.
        assert list(hf["TransformGroup/0"]) == ["TransformType"]
        assert hf["TransformGroup/0/TransformType"].id.get_type().is_variable_str()
        for key in ("1", "2"):
            group = hf[f"TransformGroup/{key}"]
            assert group["TransformType"].id.get_type().is_variable_str()
            assert group["TransformFixedParameters"].dtype == np.float64
            assert group["TransformParameters"].dtype == np.float32

        fixed = np.asarray(hf["TransformGroup/2/TransformFixedParameters"])
        np.testing.assert_allclose(fixed[:3], REF_SHAPE)
        # Origin and direction are stored in LPS, so x and y are negated.
        np.testing.assert_allclose(fixed[3:6], RAS2LPS @ REF_AFFINE[:3, 3])
        np.testing.assert_allclose(fixed[6:9], np.diag(REF_AFFINE[:3, :3]))
        np.testing.assert_allclose(fixed[9:18], np.diag([-1.0, -1.0, 1.0]).ravel())
