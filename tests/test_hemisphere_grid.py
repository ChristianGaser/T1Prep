"""The hemisphere maps hold what their header says, voxel by voxel.

Up to 0.9.7 the 0.5 mm grid was sampled between the *centres* of the corner
voxels of the scan, while its header has the outer *edges* in common with it.
The maps, and with them all surfaces, came out larger by (voxel size - 0.5) /
field of view: 0.2% in plane and 0.4% across the 1.2 mm slices of IXI199, up to
0.35 mm at the edge of the field of view.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep.segment import _target_res_grid  # noqa: E402
from t1prep.utils import (  # noqa: E402
    align_brain,
    get_resampled_header,
    lattice_transform,
    resample_and_save_nifti,
)

SLOPE = np.array([0.31, -0.17, 0.23])       # of a linear function of x, y, z
WORK_SHAPE = (60, 70, 64)


def _scan(codes, zooms, shape, tilt=0.0):
    """An image as preprocess_input leaves it: axes permuted, not flipped."""
    ornt = nib.orientations.axcodes2ornt(codes)
    ras = np.diag([*zooms, 1.0])
    ras[:3, 3] = [-12.0, 17.0, -9.0]
    c, s = np.cos(tilt), np.sin(tilt)
    ras = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]]) @ ras
    img = nib.Nifti1Image(np.zeros(shape, np.float32), ras)
    img = img.as_reoriented(nib.orientations.ornt_transform(
        nib.orientations.axcodes2ornt("RAS"), ornt))
    img.set_qform(img.affine, 1)
    img.set_sform(img.affine, 1)
    vol, aff, hdr, _ = align_brain(
        img.get_fdata(), img.affine, img.header.copy(), np.eye(4), do_flip=0)
    return nib.Nifti1Image(vol.astype(np.float32), aff, hdr)


def _world(affine, shape):
    ijk = np.indices(shape).reshape(3, -1)
    return (affine[:3, :3] @ ijk + affine[:3, 3:]).T


def _working_map(scan, affine):
    """SLOPE . (x, y, z) of the scan's world, on a working grid that *affine*
    registers it to."""
    canonical = nib.as_closest_canonical(scan)
    grid = F.affine_grid(torch.from_numpy(affine)[None, :3],
                         [1, 1, *WORK_SHAPE], align_corners=True)[0].numpy()
    ijk = (grid[..., ::-1] + 1.0) / 2.0 * (np.array(canonical.shape) - 1)
    xyz = ijk @ canonical.affine[:3, :3].T + canonical.affine[:3, 3]
    return nib.Nifti1Image((xyz @ SLOPE + 100.0).astype(np.float32), np.eye(4))


class TestTheHemisphereGrid(unittest.TestCase):
    # the zooms leave whole and broken numbers of 0.5 mm voxels
    CASES = [("RAS", (1.0, 1.0, 1.0), 0.0), ("PSR", (1.2, 0.9375, 0.9375), 0.0),
             ("LPI", (0.7, 1.13, 0.83), 0.0), ("PIL", (0.75, 0.75, 0.75), 0.2),
             ("LAS", (1.3, 0.9, 0.61), -0.3)]
    SHAPE = (27, 34, 31)

    def _saved(self, scan, bspline=False):
        # native -> working grid; the grid is larger than the scan
        affine = np.diag([1.3, 1.25, 1.35, 1.0])
        affine[:3, 3] = [0.03, -0.05, 0.02]
        work = _working_map(scan, affine)
        header, target = get_resampled_header(
            scan.header, scan.affine, np.array([0.5] * 3))
        inv = torch.linalg.inv(torch.from_numpy(affine).float())
        grid = _target_res_grid(inv, scan, header, target)
        with tempfile.TemporaryDirectory() as tmp:
            resample_and_save_nifti(work, grid, target, header, f"{tmp}/lh.nii",
                                    True, True, bspline=bspline)
            img = nib.load(f"{tmp}/lh.nii")
            return img.get_fdata(), img.affine, img.header.get_zooms()

    def test_every_voxel_holds_the_value_at_its_world_position(self):
        for codes, zooms, tilt in self.CASES:
            for bspline in (False, True):
                with self.subTest(codes=codes, zooms=zooms, bspline=bspline):
                    data, affine, vox = self._saved(
                        _scan(codes, zooms, self.SHAPE, tilt), bspline)
                    np.testing.assert_allclose(vox, 0.5, atol=1e-6)
                    want = (_world(affine, data.shape) @ SLOPE + 100.0).reshape(data.shape)
                    # cropping pads an odd axis with one plane of zeros
                    self.assertTrue((data[:-1, :-1, :-1] > 0).all())
                    held = data > 0
                    # 0.01 mm along an axis changes the value by 0.002-0.003
                    np.testing.assert_allclose(data[held], want[held], rtol=0, atol=1e-3)

    def test_the_same_lattice_is_left_alone(self):
        scan = _scan("LAS", (0.5, 0.5, 0.5), self.SHAPE)
        header, target = get_resampled_header(
            scan.header, scan.affine, np.array([0.5] * 3))
        np.testing.assert_allclose(
            lattice_transform(target, header["dim"][1:4], scan.affine, scan.shape),
            np.eye(4), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
