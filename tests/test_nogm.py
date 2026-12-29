"""Tests for the non-cortical grey matter rule and what :mod:`t1prep.nogm` does with it.

The phantom is a concentric CSF/GM/WM brain with a ventricle carved out of the
white-matter core, and a one-voxel film of grey-matter-valued label between the
ventricle CSF and the surrounding white matter -- the partial-volume artefact
the ``nogm`` step exists to remove.

The negative control carries more weight than the detection.  The cortical
ribbon is also grey matter between white matter and CSF, so a rule that only
asks for both neighbours deletes the cortex.

The phantom is not in MNI space, so the atlas is replaced: everything is cerebral
white matter by it, unless a test says otherwise.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

# Allow running tests without installing the package (repo checkout / editable dev)
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import nogm  # noqa: E402

VX = 0.5
N = 128
C = N // 2


def _phantom():
    """Concentric brain with a ventricle and a periventricular GM film.

    Returns:
        ``(p0_img, film, ribbon)`` -- the label map, the mask of the artificial
        white-matter/CSF partial volume, and the mask of the cortical ribbon
        that must survive.
    """
    zz, yy, xx = np.mgrid[0:N, 0:N, 0:N].astype(np.float32)
    r = np.sqrt((zz - C) ** 2 + (yy - C) ** 2 + (xx - C) ** 2) * VX

    p0 = np.zeros((N, N, N), np.float32)
    p0[r < 30.0] = 3.0                     # white matter core
    ribbon = (r >= 30.0) & (r < 32.5)      # 2.5 mm cortical ribbon
    p0[ribbon] = 2.0
    p0[(r >= 32.5) & (r < 35.0)] = 1.0     # surrounding CSF

    # Ventricle carved out of the white matter, with a one-voxel film of
    # GM-valued label at its border: half white matter, half CSF by volume,
    # so an intensity-driven segmentation calls it grey matter.
    rv = np.sqrt((zz - C) ** 2 + (yy - C) ** 2 + ((xx - C) * 2.0) ** 2) * VX
    p0[rv < 10.0] = 1.0
    film = (rv >= 10.0) & (rv < 10.0 + VX)
    p0[film] = 2.0

    affine = np.diag([VX, VX, VX, 1.0]).astype(np.float64)
    affine[:3, 3] = -C * VX
    return nib.Nifti1Image(p0, affine), film, ribbon


def _with_atlas(function, *args, atlas=None, **kwargs):
    """Call *function* with *atlas* in place of Neuromorphometrics."""

    def resampled(img, affine, shape, nearest):
        return np.full(shape, 45, np.float32) if atlas is None else atlas

    with (
        mock.patch.object(nogm, "resolve_template_file"),
        mock.patch.object(nogm.nib, "load"),
        mock.patch.object(nogm, "resample_to", side_effect=resampled),
    ):
        return function(*args, **kwargs)


class NoGMMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p0, cls.film, cls.ribbon = _phantom()
        cls.mask = _with_atlas(nogm.noncortical_gm_mask, cls.p0)

    def test_periventricular_film_is_detected(self):
        """The WM/CSF partial volume is what the rule is for."""
        hit = (self.mask & self.film).sum() / self.film.sum()
        self.assertGreater(hit, 0.5, f"only {100 * hit:.1f}% of the film found")

    def test_cortical_ribbon_is_never_touched(self):
        """The ribbon is also a WM/CSF sandwich; deleting it is the failure mode.

        Without the grey-matter fraction ceiling this is what the sandwich test
        does to the cortex, so the bound is deliberately tight.
        """
        hit = (self.mask & self.ribbon).sum() / self.ribbon.sum()
        self.assertLess(hit, 0.02, f"{100 * hit:.1f}% of the ribbon removed")

    def test_white_matter_and_csf_are_not_flagged(self):
        """Only grey-matter-valued voxels are ever reassigned."""
        p0 = np.asanyarray(self.p0.dataobj)
        self.assertEqual(set(np.unique(p0[self.mask])), {2.0})

    def test_only_the_structures_of_the_atlas_count(self):
        """Nothing further than 1.5 mm from them is corrected, whatever the cues."""
        atlas = np.zeros(self.p0.shape, np.float32)
        atlas[: N // 2] = 52  # left lateral ventricle
        atlas[N // 2 :] = 101  # a cortical parcel
        masked = _with_atlas(nogm.noncortical_gm_mask, self.p0, atlas=atlas)
        self.assertFalse(masked[N // 2 + 3 :].any())
        self.assertTrue(masked[: N // 2].any())


class TissueMapTests(unittest.TestCase):
    """The reassignment is that of ``deepmriprep``'s ``apply_nogm``."""

    @classmethod
    def setUpClass(cls):
        cls.p0, cls.film, _ = _phantom()
        cls.images = _with_atlas(nogm.tissue_maps, cls.p0)
        cls.gm, cls.wm, cls.csf = (np.asanyarray(img.dataobj) for img in cls.images)

    def test_images_on_the_grid_of_the_label(self):
        for image in self.images:
            self.assertEqual(image.shape, self.p0.shape)
            np.testing.assert_allclose(image.affine, self.p0.affine)

    def test_grey_matter_is_split_evenly(self):
        film = self.film & (self.gm == 0)
        self.assertGreater(film.sum(), 0.5 * self.film.sum())
        np.testing.assert_array_equal(self.wm[film], 0.5)
        np.testing.assert_array_equal(self.csf[film], 0.5)

    def test_label_map_is_unchanged(self):
        """The even split is exactly neutral on ``p0``, so no surface moves."""
        np.testing.assert_array_equal(
            self.csf + 2 * self.gm + 3 * self.wm, np.asanyarray(self.p0.dataobj)
        )

    def test_one_hot_matches_deepmriprep(self):
        """Guards the hand-rolled three-channel build against upstream."""
        try:
            import torch
            from deepmriprep.segment import one_hot
        except ImportError:  # pragma: no cover - deepmriprep is optional here
            self.skipTest("deepmriprep not available")
        rng = np.random.default_rng(0)
        p0 = rng.uniform(0.0, 3.0, size=(6, 7, 8)).astype(np.float32)
        gm, wm, csf = nogm.one_hot_gm_wm_csf(p0)
        ref = one_hot(torch.from_numpy(p0)[None, None])
        np.testing.assert_allclose(gm, ref[0, 2].numpy(), atol=1e-6)
        np.testing.assert_allclose(wm, ref[0, 3].numpy(), atol=1e-6)
        np.testing.assert_allclose(csf, ref[0, 1].numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
