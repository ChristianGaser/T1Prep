"""Blood vessels labelled as brain tissue become CSF (``t1prep.vessels``).

What counts as a vessel is libCAT's (``CAT_Vessels``, tested there).  Here: the
atlas gets to where the brain is, and the two images change in the vessels and
nowhere else.
"""

from unittest import mock

import nibabel as nib
import numpy as np
import pytest

from t1prep import vessels

N = 60


@pytest.fixture
def brain():
    """A ball of WM in GM in CSF, with a bright tube in the CSF called WM."""
    x, y, z = np.indices((N, N, N)) - (N - 1) / 2
    r = np.sqrt(x**2 + y**2 + z**2)
    label = np.select([r < 15, r < 18, r < 28], [3, 2, 1], 0).astype(np.float32)
    tube = (np.hypot(x - 23, y) < 2) & (np.abs(z) < 10)
    label[tube] = 3
    image = np.where(tube, 1.3, label / 3).astype(np.float32)
    return image, label, tube


@pytest.mark.parametrize("affine", [np.eye(4), np.diag([-1.0, 1.0, 1.0, 1.0])])
def test_vessels_become_csf_in_both_images(brain, affine):
    image, label, tube = brain
    new_image, new_label, ml = vessels.remove_vessels(
        nib.Nifti1Image(image, affine), nib.Nifti1Image(label, affine), 0.5 * tube
    )
    changed = np.asarray(new_label.dataobj) != label
    assert changed[tube].mean() > 0.9 and not changed[~tube].any()
    assert ml == pytest.approx(changed.sum() / 1000)
    np.testing.assert_array_equal(np.asarray(new_label.dataobj)[changed], 1)
    np.testing.assert_allclose(np.asarray(new_image.dataobj)[changed], 1 / 3)
    np.testing.assert_array_equal(np.asarray(new_image.dataobj)[~changed], image[~changed])
    np.testing.assert_array_equal(new_label.affine, affine)


@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_the_atlas_is_pulled_through_the_deformation(tmp_path, flip):
    # Atlas and template grid of 1.5 mm, a label map three times as fine whose
    # voxels run in either direction, and a deformation of 6 mm along y
    shape = (20, 24, 22)
    grid = np.diag([1.5, 1.5, 1.5, 1.0])
    atlas = np.zeros(shape, np.float32)
    atlas[14, 12, 8] = 1
    nib.save(nib.Nifti1Image(atlas, grid), tmp_path / "atlas.nii.gz")

    axes = [np.linspace(-1, 1, n, dtype=np.float32) for n in shape]
    positions = np.stack(np.meshgrid(*axes, indexing="ij")[::-1], axis=-1)
    positions[..., 1] += 2 * 4 / (shape[1] - 1)

    fine = tuple(3 * (n - 1) + 1 for n in shape)
    affine = np.diag([flip * 0.5, 0.5, 0.5, 1.0])
    affine[0, 3] = 0 if flip > 0 else 0.5 * (fine[0] - 1)
    label = nib.Nifti1Image(np.full(fine, 2, np.float32), affine)
    seen = []

    def register(gm, wm, wj):
        seen.append((float(np.max(gm)), float(np.max(wm))))
        return {"warp_yx": nib.Nifti1Image(positions, grid)}

    with mock.patch.object(vessels, "resolve_template_file",
                           return_value=str(tmp_path / "atlas.nii.gz")), \
            mock.patch.object(vessels, "shoot_register", side_effect=register):
        out = vessels.vessel_atlas(label, lambda image: np.asarray(image.dataobj))

    assert out.shape == fine and seen == [(1.0, 0.0)]
    peak = nib.affines.apply_affine(affine, np.unravel_index(out.argmax(), fine))
    np.testing.assert_allclose(peak, [14 * 1.5, 8 * 1.5, 8 * 1.5], atol=1e-6)
    assert out.max() == pytest.approx(1, abs=1e-5)
