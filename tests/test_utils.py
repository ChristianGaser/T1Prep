import unittest
import sys
import tempfile
from pathlib import Path

import numpy as np


# Allow running tests without installing the package (repo checkout / editable dev)
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import t1prep.utils as t1prep_utils
from t1prep.utils import (
    get_filenames,
    get_ras,
    load_namefile,
    smart_round,
    substitute_pattern,
)

class TestUtils(unittest.TestCase):

    def test_smart_round(self):
        """Test the smart_round function."""
        self.assertEqual(smart_round(0.123456789), 0.12346)
        self.assertEqual(smart_round(1.123456789), 1.123)
        self.assertEqual(smart_round(10.123456789), 10.12)
        self.assertEqual(smart_round(-0.123456789), -0.12346)
        self.assertEqual(smart_round(-1.123456789), -1.123)
        self.assertEqual(smart_round(-10.123456789), -10.12)
        self.assertEqual(smart_round(0), 0.0)

    def test_get_ras_identity(self):
        aff = np.eye(4)
        ras, dirs = get_ras(aff, 3)
        np.testing.assert_array_equal(ras, np.array([0, 1, 2]))
        np.testing.assert_array_equal(dirs, np.array([1, 1, 1]))

    def test_get_ras_swapped_xy(self):
        aff = np.eye(4)
        aff[:3, :3] = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        ras, dirs = get_ras(aff, 3)
        np.testing.assert_array_equal(ras, np.array([1, 0, 2]))
        np.testing.assert_array_equal(dirs, np.array([1, 1, 1]))

    def test_substitute_pattern_basic(self):
        pat = "{bname}_hemi-{side}{desc}{space}.{nii_ext}"
        out = substitute_pattern(pat, bname="sub-01", side="L", desc="", space="", nii_ext="nii.gz")
        self.assertEqual(out, "sub-01_hemi-L.nii.gz")

    def test_load_namefile_parsing(self):
        content = """# comment\n\nA\tfoo\tbar\nB\tbaz\n"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "names.tsv"
            p.write_text(content)
            d = load_namefile(str(p))
        self.assertEqual(d["A"], ("foo", "bar"))
        self.assertEqual(d["B"], ("baz", ""))

    def test_get_filenames_bids_vs_legacy(self):
        # This asserts the naming contract encoded in src/t1prep/data/Names.tsv.
        bname = "sub-01"
        nii_ext = "nii.gz"
        legacy = get_filenames(False, bname=bname, side="left", desc="", space="", nii_ext=nii_ext)
        bids = get_filenames(True, bname=bname, side="left", desc="", space="", nii_ext=nii_ext)
        self.assertEqual(legacy["Hemi_volume"], "lh.seg.sub-01.nii.gz")
        self.assertEqual(bids["Hemi_volume"], "sub-01_hemi-L_seg.nii.gz")

    def test_only_bids_names_drop_the_t1w_of_the_image(self):
        legacy, bids = (
            get_filenames(use_bids, "sub-01_T1w", "left", "", "", "nii") for use_bids in (False, True))
        self.assertEqual(legacy["Hemi_volume"], "lh.seg.sub-01_T1w.nii")
        self.assertEqual(legacy["Report_file"], "log_sub-01_T1w.json")
        self.assertEqual(bids["Hemi_volume"], "sub-01_hemi-L_seg.nii")
        self.assertEqual(bids["mT1_volume"], "sub-01_desc-preproc_T1w.nii")


class TestBoxMorphology(unittest.TestCase):
    """The box helpers must equal the ``binary_*`` calls they replace.

    They stand in for a 26-connected dilation/erosion/closing/opening by ``n``
    steps, which is a box of side 2n+1, done in libCAT by sliding-window
    counts.  The results have to stay identical, borders included -- hence
    the planes of foreground at three faces below.
    """

    def _masks(self):
        rng = np.random.default_rng(3)
        for touching in (False, True):
            mask = rng.random((21, 23, 19)) < 0.1
            if touching:
                mask[0] = True
                mask[:, -1] = True
                mask[..., 0] = True
            yield mask

    def test_matches_scipy_for_every_iteration_count(self):
        from scipy.ndimage import (
            binary_closing,
            binary_dilation,
            binary_erosion,
            binary_opening,
            generate_binary_structure,
        )

        box = generate_binary_structure(3, 3)
        for mask in self._masks():
            for n in (1, 2, 3, 4, 5, 7, 10):
                with self.subTest(iterations=n, touching=bool(mask[0].any())):
                    np.testing.assert_array_equal(
                        t1prep_utils.box_dilate(mask, n),
                        binary_dilation(mask, box, n))
                    np.testing.assert_array_equal(
                        t1prep_utils.box_erode(~mask, n),
                        binary_erosion(~mask, box, n))
                    np.testing.assert_array_equal(
                        t1prep_utils.box_close(mask, n),
                        binary_closing(mask, box, n))
                    np.testing.assert_array_equal(
                        t1prep_utils.box_open(mask, n),
                        binary_opening(mask, box, n))

    def test_any_non_zero_voxel_is_foreground(self):
        # as for binary_*: the input need not be boolean, the result is
        from scipy.ndimage import binary_dilation, generate_binary_structure

        mask = next(self._masks())
        weights = mask.astype(np.uint8) * 3
        out = t1prep_utils.box_dilate(weights, 2)
        self.assertEqual(out.dtype, np.bool_)
        np.testing.assert_array_equal(
            out, binary_dilation(weights, generate_binary_structure(3, 3), 2))
        np.testing.assert_array_equal(t1prep_utils.box_dilate(mask, 0), mask)


if __name__ == '__main__':
    unittest.main()
