import sys
import unittest
from pathlib import Path


# Allow running tests without installing the package (repo checkout / editable dev)
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep.utils import get_filenames, smart_round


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

    def test_two_dots_become_one_as_in_the_surface_names(self):
        # The volumes kept both, so the surfaces did not find the label maps
        names = get_filenames(False, "a..b", "left", "", "", "nii")
        self.assertEqual(names["Hemi_volume"], "lh.seg.a.b.nii")
        self.assertEqual(names["Mid_surface"], "lh.central.a.b.gii")


if __name__ == '__main__':
    unittest.main()
