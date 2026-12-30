"""The table of a label atlas names the labels the atlas has, each once.

Up to 0.8.0 the volumes were matched to the rows of the CSV by position, so
every row after an id the atlas lacks carried the next region's volume.
Neuromorphometrics (a default atlas) lists the vessels, ids 63/64, which the
atlas does not have: 106 of its 136 rows were shifted.
"""

import glob
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep._atlas import roi_table  # noqa: E402
from t1prep.templates import MNI_FOLDER, folder  # noqa: E402


class TestRoiTable(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_csv_rows_of_absent_ids_go_and_unnamed_labels_come(self):
        csv = self.tmp / "a.csv"
        csv.write_text("ROIid;ROIname\n1;one\n2;two\n3;not in the atlas\n")
        rois = roi_table(str(csv), [0, 1, 2, 5])
        self.assertEqual(rois["ROIid"].tolist(), [1, 2, 5])
        self.assertEqual(rois["ROIname"].tolist(), ["one", "two", "Region_5"])

    def test_without_a_csv_every_label_gets_a_name(self):
        rois = roi_table(str(self.tmp / "none.csv"), [0, 3, 7])
        self.assertEqual(rois["ROIname"].tolist(), ["Region_3", "Region_7"])

    def test_every_shipped_atlas_reports_each_label_once(self):
        for nii in sorted(glob.glob(os.path.join(folder(MNI_FOLDER), "*.nii.gz"))):
            csv = nii[: -len(".nii.gz")] + ".csv"
            if not os.path.exists(csv):
                continue
            with self.subTest(atlas=os.path.basename(nii)):
                ids = np.unique(np.asarray(nib.load(nii).dataobj)).astype(np.int64)
                rois = roi_table(csv, ids)
                self.assertEqual(sorted(rois["ROIid"]), sorted(ids[ids > 0]))
                self.assertFalse(rois["ROIid"].duplicated().any())


if __name__ == "__main__":
    unittest.main()
