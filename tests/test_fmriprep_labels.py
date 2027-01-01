"""The --fmriprep label images hold exact integers.

Up to 0.8.0 the native ``_dseg`` (GM=1, WM=2, CSF=3) and the brain mask
were the 0.5 mm label resampled *trilinearly* and saved through a uint8
header with a scale factor: on IXI199 the dseg had 256 distinct values and
not one voxel equal to 1, 2 or 3, CSF (3) and GM (1) met through WM (2) at
the pial surface, and no mask or ribbon voxel was exactly 1.  fMRIPrep and
ANTs select labels by value.
"""

import argparse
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

from t1prep import _segmentation as segmentation  # noqa: E402
from t1prep import segment  # noqa: E402


class _Segmentation:
    """What the extras read of :class:`t1prep._segmentation.Segmentation`."""

    lh = True
    label = np.zeros((6, 6, 6), np.float32)
    t1 = nib.Nifti1Image(label, np.diag([1.0, 1.0, 1.0, 1]))

    def image(self, data, dtype=np.uint8):
        return segmentation.like(self.t1, data, dtype)

    def nearest_label(self):
        """0 to 3, a partial volume and a lesion (3.7)."""
        out = np.zeros(self.label.shape, np.float32)
        out[1:5], out[2:5], out[3:5], out[4] = 1.0, 2.0, 2.8, 3.7
        return out

    def ribbon(self):
        return (np.round(self.nearest_label()) == 2).astype(np.uint8)


class TestFmriprepExtras(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_dseg_and_mask_are_exact(self):
        args = argparse.Namespace(
            name="",
            input=str(self.tmp / "sub-01_T1w.nii.gz"), mri_dir=str(self.tmp),
            label_dir=str(self.tmp), report_dir=str(self.tmp), atlas="",
            surf=False, csf=True, mwp=False, wp=False, p=True, rp=False,
            lesions=False, save_h5=False, save_fmriprep=True, bids=True, gz=True,
        )
        opts = segment.OutputOptions.from_args(args)
        names = segment._output_names(opts)
        segment._save_fmriprep_extras(opts, names, _Segmentation())

        dseg, mask = (nib.load(self.tmp / names.native[code]) for code in ("dseg_volume", "mask_volume"))
        self.assertEqual(dseg.get_data_dtype(), np.uint8)
        # fMRIPrep's order: GM 1, WM 2, CSF 3
        self.assertEqual(dseg.get_fdata()[:, 3, 3].tolist(), [0, 3, 1, 2, 2, 0])
        self.assertEqual(mask.get_fdata()[:, 3, 3].tolist(), [0, 1, 1, 1, 1, 0])
        for name in ("mask_volume", "ribbon_volume", "mT1_volume"):
            sidecar = names.native[name].replace(".nii.gz", ".json")
            self.assertTrue((self.tmp / sidecar).is_file(), sidecar)


if __name__ == "__main__":
    unittest.main()
