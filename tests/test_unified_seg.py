"""``--unified-seg``: its templates, and the way of the option.

The segmentation itself is CAT-Surface's and tested there.  These tests hold
the templates it needs, how the option travels from the command lines to
``segment.py``, and what the report says of it.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import report  # noqa: E402
from t1prep import t1prep as orchestrator  # noqa: E402
from t1prep._segmentation import TEMPLATES  # noqa: E402
from t1prep.launch import options as opt  # noqa: E402
from t1prep.templates import MNI_FOLDER, folder  # noqa: E402
from t1prep.utils import get_filenames  # noqa: E402


class TestTemplates(unittest.TestCase):
    """The one template series of the default registration and of --unified-seg."""

    def test_six_classes_that_sum_to_one_on_one_grid(self):
        # CAT12's GM and WM are kept to the integer, so that the default
        # registration reads what it always read; where they sum to more than
        # one (a few hundred voxels, up to 1.43) the other four classes are
        # zero, and libCAT renormalises.
        grid = nib.load(folder(MNI_FOLDER) / "Template_4_GS.nii.gz")
        for name in TEMPLATES:
            with self.subTest(template=name):
                img = nib.load(folder(MNI_FOLDER) / f"{name}.nii.gz")
                self.assertEqual(img.shape, grid.shape[:3] + (6,))
                np.testing.assert_allclose(img.affine, grid.affine)
                # stored as CAT12 stores its GM and WM: uint16, 2^-16 per unit
                self.assertEqual(img.get_data_dtype(), np.uint16)
                self.assertEqual(img.dataobj.slope, 2.0 ** -16)
                raw = np.asarray(img.dataobj.get_unscaled(), dtype=np.int64)
                over = raw[..., :2].sum(-1) > 65536
                self.assertLess(over.sum(), 400)
                np.testing.assert_array_equal(raw.sum(-1)[~over], 65536)
                np.testing.assert_array_equal(raw[..., 2:][over], 0)


class TestCommandLines(unittest.TestCase):
    """--unified-seg goes from t1prep-run and the Python API to segment.py."""

    def command(self, **settings):
        folders = orchestrator.Folders("m", "s", "r", "l")
        return orchestrator._segment_cmd("in.nii", "in", folders, orchestrator.Options(**settings))

    def test_the_segmentation_gets_the_flag(self):
        cmd = self.command(unified_seg=True)
        self.assertIn("--unified-seg", cmd)
        self.assertNotIn("--unified-seg", self.command())

    def test_t1prep_run_passes_it_on(self):
        with mock.patch.object(orchestrator, "_process_single", return_value=True) as single, \
             mock.patch.object(orchestrator.os.path, "isfile", return_value=True):
            orchestrator.main(["x.nii", "--unified-seg", "--amap", "--no-surf"])
        opts = single.call_args.args[1]
        self.assertTrue(opts.unified_seg and opts.amap)

    def test_segment_understands_it(self):
        from t1prep import segment

        argv = ["segment", "--input", "x.nii", "--mri-dir", "m", "--report-dir", "r",
                "--label-dir", "l", "--unified-seg", "--amap"]
        with mock.patch.object(sys, "argv", argv):
            args = segment.parse_arguments()
        self.assertTrue(args.unified_seg and args.amap)


class TestReport(unittest.TestCase):
    # libCAT's summaries of two runs of T1Prep's setting on NKI scans
    HEALTHY = {"iterations": 62, "det_min": 0.111, "det_max": 3.76,
               "hotspot_corrections": 0, "step_halvings": 11, "steps_reverted": 2}
    RUNAWAY = {"iterations": 54, "det_min": -148.7, "det_max": 1637.8,
               "hotspot_corrections": 7, "step_halvings": 0, "steps_reverted": 0}

    def _report(self, segmentation):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as text:
            path = Path(tmp, get_filenames(False, "sub01", "", "", "", "")["Report_file"])
            report.write_t1prep_report(tmp, "sub01", False, str(Path(tmp, "sub01.nii")), {}, {},
                                       segmentation=segmentation)
            return json.loads(path.read_text()), text.getvalue()

    def test_a_deformation_that_ran_away_is_flagged(self):
        self.assertEqual(report.shooting_signs(self.HEALTHY), [])
        signs = report.shooting_signs(self.RUNAWAY)
        self.assertEqual(len(signs), 3)
        self.assertIn("1.64e+03", signs[0])
        for key, value in (("det_max", report.SHOOTING_DET_MAX + 1), ("det_min", 0.0),
                           ("hotspot_corrections", 1)):
            self.assertEqual(len(report.shooting_signs({**self.HEALTHY, key: value})), 1, key)

    def test_the_report_says_so_and_names_the_segmentation(self):
        for shooting, flag in ((self.HEALTHY, 0), (self.RUNAWAY, 1)):
            written, printed = self._report({"networks": {"done": 0}, "image": "x",
                                             "unified_seg": {"shooting": shooting}})
            quality = written["qualitymeasures"]["unified_shooting"]
            self.assertEqual(quality["value"], flag)
            self.assertEqual("folded" in quality["desc"], bool(flag))
            self.assertEqual("may have run away" in printed, bool(flag))
            software = written["software"]
            self.assertEqual(software["segmentation"]["method"], "unified")
            self.assertEqual(software["segmentation"]["unified_seg"]["shooting"], shooting)
            self.assertIsNone(software["models"])        # no network ran

    def test_networks_leave_no_flag(self):
        for segmentation in (None, {"networks": {"done": 1}, "unified_seg": {}}):
            written, _ = self._report(segmentation)
            self.assertNotIn("unified_shooting", written["qualitymeasures"])
            self.assertEqual(written["software"]["segmentation"]["method"], "deepmriprep")


class TestLauncher(unittest.TestCase):
    def test_the_backend_does_not_matter_without_networks(self):
        values = dict(opt.default_values({}, environ={}), unified_seg=True,
                      nn_backend="tinygrad")
        self.assertIn("nn_backend", opt.irrelevant(values))
        arguments = opt.build_arguments(values, {}, environ={})
        self.assertIn("--unified-seg", arguments)
        self.assertNotIn("--nn-backend", arguments)


if __name__ == "__main__":
    unittest.main()
