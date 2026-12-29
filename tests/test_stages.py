"""T1Prep's image stages (:mod:`t1prep.stages`) on libCAT and stand-in networks.

What happens around the networks is libCAT's and tested there against deepbet's
and deepmriprep's code (``tests/test_brainnet.c`` of CAT-Surface).  These tests
hold what T1Prep adds: that the networks are found and run where they should,
and that images, grids and matrices are handed over correctly.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from t1prep.stages import networks, preprocess  # noqa: E402

GRID = (339, 411, 339)


def _brighter_half(name, x):
    """Stand-in for deepbet's networks: probability 1 where the input is bright."""
    bright = (x > (x.min() + x.max()) / 2).astype(np.float32)
    return np.concatenate([1 - bright, bright], axis=1)


def _preprocess(run):
    prep = preprocess.Preprocess(no_gpu=True)
    prep.networks = mock.Mock(side_effect=run, device=torch.device("cpu"))
    return prep


class TestStructure(unittest.TestCase):
    def test_the_pipeline_imports_neither_deepmriprep_nor_deepbet(self):
        # in a fresh interpreter: other tests import them to compare with them
        code = (
            "import sys, t1prep.segment; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('deepmriprep', 'deepbet')))"
        )
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(_SRC), *sys.path[1:]]),
            "T1PREP_NO_TRACK": "1",
        }
        out = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(out.stdout.strip().splitlines()[-1], "[]")


class TestNetworks(unittest.TestCase):
    def test_a_network_is_loaded_once_and_when_it_is_needed(self):
        loaded = []

        def load(name, backend, device):
            loaded.append((name, backend, device.type))
            return lambda x: 2 * x

        with (
            mock.patch.dict(os.environ, {"T1PREP_NN_BACKEND": "torch"}),
            mock.patch.object(networks, "load_network", load),
        ):
            run = networks.Networks(no_gpu=True)
            self.assertEqual(loaded, [])
            for _ in range(2):
                out = run("segmentation_model", np.ones((1, 1, 2, 2, 2), np.float32))
        self.assertEqual(loaded, [("segmentation_model", "torch", "cpu")])
        self.assertEqual(float(out.max()), 2.0)

    def test_where_the_networks_compute(self):
        """It decides which device the GPU lock is taken for."""
        mps = torch.device("mps")
        with mock.patch.object(networks, "resolve_device", lambda: (mps, False)):
            for backend, expected in (
                ("torch", "mps"),
                ("tinygrad", "mps"),
                ("onnx", "cpu"),
            ):
                with (
                    self.subTest(backend=backend),
                    mock.patch.dict(os.environ, {"T1PREP_NN_BACKEND": backend}),
                ):
                    self.assertEqual(networks.Networks().device.type, expected)
                    self.assertEqual(networks.Networks(no_gpu=True).device.type, "cpu")


class TestSkullStrip(unittest.TestCase):
    def test_the_brain_keeps_the_grid_of_the_scan(self):
        rng = np.random.default_rng(0)
        head = rng.random((40, 48, 36), dtype=np.float32) * 50
        head[8:32, 8:40, 6:30] += 500
        inside = np.zeros(head.shape, bool)
        inside[8:32, 8:40, 6:30] = True
        ras = nib.Nifti1Image(head, np.eye(4))
        for codes in ("RAS", "LPI", "PIR"):
            orientation = nib.orientations.axcodes2ornt(codes)
            t1 = ras.as_reoriented(orientation)
            truth = nib.Nifti1Image(inside.astype(np.uint8), np.eye(4)).as_reoriented(
                orientation
            )
            before = t1.get_fdata().copy()
            with self.subTest(orientation=codes):
                out = _preprocess(_brighter_half).run_bet(t1)
                np.testing.assert_array_equal(out["mask"].affine, t1.affine)
                np.testing.assert_array_equal(out["mask"].dataobj, truth.dataobj)
                self.assertEqual(out["mask"].get_data_dtype(), np.uint8)
                np.testing.assert_array_equal(
                    out["brain"].dataobj, before * (np.asarray(truth.dataobj) > 0)
                )
                np.testing.assert_array_equal(t1.get_fdata(), before)

    def test_the_mask_keeps_codes_and_units_of_the_scan(self):
        rng = np.random.default_rng(2)
        head = rng.random((30, 30, 30), dtype=np.float32)
        head[8:22, 8:22, 8:22] += 20
        t1 = nib.Nifti1Image(head, np.eye(4))
        t1.set_sform(np.eye(4), code=1)
        t1.set_qform(np.eye(4), code=1)
        t1.header.set_xyzt_units("mm")
        header = _preprocess(_brighter_half).run_bet(t1)["mask"].header
        self.assertEqual((int(header["sform_code"]), int(header["qform_code"])), (1, 1))
        self.assertEqual(header.get_xyzt_units()[0], "mm")

    def test_the_error_of_a_network_comes_through(self):
        def broken(name, x):
            raise MemoryError("no memory on the GPU")

        t1 = nib.Nifti1Image(
            np.random.default_rng(1).random((20, 20, 20), np.float32), np.eye(4)
        )
        with self.assertRaisesRegex(MemoryError, "on the GPU"):
            _preprocess(broken).run_bet(t1)


class TestAffineRegistration(unittest.TestCase):
    """The brain lands where the registration of the head says, with its size fitted."""

    def _register(self, world, background=0.0):
        head = np.zeros((60, 70, 60), np.float32)
        head[15:45, 10:50, 15:45] = 100.0
        affine = np.diag([4.0, 4.0, 4.0, 1.0])
        affine[:3, 3] = -120
        t1 = nib.Nifti1Image(head, affine)
        mask = nib.Nifti1Image((head > 0).astype(np.uint8), t1.affine)
        t1 = nib.Nifti1Image(
            np.where(head > 0, head, background).astype(np.float32), affine
        )
        prep = _preprocess(_brighter_half)
        with (
            mock.patch.object(
                preprocess, "unified_templates", return_value=([], np.eye(4))
            ),
            mock.patch.object(
                preprocess, "affine_registration", return_value=(world, {})
            ) as registration,
        ):
            out = prep.run_affine_register(t1, t1, mask)
        self.assertEqual(registration.call_count, 1)
        return out

    def test_the_brain_has_the_size_the_networks_know(self):
        out = self._register(np.eye(4))
        self.assertEqual(out["brain_large"].shape, GRID)
        inside = np.asarray(out["mask_large"].dataobj) > 0.5
        voxel = np.prod(out["mask_large"].header.get_zooms()[:3]) / 1000
        # 2304 ml, which asks for a factor of 0.923
        self.assertAlmostEqual(inside.sum() * voxel, 1813, delta=30)
        brain = np.asarray(out["brain_large"].dataobj)
        self.assertGreaterEqual(brain.min(), 0.0)
        core = np.asarray(out["mask_large"].dataobj) > 0.99
        self.assertAlmostEqual(float(np.median(brain[core])), 100.0, delta=0.5)

    def test_a_background_of_nan_does_not_reach_the_brain(self):
        """As a scan stripped with SPM has it (``--skip-skullstrip``)."""
        plain, masked = (
            np.asarray(self._register(np.eye(4), value)["brain_large"].dataobj)
            for value in (0.0, np.nan)
        )
        np.testing.assert_array_equal(plain, masked)

    def test_a_brain_that_cannot_have_it_is_reported(self):
        import contextlib
        import io

        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self._register(np.diag([2.0, 2.0, 2.0, 1.0]))
        self.assertIn("does not fit the registration", text.getvalue())


class TestSegmentation(unittest.TestCase):
    def test_label_and_corrected_brain_on_the_working_grid(self):
        def run(name, x):
            # the coarse network calls what is bright white matter; the others
            # repeat its label, their second channel
            return (
                x[:, 1:]
                if x.shape[1] == 2
                else np.where(x > 0.3, 3.0, 0.0).astype(np.float32)
            )

        brain = np.zeros(GRID, np.float32)
        ramp = 1 + 0.1 * np.linspace(-1, 1, 200, dtype=np.float32)
        brain[70:270, 100:300, 70:270] = 100 * ramp[:, None, None]
        mask = brain > 0
        mask[:, :, :80] = False
        prep = _preprocess(run)
        affine = prep.affine_template.affine
        out = prep.run_segment_brain(
            nib.Nifti1Image(brain, affine),
            nib.Nifti1Image(mask.astype(np.float32), affine),
        )
        label, corrected = (
            np.asarray(out[k].dataobj) for k in ("p0_large", "brain_large")
        )
        self.assertEqual(label.shape, GRID)
        np.testing.assert_array_equal(out["p0_large"].affine, affine)
        self.assertEqual(float(label[~mask].max()), 0.0)
        core = np.zeros(GRID, bool)
        core[85:255, 115:285, 95:255] = True
        self.assertAlmostEqual(float(np.median(label[core])), 3.0, places=4)
        self.assertLess(corrected[core].std() / corrected[core].mean(), 0.01)
        self.assertGreater(brain[core].std() / brain[core].mean(), 0.04)


if __name__ == "__main__":
    unittest.main()
