"""What T1Prep adds to libCAT's segmentation (:mod:`t1prep._segmentation`).

The stages themselves are libCAT's (``cat_surf.vol_segment``) and tested there.
These tests hold what T1Prep adds: the networks are found and run where they
should, templates and options are handed over, and the maps of the result reach
the grids of the outputs, for a scan with a permuted and flipped storage order.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from t1prep import _segmentation as segmentation  # noqa: E402
from t1prep import segment as pipeline  # noqa: E402
from t1prep.nn import networks  # noqa: E402

#: Voxel to mm of the templates (stored LAS, as CAT's are), of the grid with a third
#: of their voxel size in the same box, and of a scan stored LPI.
TEMPLATE = np.array([[-3.0, 0, 0, 30], [0, 3.0, 0, -30], [0, 0, 3.0, -30], [0, 0, 0, 1]])
GRID = np.array([[1.0, 0, 0, -30], [0, 1.0, 0, -30], [0, 0, 1.0, -30], [0, 0, 0, 1]])
SCAN = np.array([[-2.0, 0, 0, 40], [0, -2.0, 0, 44], [0, 0, -2.0, 36], [0, 0, 0, 1]])
#: The registration, from mm of the templates to mm of the scan.
LINEAR = np.array([[1.2, 0.1, 0, 3], [-0.1, 1.1, 0, -2], [0, 0, 1.15, 1], [0, 0, 0, 1]])
T_SHAPE, G_SHAPE, S_SHAPE = (21, 21, 21), (61, 61, 61), (41, 43, 39)


def _positions(affine, shape):
    """The mm of every voxel, (X, Y, Z, 3)."""
    index = np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1)
    return index @ affine[:3, :3].T + affine[:3, 3]


def _ball(mm, radius=12.0):
    """1 inside a ball round (4, 0, 0) mm in the space of the templates, soft edge."""
    r = np.linalg.norm(mm - [4.0, 0.0, 0.0], axis=-1)
    return np.clip((radius - r) / 3.0 + 0.5, 0, 1)


def _result():
    """What ``vol_segment`` gives for a ball of grey matter and no deformation."""
    to_scan = np.linalg.inv(SCAN) @ LINEAR
    y = _positions(to_scan @ TEMPLATE, T_SHAPE).astype(np.float32)
    iy = _positions(np.linalg.inv(TEMPLATE) @ GRID, G_SHAPE).astype(np.float32)
    iy[0, 0, 0] = iy[30, 0, 0] = np.nan
    ball = _ball(_positions(GRID, G_SHAPE))
    in_scan = _ball(_positions(np.linalg.inv(LINEAR) @ SCAN, S_SHAPE))
    prob = np.zeros(G_SHAPE + (3,), np.uint8)
    prob[..., 0] = np.round(255 * ball)
    hemisphere = np.diag([0.5, 0.5, 0.5, 1.0])      # half the voxel size of the scan
    lattice = _positions(np.linalg.inv(LINEAR) @ SCAN @ hemisphere, tuple(2 * n for n in S_SHAPE))
    left = lattice[..., 0] < 4.0
    return {
        "label": (2 * in_scan).astype(np.float32),
        "las": (2 / 3 * in_scan).astype(np.float32),
        "prob": np.zeros(S_SHAPE + (3,), np.uint8),
        "lh": ((1 + _ball(lattice) * left).astype(np.float32), SCAN @ hemisphere),
        "rh": ((1 + _ball(lattice) * ~left).astype(np.float32), SCAN @ hemisphere),
        "y": y,
        "jac": np.full(T_SHAPE, np.linalg.det(to_scan @ TEMPLATE), np.float32),
        "info": {},
        "grid": {"label": (2 * ball).astype(np.float32), "prob": prob, "iy": iy, "affine": GRID,
                 "from_image": np.linalg.inv(GRID) @ np.linalg.inv(LINEAR) @ SCAN},
    }


class TestForms(unittest.TestCase):
    """The maps on the grids of the outputs."""

    @classmethod
    def setUpClass(cls):
        scan = nib.Nifti1Image(np.zeros(S_SHAPE, np.float32), SCAN)
        scan.header.set_xyzt_units("mm")
        with mock.patch.object(
            segmentation, "template",
            return_value=nib.Nifti1Image(np.zeros(T_SHAPE, np.uint8), TEMPLATE),
        ):
            cls.seg = segmentation.Segmentation(scan, _result())
        cls.on_templates = _ball(_positions(TEMPLATE, T_SHAPE))
        #: ml of the ball in the scan
        cls.ml = _ball(_positions(GRID, G_SHAPE)).sum() * np.linalg.det(LINEAR[:3, :3]) / 1000

    def test_the_affine_registration(self):
        np.testing.assert_allclose(self.seg.linear, LINEAR, atol=1e-9)

    def test_tissue_on_the_grid_of_the_templates(self):
        """The mean over a voxel, which is not the value at its centre at the edge."""
        inside = self.on_templates > 0.999
        for tissue in (self.seg.affine_map(0), self.seg.warped_map(0)):
            np.testing.assert_allclose(tissue, self.on_templates, atol=0.12)
            self.assertAlmostEqual(tissue.sum(), self.on_templates.sum(), delta=0.01 * inside.sum())
        self.assertEqual(float(self.seg.warped_map(1).max()), 0.0)

    def test_the_modulated_map_keeps_the_volume_of_the_scan(self):
        total = self.seg.warped_map(0, modulated=True).sum() * 3.0**3 / 1000
        self.assertAlmostEqual(total, self.ml, delta=0.01 * self.ml)

    def test_the_deformation_in_mm(self):
        mm, affine = self.seg.deformation()
        expected = _positions(LINEAR @ TEMPLATE, T_SHAPE)
        np.testing.assert_allclose(mm, expected, atol=1e-3)
        np.testing.assert_array_equal(affine, TEMPLATE)

    def test_the_inverse_deformation_has_no_gaps(self):
        mm, affine = self.seg.inverse_deformation()
        self.assertEqual(mm.shape, T_SHAPE + (3,))
        np.testing.assert_allclose(mm, _positions(affine, T_SHAPE), atol=1e-3)

    def test_volumes_of_regions(self):
        """Half of the ball, on an atlas with other voxels than the templates."""
        affine = np.array([[2.0, 0, 0, -31], [0, 2.0, 0, -31], [0, 0, 2.0, -31], [0, 0, 0, 1]])
        labels = np.where(_positions(affine, (32, 32, 32))[..., 0] < 4.0, 7, 2).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            nib.save(nib.Nifti1Image(labels, affine), f"{folder}/halves.nii.gz")
            Path(folder, "halves.csv").write_text("ROIid;ROIname\n7;left\n2;right\n5;nowhere\n")
            regions = self.seg.region_volumes(f"{folder}/halves.nii.gz")
        self.assertEqual([region["ROIname"] for region in regions], ["left", "right"])
        grey = [region["gmv_cm3"] for region in regions]
        self.assertAlmostEqual(sum(grey), self.ml, delta=0.01 * self.ml)
        self.assertAlmostEqual(grey[0], grey[1], delta=0.15 * self.ml)
        self.assertGreater(regions[0]["region_cm3"], grey[0])

    def test_the_nearest_label_is_not_interpolated(self):
        labels = self.seg.nearest_label()
        self.assertEqual(labels.shape, S_SHAPE)
        self.assertTrue(np.isin(labels, self.seg.grid_label).all())
        inside = _ball(_positions(np.linalg.inv(LINEAR) @ SCAN, S_SHAPE), radius=9) > 0.9
        self.assertTrue((labels[inside] == 2).all())

    def test_the_ribbon_joins_the_hemispheres(self):
        depth = _ball(_positions(np.linalg.inv(LINEAR) @ SCAN, S_SHAPE), radius=9)
        ribbon = self.seg.ribbon()
        self.assertEqual(ribbon.dtype, np.uint8)
        # but for the plane between them, where both maps fade out
        self.assertGreater(ribbon[depth > 0.9].mean(), 0.9)
        self.assertEqual(int(ribbon[self.seg.label == 0].sum()), 0)

    def test_images_keep_the_header_of_the_scan(self):
        image = self.seg.image(self.seg.label)
        self.assertEqual(image.get_data_dtype(), np.uint8)
        self.assertEqual(image.header.get_xyzt_units()[0], "mm")
        np.testing.assert_array_equal(image.affine, SCAN)
        self.assertEqual(nib.aff2axcodes(self.seg.lh.affine), ("R", "A", "S"))
        saved = nib.Nifti1Image.from_bytes(self.seg.fraction(0).to_bytes())
        self.assertAlmostEqual(float(saved.dataobj.slope), 1 / 255, places=6)


class TestSegment(unittest.TestCase):
    """What libCAT is asked for."""

    def _call(self, **options):
        scan = nib.Nifti1Image(np.ones(S_SHAPE, np.float32), SCAN)
        with (
            mock.patch.object(segmentation.cat_surf, "vol_segment", return_value=_result()) as run,
            mock.patch.object(segmentation, "template",
                              return_value=nib.Nifti1Image(np.zeros((4, 4, 4, 6)), TEMPLATE)),
        ):
            segmentation.segment(scan, **options)
        return run.call_args.kwargs

    def test_defaults(self):
        asked = self._call()
        self.assertEqual(set(segmentation.ATLASES), {"atlas", "guard", "vessels", "lesions"} & set(asked))
        self.assertEqual((asked["run"], asked["amap"], asked["wmh"], asked["skullstripped"]),
                         (None, False, False, -1))
        self.assertNotIn("deform_regstr", asked)

    def test_options(self):
        self.assertNotIn("vessels", self._call(vessels=False))
        self.assertTrue(self._call(amap=True)["wmh"])       # AMAP needs the lesions
        self.assertEqual(self._call(skullstripped=True)["skullstripped"], 1)
        asked = self._call(fmriprep=True)
        self.assertEqual((asked["deform_regstr"], asked["denoised"]), (1.0, True))

    def test_steps_reach_the_progress_bar_and_free_the_cache(self):
        seen, nets = [], mock.Mock()
        step = self._call(networks=nets, on_step=seen.append)["step"]
        for name in ("skull-stripping", "blood vessels", "hemispheres"):
            step(name)
        self.assertEqual(seen, ["Skull-stripping", "Hemispheres"])
        self.assertEqual(nets.release.call_count, 3)

    def test_the_orchestrator_counts_the_steps(self):
        from t1prep import t1prep

        volume, _ = t1prep._steps(t1prep.Options())
        self.assertEqual(volume, len(segmentation.STEPS))

    def test_templates_with_three_classes_are_refused(self):
        with (
            mock.patch.object(segmentation, "template",
                              return_value=nib.Nifti1Image(np.zeros((4, 4, 4, 3)), TEMPLATE)),
            self.assertRaisesRegex(RuntimeError, "6 classes"),
        ):
            segmentation.check_templates()


def _brighter_half(name, x):
    """Stand-in for deepbet's networks: probability 1 where the input is bright."""
    bright = (x > (x.min() + x.max()) / 2).astype(np.float32)
    return np.concatenate([1 - bright, bright], axis=1)


class TestSkullStrip(unittest.TestCase):
    def test_the_brain_keeps_the_grid_of_the_scan(self):
        rng = np.random.default_rng(0)
        head = rng.random((40, 48, 36), dtype=np.float32) * 50
        head[8:32, 8:40, 6:30] += 500
        inside = np.zeros(head.shape, np.uint8)
        inside[8:32, 8:40, 6:30] = 1
        for codes in ("RAS", "LPI", "PIR"):
            orientation = nib.orientations.axcodes2ornt(codes)
            t1, truth = (
                nib.Nifti1Image(data, np.eye(4)).as_reoriented(orientation)
                for data in (head, inside)
            )
            with self.subTest(orientation=codes):
                brain, mask = segmentation.strip_skull(t1, mock.Mock(side_effect=_brighter_half))
                np.testing.assert_array_equal(mask.affine, t1.affine)
                np.testing.assert_array_equal(mask.dataobj, truth.dataobj)
                self.assertEqual(mask.get_data_dtype(), np.uint8)
                np.testing.assert_array_equal(
                    brain.dataobj, np.asarray(t1.dataobj) * np.asarray(truth.dataobj)
                )

    def test_without_networks_the_unified_segmentation_does_it(self):
        scan = nib.Nifti1Image(np.ones(S_SHAPE, np.float32), SCAN)
        result = {**_result(), "denoised": np.full(S_SHAPE, 5, np.float32)}
        with (
            mock.patch.object(segmentation.cat_surf, "vol_segment", return_value=result) as run,
            mock.patch.object(segmentation, "template",
                              return_value=nib.Nifti1Image(np.zeros((4, 4, 4, 6)), TEMPLATE)),
        ):
            brain, mask = segmentation.strip_skull(scan, None, denoised=True)
        self.assertEqual(set(run.call_args.kwargs), {"denoised"})      # no atlas, no AMAP
        self.assertEqual(mask.get_data_dtype(), np.uint8)
        np.testing.assert_array_equal(mask.dataobj, result["label"] >= 0.5)
        np.testing.assert_array_equal(brain.dataobj, 5 * (result["label"] >= 0.5))

    def test_the_error_of_a_network_comes_through(self):
        t1 = nib.Nifti1Image(np.random.default_rng(1).random((20, 20, 20), np.float32), np.eye(4))
        with self.assertRaisesRegex(MemoryError, "on the GPU"):
            segmentation.strip_skull(
                t1, mock.Mock(side_effect=MemoryError("no memory on the GPU"))
            )


class TestPipeline(unittest.TestCase):
    """``segment.run_segment`` with a stand-in for libCAT."""

    INFO = {
        "volume_ml": {"CSF": 300.0, "GM": 600.0, "WM": 500.0, "TIV": 1400.0},
        "networks": {"done": 0},
        "lesions": {"ml": 5.0},
        "partition": {"euler": [2, -6]},
        "quality": {**{name: {"value": 0.0412, "mark": 2.67} for name in
                       ("NCR", "ICR", "contrastr", "res_RMS", "res_ECR", "FEC")},
                    **{name: {"value": 2.41, "grade": "B-"} for name in ("IQR", "SIQR")}},
        "unified_seg": {"shooting": {"det_min": 0.1, "det_max": 3.0, "hotspot_corrections": 0}},
    }

    def _run(self, *options, hemispheres=True):
        """Run it in a new folder.

        Returns:
            ``(error, files, report)``: what it stopped with (None: it went
            through), the names it wrote and its report.
        """
        result = {**_result(), "info": self.INFO, "wmh": np.zeros(S_SHAPE, np.float32)}
        if not hemispheres:
            del result["lh"], result["rh"]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        scan = np.random.default_rng(0).normal(100, 5, S_SHAPE).astype(np.float32)
        scan[0, 0, 0], scan[0, 0, 1] = np.inf, np.nan
        nib.save(nib.Nifti1Image(scan, SCAN), out / "sub.nii")
        for name in ("mri", "report", "label"):
            (out / name).mkdir()
        argv = ["segment", "--input", str(out / "sub.nii"), "--mri-dir", str(out / "mri"),
                "--report-dir", str(out / "report"), "--label-dir", str(out / "label"),
                "--unified-seg", *options]
        error = None
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(segmentation.cat_surf, "vol_segment", return_value=result) as run,
            mock.patch.object(segmentation, "template",
                              return_value=nib.Nifti1Image(np.zeros((21, 21, 21, 6)), TEMPLATE)),
            mock.patch.object(pipeline, "prepare_template_files"),
            mock.patch.object(pipeline, "init_crash_reporting"),
            mock.patch.object(pipeline, "setup_determinism"),
        ):
            try:
                pipeline.run_segment()
            except SystemExit as stop:
                error = str(stop)
        self.libcat = run
        report = out / "report" / "log_sub.json"
        files = {path.name for path in (out / "mri").iterdir()}
        return error, files, json.loads(report.read_text()) if report.exists() else None

    def test_outputs_and_report(self):
        error, files, report = self._run("--surf", "--p", "--lesions")
        self.assertIsNone(error)
        self.assertEqual(files, {"p0sub.nii", "msub.nii", "p1sub.nii", "p2sub.nii", "p4sub.nii",
                                 "y_sub.nii", "lh.seg.sub.nii", "rh.seg.sub.nii"})
        measures = {name: entry["value"] for name, entry in report["subjectmeasures"].items()}
        self.assertEqual(measures, {
            "vol_TIV": 1400.0, "vol_abs_CGW": [300.0, 600.0, 500.0],
            "vol_rel_CGW": [0.21429, 0.42857, 0.35714], "vol_WMH": 5.0, "vol_rel_WMH": 0.01})
        self.assertEqual(report["qualitymeasures"]["EC_abs"]["value"], 8)
        self.assertEqual(report["qualitymeasures"]["IQR"]["grade"], "B-")
        self.assertEqual({name for name, entry in report["qualitymeasures"].items()
                          if entry.get("mark") == 2.67 and entry["desc"]},
                         {"NCR", "ICR", "contrastr", "res_RMS", "res_ECR", "FEC"})
        self.assertEqual(report["qualitymeasures"]["unified_shooting"]["value"], 0)
        self.assertTrue(np.isfinite(self.libcat.call_args.args[0]).all())

    def test_a_brain_without_two_hemispheres_keeps_all_but_these(self):
        error, files, report = self._run("--surf", "--p", hemispheres=False)
        self.assertIn("No two hemispheres", error)
        self.assertEqual(files, {"p0sub.nii", "msub.nii", "p1sub.nii", "p2sub.nii", "y_sub.nii"})
        self.assertEqual(report["subjectmeasures"]["vol_TIV"]["value"], 1400.0)
        self.assertNotIn("euler_lh", report["qualitymeasures"])
        self.assertIsNone(self._run("--p", hemispheres=False)[0])       # nobody asked for them

    def test_the_t1w_for_fmriprep_keeps_the_head(self):
        """fMRIPrep registers BOLD against it, so scalp and skull have to stay."""
        label = np.zeros((24, 24, 24), np.float32)
        label[6:18, 6:18, 6:18] = 3
        scan = np.where(label > 0, 200, 80).astype(np.float32)
        seg = mock.Mock(label=label, denoised=scan, las=label / 3)
        seg.t1 = nib.Nifti1Image(scan, np.eye(4))
        seg.image = lambda data, dtype=np.uint8: segmentation.like(seg.t1, data, dtype)
        with tempfile.TemporaryDirectory() as folder:
            opts = mock.Mock(mri_dir=folder, use_bids=True, out_name="sub-01_T1w", ext="nii",
                             save_fmriprep=True, save_p=False, save_lesions=False)
            pipeline._save_native_outputs(opts, pipeline._output_names(opts), seg)
            head = nib.load(Path(folder, "sub-01_desc-preproc_T1w.nii")).get_fdata()
        self.assertAlmostEqual(float(np.median(head[label == 3])), 1.0, places=2)
        self.assertGreater(float(head[label == 0].min()), 0.2)

    def test_an_unknown_atlas_ends_it_before_the_work(self):
        error, files, _ = self._run("--atlas", "'Neuromorfometrics'")
        self.assertIn("Neuromorfometrics", error)
        self.assertEqual(files, set())
        self.libcat.assert_not_called()


class TestNetworks(unittest.TestCase):
    def test_a_network_is_loaded_once_and_when_it_is_needed(self):
        loaded = []

        def load(name, backend, device):
            loaded.append((name, backend, device.type))
            return lambda x: 2 * x

        with (
            mock.patch.dict(os.environ, {"T1PREP_NN_BACKEND": "torch", "T1PREP_DEVICE": "cpu"}),
            mock.patch.object(networks, "load_network", load),
        ):
            run = networks.Networks()
            self.assertEqual(loaded, [])
            for _ in range(2):
                out = run("segmentation_model", np.ones((1, 1, 2, 2, 2), np.float32))
        self.assertEqual(loaded, [("segmentation_model", "torch", "cpu")])
        self.assertEqual(float(out.max()), 2.0)

    def test_where_the_networks_compute(self):
        """It decides which device the GPU lock is taken for."""
        mps = torch.device("mps")
        with mock.patch.object(networks, "resolve_device", lambda: mps):
            for backend, expected in (("torch", "mps"), ("tinygrad", "mps"), ("onnx", "cpu")):
                with (
                    self.subTest(backend=backend),
                    mock.patch.dict(os.environ, {"T1PREP_NN_BACKEND": backend}),
                ):
                    self.assertEqual(networks.Networks().device.type, expected)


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
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(out.stdout.strip().splitlines()[-1], "[]")


if __name__ == "__main__":
    unittest.main()
