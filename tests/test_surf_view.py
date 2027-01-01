import contextlib
import io
import math
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
import warnings
from pathlib import Path

import numpy as np

# Allow running tests without installing the package (repo checkout / editable dev)
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Importing the viewer pulls in Qt; keep it headless for CI
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from t1prep.gui.cat_surf_view import (
        SSAO_BIAS_MIN, SSAO_BIAS_PER_MM, UNDERLAY_GREYS, UNDERLAY_PLAIN_GREY, VIEWER_KEYS,
        Viewer,
    )
    from t1prep.gui.colormaps import format_p_value_label, logp_colorbar_ticks
    from t1prep.gui.surf_data import (
        add_point_normals, read_annotation_colours, smooth_on_mesh, default_overlay_range,
        _is_scalars_only_gifti, atlas_border_lines, find_surface_clusters,
        read_annotation, vertex_areas,
    )
    from t1prep.gui.surf_dialogs import ClusterTableDialog
    from t1prep.gui.surf_files import (
        is_annotation_file, available_surface_atlases, convert_filename_to_mesh,
        is_combined_hemisphere_mesh, is_overlay_file, read_mesh_pair,
    )
    from t1prep.gui.surf_options import parse_args
    from t1prep.gui.viewer_common import is_logp_overlay
except Exception as exc:  # pragma: no cover - depends on optional GUI deps
    raise unittest.SkipTest(f"cat_surf_view unavailable: {exc}")

from t1prep.templates import folder  # noqa: E402


class TestLogPDetection(unittest.TestCase):

    def test_logp_filenames(self):
        """Files with 'log' in their name are treated as -log10(p) maps."""
        for name in (
            "logP_age_(polynomial_of_degree_3)_pFWE0.1_k0.gii",
            "/tmp/stat/logP_0001.gii",
            "LogP_0001.gii",
        ):
            self.assertTrue(is_logp_overlay(name), name)

    def test_non_logp_filenames(self):
        for name in ("lh.thickness.subj", "spmT_0001.gii", "", None):
            self.assertFalse(is_logp_overlay(name), name)


class TestPValueLabels(unittest.TestCase):

    def test_thresholds(self):
        """The tick labels match the p-values shown by cat_surf_results."""
        self.assertEqual(format_p_value_label(-math.log10(0.05)), "0.05")
        self.assertEqual(format_p_value_label(2), "0.01")
        self.assertEqual(format_p_value_label(3), "0.001")
        self.assertEqual(format_p_value_label(7), "0.0000001")

    def test_negative_tail_and_exponential(self):
        self.assertEqual(format_p_value_label(-2), "-0.01")
        self.assertEqual(format_p_value_label(8), "1e-08")
        self.assertEqual(format_p_value_label(-8), "-1e-08")

    def test_compact_form_keeps_the_named_thresholds(self):
        """Crowded bars shorten the labels but keep 0.05/0.01/0.001 intact."""
        self.assertEqual(format_p_value_label(-math.log10(0.05), True), "0.05")
        self.assertEqual(format_p_value_label(2, True), "0.01")
        self.assertEqual(format_p_value_label(3, True), "0.001")
        self.assertEqual(format_p_value_label(4, True), "1e-04")
        self.assertEqual(format_p_value_label(-7, True), "-1e-07")

    def test_zero_has_no_p_value(self):
        self.assertEqual(format_p_value_label(0), "")


class TestLogPTicks(unittest.TestCase):

    def test_one_sided_threshold(self):
        """Thresholded at p<0.05 the first tick sits at -log10(0.05)."""
        ticks = logp_colorbar_ticks(0.0, 8.0, (-1.3, 1.3))
        labels = [format_p_value_label(t) for t in ticks]
        self.assertAlmostEqual(ticks[0], 1.30103, places=4)
        self.assertEqual(labels[:3], ["0.05", "0.01", "0.001"])

    def test_two_sided_threshold(self):
        ticks = logp_colorbar_ticks(-8.0, 8.0, (-1.3, 1.3))
        labels = [format_p_value_label(t) for t in ticks]
        self.assertIn("-0.05", labels)
        self.assertIn("0.05", labels)
        self.assertNotIn(0.0, ticks)

    def test_unthresholded_uses_integer_steps(self):
        ticks = logp_colorbar_ticks(0.0, 4.0, (0.0, -1.0))
        self.assertEqual(ticks, [1.0, 2.0, 3.0, 4.0])

    def test_ticks_stay_inside_range(self):
        ticks = logp_colorbar_ticks(2.0, 8.0, (-100.0, 6.0))
        self.assertTrue(all(2.0 <= t <= 8.0 for t in ticks))

    def test_empty_range(self):
        self.assertEqual(logp_colorbar_ticks(0.0, 0.0, None), [])
        self.assertEqual(logp_colorbar_ticks(0.0, -1.0, (-1.3, 1.3)), [])


class TestScalarsOnlyGifti(unittest.TestCase):
    """A .gii holding values but no surface must be treated as an overlay.

    CAT12/TFCE statistic results (TFCE_log_pFWE_0001.gii) carry a free-form
    name and are not always accompanied by the SPM.mat that used to be the
    only marker, so they were mistaken for meshes and failed to load.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import nibabel as nib
        except Exception as exc:  # pragma: no cover - optional dependency
            raise unittest.SkipTest(f"nibabel unavailable: {exc}")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.overlay = Path(cls._tmp.name) / "TFCE_log_pFWE_0001.gii"
        # 2 x 32492 values: a 32k template overlay covering both hemispheres
        values = np.zeros(2 * 32492, dtype=np.float32)
        img = nib.gifti.GiftiImage(
            darrays=[nib.gifti.GiftiDataArray(values, intent="NIFTI_INTENT_SHAPE")]
        )
        nib.save(img, str(cls.overlay))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_detected_as_overlay(self):
        self.assertTrue(_is_scalars_only_gifti(str(self.overlay)))
        self.assertTrue(is_overlay_file(str(self.overlay)))

    def test_mesh_falls_back_to_matching_template(self):
        """No surface in the folder: the value count picks the template."""
        mesh = Path(convert_filename_to_mesh(str(self.overlay)))
        self.assertNotEqual(mesh, self.overlay)
        self.assertTrue(mesh.exists(), mesh)
        self.assertIn("templates_surfaces_32k", mesh.parts)

    def test_parse_args_keeps_it_as_overlay(self):
        opts = parse_args([str(self.overlay)])
        self.assertEqual(opts.overlay, str(self.overlay))
        self.assertTrue(Path(opts.mesh_left).exists())
        self.assertNotEqual(Path(opts.mesh_left), self.overlay)

    def test_real_mesh_is_not_an_overlay(self):
        template = (
            folder("templates_surfaces_32k") / "lh.central.freesurfer.gii"
        )
        if not template.exists():  # pragma: no cover - depends on packaged data
            self.skipTest("template surfaces not installed")
        self.assertFalse(_is_scalars_only_gifti(str(template)))
        self.assertFalse(is_overlay_file(str(template)))


class TestBidsOverlayNames(unittest.TestCase):
    """BIDS overlays resolve to the surface the pipeline wrote next to them.

    T1Prep writes ``sub-01_hemi-L_thickness.shape.gii`` beside
    ``sub-01_hemi-L_midthickness.surf.gii`` (``Names.tsv``).  The viewer used
    to build ``sub-01_thickness.shape_hemi-L_space-MNI152NLin2009cAsym_desc-
    midthickness.surf.gii`` instead -- ``Path.stem`` leaves ``thickness.shape``
    in the base name, and that ``_desc-midthickness`` form was never written --
    and its glob fallback looked for ``lh``/``rh``, which BIDS names lack.  So a
    BIDS overlay could not be opened at all.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import nibabel as nib
        except Exception as exc:  # pragma: no cover - optional dependency
            raise unittest.SkipTest(f"nibabel unavailable: {exc}")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls._tmp.name)
        # A tiny but real GIFTI mesh, so content-based checks see a surface.
        coords = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        for side in ("L", "R"):
            img = nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray(coords, intent="NIFTI_INTENT_POINTSET"),
                nib.gifti.GiftiDataArray(faces, intent="NIFTI_INTENT_TRIANGLE"),
            ])
            nib.save(img, str(cls.folder / f"sub-01_hemi-{side}_midthickness.surf.gii"))
            for suffix in ("thickness.shape", "pbt.shape", "area.shape",
                           "sulc.shape", "desc-cortex_mask.label"):
                (cls.folder / f"sub-01_hemi-{side}_{suffix}.gii").write_bytes(b"")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_shape_and_label_overlays_map_to_midthickness(self):
        mesh = self.folder / "sub-01_hemi-L_midthickness.surf.gii"
        for name in ("sub-01_hemi-L_thickness.shape.gii",
                     "sub-01_hemi-L_pbt.shape.gii",
                     "sub-01_hemi-L_area.shape.gii",
                     "sub-01_hemi-L_sulc.shape.gii",
                     "sub-01_hemi-L_desc-cortex_mask.label.gii"):
            got = Path(convert_filename_to_mesh(str(self.folder / name)))
            self.assertEqual(got, mesh, name)

    def test_right_hemisphere_maps_to_its_own_surface(self):
        got = Path(convert_filename_to_mesh(str(self.folder / "sub-01_hemi-R_thickness.shape.gii")))
        self.assertEqual(got, self.folder / "sub-01_hemi-R_midthickness.surf.gii")

    def test_t1w_suffix_is_stripped_like_the_producer_does(self):
        # output_bname() drops a trailing _T1w from the base name of BIDS names.
        from t1prep.gui.surf_files import _bids_overlay_to_mesh
        got = _bids_overlay_to_mesh(self.folder / "sub-01_T1w_hemi-L_thickness.shape.gii")
        self.assertEqual(got, self.folder / "sub-01_hemi-L_midthickness.surf.gii")

    def test_parse_args_hands_the_viewer_an_existing_mesh(self):
        overlay = self.folder / "sub-01_hemi-L_thickness.shape.gii"
        opts = parse_args([str(overlay)])
        self.assertEqual(opts.overlay, str(overlay))
        self.assertEqual(Path(opts.mesh_left), self.folder / "sub-01_hemi-L_midthickness.surf.gii")

    def test_overlay_kind_from_current_and_older_bids_names(self):
        from t1prep.gui.surf_files import detect_overlay_kind
        self.assertEqual(detect_overlay_kind("sub-01_hemi-L_thickness.shape.gii"), "thickness")
        self.assertEqual(detect_overlay_kind("sub-01_hemi-L_pbt.shape.gii"), "pbt")
        self.assertEqual(detect_overlay_kind("sub-01_hemi-L_desc-thickness.gii"), "thickness")
        self.assertEqual(detect_overlay_kind("lh.thickness.subj"), "thickness")
        self.assertEqual(detect_overlay_kind("lh.thickness"), "thickness")
        self.assertIsNone(detect_overlay_kind("sub-01_hemi-L_sulc.shape.gii"))
        self.assertIsNone(detect_overlay_kind("sub-01_hemi-L_midthickness.surf.gii"))

    def test_shape_and_label_files_are_overlays_by_name(self):
        # Empty files: nothing for the content checks to go on, so the name decides.
        for name in ("sub-01_hemi-L_sulc.shape.gii", "sub-01_hemi-L_desc-cortex_mask.label.gii"):
            self.assertTrue(is_overlay_file(str(self.folder / name)), name)
        self.assertFalse(is_overlay_file(str(self.folder / "sub-01_hemi-L_midthickness.surf.gii")))

    def test_freesurfer_names_still_resolve(self):
        # The FreeSurfer/CAT12 path must not have been disturbed.
        got = Path(convert_filename_to_mesh(str(self.folder / "lh.thickness.subj")))
        self.assertEqual(got, self.folder / "lh.central.subj.gii")

    def test_gui_glob_fallback_knows_bids_hemisphere_tokens(self):
        # Simulate the Viewer's step-2 search without a window: a BIDS overlay
        # whose derived name does NOT exist must still find the surface by glob.
        from t1prep.gui.cat_surf_view import Viewer
        # A different subject: the table-derived name does not exist here, so
        # only the glob can find the surface that is present.
        stray = self.folder / "sub-02_hemi-L_thickness.shape.gii"
        stray.write_bytes(b"")
        self.assertFalse((self.folder / "sub-02_hemi-L_midthickness.surf.gii").exists())
        found = Viewer._find_mesh_for_overlay(SimpleNamespace(), str(stray))
        self.assertEqual(found, self.folder / "sub-01_hemi-L_midthickness.surf.gii")


class TestLogPThresholds(unittest.TestCase):
    """The p-value thresholds offered for -log10(p) overlays."""

    def test_table_matches_cat_surf_results(self):
        from t1prep.gui.controls import LOGP_THRESHOLDS
        labels = [label for label, _ in LOGP_THRESHOLDS]
        self.assertEqual(labels, ["none", "p<0.05", "p<0.01", "p<0.001"])
        values = [value for _, value in LOGP_THRESHOLDS]
        self.assertEqual(values[0], 0.0)
        for value, p in zip(values[1:], (0.05, 0.01, 0.001)):
            self.assertAlmostEqual(value, -math.log10(p), places=6)

    def test_labels_match_the_colorbar(self):
        """The entry and the tick it produces must say the same p-value."""
        from t1prep.gui.controls import LOGP_THRESHOLDS
        for label, value in LOGP_THRESHOLDS[1:]:
            self.assertEqual(f"p<{format_p_value_label(value)}", label)


class TestThresholdWidget(unittest.TestCase):
    """The control-panel entry follows, and drives, the clip window."""

    @classmethod
    def setUpClass(cls):
        try:
            from PySide6 import QtWidgets
            cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            from t1prep.gui.controls import ControlPanel
            cls.panel = ControlPanel()
        except Exception as exc:  # pragma: no cover - needs a Qt platform plugin
            raise unittest.SkipTest(f"Qt unavailable: {exc}")

    def test_hidden_until_asked_for(self):
        self.panel.set_threshold_visible(False)
        self.assertFalse(self.panel.threshold_row.isVisibleTo(self.panel))
        self.panel.set_threshold_visible(True)
        self.assertTrue(self.panel.threshold_row.isVisibleTo(self.panel))

    def test_selection_follows_the_clip_window(self):
        self.panel.set_threshold_from_clip((-2.0, 2.0))
        self.assertEqual(self.panel.threshold.currentText(), "p<0.01")
        self.panel.set_threshold_from_clip((-1.3, 1.3))
        self.assertEqual(self.panel.threshold.currentText(), "p<0.05")
        self.panel.set_threshold_from_clip((-3.0, 3.0))
        self.assertEqual(self.panel.threshold.currentText(), "p<0.001")

    def test_other_clips_show_as_none(self):
        for clip in ((0.0, 0.0), (-4.0, 4.0), (-100.0, 6.0), (0.0, -1.0)):
            self.panel.set_threshold_from_clip(clip)
            self.assertEqual(self.panel.threshold.currentText(), "none", clip)


class TestPresets(unittest.TestCase):
    """-preset applies several options at once."""

    MESH = str(folder("templates_surfaces_32k") / "lh.central.freesurfer.gii")

    def _opts(self, *args):
        return parse_args([self.MESH, *args])

    def test_preset_one(self):
        from t1prep.gui.colormaps import C3
        opts = self._opts("-preset", "1")
        self.assertEqual(opts.colormap, C3)
        self.assertEqual(opts.discrete, 16)

    def test_defaults_are_untouched_without_a_preset(self):
        from t1prep.gui.colormaps import JET
        opts = self._opts()
        self.assertEqual(opts.colormap, JET)
        self.assertEqual(opts.discrete, 0)

    def test_explicit_options_win(self):
        """A preset must not overrule what the user typed, in either order."""
        from t1prep.gui.colormaps import FIRE
        self.assertEqual(self._opts("-preset", "1", "-dsc", "8").discrete, 8)
        self.assertEqual(self._opts("-preset", "1", "-fire").colormap, FIRE)
        self.assertEqual(self._opts("-fire", "-preset", "1").colormap, FIRE)
        # …and the rest of the preset still applies
        self.assertEqual(self._opts("-preset", "1", "-fire").discrete, 16)

    def test_unknown_preset_is_rejected(self):
        with self.assertRaises(SystemExit):
            self._opts("-preset", "99")

    def test_every_preset_is_documented(self):
        from t1prep.gui.surf_options import PRESETS, PRESET_HELP
        self.assertEqual(sorted(PRESETS), sorted(PRESET_HELP))
        for number in PRESETS:
            self.assertTrue(PRESET_HELP[number].strip(), number)


class TestDefaultsFile(unittest.TestCase):
    """The packaged defaults file, or another one given with --defaults."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _opts(self, *args, file=None):
        if file is not None:
            path = Path(self._tmp.name) / "defaults.txt"
            path.write_text(file)
            args += ("--defaults", str(path))
        return parse_args(["lh.central.gii", *args])

    def test_its_values_are_used(self):
        """Among them the colormap, which is no option of its own."""
        from t1prep.gui.colormaps import FIRE
        opts = self._opts(file="colormap=FIRE\nopacity=0.5\nsize=700, 500\n")
        self.assertEqual(opts.colormap, FIRE)
        self.assertEqual(opts.opacity, 0.5)
        self.assertEqual(opts.size, (700, 500))

    def test_the_command_line_wins(self):
        from t1prep.gui.colormaps import C2
        opts = self._opts("--c2", "--opacity", "1", file="colormap=FIRE\nopacity=0.5\n")
        self.assertEqual(opts.colormap, C2)
        self.assertEqual(opts.opacity, 1.0)

    def test_also_with_the_value_the_parser_has_anyway(self):
        """1800 x 800 is the size without a file; the packaged one says 1500 x 800."""
        from t1prep.gui.surf_options import DEFAULT_WINDOW_SIZE
        self.assertNotEqual(self._opts().size, DEFAULT_WINDOW_SIZE)
        opts = self._opts("--size", *map(str, DEFAULT_WINDOW_SIZE))
        self.assertEqual(opts.size, DEFAULT_WINDOW_SIZE)
        self.assertEqual(self._opts("--preset", "1", "--discrete", "0").discrete, 0)

    def test_a_value_that_cannot_be_read_is_named_and_left_out(self):
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            opts = self._opts(file="opacity=much\nfontsize=20\ncolormap=FIER\n")
        self.assertEqual(opts.opacity, 0.8)
        self.assertEqual(opts.fontsize, 20)
        self.assertEqual(opts.colormap, self._opts().colormap)
        for entry in ("opacity=much", "colormap=FIER"):
            self.assertIn(entry, said.getvalue())

    def test_a_file_that_is_not_there(self):
        said = io.StringIO()
        with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            self._opts("--defaults", "/nonexistent/defaults.txt")
        self.assertIn("/nonexistent/defaults.txt", said.getvalue())

    def test_the_colorbar_is_on_and_can_be_switched_off(self):
        self.assertTrue(self._opts().colorbar)
        self.assertFalse(self._opts("--no-colorbar").colorbar)
        self.assertTrue(self._opts("--colorbar", file="colorbar=false\n").colorbar)


class TestColorbarTable(unittest.TestCase):
    """The colorbar shows the colours the surface has."""

    class _View:
        _draw_colorbar_gaps = Viewer._draw_colorbar_gaps

        def __init__(self, *options, overlay_range=(0.0, 8.0)):
            self.opts = parse_args(["lh.central.gii", *options])
            self.overlay_range = overlay_range

    def _tables(self, view):
        """The colours of the bar and of the surface, without opacity."""
        from t1prep.gui.colormaps import build_overlay_lut
        bar = Viewer._colorbar_lut(view)
        surface = build_overlay_lut(view.opts.colormap, view.opts.opacity,
                                    inverse=view.opts.inverse, discrete=view.opts.discrete)
        return [[lut.GetTableValue(i)[:3] for i in range(256)] for lut in (bar, surface)]

    def test_it_has_as_many_levels_as_the_surface(self):
        """The number of levels was taken for their width: 32 bands for 8 levels."""
        for levels in (2, 8, 16, 20, 64, 200):
            bar, surface = self._tables(self._View("--discrete", str(levels)))
            shown = {colour for colour in bar if colour != (0.0, 0.0, 0.0)}
            self.assertEqual(shown, set(surface), levels)

    def test_the_gaps_have_the_colour_of_the_background(self):
        for options, colour in (((), (0.0, 0.0, 0.0)), (("--white",), (1.0, 1.0, 1.0))):
            bar, surface = self._tables(self._View("--discrete", "8", *options))
            gaps = {index: at for index, at in enumerate(bar) if at != surface[index]}
            self.assertEqual(len(gaps), 7 * 3)
            self.assertEqual(set(gaps.values()), {colour})

    def test_only_clipped_values_are_grey(self):
        """Not the whole level whose first value is clipped."""
        view = self._View("--discrete", "8", "--clip", "-1.3", "1.3",
                          overlay_range=(1.3, 8.0))
        bar, surface = self._tables(view)
        np.testing.assert_allclose(bar[0], 0.5, atol=0.01)
        self.assertEqual(bar[1:29], surface[1:29])


class TestHemisphereLookup(unittest.TestCase):
    """The partner surface is found from either side."""

    def test_hemisphere_is_recognised(self):
        from t1prep.gui.surf_files import hemisphere_of
        for name, side in (("lh.central.subj.gii", "lh"),
                           ("rh.central.subj.gii", "rh"),
                           ("sub-01_hemi-L_midthickness.surf.gii", "lh"),
                           ("sub-01_hemi-R_midthickness.surf.gii", "rh"),
                           ("left_hemisphere.gii", "lh"),
                           ("right_hemisphere.gii", "rh"),
                           ("mesh.central.gii", None),
                           ("TFCE_log_pFWE_0001.gii", None)):
            self.assertEqual(hemisphere_of(name), side, name)

    def test_counterpart_works_in_both_directions(self):
        from t1prep.gui.surf_files import _hemi_counterpart
        pairs = (("lh.central.subj.gii", "rh.central.subj.gii"),
                 ("sub-01_hemi-L_thickness.shape.gii", "sub-01_hemi-R_thickness.shape.gii"),
                 ("sub-01_hemi-L_desc-thickness.gii", "sub-01_hemi-R_desc-thickness.gii"),
                 ("left_hemisphere.gii", "right_hemisphere.gii"))
        for left, right in pairs:
            self.assertEqual(_hemi_counterpart(Path(left)).name, right)
            self.assertEqual(_hemi_counterpart(Path(right)).name, left)

    def test_no_hemisphere_has_no_counterpart(self):
        from t1prep.gui.surf_files import _hemi_counterpart
        self.assertIsNone(_hemi_counterpart(Path("mesh.central.Template_T1.gii")))

    def test_pair_is_ordered_left_then_right(self):
        """What was selected decides which of the two is the left one."""
        from t1prep.gui.surf_files import order_by_hemisphere
        self.assertEqual(order_by_hemisphere("lh.central.gii", "own", "other"),
                         ("own", "other"))
        self.assertEqual(order_by_hemisphere("rh.central.gii", "own", "other"),
                         ("other", "own"))
        # nothing to order without a partner
        self.assertEqual(order_by_hemisphere("rh.central.gii", "own", None),
                         ("own", None))

    def test_template_follows_the_hemisphere(self):
        """A right-hemisphere overlay falls back to the right template."""
        from t1prep.gui.surf_files import _template_mesh_for_points
        left = _template_mesh_for_points(32492, "lh")
        right = _template_mesh_for_points(32492, "rh")
        if left is None or right is None:  # pragma: no cover - packaged data
            self.skipTest("template surfaces not installed")
        self.assertTrue(left.name.startswith("lh."))
        self.assertTrue(right.name.startswith("rh."))


class TestMeshTitle(unittest.TestCase):
    """Several surfaces are numbered in the title, like several overlays."""

    def _title(self, path, meshes, index=0, custom=None):
        import types
        from t1prep.gui.cat_surf_view import Viewer
        stub = types.SimpleNamespace(
            opts=types.SimpleNamespace(title=custom),
            mesh_list=list(meshes),
            current_mesh_index=index,
        )
        return Viewer._mesh_title(stub, path)

    def test_single_surface_has_no_counter(self):
        self.assertNotIn("(", self._title("/data/lh.central.gii", ["/data/lh.central.gii"]))

    def test_several_surfaces_are_counted(self):
        meshes = [f"/data/sub-{i}/lh.central.gii" for i in range(4)]
        self.assertTrue(self._title(meshes[0], meshes).endswith("(1/4)"))
        self.assertTrue(self._title(meshes[3], meshes, index=3).endswith("(4/4)"))

    def test_explicit_title_wins(self):
        meshes = ["/data/a.gii", "/data/b.gii"]
        self.assertEqual(self._title(meshes[0], meshes, custom="my title"), "my title")


class TestCombinedHemisphereMesh(unittest.TestCase):
    """CAT12 stores both hemispheres in one file (mesh.central.*).

    Without splitting them, the viewer treated the pair as a single left
    hemisphere and the six-view montage showed only part of the surface.
    """

    TEMPLATES = folder("templates_surfaces_32k")

    def setUp(self):
        if not self.TEMPLATES.exists():  # pragma: no cover - depends on packaged data
            self.skipTest("template surfaces not installed")

    def test_name_detection(self):
        self.assertTrue(is_combined_hemisphere_mesh("mesh.central.Template_T1.gii"))
        self.assertTrue(is_combined_hemisphere_mesh("mesh.inflated.freesurfer.gii"))
        self.assertFalse(is_combined_hemisphere_mesh("lh.central.freesurfer.gii"))
        self.assertFalse(is_combined_hemisphere_mesh("s12.mesh.thickness.subj.gii"))

    def test_combined_mesh_is_split(self):
        poly_l, poly_r = read_mesh_pair(str(self.TEMPLATES / "mesh.central.Template_T1.gii"))
        self.assertIsNotNone(poly_r)
        self.assertEqual(poly_l.GetNumberOfPoints(), 32492)
        self.assertEqual(poly_r.GetNumberOfPoints(), 32492)
        # No triangle may be lost when the halves are separated
        self.assertEqual(poly_l.GetNumberOfPolys() + poly_r.GetNumberOfPolys(), 129960)

    def test_single_hemisphere_keeps_its_sibling(self):
        poly_l, poly_r = read_mesh_pair(str(self.TEMPLATES / "lh.central.freesurfer.gii"))
        self.assertIsNotNone(poly_r)
        self.assertEqual(poly_l.GetNumberOfPoints(), 32492)
        self.assertEqual(poly_r.GetNumberOfPoints(), 32492)


if __name__ == "__main__":
    unittest.main()


def _grid_mesh(rows=12, columns=12, spacing=1.0):
    """A flat triangulated sheet, so areas and clusters have known answers."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    points = vtkPoints()
    for j in range(rows):
        for i in range(columns):
            points.InsertNextPoint(i * spacing, j * spacing, 0.0)
    triangles = vtkCellArray()
    for j in range(rows - 1):
        for i in range(columns - 1):
            a = j * columns + i
            b, c, d = a + 1, a + columns, a + columns + 1
            for triangle in ((a, b, c), (b, d, c)):
                triangles.InsertNextCell(3)
                for vertex in triangle:
                    triangles.InsertCellPoint(vertex)
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(triangles)
    return poly


class TestVertexAreas(unittest.TestCase):
    """Cluster sizes are reported in mm², which needs a per-vertex area."""

    def test_the_areas_add_up_to_the_surface(self):
        poly = _grid_mesh(rows=10, columns=10, spacing=2.0)
        areas = vertex_areas(poly)
        self.assertEqual(len(areas), 100)
        # 9 x 9 squares of 2 x 2 mm
        self.assertAlmostEqual(areas.sum(), 9 * 9 * 4.0, places=5)

    def test_a_mesh_without_triangles_has_no_area(self):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        poly = vtkPolyData()
        points = vtkPoints()
        points.InsertNextPoint(0.0, 0.0, 0.0)
        poly.SetPoints(points)
        self.assertEqual(list(vertex_areas(poly)), [0.0])


class TestClusterFinding(unittest.TestCase):
    """Suprathreshold clusters, as a statistical map is finally reported."""

    def setUp(self):
        self.poly = _grid_mesh(rows=12, columns=12, spacing=1.0)
        self.values = np.zeros(144)
        # two blobs of opposite sign, well apart on the sheet
        for index in (13, 14, 25, 26):
            self.values[index] = 5.0
        for index in (117, 118, 129, 130):
            self.values[index] = -4.0

    def test_both_tails_are_found(self):
        clusters = find_surface_clusters(self.poly, self.values, threshold=1.0)
        self.assertEqual(len(clusters), 2)
        self.assertEqual([round(c['peak_value'], 1) for c in clusters], [5.0, -4.0])
        self.assertEqual([c['vertices'] for c in clusters], [4, 4])

    def test_the_peak_is_the_strongest_vertex(self):
        self.values[26] = 9.0
        clusters = find_surface_clusters(self.poly, self.values, threshold=1.0)
        self.assertEqual(clusters[0]['peak_vertex'], 26)
        self.assertAlmostEqual(clusters[0]['peak_value'], 9.0)

    def test_touching_blobs_of_opposite_sign_stay_apart(self):
        """A positive and a negative finding are two findings, not one."""
        values = np.zeros(144)
        values[13] = values[14] = 3.0
        values[25] = values[26] = -3.0      # neighbours of the two above
        clusters = find_surface_clusters(self.poly, values, threshold=1.0)
        self.assertEqual(len(clusters), 2)
        self.assertEqual(sorted(round(c['peak_value']) for c in clusters), [-3, 3])

    def test_the_area_is_in_square_millimetres(self):
        clusters = find_surface_clusters(self.poly, self.values, threshold=1.0)
        areas = vertex_areas(self.poly)
        self.assertAlmostEqual(clusters[0]['area'],
                               float(areas[[13, 14, 25, 26]].sum()), places=6)

    def test_small_clusters_can_be_dropped(self):
        self.values[70] = 5.0            # a single-vertex speck
        self.assertEqual(len(find_surface_clusters(self.poly, self.values, 1.0)), 3)
        big = find_surface_clusters(self.poly, self.values, 1.0, min_area=1.0)
        self.assertEqual(len(big), 2)

    def test_nothing_above_the_threshold(self):
        self.assertEqual(find_surface_clusters(self.poly, self.values, 99.0), [])

    def test_they_come_ordered_by_peak(self):
        self.values[70] = 7.0
        peaks = [abs(c['peak_value'])
                 for c in find_surface_clusters(self.poly, self.values, 1.0)]
        self.assertEqual(peaks, sorted(peaks, reverse=True))

    def test_the_triangles_are_not_read_through_the_legacy_export(self):
        """VTK 9.6+ deprecates ``GetPolys().GetData()``, which re-exports into
        one buffer per call: the triangles taken before ``vertex_areas`` asked
        again pointed into freed memory (garbage indices on Linux)."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            clusters = find_surface_clusters(self.poly, self.values, 1.0)
        self.assertEqual(len(clusters), 2)


class TestSurfaceAtlases(unittest.TestCase):
    """Region names come from the .annot files shipped with T1Prep."""

    def test_the_shipped_atlases_are_listed(self):
        names = [name for name, _ in available_surface_atlases()]
        self.assertTrue(any("aparc_DK40" in name for name in names), names)
        for _name, path in available_surface_atlases():
            self.assertTrue(os.path.exists(path))
            self.assertTrue(os.path.basename(path).startswith("lh."))

    def test_an_annotation_reads_as_labels_and_names(self):
        atlases = dict((n, p) for n, p in available_surface_atlases())
        path = next((p for n, p in atlases.items() if "aparc_DK40" in n), None)
        if path is None:
            self.skipTest("DK40 atlas not installed")
        labels, names = read_annotation(path)
        self.assertEqual(len(labels), 32492)          # the 32k template
        self.assertIn("insula", names)
        self.assertGreaterEqual(labels.min(), -1)     # -1 = unlabelled
        self.assertLess(labels.max(), len(names))

    def test_region_names_need_not_be_utf8(self):
        # cat-surf before 1.0.29 wrote heap bytes after each name when its
        # input annot lacked NUL terminators; the viewer must still load it.
        import nibabel as nib

        ctab = np.array([[25, 5, 25, 0, 0], [25, 100, 40, 0, 0]], np.int32)
        ctab[:, 4] = ctab[:, 0] + ctab[:, 1] * 2**8 + ctab[:, 2] * 2**16
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lh.garbled.annot")
            nib.freesurfer.io.write_annot(
                path, np.array([0, 1, 1], np.int32), ctab,
                [b"unknown", b"bankssts M(C\xa0\x17\"C"])
            labels, names = read_annotation(path)
        self.assertEqual(list(labels), [0, 1, 1])
        self.assertTrue(names[1].startswith("bankssts"))

    def test_an_unreadable_file_says_so(self):
        with tempfile.NamedTemporaryFile(suffix=".annot") as handle:
            handle.write(b"not an annotation")
            handle.flush()
            with self.assertRaises(RuntimeError):
                read_annotation(handle.name)

    def test_the_colours_come_in_the_order_of_the_names(self):
        import nibabel as nib

        ctab = np.array([[25, 5, 25, 0, 0], [220, 20, 10, 0, 0]], np.int32)
        ctab[:, 4] = ctab[:, 0] + ctab[:, 1] * 2**8 + ctab[:, 2] * 2**16
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lh.two.annot")
            nib.freesurfer.io.write_annot(path, np.array([0, 1, 1], np.int32), ctab,
                                          [b"unknown", b"precentral"])
            colours = read_annotation_colours(path)
        np.testing.assert_allclose(colours, ctab[:, :3] / 255.0)

    def test_an_annotation_is_not_read_as_values(self):
        from t1prep.gui.surf_data import read_scalars
        self.assertTrue(is_annotation_file("lh.aparc_DK40.freesurfer.sub-01.annot"))
        self.assertFalse(is_annotation_file("lh.thickness.sub-01"))
        with self.assertRaisesRegex(RuntimeError, "annotation"):
            read_scalars("lh.aparc_DK40.freesurfer.sub-01.annot")


class TestAnnotationSurface(unittest.TestCase):
    """The surface an annotation belongs to, found from its name."""

    def test_a_subject_annotation_finds_its_central_surface(self):
        # the atlas name holds a dot itself: aparc_DK40.freesurfer
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("lh.central.sub-01.gii", "rh.central.sub-01.gii"):
                Path(tmp, name).touch()
            for hemi in ("lh", "rh"):
                annot = os.path.join(tmp, f"{hemi}.aparc_DK40.freesurfer.sub-01.annot")
                self.assertEqual(convert_filename_to_mesh(annot),
                                 os.path.join(tmp, f"{hemi}.central.sub-01.gii"))
            annot = os.path.join(tmp, "lh.aparc_HCP_MMP1.sub-01.annot")
            self.assertEqual(convert_filename_to_mesh(annot),
                             os.path.join(tmp, "lh.central.sub-01.gii"))

    def test_a_template_atlas_is_shown_on_the_template(self):
        atlases = dict(available_surface_atlases())
        path = next((p for n, p in atlases.items() if "aparc_DK40" in n), None)
        if path is None:
            self.skipTest("DK40 atlas not installed")
        mesh = convert_filename_to_mesh(path)
        self.assertTrue(mesh.endswith(os.path.join("templates_surfaces_32k", "lh.central.freesurfer.gii")))
        self.assertTrue(os.path.exists(mesh))


class TestPickReadout(unittest.TestCase):
    """What the status bar says about the marked vertex."""

    class _Stub:
        """A viewer, reduced to what the readout touches."""
        _pick_text = Viewer._pick_text
        _pick_value = Viewer._pick_value
        _atlas_region = Viewer._atlas_region

        def __init__(self, poly, values=None, atlas=None, logp=False):
            from vtkmodules.util.numpy_support import numpy_to_vtk
            self.poly_l, self.poly_r = poly, None
            self._y_shift_l = self._y_shift_r = 0.0
            self.scal_l = (numpy_to_vtk(np.asarray(values, dtype=float), deep=True)
                           if values is not None else None)
            self.scal_r = None
            self._atlas = atlas
            self._cursor_vertex = None
            self._logp = logp

        def _uses_logp_scale(self):
            return self._logp

    def setUp(self):
        self.poly = _grid_mesh(rows=4, columns=4)

    def test_nothing_marked_says_nothing(self):
        stub = self._Stub(self.poly)
        self.assertEqual(stub._pick_text(), "")

    def test_hemisphere_vertex_and_position(self):
        stub = self._Stub(self.poly)
        stub._cursor_vertex = (0, 5)
        text = stub._pick_text()
        self.assertIn("lh vertex 5", text)
        self.assertIn("(1.0, 1.0, 0.0) mm", text)

    def test_the_overlay_value_is_reported(self):
        stub = self._Stub(self.poly, values=np.arange(16) * 0.5)
        stub._cursor_vertex = (0, 6)
        self.assertIn("value 3", stub._pick_text())

    def test_a_logp_value_also_as_a_p_value(self):
        stub = self._Stub(self.poly, values=np.full(16, 2.0), logp=True)
        stub._cursor_vertex = (0, 6)
        self.assertIn("p 0.01", stub._pick_text())

    def test_the_atlas_region_is_named(self):
        atlas = {'name': 'DK40', 'names': ['unknown', 'insula'],
                 'labels': {0: np.array([1, 0] * 8)}}
        stub = self._Stub(self.poly, atlas=atlas)
        stub._cursor_vertex = (0, 0)
        self.assertIn("DK40: insula", stub._pick_text())
        stub._cursor_vertex = (0, 1)       # 'unknown' is not a region
        self.assertIn("DK40: -", stub._pick_text())


class TestClusterTableColumns(unittest.TestCase):
    """The table shows the p-value and the atlas only when they exist."""

    class _Viewer:
        def __init__(self, logp=False, atlas=None):
            self._logp, self._atlas = logp, atlas

        def _uses_logp_scale(self):
            return self._logp

    def _dialog(self, viewer):
        dialog = ClusterTableDialog.__new__(ClusterTableDialog)
        dialog.viewer = viewer
        return dialog

    def test_a_plain_overlay(self):
        columns = self._dialog(self._Viewer()).columns()
        self.assertEqual(columns, ["hemi", "peak", "vertex", "x", "y", "z",
                                   "vertices", "area (mm²)"])

    def test_a_logp_overlay_gets_a_p_column(self):
        self.assertIn("p", self._dialog(self._Viewer(logp=True)).columns())

    def test_an_atlas_adds_its_own_column(self):
        dialog = self._dialog(self._Viewer(atlas={'name': 'DK40'}))
        self.assertEqual(dialog.columns()[-1], "DK40")

    def test_the_cells_line_up_with_the_columns(self):
        dialog = self._dialog(self._Viewer(logp=True, atlas={'name': 'DK40'}))
        cluster = {'hemi': 'lh', 'peak_value': 3.0, 'peak_vertex': 7,
                   'mm': (1.0, 2.0, 3.0), 'vertices': 12, 'area': 34.5,
                   'region': 'insula'}
        self.assertEqual(len(dialog._cells(cluster)), len(dialog.columns()))
        self.assertEqual(dialog._cells(cluster)[2], "0.001")   # p for 3.0


class TestClusterRows(unittest.TestCase):
    """Selecting a row marks the peak of that row."""

    @classmethod
    def setUpClass(cls):
        try:
            from PySide6 import QtWidgets
            cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        except Exception as exc:  # pragma: no cover - needs a Qt platform plugin
            raise unittest.SkipTest(f"Qt unavailable: {exc}")

    def test_the_hemispheres_count_their_vertices_each(self):
        marked = []

        class _Viewer(TestClusterTableColumns._Viewer):
            _default_cluster_threshold = staticmethod(lambda: 1.3)
            go_to_cluster = staticmethod(marked.append)

            @staticmethod
            def collect_clusters(_threshold, _min_area):
                return [{'hemi': hemi, 'peak_value': peak, 'peak_vertex': 7,
                         'mm': (x, 2.0, 3.0), 'vertices': 12, 'area': 34.5}
                        for hemi, peak, x in (('lh', 5.0, -40.0), ('rh', 3.0, 40.0))]

        dialog = ClusterTableDialog(_Viewer())
        self.addCleanup(dialog.deleteLater)
        rows = {dialog.table.item(row, 0).text(): row for row in range(2)}
        for hemi in ('rh', 'lh'):
            marked.clear()
            dialog.table.selectRow(rows[hemi])
            self.assertEqual([cluster['hemi'] for cluster in marked], [hemi])


class TestBatchWithoutItsOverlay(unittest.TestCase):
    """--output with an overlay that cannot be read: no picture and status 1."""

    def test_a_failed_load_is_remembered(self):

        def fail(_path):
            raise RuntimeError("no values in it")

        view = SimpleNamespace(opts=SimpleNamespace(output="a.png"), failed=False,
                               _warn=lambda *args: Viewer._warn(view, *args),
                               is_mapped=lambda _path: False,
                               _capture_camera_state=lambda: None,
                               _read_overlay_scalars=fail)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            Viewer._load_overlay_body(view, "lh.thickness.sub")
        self.assertTrue(view.failed)
        self.assertIn("no values in it", err.getvalue())

    def test_the_call_ends_with_an_error(self):
        from unittest import mock
        from t1prep.gui import cat_surf_view

        for failed, status, written in ((True, 1, []), (False, 0, ["a.png"])):
            saved, ended = [], []
            view = SimpleNamespace(opts=SimpleNamespace(output="a.png"), failed=failed,
                                   _render=lambda: None, save_png=saved.append)
            app = SimpleNamespace(instance=lambda: SimpleNamespace(exit=ended.append))
            with mock.patch.object(cat_surf_view.QtWidgets, "QApplication", app), \
                    contextlib.redirect_stderr(io.StringIO()):
                Viewer._save_and_quit(view)
            self.assertEqual((ended, saved), ([status], written))


class TestViewerKeys(unittest.TestCase):
    """Keys the viewer handles must be kept from VTK's own bindings."""

    def test_the_keys_the_viewer_acts_on_are_claimed(self):
        for key in ("r", "R", "u", "d", "l", "o", "b", "g", "h", "m",
                    "Left", "Right"):
            self.assertIn(key, VIEWER_KEYS)

    def test_vtk_keys_the_viewer_does_not_use_are_left_alone(self):
        for key in ("w", "s", "3", "f", "p"):
            self.assertNotIn(key, VIEWER_KEYS)

    @staticmethod
    def _press(view, key):
        """*key* on a stand-in that brings what the key needs."""
        from vtkmodules.vtkRenderingCore import vtkRenderer
        view.ren = vtkRenderer()
        view.iren = SimpleNamespace(GetShiftKey=lambda: 0, GetControlKey=lambda: 0)
        view._render = lambda: None
        Viewer._handle_key(view, key)

    def test_o_frames_the_view_as_at_the_start(self):
        """It had a zoom of its own, made for the six views in a wide window."""
        framed = []
        self._press(SimpleNamespace(_fit_camera=lambda: framed.append(True)), "o")
        self.assertEqual(framed, [True])

    def test_b_flips_the_borders_of_the_atlas_with_the_surface(self):
        from vtkmodules.vtkRenderingCore import vtkActor
        groups = {name: [vtkActor() for _ in range(6)]
                  for name in ("_montage_bkg", "_montage_ov", "_montage_border")}
        self._press(SimpleNamespace(**groups), "b")
        for name, actors in groups.items():
            turned = [actor.GetMatrix().GetElement(2, 2) < 0 for actor in actors]
            self.assertEqual(turned, [False] * 4 + [True] * 2, name)

    def test_only_what_the_viewer_reads_can_be_dropped(self):
        """A .vtk file was taken and its text read as the values of an overlay."""
        from PySide6.QtCore import QUrl
        for name, taken in (("lh.central.gii", True), ("lh.DK40.annot", True),
                            ("values.txt", True), ("lh.central.vtk", False),
                            ("lh.central.vtp", False)):
            self.assertEqual(Viewer._droppable(QUrl.fromLocalFile("/tmp/" + name)), taken, name)

    def test_every_documented_shortcut_says_what_it_does(self):
        for keys, what in Viewer.SHORTCUTS:
            self.assertTrue(keys and what)


class TestSurfaceTypes(unittest.TestCase):
    """Switching between central, inflated and the other siblings."""

    class _Stub:
        available_surface_types = Viewer.available_surface_types
        current_surface_type = Viewer.current_surface_type

        class _Opts:
            mesh_left = None

        def __init__(self, path):
            self.opts = self._Opts()
            self.opts.mesh_left = path

    def setUp(self):
        import nibabel as nib
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        mesh = nib.gifti.GiftiImage(darrays=[
            nib.gifti.GiftiDataArray(points, intent="NIFTI_INTENT_POINTSET"),
            nib.gifti.GiftiDataArray(faces, intent="NIFTI_INTENT_TRIANGLE")])
        for name in ("lh.central.sub-01.gii", "lh.inflated.sub-01.gii",
                     "lh.patch.sub-01.gii", "lh.sphere.sub-01.gii"):
            nib.save(mesh, str(self.tmp / name))
        # Named like a surface, but holding scalars — this is what used to be
        # offered and then failed to load
        scalars = nib.gifti.GiftiImage(darrays=[
            nib.gifti.GiftiDataArray(np.zeros(3, dtype=np.float32),
                                     intent="NIFTI_INTENT_SHAPE")])
        for name in ("lh.mc.sub-01.gii", "lh.sqrtsulc.sub-01.gii"):
            nib.save(scalars, str(self.tmp / name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_the_three_useful_surfaces_are_offered(self):
        stub = self._Stub(str(self.tmp / "lh.central.sub-01.gii"))
        found = dict(stub.available_surface_types())
        self.assertEqual(sorted(found), ["central", "inflated", "patch"])
        self.assertTrue(found["inflated"].endswith("lh.inflated.sub-01.gii"))

    def test_scalar_files_named_like_surfaces_are_not_offered(self):
        """lh.mc.* and lh.sqrtsulc.* hold values, not geometry."""
        stub = self._Stub(str(self.tmp / "lh.central.sub-01.gii"))
        offered = dict(stub.available_surface_types())
        self.assertNotIn("mc", offered)
        self.assertNotIn("sqrtsulc", offered)

    def test_the_current_one_is_known(self):
        stub = self._Stub(str(self.tmp / "lh.inflated.sub-01.gii"))
        self.assertEqual(stub.current_surface_type(), "inflated")
        self.assertIsNone(
            self._Stub(str(self.tmp / "lh.sphere.sub-01.gii")).current_surface_type())

    def test_a_name_without_a_type_token(self):
        stub = self._Stub(str(self.tmp / "surface.gii"))
        self.assertEqual(stub.available_surface_types(), [])
        self.assertIsNone(stub.current_surface_type())


class TestFreeSurferSubject(unittest.TestCase):
    """A FreeSurfer surf/ folder: binary surfaces and no central one."""

    def setUp(self):
        from nibabel.freesurfer.io import write_geometry, write_morph_data
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
                         dtype=np.int32)
        for hemi in ("lh", "rh"):
            for kind in ("pial", "inflated", "orig"):
                write_geometry(str(self.tmp / f"{hemi}.{kind}"), points, faces)
            write_morph_data(str(self.tmp / f"{hemi}.thickness"),
                             np.arange(4, dtype=np.float32))

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_binary_surface_is_read(self):
        left, right = read_mesh_pair(str(self.tmp / "lh.pial"))
        self.assertEqual(left.GetNumberOfPoints(), 4)
        self.assertEqual(left.GetNumberOfPolys(), 4)
        self.assertIsNotNone(right)

    def test_a_binary_surface_is_no_overlay(self):
        """lh.orig looks like lh.<kind> of an overlay; its magic says mesh."""
        self.assertFalse(is_overlay_file(str(self.tmp / "lh.orig")))
        self.assertTrue(is_overlay_file(str(self.tmp / "lh.thickness")))

    def test_thickness_without_central_is_shown_on_pial(self):
        self.assertEqual(
            Path(convert_filename_to_mesh(str(self.tmp / "rh.thickness"))),
            self.tmp / "rh.pial")

    def test_central_is_still_preferred(self):
        (self.tmp / "lh.central.gii").write_bytes(b"")
        self.assertEqual(
            Path(convert_filename_to_mesh(str(self.tmp / "lh.thickness"))),
            self.tmp / "lh.central.gii")

    def test_several_binary_surfaces_are_surfaces(self):
        """Without a .gii extension they used to become overlays."""
        opts = parse_args([str(self.tmp / "lh.pial"), str(self.tmp / "lh.inflated"),
                           str(self.tmp / "lh.thickness")])
        self.assertEqual([Path(m).name for m in opts.meshes],
                         ["lh.pial", "lh.inflated"])
        self.assertEqual([Path(o).name for o in opts.overlays], ["lh.thickness"])

    def test_each_subject_finds_its_own_surface_from_a_relative_path(self):
        """sub/surf/lh.thickness used to look for sub/surf/sub/surf/lh.pial."""
        from nibabel.freesurfer.io import write_geometry
        points = np.zeros((4, 3))
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        for sub in ("s1", "s2"):
            (self.tmp / sub / "surf").mkdir(parents=True)
            write_geometry(str(self.tmp / sub / "surf" / "lh.pial"), points, faces)
        cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            found = Viewer._find_mesh_for_overlay(None, "s2/surf/lh.thickness")
        finally:
            os.chdir(cwd)
        self.assertEqual(found, Path("s2/surf/lh.pial"))

    def test_pial_is_offered_in_place_of_central(self):
        stub = TestSurfaceTypes._Stub(str(self.tmp / "lh.inflated"))
        self.assertEqual(sorted(dict(stub.available_surface_types())),
                         ["inflated", "pial"])
        self.assertEqual(stub.current_surface_type(), "inflated")


class TestFlatSurfaces(unittest.TestCase):
    """A flat map is shown once per hemisphere, not rotated into six views."""

    def test_a_flat_patch_is_recognised(self):
        poly = _grid_mesh(rows=6, columns=6)      # lies in z = 0
        self.assertTrue(Viewer.is_flat_surface(poly))

    def test_a_folded_surface_is_not(self):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        source = vtkSphereSource()
        source.SetRadius(50.0)
        source.Update()
        self.assertFalse(Viewer.is_flat_surface(source.GetOutput()))

    def test_nothing_loaded(self):
        self.assertFalse(Viewer.is_flat_surface(None))

    def test_the_layout_has_one_view_per_hemisphere(self):
        stub = type("_Stub", (), {
            '_montage_layout': Viewer._montage_layout,
            'is_flat_surface': staticmethod(Viewer.is_flat_surface),
            '_MONTAGE_ORDER': Viewer._MONTAGE_ORDER,
            'poly_l': _grid_mesh(rows=6, columns=6),
        })()
        order, posx, posy, rotx, rotz = stub._montage_layout()
        self.assertEqual(order, (0, 1))
        self.assertEqual(len(posx), 2)
        # Both start at the origin; _separate_flat_views moves the right one
        # once its rotated bounds are known (see TestMontageHemispheres)
        self.assertEqual(posx, [0.0, 0.0])
        self.assertEqual(rotx, [270, 270])
        # turned opposite ways, so the second map mirrors the first
        self.assertEqual(rotz, [90, -90])

    def test_a_folded_surface_keeps_the_six_views(self):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        source = vtkSphereSource(); source.SetRadius(50.0); source.Update()
        stub = type("_Stub", (), {
            '_montage_layout': Viewer._montage_layout,
            'is_flat_surface': staticmethod(Viewer.is_flat_surface),
            '_MONTAGE_ORDER': Viewer._MONTAGE_ORDER,
            'poly_l': source.GetOutput(),
        })()
        order, posx, _posy, _rotx, _rotz = stub._montage_layout()
        self.assertEqual(order, Viewer._MONTAGE_ORDER)
        self.assertEqual(len(posx), 6)


class TestZoomLock(unittest.TestCase):
    """The mouse must not change the zoom: a right-click leaves the style
    zooming on every later mouse move, which makes clicking a vertex
    impossible."""

    def test_locked_unless_asked_otherwise(self):
        self.assertFalse(parse_args(["lh.central.gii"]).free_zoom)
        self.assertTrue(parse_args(["lh.central.gii", "-free-zoom"]).free_zoom)

    def test_the_zoom_keys_are_claimed_from_vtk(self):
        for key in ("plus", "equal", "minus"):
            self.assertIn(key, VIEWER_KEYS)

    def test_zooming_is_documented(self):
        self.assertTrue(any("zoom" in what.lower() for _keys, what in Viewer.SHORTCUTS))


class TestUnderlay(unittest.TestCase):
    """What the surface is shaded with, separate from which surface it is."""

    class _Stub:
        _underlay_file = Viewer._underlay_file
        available_underlays = Viewer.available_underlays
        UNDERLAYS = Viewer.UNDERLAYS

        class _Opts:
            mesh_left = None

        def __init__(self, path):
            self.opts = self._Opts()
            self.opts.mesh_left = path

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        for name in ("lh.central.sub-01.gii", "lh.mc.sub-01.gii",
                     "lh.sqrtsulc.sub-01.gii"):
            (self.tmp / name).write_text("")
        self.mesh = str(self.tmp / "lh.central.sub-01.gii")

    def tearDown(self):
        self._tmp.cleanup()

    def test_the_shading_files_are_found_next_to_the_surface(self):
        stub = self._Stub(self.mesh)
        self.assertTrue(str(stub._underlay_file("mc")).endswith("lh.mc.sub-01.gii"))
        self.assertTrue(
            str(stub._underlay_file("sqrtsulc")).endswith("lh.sqrtsulc.sub-01.gii"))

    def test_all_three_are_offered_when_the_files_are_there(self):
        offered = self._Stub(self.mesh).available_underlays()
        self.assertEqual(offered, [("Mean curvature", "mc"),
                                   ("Sulcal depth", "sqrtsulc"),
                                   ("None", None)])

    def test_sulcal_depth_needs_its_file(self):
        (self.tmp / "lh.sqrtsulc.sub-01.gii").unlink()
        offered = dict((label, token)
                       for label, token in self._Stub(self.mesh).available_underlays())
        self.assertNotIn("Sulcal depth", offered)
        # curvature can be computed from the mesh, so it is always offered
        self.assertIn("Mean curvature", offered)
        self.assertIn("None", offered)

    def test_a_surface_without_siblings(self):
        stub = self._Stub(str(self.tmp / "surface.gii"))
        self.assertIsNone(stub._underlay_file("mc"))
        self.assertEqual([token for _l, token in stub.available_underlays()],
                         ["mc", None])


class TestMontageHemispheres(unittest.TestCase):
    """Each view shows its own hemisphere, and flat maps are kept apart."""

    class _Stub:
        _separate_flat_views = Viewer._separate_flat_views

        def __init__(self, left, right):
            self._montage_bkg = [left, right]
            self._montage_ov = [None, None]

    @staticmethod
    def _actor(x_offset):
        from vtkmodules.vtkFiltersSources import vtkCubeSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        source = vtkCubeSource()
        source.SetXLength(100.0); source.SetYLength(60.0); source.SetZLength(1.0)
        source.Update()
        mapper = vtkPolyDataMapper(); mapper.SetInputData(source.GetOutput())
        actor = vtkActor(); actor.SetMapper(mapper)
        actor.AddPosition(x_offset, 0.0, 0.0)
        return actor

    def test_overlapping_maps_are_moved_apart(self):
        left, right = self._actor(0.0), self._actor(0.0)   # exactly on top
        stub = self._Stub(left, right)
        stub._separate_flat_views()
        self.assertGreaterEqual(right.GetBounds()[0], left.GetBounds()[1])

    def test_they_end_up_level_with_each_other(self):
        left, right = self._actor(0.0), self._actor(0.0)
        right.AddPosition(0.0, 40.0, 0.0)
        stub = self._Stub(left, right)
        stub._separate_flat_views()
        left_centre = 0.5 * (left.GetBounds()[2] + left.GetBounds()[3])
        right_centre = 0.5 * (right.GetBounds()[2] + right.GetBounds()[3])
        self.assertAlmostEqual(left_centre, right_centre, places=5)

    def test_the_overlay_clone_follows_its_surface(self):
        left, right = self._actor(0.0), self._actor(0.0)
        overlay = self._actor(0.0)
        stub = self._Stub(left, right)
        stub._montage_ov = [None, overlay]
        stub._separate_flat_views()
        self.assertAlmostEqual(overlay.GetBounds()[0], right.GetBounds()[0], places=5)

    def test_a_missing_hemisphere_is_survived(self):
        stub = self._Stub(self._actor(0.0), None)
        stub._separate_flat_views()      # must not raise


class TestOverlayRange(unittest.TestCase):
    """The default colour range, as cat_surf_results.m picks it.

    Its three rules: symmetric scaling for two-sided data, whole numbers for
    -log10(p) maps, and a range that starts at the threshold when nothing
    lies below the negative one — otherwise part of the colormap is spent on
    values that are hidden anyway.
    """

    def test_a_thresholded_one_sided_map_starts_at_the_threshold(self):
        values = np.array([0.0, 2.0, 5.7])
        self.assertEqual(default_overlay_range(values, threshold=1.3, logp=True),
                         (1.3, 6.0))

    def test_without_a_threshold_it_starts_at_the_data(self):
        values = np.array([0.0, 2.0, 5.7])
        self.assertEqual(default_overlay_range(values, threshold=0.0, logp=True),
                         (0.0, 6.0))

    def test_two_sided_data_is_scaled_symmetrically(self):
        values = np.array([-4.2, 0.0, 5.7])
        self.assertEqual(default_overlay_range(values, threshold=1.3, logp=True),
                         (-6.0, 6.0))
        # the same without the rounding of a p-map
        low, high = default_overlay_range(values, threshold=0.0, logp=False)
        self.assertAlmostEqual(low, -5.7)
        self.assertAlmostEqual(high, 5.7)

    def test_a_p_map_gets_whole_numbers(self):
        low, high = default_overlay_range(np.array([0.3, 4.2]), 0.0, logp=True)
        self.assertEqual((low, high), (0.0, 5.0))

    def test_ordinary_data_is_left_as_it_is(self):
        low, high = default_overlay_range(np.array([0.6, 2.5, 4.1]), 0.0, False)
        self.assertAlmostEqual(low, 0.6)
        self.assertAlmostEqual(high, 4.1)

    def test_nothing_to_scale(self):
        self.assertIsNone(default_overlay_range(np.array([])))
        self.assertIsNone(default_overlay_range(np.array([2.0, 2.0])))
        self.assertIsNone(default_overlay_range(np.array([np.nan, np.inf])))


class TestCurvatureShading(unittest.TestCase):
    """The underlay greys, following cat_surf_results.m."""

    def test_the_relief_keeps_its_order(self):
        values = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
        shaded = Viewer.shade_from_curvature(values)
        self.assertTrue(np.all(np.diff(shaded) > 0))

    def test_the_greys_stay_inside_the_band(self):
        rng = np.random.default_rng(0)
        shaded = Viewer.shade_from_curvature(rng.normal(0, 20, 5000))
        self.assertGreaterEqual(shaded.min(), UNDERLAY_GREYS[0] - 1e-9)
        self.assertLessEqual(shaded.max(), UNDERLAY_GREYS[1] + 1e-9)

    def test_the_square_root_pulls_in_the_tails(self):
        """A few extreme vertices must not flatten everything else."""
        values = np.concatenate([np.linspace(-1, 1, 99), [500.0]])
        shaded = Viewer.shade_from_curvature(values)
        with_root = float(shaded[:99].max() - shaded[:99].min())
        # what a plain linear mapping of the same data would leave for the bulk
        band = UNDERLAY_GREYS[1] - UNDERLAY_GREYS[0]
        linear = band * (values[:99].max() - values[:99].min()) / (500.0 + 1.0)
        self.assertGreater(with_root, 5 * linear)

    def test_sulcal_depth_is_inverted(self):
        values = np.array([0.0, 1.0, 4.0, 9.0])
        plain = Viewer.shade_from_curvature(values)
        inverted = Viewer.shade_from_curvature(values, invert=True)
        self.assertTrue(np.all(np.diff(inverted) < 0))     # deep = dark
        self.assertAlmostEqual(float(plain[0] + inverted[0]),
                               float(UNDERLAY_GREYS[0] + UNDERLAY_GREYS[1]), places=6)

    def test_a_flat_surface_does_not_divide_by_zero(self):
        shaded = Viewer.shade_from_curvature(np.zeros(10))
        self.assertTrue(np.all(np.isfinite(shaded)))

    def test_a_few_spikes_do_not_flatten_the_relief(self):
        """Curvature computed on a mesh peaks a thousandfold at bad triangles.

        Scaled to those peaks, every fold fell inside a hundredth of a grey
        level: surfaces came out an even, bright grey with no sulci in them.
        """
        rng = np.random.default_rng(3)
        folds = rng.normal(0.0, 0.4, 20000)
        shaded = Viewer.shade_from_curvature(
            np.concatenate([folds, rng.normal(0.0, 1e5, 100)]))[:folds.size]
        band = UNDERLAY_GREYS[1] - UNDERLAY_GREYS[0]
        self.assertGreater(float(shaded.max() - shaded.min()), 0.8 * band)

    def test_the_same_folds_are_shaded_the_same(self):
        """The spikes differ from subject to subject; the brightness must not."""
        rng = np.random.default_rng(4)
        folds = rng.normal(0.0, 0.4, 20000)
        mild = Viewer.shade_from_curvature(np.concatenate([folds, [6.0, -6.0]]))
        wild = Viewer.shade_from_curvature(np.concatenate([folds, [7e5, -3e5]]))
        self.assertAlmostEqual(float(np.median(mild)), float(np.median(wild)),
                               places=2)
        self.assertAlmostEqual(float(mild[:folds.size].std()),
                               float(wild[:folds.size].std()), places=2)

    def test_what_lies_outside_the_scale_saturates(self):
        values = np.linspace(-1.0, 1.0, 1001)
        shaded = Viewer.shade_from_curvature(values)
        low, high = UNDERLAY_GREYS
        self.assertAlmostEqual(float(shaded.min()), low, places=6)
        self.assertAlmostEqual(float(shaded.max()), high, places=6)
        # the ends saturate, not the folds in between
        self.assertLess(float(np.mean(shaded == low)), 0.05)
        self.assertGreater(float(np.mean(shaded == low)), 0.0)

    def test_values_that_are_not_numbers_are_kept_out_of_the_scale(self):
        shaded = Viewer.shade_from_curvature(
            np.array([np.nan, -1.0, -0.5, 0.0, 0.5, 1.0, np.inf]))
        self.assertTrue(np.all(np.isfinite(shaded)))
        self.assertGreaterEqual(shaded.min(), UNDERLAY_GREYS[0] - 1e-9)
        self.assertLessEqual(shaded.max(), UNDERLAY_GREYS[1] + 1e-9)


class TestRangeFollowsThreshold(unittest.TestCase):
    """Changing the threshold moves the lower end of the range with it.

    cat_surf_results sets clim right after clip, so the colours always span
    the values that are actually shown — unless the range was given by hand.
    """

    class _Stub:
        _rescale_overlay_to_clip = Viewer._rescale_overlay_to_clip

        class _Opts:
            fix_scaling = False

        def __init__(self, auto, user_set=False, fix_scaling=False):
            self.opts = self._Opts()
            self.opts.fix_scaling = fix_scaling
            self._user_set_range = user_set
            self._auto = auto
            self.overlay_range = [0.0, 6.0]

        def _auto_overlay_range(self):
            return self._auto

    def test_the_range_follows(self):
        stub = self._Stub((3.0, 6.0))
        stub._rescale_overlay_to_clip()
        self.assertEqual(stub.overlay_range, [3.0, 6.0])

    def test_a_range_given_by_hand_is_kept(self):
        stub = self._Stub((3.0, 6.0), user_set=True)
        stub._rescale_overlay_to_clip()
        self.assertEqual(stub.overlay_range, [0.0, 6.0])

    def test_a_range_fixed_across_overlays_is_kept(self):
        stub = self._Stub((3.0, 6.0), fix_scaling=True)
        stub._rescale_overlay_to_clip()
        self.assertEqual(stub.overlay_range, [0.0, 6.0])

    def test_nothing_to_scale_changes_nothing(self):
        for auto in (None, (5.0, 5.0), (6.0, 3.0)):
            stub = self._Stub(auto)
            stub._rescale_overlay_to_clip()
            self.assertEqual(stub.overlay_range, [0.0, 6.0])


class TestFoldedCurvature(unittest.TestCase):
    """Shading comes from the folded surface, whatever surface is shown.

    An inflated or flattened surface is smooth by construction, so its own
    curvature carries no relief — cat_surf_results shades every surface with
    the curvature of the folded one.
    """

    TEMPLATES = folder("templates_surfaces_32k")

    class _Stub:
        _folded_curvature = Viewer._folded_curvature
        available_surface_types = Viewer.available_surface_types
        current_surface_type = Viewer.current_surface_type

        class _Opts:
            mesh_left = None

        def __init__(self, path, poly_l, poly_r=None):
            self.opts = self._Opts()
            self.opts.mesh_left = path
            self.poly_l, self.poly_r = poly_l, poly_r

    def setUp(self):
        if not (self.TEMPLATES / "lh.inflated.freesurfer.gii").exists():
            self.skipTest("surface templates not installed")

    @staticmethod
    def _own_curvature(poly):
        from vtkmodules.vtkFiltersGeneral import vtkCurvatures
        from vtkmodules.util.numpy_support import vtk_to_numpy
        curvature = vtkCurvatures()
        curvature.SetInputData(poly)
        curvature.SetCurvatureTypeToMean()
        curvature.Update()
        return vtk_to_numpy(curvature.GetOutput().GetPointData().GetScalars())

    def test_an_inflated_surface_is_shaded_with_the_folded_one(self):
        path = str(self.TEMPLATES / "lh.inflated.freesurfer.gii")
        inflated = read_mesh_pair(path)[0]
        stub = self._Stub(path, inflated)
        shading = stub._folded_curvature()[0]
        own = self._own_curvature(inflated)
        self.assertEqual(len(shading), inflated.GetNumberOfPoints())
        # the inflated surface has almost no relief of its own
        self.assertGreater(shading.std(), 3 * own.std())

    def test_the_folded_surface_uses_its_own(self):
        path = str(self.TEMPLATES / "lh.central.freesurfer.gii")
        central = read_mesh_pair(path)[0]
        stub = self._Stub(path, central)
        shading = stub._folded_curvature()[0]
        np.testing.assert_allclose(shading, self._own_curvature(central), atol=1e-9)

    def test_a_surface_without_a_central_sibling(self):
        """Nothing to borrow from: the displayed surface has to do."""
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            path = str(Path(tmp) / "lh.inflated.sub-01.gii")
            shutil.copy(self.TEMPLATES / "lh.inflated.freesurfer.gii", path)
            poly = read_mesh_pair(path)[0]
            stub = self._Stub(path, poly)
            shading = stub._folded_curvature()[0]
            np.testing.assert_allclose(shading, self._own_curvature(poly), atol=1e-9)


class TestRenderingHelpers(unittest.TestCase):
    """Vertex normals, curvature smoothing and the ambient-occlusion bias."""

    @staticmethod
    def _sphere(radius=50.0):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        source = vtkSphereSource()
        source.SetRadius(radius)
        source.SetThetaResolution(40)
        source.SetPhiResolution(40)
        source.Update()
        poly = vtkPolyData()
        poly.DeepCopy(source.GetOutput())
        poly.GetPointData().SetNormals(None)
        return poly

    def test_normals_are_added_in_place_and_face_outwards(self):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        poly = self._sphere()
        self.assertIs(add_point_normals(poly), poly)
        normals = vtk_to_numpy(poly.GetPointData().GetNormals())
        points = vtk_to_numpy(poly.GetPoints().GetData())
        self.assertEqual(len(normals), poly.GetNumberOfPoints())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
        self.assertTrue((np.einsum('ij,ij->i', normals, points) > 0).all())

    def test_no_mesh_is_left_alone(self):
        self.assertIsNone(add_point_normals(None))

    def test_smoothing_calms_noise_and_keeps_the_mean(self):
        poly = self._sphere()
        rng = np.random.default_rng(0)
        values = 1.0 + rng.normal(0, 0.2, poly.GetNumberOfPoints())
        smoothed = smooth_on_mesh(values, poly, 6)
        self.assertEqual(smoothed.shape, values.shape)
        self.assertLess(smoothed.std(), 0.5 * values.std())
        self.assertAlmostEqual(smoothed.mean(), values.mean(), delta=0.02)
        np.testing.assert_array_equal(smooth_on_mesh(values, poly, 0), values)

    def test_a_spike_does_not_spread(self):
        poly = self._sphere()
        values = np.zeros(poly.GetNumberOfPoints())
        values[0] = 1e6                     # a degenerate triangle's curvature
        smoothed = smooth_on_mesh(values, poly, 6)
        self.assertLessEqual(smoothed.max(), np.percentile(values, 99) + 1e-12)

    def test_ssao_bias_follows_the_camera_distance(self):
        from vtkmodules.vtkRenderingCore import vtkRenderer
        renderer = vtkRenderer()
        camera = renderer.GetActiveCamera()
        for distance in (100.0, 1000.0, 3000.0):
            camera.SetFocalPoint(0, 0, 0)
            camera.SetPosition(0, 0, distance)
            Viewer._adapt_ssao_bias(renderer, None)
            self.assertAlmostEqual(renderer.GetSSAOBias(),
                                   max(SSAO_BIAS_MIN, SSAO_BIAS_PER_MM * distance))


class TestAtlasBorders(unittest.TestCase):
    """The boundaries between atlas regions, drawn on the surface.

    cat_surf_results draws the 0.5-isocontour of each region; the same lines
    come out of one pass over the triangles.
    """

    def setUp(self):
        # a 10 x 10 sheet of unit squares, split into a left and a right region
        self.poly = _grid_mesh(rows=10, columns=10, spacing=1.0)
        self.labels = np.zeros(100, dtype=int)
        for vertex in range(100):
            if vertex % 10 >= 5:            # x >= 5 is the second region
                self.labels[vertex] = 1

    @staticmethod
    def _points(border):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        return vtk_to_numpy(border.GetPoints().GetData())

    def test_a_boundary_becomes_line_segments(self):
        border = atlas_border_lines(self.poly, self.labels)
        self.assertGreater(border.GetNumberOfLines(), 0)
        self.assertEqual(border.GetNumberOfPoints(), 2 * border.GetNumberOfLines())

    def test_the_lines_lie_on_the_boundary(self):
        border = atlas_border_lines(self.poly, self.labels)
        x = self._points(border)[:, 0]
        # the two regions meet between x = 4 and x = 5
        self.assertGreaterEqual(x.min(), 4.0 - 1e-9)
        self.assertLessEqual(x.max(), 5.0 + 1e-9)

    def test_one_region_has_no_boundary(self):
        border = atlas_border_lines(self.poly, np.zeros(100, dtype=int))
        self.assertEqual(border.GetNumberOfLines(), 0)

    def test_three_regions_meeting_are_closed_through_the_centre(self):
        labels = self.labels.copy()
        labels[55] = 2                      # a third region inside the second
        border = atlas_border_lines(self.poly, labels)
        self.assertGreater(border.GetNumberOfLines(),
                           atlas_border_lines(self.poly, self.labels).GetNumberOfLines())

    def test_labels_that_do_not_fit_the_surface(self):
        self.assertEqual(
            atlas_border_lines(self.poly, np.zeros(7, dtype=int)).GetNumberOfLines(), 0)
        self.assertEqual(atlas_border_lines(self.poly, None).GetNumberOfLines(), 0)
        self.assertEqual(atlas_border_lines(None, self.labels).GetNumberOfLines(), 0)

    def test_a_real_atlas_gives_borders_for_every_region(self):
        atlases = dict(available_surface_atlases())
        path = next((p for n, p in atlases.items() if "aparc_DK40" in n), None)
        if path is None:
            self.skipTest("DK40 atlas not installed")
        templates = (folder("templates_surfaces_32k") / "lh.central.freesurfer.gii")
        if not templates.exists():
            self.skipTest("surface templates not installed")
        poly = read_mesh_pair(str(templates))[0]
        labels, _names = read_annotation(path)
        border = atlas_border_lines(poly, labels)
        self.assertGreater(border.GetNumberOfLines(), 1000)


class TestAtlasHemisphereOrder(unittest.TestCase):
    """An rh.* annotation names the right hemisphere, whichever was chosen.

    Picking the rh file (through "Other…" or by dropping it on the window)
    used to put its labels on the left surface, which draws every region — and
    every border — in the wrong place.
    """

    ATLASES = folder("atlases_surfaces_32k")

    class _Stub:
        set_atlas = Viewer.set_atlas
        _update_pick_label = lambda self: None
        _build_border_actors = lambda self: None
        _build_montage = lambda self: None
        _apply_atlas_colours = lambda self: None
        _render = lambda self: None
        show_borders = False
        poly_l = poly_r = None

        def __init__(self):
            self._atlas = None
            self.atlas_path = None

    def setUp(self):
        self.left = self.ATLASES / "lh.aparc_DK40.freesurfer.annot"
        self.right = self.ATLASES / "rh.aparc_DK40.freesurfer.annot"
        if not (self.left.exists() and self.right.exists()):
            self.skipTest("surface atlases not installed")

    def _labels(self, chosen):
        stub = self._Stub()
        stub.set_atlas(str(chosen))
        return stub._atlas['labels']

    def test_choosing_either_file_fills_the_slots_the_same_way(self):
        from_left = self._labels(self.left)
        from_right = self._labels(self.right)
        np.testing.assert_array_equal(from_left[0], from_right[0])
        np.testing.assert_array_equal(from_left[1], from_right[1])

    def test_the_left_slot_holds_the_left_hemisphere(self):
        expected, _names = read_annotation(str(self.left))
        for chosen in (self.left, self.right):
            np.testing.assert_array_equal(self._labels(chosen)[0], expected)


class TestPlainUnderlay(unittest.TestCase):
    """With no shading the surface is an even grey, not almost white."""

    def test_it_is_a_mid_grey(self):
        for channel in UNDERLAY_PLAIN_GREY:
            self.assertGreater(channel, 0.2)
            self.assertLess(channel, 0.45)     # 0.5 comes out nearly white

    def test_it_is_neutral(self):
        self.assertEqual(len(set(UNDERLAY_PLAIN_GREY)), 1)

    def test_it_is_darker_than_the_shading_band(self):
        """Otherwise 'nothing' would look brighter than the shaded surfaces."""
        self.assertLess(UNDERLAY_PLAIN_GREY[0], UNDERLAY_GREYS[1])


def _ramp_volume(axis=0, spacing=2.0, size=101):
    """A volume whose value is the mm coordinate along *axis*, centred on 0.

    Linear interpolation reproduces such a ramp exactly, so a surface read
    from it has to give back its own coordinates.
    """
    origin = -0.5 * spacing * (size - 1)
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = origin
    ramp = (origin + spacing * np.arange(size)).astype(np.float32)
    shape = [1, 1, 1]
    shape[axis] = size
    data = np.broadcast_to(ramp.reshape(shape), (size, size, size)).copy()
    return data, affine


class TestVolumeToSurface(unittest.TestCase):
    """Intensities of a volume where a surface passes through it."""

    def setUp(self):
        try:
            import cat_surf  # noqa: F401
        except ImportError:
            self.skipTest("cat_surf not installed")
        from t1prep.gui.surf_data import map_volume_to_surface
        self.map = map_volume_to_surface
        self.sheet = _grid_mesh(rows=6, columns=6, spacing=3.0)
        # lift the sheet off the origin, so a value of 0 means something
        points = self.sheet.GetPoints()
        for index in range(points.GetNumberOfPoints()):
            x, y, _z = points.GetPoint(index)
            points.SetPoint(index, x - 7.0, y + 4.0, 12.0)

    def coordinates(self, axis):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        return vtk_to_numpy(self.sheet.GetPoints().GetData())[:, axis]

    def test_the_crossing_gives_the_value_at_each_vertex(self):
        for axis in range(3):
            values = self.map(_ramp_volume(axis), self.sheet)
            np.testing.assert_allclose(values, self.coordinates(axis), atol=1e-4)

    def test_the_band_takes_the_largest_value_along_the_normal(self):
        """±0.5 mm across the sheet: the ramp along z peaks 0.5 mm off it."""
        values = self.map(_ramp_volume(2), self.sheet, sampling="band")
        np.testing.assert_allclose(values, 12.5, atol=1e-4)
        # along the sheet nothing changes with the normal
        values = self.map(_ramp_volume(0), self.sheet, sampling="band")
        np.testing.assert_allclose(values, self.coordinates(0), atol=1e-4)

    def test_a_path_gives_the_same_as_the_loaded_volume(self):
        import nibabel as nib
        from t1prep.gui.surf_data import load_volume_for_mapping
        data, affine = _ramp_volume(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ramp.nii.gz")
            nib.save(nib.Nifti1Image(data, affine), path)
            loaded = load_volume_for_mapping(path)
            np.testing.assert_allclose(self.map(loaded, self.sheet),
                                       self.map(path, self.sheet), atol=1e-6)

    def test_nan_in_the_volume_reads_zero(self):
        """As in an overlay file: NaN would otherwise colour nothing sensible."""
        data, affine = _ramp_volume(0)
        data[:] = np.nan
        values = self.map((data, affine), self.sheet)
        np.testing.assert_array_equal(values, 0.0)

    def test_only_triangles_are_accepted(self):
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from t1prep.gui.surf_data import surface_arrays
        quad = vtkPolyData()
        quad.SetPoints(self.sheet.GetPoints())
        cells = vtkCellArray()
        cells.InsertNextCell(4)
        for vertex in (0, 1, 7, 6):
            cells.InsertCellPoint(vertex)
        quad.SetPolys(cells)
        with self.assertRaises(ValueError):
            surface_arrays(quad)


class TestVolumeOnUnfoldedSurfaces(unittest.TestCase):
    """An inflated surface is read where its folded sibling lies."""

    def setUp(self):
        try:
            import cat_surf  # noqa: F401
        except ImportError:
            self.skipTest("cat_surf not installed")
        import nibabel as nib
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        points = np.array([[1., 2, 3], [9, 2, 3], [1, 9, 3], [9, 9, 5]],
                          dtype=np.float32)
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        for name, shift in (("lh.central.sub-01.gii", 0.0),
                            ("lh.inflated.sub-01.gii", 20.0)):
            nib.save(nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray(points + shift,
                                         intent="NIFTI_INTENT_POINTSET"),
                nib.gifti.GiftiDataArray(faces, intent="NIFTI_INTENT_TRIANGLE"),
            ]), str(self.tmp / name))
        self.x = points[:, 0]

    def tearDown(self):
        self._tmp.cleanup()

    def test_the_central_positions_are_used(self):
        from t1prep.gui.surf_files import map_volume_to_mesh
        left, right = map_volume_to_mesh(
            _ramp_volume(0), str(self.tmp / "lh.inflated.sub-01.gii"))
        self.assertIsNone(right)
        np.testing.assert_allclose(left, self.x, atol=1e-4)

    def test_without_the_central_one_the_surface_itself_is_read(self):
        from t1prep.gui.surf_files import map_volume_to_mesh
        (self.tmp / "lh.central.sub-01.gii").unlink()
        left, _right = map_volume_to_mesh(
            _ramp_volume(0), str(self.tmp / "lh.inflated.sub-01.gii"))
        np.testing.assert_allclose(left, self.x + 20.0, atol=1e-4)


class TestWhatAVolumeIsMappedOnto(unittest.TestCase):
    """Only a bare surface gets intensities, and each given surface once."""

    class _Stub:
        _meshes_to_map = Viewer._meshes_to_map
        can_map_volume = Viewer.can_map_volume
        is_mapped = Viewer.is_mapped

        def __init__(self, current, meshes=(), overlays=(), overlay=None, mapped=()):
            self.opts = SimpleNamespace(mesh_left=current, overlay=overlay)
            self.mesh_list = list(meshes)
            self.overlay_list = list(overlays)
            self._mapped = {name: (None, None) for name in mapped}
            self.poly_l = object()

    def test_every_given_surface_once_per_hemisphere_pair(self):
        meshes = ["/s/lh.central.x.gii", "/s/rh.central.x.gii",
                  "/s/lh.pial.x.gii", "/s/rh.pial.x.gii", "/s/lh.pial.x.gii"]
        stub = self._Stub(meshes[0], meshes)
        self.assertEqual(stub._meshes_to_map(),
                         ["/s/lh.central.x.gii", "/s/lh.pial.x.gii"])

    def test_a_surface_opened_later_is_mapped_on_its_own(self):
        stub = self._Stub("/s/lh.inflated.x.gii",
                          ["/s/lh.central.x.gii", "/s/lh.pial.x.gii"])
        self.assertEqual(stub._meshes_to_map(), ["/s/lh.inflated.x.gii"])
        # unless it replaced mapped ones: they are mapped again
        stub._mapped = {"v.nii on lh.central.x.gii": (None, None)}
        self.assertEqual(len(stub._meshes_to_map()), 2)

    def test_only_a_surface_without_values(self):
        self.assertTrue(self._Stub("/s/lh.central.x.gii").can_map_volume())
        self.assertFalse(self._Stub("/s/lh.central.x.gii",
                                    overlay="/s/lh.thickness.x").can_map_volume())
        # a file overlay that failed to load is still in the list
        self.assertFalse(self._Stub("/s/lh.central.x.gii",
                                    overlays=["/s/lh.thickness.x"]).can_map_volume())
        stub = self._Stub("/s/lh.central.x.gii", overlay="old", overlays=["old"])
        stub.poly_l = None
        self.assertFalse(stub.can_map_volume())

    def test_intensities_of_an_earlier_volume_are_replaced(self):
        stub = self._Stub("/s/lh.central.x.gii", overlays=["a", "b"],
                          overlay="a", mapped=["a", "b"])
        self.assertTrue(stub.can_map_volume())

    def test_the_sampling_option(self):
        self.assertEqual(parse_args(["/s/lh.central.x.gii"]).sampling, "crossing")
        self.assertEqual(parse_args(["/s/lh.central.x.gii", "--sampling", "band"]
                                    ).sampling, "band")
        with self.assertRaises(SystemExit):
            parse_args(["/s/lh.central.x.gii", "--sampling", "median"])


class TestFinderOpenEventsSurface(unittest.TestCase):
    """The surface viewer gets the same re-sent files and must ignore them."""

    class _Stub:
        _already_shown = Viewer._already_shown

        class _Opts:
            mesh_left = None
            overlay = None

        def __init__(self, mesh=None, overlay=None, atlas=None, overlays=(),
                     meshes=()):
            self.opts = self._Opts()
            self.opts.mesh_left = mesh
            self.opts.overlay = overlay
            self.atlas_path = atlas
            self.overlay_list = list(overlays)
            self.mesh_list = list(meshes)

    def test_the_displayed_surface_is_recognised(self):
        stub = self._Stub(mesh="/data/lh.central.gii")
        self.assertTrue(stub._already_shown("/data/lh.central.gii"))
        self.assertTrue(stub._already_shown("/data/./lh.central.gii"))
        self.assertFalse(stub._already_shown("/data/lh.inflated.gii"))

    def test_the_atlas_and_the_overlays_too(self):
        stub = self._Stub(mesh="/data/lh.central.gii", atlas="/data/lh.aparc.annot",
                          overlays=["/data/lh.thickness"])
        self.assertTrue(stub._already_shown("/data/lh.aparc.annot"))
        self.assertTrue(stub._already_shown("/data/lh.thickness"))
        self.assertFalse(stub._already_shown("/data/lh.other"))

    def test_every_surface_given_counts_not_only_the_one_on_screen(self):
        stub = self._Stub(mesh="/a/lh.pial.gii",
                          meshes=["/a/lh.pial.gii", "/b/lh.pial.gii"])
        self.assertTrue(stub._already_shown("/b/lh.pial.gii"))
        self.assertFalse(stub._already_shown("/c/lh.pial.gii"))

    def test_nothing_displayed_yet(self):
        self.assertFalse(self._Stub()._already_shown("/data/lh.central.gii"))
        self.assertFalse(self._Stub(mesh="/data/lh.central.gii")._already_shown(""))
