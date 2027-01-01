"""Integration tests for CAT_SurfView, driving a real viewer window.

The unit tests in test_surf_view.py cover the pure functions; these cover the
wiring that broke in practice — the shading following a surface switch, the
overlay surviving it, the range following the threshold, the montage layout
and the interaction guards.

A viewer needs a window system: QVTKRenderWindowInteractor uses a
QOpenGLWidget, which the "offscreen" Qt platform cannot host (it aborts rather
than raising).  The module therefore skips itself unless a real platform is
available, which is also what keeps it out of the way on a headless CI box.
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep.templates import folder  # noqa: E402

_SURFACES = folder("templates_surfaces_32k")
_ATLASES = folder("atlases_surfaces_32k")

if os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal"):
    raise unittest.SkipTest("no window system for an OpenGL viewer")
if not (_SURFACES / "lh.central.freesurfer.gii").exists():
    raise unittest.SkipTest("surface templates not installed")

try:
    from PySide6 import QtWidgets
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from t1prep.gui import cat_surf_view as sv
    from t1prep.gui.surf_data import (
        default_overlay_range, read_annotation, read_annotation_colours,
    )
    from t1prep.gui.viewer_common import same_file
except Exception as exc:  # pragma: no cover - depends on optional GUI deps
    raise unittest.SkipTest(f"cat_surf_view unavailable: {exc}")


def _application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])


def _blob_overlay(path: Path, vertices, centres_and_peaks):
    """Write a -log10(p)-like overlay with Gaussian blobs at given vertices."""
    import nibabel as nib
    values = np.zeros(len(vertices), dtype=np.float32)
    for centre, peak in centres_and_peaks:
        distance = ((vertices - vertices[centre]) ** 2).sum(axis=1)
        values += (peak * np.exp(-distance / 120.0)).astype(np.float32)
    nib.save(nib.gifti.GiftiImage(
        darrays=[nib.gifti.GiftiDataArray(values)]), str(path))
    return path


class _ViewerTest(unittest.TestCase):
    """Shared setup: one temporary directory and overlays for the whole class."""

    MESH = str(_SURFACES / "lh.central.freesurfer.gii")
    ATLAS = str(_ATLASES / "lh.aparc_DK40.freesurfer.annot")

    @classmethod
    def setUpClass(cls):
        import tempfile
        import nibabel as nib
        cls.app = _application()
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        vertices = nib.load(cls.MESH).darrays[0].data
        # one-sided (positive only) and two-sided maps, both named as -log10(p)
        cls.one_sided = str(_blob_overlay(tmp / "lh.logP_one.gii", vertices,
                                          [(1000, 6.0), (9000, 2.4)]))
        cls.two_sided = str(_blob_overlay(tmp / "lh.logP_two.gii", vertices,
                                          [(1000, 6.0), (20000, -4.0)]))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def viewer(self, *argv):
        """A shown, rendered viewer; closed again when the test ends."""
        view = sv.Viewer(sv.parse_args(list(argv)))
        view.show()
        self.app.processEvents()
        view._post_init_render()
        for _ in range(2):
            self.app.processEvents()
        self.addCleanup(view.close)
        return view

    def settle(self):
        for _ in range(2):
            self.app.processEvents()

    @staticmethod
    def shading(view):
        scalars = view.curv_l_out.GetPointData().GetScalars()
        return vtk_to_numpy(scalars) if scalars is not None else None


class TestUnderlayFollowsTheSurface(_ViewerTest):
    """The shading is applied from the start and survives a surface switch."""

    def test_the_surface_is_shaded_at_startup(self):
        view = self.viewer(self.MESH)
        greys = self.shading(view)
        low, high = sv.UNDERLAY_GREYS
        self.assertGreaterEqual(greys.min(), low - 1e-6)
        self.assertLessEqual(greys.max(), high + 1e-6)

    def test_switching_the_surface_keeps_the_shading(self):
        view = self.viewer(self.MESH)
        before = self.shading(view).copy()
        surfaces = dict(view.available_surface_types())
        if "inflated" not in surfaces:
            self.skipTest("no inflated template")
        view.switch_surface_type(surfaces["inflated"])
        self.settle()
        np.testing.assert_allclose(self.shading(view), before, atol=1e-6)

    def test_an_inflated_surface_keeps_the_relief_of_the_folded_one(self):
        view = self.viewer(self.MESH)
        surfaces = dict(view.available_surface_types())
        if "inflated" not in surfaces:
            self.skipTest("no inflated template")
        view.switch_surface_type(surfaces["inflated"])
        self.settle()
        # its own curvature would be nearly flat; the folded one is not
        self.assertGreater(self.shading(view).std(), 0.02)

    def test_the_light_shows_the_whole_band(self):
        """Ambient and diffuse above one together clip the shading to white.

        The shading actor sat at 1.5, which drove two thirds of a surface to
        pure white and took the sulci with it.
        """
        view = self.viewer(self.MESH)
        for actor in (view.actor_bkg_l, view.actor_bkg_r,
                      view.actor_ov_l, view.actor_ov_r):
            if actor is None:
                continue
            light = actor.GetProperty()
            self.assertLessEqual(light.GetAmbient() + light.GetDiffuse(),
                                 1.0 + 1e-6)

    def test_the_underlays_can_be_switched(self):
        view = self.viewer(self.MESH)
        for _label, token in view.available_underlays():
            view.set_underlay(token)
            self.settle()
            self.assertEqual(view.underlay, token)
            if token is None:
                self.assertFalse(view.actor_bkg_l.GetMapper().GetScalarVisibility())
                for channel, expected in zip(view.actor_bkg_l.GetProperty().GetColor(),
                                             sv.UNDERLAY_PLAIN_GREY):
                    self.assertAlmostEqual(channel, expected, places=5)
            else:
                self.assertTrue(view.actor_bkg_l.GetMapper().GetScalarVisibility())


class TestOverlaySurvivesSurfaceSwitch(_ViewerTest):
    """Switching the surface used to leave the overlay behind."""

    def test_the_values_stay_on_the_new_surface(self):
        view = self.viewer(self.MESH, "-overlay", self.one_sided)
        surfaces = dict(view.available_surface_types())
        for kind in ("inflated", "central"):
            if kind not in surfaces:
                continue
            view.switch_surface_type(surfaces[kind])
            self.settle()
            attached = view.poly_l.GetPointData().GetScalars()
            self.assertIsNotNone(attached, f"overlay lost on {kind}")
            self.assertEqual(attached.GetNumberOfTuples(),
                             view.poly_l.GetNumberOfPoints())
            self.assertAlmostEqual(float(np.abs(vtk_to_numpy(attached)).max()),
                                   6.0, places=3)


class TestRangeFollowsTheThreshold(_ViewerTest):
    """cat_surf_results sets the colour limits right after the clip window."""

    def test_a_one_sided_map_starts_at_the_threshold(self):
        view = self.viewer(self.MESH, "-overlay", self.one_sided,
                           "-clip", "-1.3", "1.3")
        self.assertAlmostEqual(view.overlay_range[0], 1.3, places=3)
        for index, expected in ((2, 2.0), (3, 3.0), (0, 0.0)):
            view.ctrl.threshold.setCurrentIndex(index)
            self.settle()
            self.assertAlmostEqual(view.overlay_range[0], expected, places=3)
            self.assertAlmostEqual(view.ctrl.range_min.value(), expected, places=3)

    def test_a_two_sided_map_stays_symmetric(self):
        view = self.viewer(self.MESH, "-overlay", self.two_sided,
                           "-clip", "-1.3", "1.3")
        for index in (0, 1, 2, 3):
            view.ctrl.threshold.setCurrentIndex(index)
            self.settle()
            low, high = view.overlay_range
            self.assertAlmostEqual(low, -high, places=6)

    def test_a_range_given_on_the_command_line_is_kept(self):
        view = self.viewer(self.MESH, "-overlay", self.one_sided,
                           "-range", "0", "8")
        view.ctrl.threshold.setCurrentIndex(3)
        self.settle()
        self.assertEqual([round(v, 3) for v in view.overlay_range], [0.0, 8.0])


class TestRangeSetInThePanel(_ViewerTest):
    """The hidden values and the colour bar follow a range typed in the panel."""

    def hidden(self, view):
        """How many of the 256 colours on the surface are transparent."""
        table = view.actor_ov_l.GetMapper().GetLookupTable()
        return sum(table.GetTableValue(i)[3] == 0.0 for i in range(table.GetNumberOfTableValues()))

    def test_the_hidden_values_stay_the_same(self):
        """The clip window used to stay where it was in the old range, so the
        colours hid other values than those asked for."""
        view = self.viewer(self.MESH, "-overlay", self.one_sided, "-colorbar",
                           "-range", "0", "8", "-clip", "-2", "2")
        self.assertAlmostEqual(self.hidden(view), 64, delta=1)       # 2 of 8
        view.ctrl.range_max.setValue(4.0)
        self.settle()
        self.assertEqual(list(view.overlay_range), [0.0, 4.0])
        self.assertAlmostEqual(self.hidden(view), 128, delta=1)      # 2 of 4
        self.assertEqual(view.scalar_bar.GetLookupTable().GetTableRange(), (0.0, 4.0))

    def test_releasing_the_range_scales_to_the_values(self):
        """The maximum held until then used to be kept."""
        view = self.viewer(self.MESH, "-overlay", self.one_sided)
        highest = vtk_to_numpy(view.scal_l).max()
        view.ctrl.cb_fix_scaling.setChecked(True)
        view.ctrl.range_max.setValue(3.0)
        view.ctrl.range_min.setValue(1.0)
        view.ctrl.cb_fix_scaling.setChecked(False)
        self.settle()
        self.assertAlmostEqual(view.overlay_range[1], highest, places=3)
        self.assertAlmostEqual(view.ctrl.range_max.value(), highest, places=2)


class TestMontageWiring(_ViewerTest):
    """Six views for a folded surface, two mirrored maps for a flat one."""

    def test_a_folded_surface_gets_six_views(self):
        view = self.viewer(self.MESH)
        self.assertEqual(len(view._montage_order), 6)
        self.assertEqual(sum(a is not None for a in view._montage_bkg), 6)

    def test_a_one_hemisphere_overlay_is_not_shown_on_the_other(self):
        view = self.viewer(self.MESH, "-overlay", self.one_sided)
        shown = sum(a is not None for a in view._montage_ov)
        self.assertEqual(shown, 3, "the overlay belongs to one hemisphere only")

    def test_a_flat_map_is_shown_once_per_hemisphere_and_mirrored(self):
        patch = _SURFACES / "lh.patch.freesurfer.gii"
        if not patch.exists():
            self.skipTest("no patch template")
        view = self.viewer(str(patch))
        self.assertEqual(len(view._montage_order), 2)
        left, right = view._montage_bkg[0], view._montage_bkg[1]
        self.assertGreaterEqual(right.GetBounds()[0], left.GetBounds()[1],
                                "the two flat maps overlap")
        # turned opposite ways: one is the mirror image of the other
        self.assertAlmostEqual(left.GetOrientation()[2], 90.0, places=3)
        self.assertAlmostEqual(right.GetOrientation()[2], -90.0, places=3)


class TestAtlasAndBorders(_ViewerTest):
    """Region names at the cursor, and the borders drawn on the surface."""

    def test_the_region_under_the_cursor_is_named(self):
        view = self.viewer(self.MESH, "-overlay", self.one_sided)
        view.set_atlas(self.ATLAS)
        view.go_to_peak()
        self.settle()
        text = view._pick_text()
        self.assertIn("lh vertex", text)
        self.assertIn("aparc_DK40", text)

    def test_borders_appear_and_follow_the_atlas(self):
        view = self.viewer(self.MESH)
        view.set_atlas(self.ATLAS)
        view.set_atlas_borders(True)
        self.settle()
        self.assertIsNotNone(view.actor_border_l)
        first = view.actor_border_l.GetMapper().GetInput().GetNumberOfLines()
        self.assertGreater(first, 1000)
        other = _ATLASES / "lh.aparc_a2009s.freesurfer.annot"
        if other.exists():
            view.set_atlas(str(other))
            self.settle()
            self.assertNotEqual(
                view.actor_border_l.GetMapper().GetInput().GetNumberOfLines(), first)

    def test_borders_follow_a_surface_switch(self):
        view = self.viewer(self.MESH)
        view.set_atlas(self.ATLAS)
        view.set_atlas_borders(True)
        surfaces = dict(view.available_surface_types())
        if "inflated" not in surfaces:
            self.skipTest("no inflated template")
        view.switch_surface_type(surfaces["inflated"])
        self.settle()
        drawn = view.actor_border_l.GetMapper().GetInput()
        bounds = drawn.GetBounds()
        surface = view.poly_l.GetBounds()
        for axis in range(3):
            self.assertGreaterEqual(bounds[2 * axis], surface[2 * axis] - 1.0)
            self.assertLessEqual(bounds[2 * axis + 1], surface[2 * axis + 1] + 1.0)

    def test_switching_the_atlas_off_removes_them(self):
        view = self.viewer(self.MESH)
        view.set_atlas(self.ATLAS)
        view.set_atlas_borders(True)
        view.set_atlas(None)
        self.settle()
        self.assertIsNone(view.actor_border_l)


class TestAnnotationShownInColour(_ViewerTest):
    """An .annot file given to the viewer is shown as the atlas, in its colours."""

    def colours(self, view):
        array = view.curv_l_out.GetPointData().GetArray(view.ATLAS_COLOUR_ARRAY)
        return vtk_to_numpy(array) if array is not None else None

    def assert_coloured(self, view):
        self.assertEqual(view.atlas_path, self.ATLAS)
        self.assertTrue(view.atlas_colours)
        self.assertIsNone(view.opts.overlay)
        colours = self.colours(view)
        self.assertEqual(colours.shape, (view.poly_l.GetNumberOfPoints(), 3))
        # every region in its own colour, dimmed at most to the darkest shading
        labels, _names = read_annotation(self.ATLAS)
        table = read_annotation_colours(self.ATLAS) * 255
        vertex = int(np.flatnonzero(labels >= 0)[0])
        expected = table[labels[vertex]]
        ratio = colours[vertex] / np.maximum(expected, 1)
        self.assertTrue(((ratio > 0.4) & (ratio <= 1.01))[expected > 20].all())
        self.assertEqual(view.actor_bkg_l.GetMapper().GetArrayName(), view.ATLAS_COLOUR_ARRAY)

    def test_an_annotation_opens_its_surface_and_shows_the_regions(self):
        view = self.viewer(self.ATLAS)
        self.assert_coloured(view)
        self.assertEqual(view.poly_l.GetNumberOfPoints(), len(read_annotation(self.ATLAS)[0]))

    def test_an_annotation_given_as_overlay_is_shown_the_same_way(self):
        view = self.viewer(self.MESH, "-overlay", self.ATLAS)
        self.assert_coloured(view)

    def test_switching_the_colours_off_shows_the_shading_again(self):
        view = self.viewer(self.ATLAS)
        view.set_atlas_colours(False)
        self.settle()
        self.assertIsNone(self.colours(view))
        greys = self.shading(view)
        low, high = sv.UNDERLAY_GREYS
        self.assertGreaterEqual(greys.min(), low - 1e-6)
        self.assertLessEqual(greys.max(), high + 1e-6)
        # the region under the cursor is still named
        self.assertEqual(view.atlas_path, self.ATLAS)

    def test_the_colours_follow_a_surface_switch(self):
        view = self.viewer(self.ATLAS)
        surfaces = dict(view.available_surface_types())
        if "inflated" not in surfaces:
            self.skipTest("no inflated template")
        view.switch_surface_type(surfaces["inflated"])
        self.settle()
        self.assertEqual(self.colours(view).shape, (view.poly_l.GetNumberOfPoints(), 3))

    def test_choosing_an_atlas_from_the_menu_keeps_the_surface_grey(self):
        view = self.viewer(self.MESH)
        view.set_atlas(self.ATLAS)
        self.settle()
        self.assertIsNone(self.colours(view))


class TestClusterTable(_ViewerTest):
    """The suprathreshold clusters, as the table shows them."""

    def test_the_peaks_are_found_and_named(self):
        view = self.viewer(self.MESH, "-overlay", self.two_sided,
                           "-clip", "-1.3", "1.3")
        view.set_atlas(self.ATLAS)
        clusters = view.collect_clusters(view._default_cluster_threshold(), 10.0)
        self.assertGreaterEqual(len(clusters), 2)
        peaks = sorted(round(c["peak_value"]) for c in clusters)
        self.assertEqual(peaks[0], -4)
        self.assertEqual(peaks[-1], 6)
        for cluster in clusters:
            self.assertEqual(cluster["hemi"], "lh")
            self.assertGreater(cluster["area"], 0.0)

    def test_a_higher_threshold_finds_fewer(self):
        view = self.viewer(self.MESH, "-overlay", self.two_sided)
        many = view.collect_clusters(1.3, 0.0)
        few = view.collect_clusters(5.0, 0.0)
        self.assertGreater(len(many), len(few))


class TestInteractionGuards(_ViewerTest):
    """The mouse must not zoom, and the viewer's keys are its own."""

    @staticmethod
    def _press(view, key):
        view.iren.SetKeySym(key)
        view.iren.SetKeyCode(key if len(key) == 1 else "\0")
        view.iren.KeyPressEvent()
        view.iren.CharEvent()

    def test_the_wheel_and_a_right_drag_leave_the_zoom_alone(self):
        view = self.viewer(self.MESH)
        camera = view.ren.GetActiveCamera()
        before = camera.GetViewAngle(), tuple(camera.GetPosition())
        view.iren.SetEventPosition(300, 300)
        view.iren.MouseWheelForwardEvent()
        view.iren.RightButtonPressEvent()
        view.iren.SetEventPosition(300, 400)
        view.iren.MouseMoveEvent()
        self.settle()
        self.assertEqual((camera.GetViewAngle(), tuple(camera.GetPosition())), before)

    def test_the_keys_zoom_instead(self):
        view = self.viewer(self.MESH)
        camera = view.ren.GetActiveCamera()
        before = camera.GetViewAngle()
        self._press(view, "plus")
        self.settle()
        self.assertLess(camera.GetViewAngle(), before)

    def test_r_rotates_without_vtk_resetting_the_view(self):
        view = self.viewer(self.MESH)
        camera = view.ren.GetActiveCamera()
        camera.Dolly(0.25)
        view.ren.ResetCameraClippingRange()
        distance = camera.GetDistance()
        self._press(view, "r")
        self.settle()
        self.assertAlmostEqual(camera.GetDistance(), distance, places=3)

    def test_o_fits_a_sheet_of_four_views_into_the_window_again(self):
        view = self.viewer(self.MESH, "--views", "4")
        camera = view.ren.GetActiveCamera()

        def height():
            """What the window shows at the distance of the surfaces, in mm."""
            return camera.GetDistance() * np.tan(np.radians(camera.GetViewAngle() / 2))

        before = height()
        self._press(view, "plus")
        self._press(view, "o")
        self.settle()
        self.assertAlmostEqual(height() / before, 1.0, places=2)

    def test_unlocking_gives_the_mouse_its_zoom_back(self):
        view = self.viewer(self.MESH, "-free-zoom")
        camera = view.ren.GetActiveCamera()
        # the trackball style dollies the camera; the keys change the view angle
        before = camera.GetDistance()
        view.iren.SetEventPosition(300, 300)
        view.iren.MouseWheelForwardEvent()
        self.settle()
        self.assertNotAlmostEqual(camera.GetDistance(), before, places=3)


class TestVolumeMappedOntoSurfaces(_ViewerTest):
    """A volume opened on bare surfaces shows its intensities on each of them."""

    SHIFT = 5.0

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import nibabel as nib
        try:
            import cat_surf  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("cat_surf not installed")
        tmp = Path(cls._tmp.name)
        template = nib.load(cls.MESH)
        points = template.darrays[0].data
        faces = template.darrays[1].data
        cls.x = points[:, 0].astype(float)
        # two surfaces of one "subject", the second a few mm to the side
        cls.central = str(tmp / "lh.central.sub-01.gii")
        cls.pial = str(tmp / "lh.pial.sub-01.gii")
        for path, shift in ((cls.central, 0.0), (cls.pial, cls.SHIFT)):
            nib.save(nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray((points + [shift, 0, 0]).astype(np.float32),
                                         intent="NIFTI_INTENT_POINTSET"),
                nib.gifti.GiftiDataArray(faces, intent="NIFTI_INTENT_TRIANGLE"),
            ]), path)
        # the value of every voxel is its x coordinate in mm
        size, spacing = 111, 2.0
        origin = -0.5 * spacing * (size - 1)
        affine = np.diag([spacing, spacing, spacing, 1.0])
        affine[:3, 3] = origin
        ramp = (origin + spacing * np.arange(size)).astype(np.float32)
        data = np.broadcast_to(ramp[:, None, None], (size, size, size)).copy()
        cls.volume = str(tmp / "ramp.nii.gz")
        nib.save(nib.Nifti1Image(data, affine), cls.volume)

    def values(self, view):
        return vtk_to_numpy(view.scal_l).astype(float)

    def test_each_surface_gets_its_own_values(self):
        view = self.viewer(self.central, self.pial, "--volume", self.volume)
        self.assertEqual(len(view.overlay_list), 2)
        self.assertTrue(view.is_mapped(view.opts.overlay))
        np.testing.assert_allclose(self.values(view), self.x, atol=1e-3)
        view._next_overlay()
        self.settle()
        self.assertTrue(same_file(view.opts.mesh_left, self.pial))
        np.testing.assert_allclose(self.values(view), self.x + self.SHIFT, atol=1e-3)
        self.assertIn("(2/2)", view.windowTitle())

    def test_both_are_coloured_on_one_scale(self):
        view = self.viewer(self.central, self.pial, "--volume", self.volume)
        common = default_overlay_range(
            np.concatenate([self.x, self.x + self.SHIFT]))
        alone = default_overlay_range(self.x + self.SHIFT)
        self.assertNotAlmostEqual(common[1], alone[1], places=1)
        np.testing.assert_allclose(view.overlay_range, common, atol=1e-3)
        view._next_overlay()
        self.settle()
        np.testing.assert_allclose(view.overlay_range, common, atol=1e-3)
        # and the panel shows the same numbers
        self.assertAlmostEqual(view.ctrl.range_min.value(), common[0], places=3)
        self.assertAlmostEqual(view.ctrl.range_max.value(), common[1], places=3)

    def test_the_open_events_for_the_command_line_change_nothing(self):
        view = self.viewer(self.central, self.pial, "--volume", self.volume)
        shown = view.opts.overlay
        # macOS sends one for every surface given, after the window is up
        view.open_paths([self.central])
        view.open_paths([self.pial])
        self.settle()
        self.assertTrue(same_file(view.opts.mesh_left, self.central))
        self.assertEqual(view.opts.overlay, shown)
        np.testing.assert_allclose(self.values(view), self.x, atol=1e-3)

    def test_an_overlay_is_not_replaced(self):
        view = self.viewer(self.MESH, "--overlay", self.one_sided,
                           "--volume", self.volume)
        self.assertEqual(view.overlay_list, [self.one_sided])
        self.assertFalse(view._mapped)

    def test_changing_the_sampling_maps_again_in_place(self):
        view = self.viewer(self.central, self.pial, "--volume", self.volume)
        view._next_overlay()
        self.settle()
        view.set_sampling("band")
        self.settle()
        self.assertEqual(view.current_overlay_index, 1)
        self.assertTrue(same_file(view.opts.mesh_left, self.pial))
        self.assertIn("±0.5 mm", view.opts.overlay)
        # the ramp runs across the surface, so the band reads the same values
        np.testing.assert_allclose(self.values(view), self.x + self.SHIFT, atol=0.6)


class TestScreenshots(_ViewerTest):
    """The rendered image is what everything above is for."""

    def test_a_png_is_written(self):
        import tempfile
        view = self.viewer(self.MESH, "-overlay", self.one_sided, "-colorbar")
        with tempfile.TemporaryDirectory() as tmp:
            target = str(Path(tmp) / "shot.png")
            view.save_png(target)
            self.assertTrue(os.path.exists(target))
            with open(target, "rb") as handle:
                self.assertEqual(handle.read(4), b"\x89PNG")

    def test_a_folder_that_is_not_there(self):
        view = self.viewer(self.MESH)
        with self.assertRaises(OSError):
            view.save_png("/nonexistent/shot.png")


if __name__ == "__main__":
    unittest.main()
