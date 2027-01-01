#!/usr/bin/env python3
"""
CAT_SurfView — PySide6 + VTK port with right-side control panel

Features:
  • Load a hemisphere mesh (.gii).  The other one is found from the name in either
    direction ("lh."↔"rh.", "left"↔"right", "_hemi-L_"↔"_hemi-R_"), or split off a
    combined surface holding both hemispheres (CAT12 "mesh.central.*").
  • Optional overlay scalars (.gii; FreeSurfer morph: thickness/curv/sulc; or text one value/line).
  • Optional background scalars for curvature shading.
  • Six-view montage (lat/med/sup/inf/ant/post) by cloning actors with transforms.
  • Colormaps: C1, C2, C3, JET, FIRE, BIPOLAR, GRAY. Discrete levels, inverse, clip window.
  • Colorbar (VTK 9.5-compatible AddViewProp), optional stats in title.
    Overlays holding -log10(p) values (name contains "log", or -log) are labelled
    with the p-values they stand for (1.3 -> 0.05, 2 -> 0.01, 3 -> 0.001).
  • Right-side docked control panel: range, clip, colorbar toggle, overlay picker, opacity, bkg range, stats, inverse.
    For -log10(p) overlays it also offers the p<0.05 / p<0.01 / p<0.001 thresholds.
  • Optional volume window (-volume) with three orthogonal slices, linked to the
    surface in both directions: clicking the surface moves the slices, clicking
    a slice marks the closest surface point.  Right-click for the zoom levels.
    It is the same viewer as the standalone CAT_VolView tool (cat_vol_view.py).
    A surface without an overlay also shows the intensities of that volume
    where the surface passes through it (CAT_Vol2Surf -start 0 -end 0 -steps 1),
    each surface given on the command line its own map, stepped through with
    ←/→ like overlays and coloured on one common scale.
  • Clicking a vertex reports it in the status bar: hemisphere, vertex number,
    mm position, overlay value (as a p-value for -log10(p) maps) and — with an
    atlas selected from the right-click menu — the region it belongs to.  The
    atlases are the .annot files shipped with T1Prep, and their region borders
    can be drawn on the surface (Atlas > Show region borders), as in
    cat_surf_results.  An .annot file given on the command line (also with
    -overlay) or dropped on the window becomes the atlas and is shown in its
    own colours, as in cat_surf_render (Atlas > Show region colors); its
    surface is found from the name (lh.aparc_DK40.freesurfer.<subject>.annot
    -> lh.central.<subject>.gii), or is the template for a template atlas.
  • Clusters: the suprathreshold regions of an overlay as a table (peak, p, mm,
    vertices, mm², region), with a threshold to change, rows that mark the peak
    on the surface, and CSV export.
  • 'm' marks the strongest vertex of the overlay.
  • The right-click menu switches the surface (central, inflated, patch) and,
    separately, what it is shaded with — mean curvature, sulcal depth or
    nothing — as in cat_surf_results, whose shading it follows: a signed
    square root of the curvature, inverted for sulcal depth.  The shading is
    always that of the folded surface, so an inflated or flattened one keeps
    the relief instead of turning blank, and it follows a change of surface
    without being reselected.
  • The default value range follows cat_surf_results as well: symmetric for
    two-sided data, whole numbers for -log10(p) maps, and starting at the
    threshold when there is nothing below the negative one, so the whole
    colormap is spent on the values that are actually shown.  It also saves a screenshot; dropping a
    surface, an overlay or an annotation on the window opens it.  A flat patch
    is shown once per hemisphere rather than rotated into six overlapping
    views — the two mirroring each other, as cat_surf_results shows flatmaps —
    and each view shows only the hemisphere it stands for.
  • The mouse does not change the zoom (a right-click would otherwise leave the
    view zooming on every move, so a vertex could not be clicked); use '+'/'-',
    the Zoom entries of the menu, or '--free-zoom' to allow it again.
  • Keyboard: u/d/l/r rotate (Shift=±1°, Ctrl=180°), b flip, o reset, m peak,
    g screenshot, h for the list, plus the standard VTK keys the viewer does
    not claim (w/s wireframe/shaded).

Requires: vtk (>=9), PySide6 and nibabel, which reads the GIFTI and FreeSurfer files.

Usage
-----
Installed entry point (a pip install puts it in the environment's bin/):

    CAT_SurfView <mesh_or_overlay> [more_overlays...] [options]

From a source checkout:

    scripts/run_with_env.sh src/t1prep/gui/cat_surf_view.py <mesh_or_overlay> [options]
"""
from __future__ import annotations

# Run as a file from a checkout: start over as the module, whose imports are
# relative, with the folder that holds the package on the path
if __name__ == "__main__" and __spec__ is None:
    import runpy
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    runpy.run_module("t1prep.gui.cat_surf_view", run_name="__main__", alter_sys=True)
    sys.exit()

import math
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Headless / software-rendering guard.
# Must run BEFORE any Qt or VTK import because libGL.so / libEGL.so are
# loaded as a side-effect of importing those modules.  Setting the env vars
# afterwards has no effect.
# The shell wrapper (CAT_SurfView) also sets these before launching Python;
# the block below is a belt-and-suspenders fallback for direct invocations.
# ---------------------------------------------------------------------------
def _x_display_works() -> bool:
    """Return True only when an X server is actually reachable."""
    display = os.environ.get("DISPLAY")
    if not display:
        return False
    import subprocess
    try:
        return subprocess.run(
            ["xdpyinfo"], capture_output=True, timeout=2
        ).returncode == 0
    except Exception:
        return False


_headless = not _x_display_works() and not os.environ.get("WAYLAND_DISPLAY")
if _headless:
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("MESA_GL_VERSION_OVERRIDE", "3.3")
    os.environ.setdefault("MESA_GLSL_VERSION_OVERRIDE", "330")

# --- Qt setup (PySide6 only) ---
from PySide6 import QtWidgets
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut

# Qt compatibility shims
ORIENT_H = Qt.Orientation.Horizontal
DOCK_RIGHT = Qt.DockWidgetArea.RightDockWidgetArea
DOCK_LEFT = Qt.DockWidgetArea.LeftDockWidgetArea


# --- VTK imports (module-accurate for common wheels) ---
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkLookupTable, vtkDoubleArray
from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkImageData
from vtkmodules.vtkFiltersGeneral import vtkCurvatures
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkCamera,
    vtkLightKit,
    vtkPolyDataMapper,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
    vtkRenderer,
    vtkWindowToImageFilter,  # on many wheels this class lives here
)
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
from vtkmodules.vtkRenderingCore import vtkCellPicker
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter

from .. import templates
from .cat_vol_view import VolumeViewerWindow, report_surface_colors
from .colormaps import (
    COLORMAP_ORDER, LOG10_P005, build_overlay_lut, clipped_lut_indices,
    format_p_value_label, logp_colorbar_ticks, show_p_values,
)
from .controls import ControlPanel, LOGP_THRESHOLDS
from .make_apps import ensure_apps_exist
from .surf_data import (
    VOL2SURF_SAMPLING, _split_scalars, add_point_normals, atlas_border_lines,
    default_overlay_range, find_surface_clusters, is_gifti_mesh_file,
    load_volume_for_mapping, read_annotation, read_annotation_colours,
    read_gifti_mesh, read_scalars, smooth_on_mesh,
)
from .surf_dialogs import ClusterTableDialog, HistogramWindow
from .surf_files import (
    FOLDED_FALLBACK, SWITCHABLE_SURFACES, _get_template_surface_dir, _hemi_counterpart,
    _mesh_point_capacity, _parse_mesh_combined_overlay, _template_mesh_for_points,
    available_surface_atlases, convert_filename_to_mesh, detect_overlay_kind,
    discover_spm_overlays, hemisphere_of, is_annotation_file, is_overlay_file,
    is_spm_surface_overlay, map_volume_to_mesh, order_by_hemisphere, read_mesh_pair,
    sibling_file, split_hemispheres,
)
from .surf_options import MONTAGE_VIEWS, Options, parse_args
from .viewer_common import (
    ZOOM_EVENTS, ask_and_save_png, ask_for_files, claim_event, dropped_files,
    droppable_url, finder_open_files, install_qt_message_filter, is_logp_overlay,
    note, qt_application, running_as_app, same_file, show_shortcuts,
    stay_in_the_background, write_image,
)
from .vtk_widget import QVTKRenderWindowInteractor

#: The even grey a surface gets when there is nothing to shade it with.
#: cat_surf_results paints 0.5 there; the 3D pipeline gamma-encodes what it is
#: given, so 0.5 would come out almost white — this value is what renders as
#: the same mid-grey (and matches the clipped band of the colorbar).
UNDERLAY_PLAIN_GREY = (0.33, 0.33, 0.33)

#: Darkest and lightest grey the shading uses.  The relief comes out of
#: shade_from_curvature(); this only says how much of it to show.
UNDERLAY_GREYS = (0.30, 0.80)

#: The part of the shading values the greys are spread over, as percentiles.
#: Curvature computed on the mesh carries a few values a thousand times the
#: folds' at nearly degenerate triangles, and a scale reaching all the way out
#: to those leaves the whole brain one even grey; what lies outside saturates,
#: the way it does in a display range.
UNDERLAY_PERCENTILES = (2.0, 98.0)

#: Neighbour averages applied to the curvature computed on the mesh before it
#: shades the surface.  Single triangles make that curvature speckled; six
#: averages come close to the 3 mm averaging of CAT_DumpCurv.
CURVATURE_SMOOTHING = 6

#: Specular reflection of the surfaces (amount, power): a soft highlight on
#: the crowns of the gyri which, with the light kit, gives the folds their shape.
SURFACE_SPECULAR = (0.10, 18.0)

#: Ambient part of the lighting of the underlay (curvature shading) and the
#: overlay actors; the rest is diffuse.  The shading keeps more of its own
#: grey levels, the overlay colours are modelled by the lights.
AMBIENT_UNDERLAY, AMBIENT_OVERLAY = 0.4, 0.2

#: Screen-space ambient occlusion: sulci are darkened by how much of their
#: surroundings within the radius (mm) hides them.  Too small a bias makes
#: the surface occlude itself in rings, like contour lines; the precision it
#: has to cover falls with the distance of the camera, so the bias grows with
#: it (SSAO_BIAS_PER_MM of the distance, at least SSAO_BIAS_MIN mm).
SSAO_RADIUS, SSAO_KERNEL = 5.0, 128
SSAO_BIAS_MIN, SSAO_BIAS_PER_MM = 0.5, 0.0013

#: Screenshots (-output, Save PNG) average n x n renders of the window, each
#: with the view shifted by a fraction of a pixel, which smooths the edges like
#: supersampling.  A larger image rendered in tiles would do the same, but the
#: ambient occlusion cannot see across the tile borders and leaves seams.
SCREENSHOT_SAMPLES = 2


#: The name vtkCurvatures gives the mean curvature it computes
CURVATURE_ARRAY = "Mean_Curvature"

#: Share of the window's height the colour bar and its labels take
COLORBAR_STRIP = 0.14


def montage_layout(views: int = 6):
    """Where the copies of the hemispheres go: ``(order, x, y, rotX, rotZ)``.

    ``order[i]`` is the hemisphere view *i* shows (0 left, 1 right); the other
    four lists place and turn its copy.  Even views are the left hemisphere,
    odd ones the right, in every layout.

    Args:
        views: 6 puts the lateral and medial views of both hemispheres in two
            rows with the two dorsal views between them, the sheet of
            ``cat_surf_results``.  4 leaves the dorsal views out and moves
            the hemispheres together: about as high as wide, the shape for a
            small picture.  2 keeps the lateral views alone.
    """
    shift = 180.0
    if views == 6:
        posx = [0, 2 * shift, 0.15 * shift, 1.85 * shift, shift, shift]
        posy = [0, 0, 0.8 * shift, 0.8 * shift, 0.6 * shift, 0.6 * shift]
        return ((0, 1, 0, 1, 0, 1), posx, posy,
                [270, 270, 270, 270, 0, 0], [90, -90, -90, 90, 0, 0])
    if views not in MONTAGE_VIEWS:
        raise ValueError(f"a montage has {', '.join(map(str, MONTAGE_VIEWS))} "
                         f"views, not {views}")
    # Side by side with room for a long brain; the medial views above
    aside, above = 200.0, 140.0
    if views == 4:
        return ((0, 1, 0, 1), [0.0, aside, 0.0, aside], [0.0, 0.0, above, above],
                [270, 270, 270, 270], [90, -90, -90, 90])
    return ((0, 1), [0.0, aside], [0.0, 0.0], [270, 270], [90, -90])


def _title_from_path(path: str, max_chars: int = 80) -> str:
    """Return a window-title string from *path*, trimmed to the last *max_chars* characters.

    The .gii and .txt suffixes are stripped, then the rightmost *max_chars*
    characters of the result are returned (no ellipsis prefix).
    """
    s = str(path).replace('.gii', '').replace('.txt', '')
    return s[-max_chars:] if len(s) > max_chars else s


# Overlay statistics for the colorbar title; NaN vertices are left out
def get_mean(arr: vtkDoubleArray) -> float: return float(np.nanmean(vtk_to_numpy(arr)))
def get_median(arr: vtkDoubleArray) -> float: return float(np.nanmedian(vtk_to_numpy(arr)))
def get_std(arr: vtkDoubleArray) -> float: return float(np.nanstd(vtk_to_numpy(arr)))

#: Keys the viewer acts on itself; VTK must not also act on them.  Kept at
#: module level so the interactor observer and the help dialog agree.
VIEWER_KEYS = frozenset({
    'q', 'Q', 'u', 'U', 'd', 'D', 'l', 'L', 'r', 'R', 'o', 'O', 'b', 'B',
    'g', 'G', 'h', 'H', 'm', 'M', 'Left', 'Right',
    'plus', 'equal', 'minus', 'KP_Add', 'KP_Subtract',
})


# ---- Viewer ----
class Viewer(QtWidgets.QMainWindow):
    """The CAT_SurfView window.

    Shows both hemispheres as a six-view montage (or a pair of flat maps),
    with an overlay on top of a shaded surface, a colorbar, a docked control
    panel and an optional volume window whose slices are linked to the picked
    vertex.  What is displayed comes from :class:`Options`; the right-click
    menu and the control panel change the same fields afterwards.
    """

    def __init__(self, opts: Options):
        """Build the viewer for *opts*, in the order the parts depend on.

        Window and renderers first, then the interaction that needs the
        interactor, then the data, the colours derived from it, the scene
        built from both, and finally the panel that shows all of it.
        """
        super().__init__()
        self.opts = opts
        # Render batching state, before anything that could draw a frame.
        self._render_depth = 0
        self._render_pending = False
        self._build_window()
        self._build_interaction()
        self._load_surfaces()
        self._prepare_colours()
        self._build_scene()
        self._finish_setup()

    def _build_window(self):
        """The window, its central widget and the two renderers."""
        # Cache of overlay path -> resolved mesh path.
        # Prevents ambiguous directory-based mesh resolution from "sticking" to the
        # most recently used mesh when toggling between multiple overlays.
        self._overlay_mesh_cache: dict[str, str] = {}
        #: Intensities of a volume on each surface, as (left, right) values
        #: under the overlay name they are listed with; see map_volume
        self._mapped: dict = {}
        self.mapped_volume: Optional[str] = None
        #: Whether something the user asked for could not be shown; see _warn
        self.failed = False
        self._y_shift_l: float = 0.0
        self._y_shift_r: float = 0.0
        self._hist_win = None  # histogram window reference
        self._volume_windows: List[VolumeViewerWindow] = []
        self.scalar_bar: Optional[vtkScalarBarActor] = None
        self._scalar_bar_added = False
        # Mesh navigation state (when multiple input meshes and no overlay)
        self.mesh_list: List[str] = list(self.opts.meshes or [])
        self.current_mesh_index: int = 0
        # Use the original input file for the window title
        self.setWindowTitle(self.opts.title or _title_from_path(self.opts.mesh_left))
        self.resize(*self.opts.size)

        # central widget with VTK view
        self.frame = QtWidgets.QFrame(); self.vl = QtWidgets.QVBoxLayout(); self.vl.setContentsMargins(0,0,0,0)
        self.frame.setLayout(self.vl); self.setCentralWidget(self.frame)
        self.vtk_widget = QVTKRenderWindowInteractor(self.frame); self.vl.addWidget(self.vtk_widget)
        # Ensure Qt uses a native window for the GL surface on macOS
        self.vtk_widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        # Ensure the VTK widget can accept keyboard focus
        self.vtk_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.ren = vtkRenderer(); self.ren.SetBackground(1,1,1) if self.opts.white else self.ren.SetBackground(0,0,0)
        self._setup_lighting()
        self.rw: vtkRenderWindow = self.vtk_widget.GetRenderWindow()
        self.rw.SetMultiSamples(0)
        self.rw.SetAlphaBitPlanes(0)
        # Use two layers: main 3D in layer 0, UI (colorbar) in layer 1 to keep camera bounds stable
        self.rw.SetNumberOfLayers(2)
        self.ren.SetLayer(0)
        self.rw.AddRenderer(self.ren)
        self.ren_ui = vtkRenderer(); self.ren_ui.SetLayer(1); self.ren_ui.SetInteractive(0)
        # Match UI renderer background to transparent overlay-like look
        self.ren_ui.SetBackgroundAlpha(0.0)
        self.rw.AddRenderer(self.ren_ui)

        # interactor style

    def _build_interaction(self):
        """Interactor, the keys and zoom the viewer claims, picking."""
        self.iren: vtkRenderWindowInteractor = self.rw.GetInteractor()
        self.iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
        # The viewer's own keys are taken away from the style, or VTK acts on
        # them as well: its 'r' resets the camera, undoing the rotation the
        # viewer just applied.  Most of those act on OnChar, not on the press.
        self._key_callbacks: List = []
        ours = lambda: self._pressed_key() in VIEWER_KEYS
        claim_event(self.iren, "KeyPressEvent", self._key_callbacks, ours,
                    lambda _obj: self._handle_key(self._pressed_key()))
        claim_event(self.iren, "CharEvent", self._key_callbacks, ours)

        # The mouse must not change the zoom.  Right-drag is the style's zoom
        # and the context menu opens on the same button, so the menu takes the
        # release the style waits for and every later mouse move keeps
        # zooming — which makes clicking a vertex impossible.
        self.lock_zoom = not bool(getattr(self.opts, 'free_zoom', False))
        self._zoom_callbacks: List = []
        for event in ZOOM_EVENTS:
            claim_event(self.iren, event, self._zoom_callbacks,
                        lambda: self.lock_zoom)

        # Clicking on the surface marks the spot and moves any open slice viewer
        self._cursor_actors: List[vtkActor] = []
        #: (hemisphere, vertex) the cursor sits on, and the atlas naming it
        self._cursor_vertex: Optional[Tuple[int, int]] = None
        #: What the surface is shaded with; see set_underlay
        self.underlay: Optional[str] = 'mc'
        self._atlas: Optional[dict] = None
        self.atlas_path: Optional[str] = None
        #: Draw the boundaries between atlas regions on the surface
        self.show_borders = False
        #: Paint the atlas regions in the colours of the annotation
        self.atlas_colours = False
        #: An annotation given on the command line, shown once the scene is set up
        self._startup_atlas: Optional[str] = None
        self.actor_border_l: Optional[vtkActor] = None
        self.actor_border_r: Optional[vtkActor] = None

        def _on_left_click(_obj, _evt):
            mm = self._surface_click_to_mm(*self.iren.GetEventPosition())
            if mm is not None:
                self._set_surface_cursor(mm)
                self._broadcast_world_pick(mm)
        self.iren.AddObserver("LeftButtonPressEvent", _on_left_click)


    def _load_surfaces(self):
        """The meshes, their curvature and any background scalars."""
        # Load surfaces (LH + optional RH) if provided; otherwise start empty
        self.poly_l = None
        self.poly_r = None
        if self.opts.mesh_left:
            # Check if the input is an overlay file or mesh file
            input_path = Path(self.opts.mesh_left)
            if not input_path.exists():
                raise FileNotFoundError(f"File not found: {input_path}")
            # Determine if input is an overlay file; but let .gii meshes pass through.
            # Combined 'mesh.' files contain geometry AND scalars — treat as overlay.
            is_combined_mesh_overlay = (_parse_mesh_combined_overlay(str(input_path)) is not None)
            if is_combined_mesh_overlay or (
                not is_gifti_mesh_file(str(input_path))
                and is_overlay_file(str(input_path))
            ):
                # Input is an overlay file, find the corresponding mesh
                mesh_path = convert_filename_to_mesh(str(input_path))
                mesh_path_obj = Path(mesh_path)
                if not mesh_path_obj.exists():
                    raise FileNotFoundError(f"Corresponding mesh file not found: {mesh_path}")
                left_mesh_path = mesh_path_obj
                # Set the overlay to the original input file
                self.opts.overlay = str(input_path)
            else:
                # Input is a mesh file
                left_mesh_path = input_path
            self.poly_l, self.poly_r = read_mesh_pair(str(left_mesh_path))
            add_point_normals(self.poly_l)
            add_point_normals(self.poly_r)
            # Normalize Y-origin similar to C++ utility
            self._y_shift_l = self._shift_y_to(self.poly_l) or 0.0
            if self.poly_r is not None:
                self._y_shift_r = self._shift_y_to(self.poly_r) or 0.0
            # Mesh navigation: Left/Right switch meshes when there is no overlay
            if str(left_mesh_path) not in self.mesh_list:
                self.mesh_list.insert(0, str(left_mesh_path))
            self.current_mesh_index = self.mesh_list.index(str(left_mesh_path))

        # Optional background scalars
        self.bkg_scalar_l = None; self.bkg_scalar_r = None
        if self.opts.overlay_bkg:
            self.bkg_scalar_l = read_scalars(self.opts.overlay_bkg)
            other_bkg = _hemi_counterpart(Path(self.opts.overlay_bkg))
            if other_bkg is not None and other_bkg.exists() and self.poly_r is not None:
                self.bkg_scalar_l, self.bkg_scalar_r = order_by_hemisphere(
                    self.opts.overlay_bkg, self.bkg_scalar_l, read_scalars(str(other_bkg)))
            elif self.poly_r is not None and self.bkg_scalar_l is not None and self.bkg_scalar_l.GetNumberOfTuples() == (self.poly_l.GetNumberOfPoints()+self.poly_r.GetNumberOfPoints()):
                self.bkg_scalar_l, self.bkg_scalar_r = _split_scalars(
                    self.bkg_scalar_l,
                    self.poly_l.GetNumberOfPoints(),
                    self.poly_r.GetNumberOfPoints(),
                )

        self._compute_curvature()

    def _compute_curvature(self):
        """Mean curvature of both surfaces, with the background scalars over it."""
        self.curv_l, self.curv_l_out = self._curvature(self.poly_l, self.bkg_scalar_l)
        self.curv_r = self.curv_r_out = None
        if self.poly_r is not None:
            self.curv_r, self.curv_r_out = self._curvature(self.poly_r, self.bkg_scalar_r)

    @staticmethod
    def _curvature(poly, scalars=None) -> tuple:
        """The curvature filter of *poly* and its output, which shows *scalars* if given."""
        filt = vtkCurvatures()
        filt.SetInputData(poly)
        filt.SetCurvatureTypeToMean()
        filt.Update()
        if scalars is not None:
            filt.GetOutput().GetPointData().SetScalars(scalars)
        return filt, filt.GetOutput()

    def _prepare_colours(self):
        """Value ranges and the lookup tables built from them."""
        self.overlay_range = list(self.opts.range)
        # Track which display ranges the user explicitly provided via CLI so that
        # per-overlay presets (e.g. thickness) never silently override them.
        self._user_set_range = (self.opts.range[1] > self.opts.range[0])
        self._user_set_clip = (self.opts.clip[1] > self.opts.clip[0])
        self._user_set_range_bkg = (self.opts.range_bkg[1] > self.opts.range_bkg[0])

        # Actors and LUTs
        self._actors: List[vtkActor] = []
        self._rebuild_overlay_lut()
        # The underlay is shading, not data: a band of greys rather than the
        # full black-to-white ramp, so sulci and gyri read as a relief and the
        # overlay colours stay the brightest thing on the surface
        self.lut_bkg = vtkLookupTable(); self.lut_bkg.SetHueRange(0, 0)
        self.lut_bkg.SetSaturationRange(0, 0)
        self.lut_bkg.SetValueRange(0, 1); self.lut_bkg.Build()

        # Background scalar range
        self.range_bkg = list(self.opts.range_bkg)
        if not (self.range_bkg[1] > self.range_bkg[0]):
            r = [0.0,0.0]; self.curv_l_out.GetScalarRange(r); self.range_bkg = r
        if self.range_bkg[0] < 0 < self.range_bkg[1]:
            m = max(abs(self.range_bkg[0]), abs(self.range_bkg[1])); self.range_bkg = [-m, m]
        self.lut_bkg.SetTableRange(self.range_bkg)
        # Predefine hemisphere actors; they are created as soon as the data
        # they render is known (see _ensure_hemisphere_actors)
        self.actor_bkg_l = None; self.actor_ov_l = None
        self.actor_bkg_r = None; self.actor_ov_r = None

        # Overlay management

    def _build_scene(self):
        """Overlays, hemisphere actors, the montage and the colorbar."""
        self.overlay_list = []
        self.current_overlay_index = 0
        self.fixed_overlay_range = None  # Store fixed range when fix_scaling is enabled
        
        # Initialize overlay list
        if self.opts.overlays:
            self.overlay_list = self.opts.overlays
        elif self.opts.overlay:
            self.overlay_list = [self.opts.overlay]
        # An annotation holds regions, not values: it becomes the atlas and is
        # shown in its own colours instead of on the scale of an overlay
        annotations = [p for p in self.overlay_list if is_annotation_file(p)]
        if annotations:
            self._startup_atlas = annotations[0]
            self.overlay_list = [p for p in self.overlay_list if not is_annotation_file(p)]
            self.opts.overlays = self.overlay_list or None
            self.opts.overlay = self.overlay_list[0] if self.overlay_list else None
        # Enforce initial fix scaling policy based on overlay count
        self._enforce_fix_scaling_policy()
        
        # Overlay scalars
        self.scal_l = None; self.scal_r = None
        if self.overlay_list:
            self._load_overlay(self.overlay_list[0])
            # After initial load, enforce again since scalars are present now
            self._enforce_fix_scaling_policy()

        # Mappers/actors for whichever hemispheres carry data
        self._ensure_hemisphere_actors()

        # Build 6-view montage
        self._build_montage()

        # Colorbar: create once and attach/detach based on option
        self._ensure_colorbar()
        has_overlay_initial = (self.scal_l is not None or self.scal_r is not None)
        self._colorbar_intent = bool(self.opts.colorbar)
        self.opts.colorbar = bool(self._colorbar_intent and has_overlay_initial)
        if self.opts.colorbar:
            self._attach_colorbar()
        else:
            self._detach_colorbar()
        # Defer initial render/camera setup until the Qt event loop is running
        self._cam_state = None

        # Right-side control panel (dock)

    def _finish_setup(self):
        """The panel, the context menu and the first render."""
        self._build_control_panel()

        # Start interactor after the window is shown (avoid blocking render)
        QTimer.singleShot(0, self._post_init_render)

        self.vtk_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu
                                             if hasattr(Qt, "ContextMenuPolicy")
                                             else Qt.CustomContextMenu)
        self.vtk_widget.customContextMenuRequested.connect(self._show_view_context_menu)

        # Focus is set during initialization; no extra activation timer needed

        # Optional snapshot: taken in _post_init_render once the scene is
        # rendered, then the application quits so that -output can be used
        # from batch scripts (see _save_and_quit).

        # (Shortcuts/event filter reverted to previous behavior)
        
    # -- Scene construction --
    # Layout of the six montage views: lateral/medial for both hemispheres in
    # the two rows, dorsal views in the middle.  order[i] picks the hemisphere
    # (0 = left, 1 = right) an individual view is cloned from.
    #: Which hemisphere each of the six views shows (0 = left, 1 = right)
    _MONTAGE_ORDER = (0, 1, 0, 1, 0, 1)
    #: The order actually in use; a flat map has a layout of its own
    _montage_order = _MONTAGE_ORDER

    # Marker linking the surface to the slice viewer: radius in mm, and how
    # far from the surface a picked point may be before it is ignored.
    _CURSOR_RADIUS = 3.0
    _CURSOR_MAX_DIST = 20.0

    def _ensure_hemisphere_actors(self) -> bool:
        """Create the background/overlay actors for hemispheres that have data.

        Called at start-up and again after loading an overlay: a file covering
        both hemispheres may follow one that only had a left one, and without
        the missing actors the right-hand views would keep repeating the left
        hemisphere.

        Returns:
            True when at least one actor was created.
        """
        created = False

        def _new_actor(data, lut, scalar_range, ambient) -> vtkActor:
            mapper = vtkPolyDataMapper()
            mapper.SetInputData(data)
            mapper.SetLookupTable(lut)
            if scalar_range is not None and scalar_range[1] > scalar_range[0]:
                mapper.SetScalarRange(scalar_range)
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetAmbient(ambient)
            # The two together have to stay within one, or the light hands the
            # mapper more than it can show: the shading actor sat at 1.5, which
            # clipped two thirds of a curvature-shaded surface to pure white
            # and took the folds with it.  The overlay actor was always at one.
            actor.GetProperty().SetDiffuse(1.0 - ambient)
            # Smooth shading across the vertex normals, with a soft highlight
            actor.GetProperty().SetInterpolationToPhong()
            actor.GetProperty().SetSpecular(SURFACE_SPECULAR[0])
            actor.GetProperty().SetSpecularPower(SURFACE_SPECULAR[1])
            self._actors.append(actor)
            return actor

        if self.actor_bkg_l is None and getattr(self, 'curv_l_out', None) is not None:
            self.actor_bkg_l = _new_actor(self.curv_l_out, self.lut_bkg, self.range_bkg, AMBIENT_UNDERLAY)
            created = True
        if self.actor_ov_l is None and self.scal_l is not None and self.poly_l is not None:
            self.actor_ov_l = _new_actor(self.poly_l, self.lut_overlay, self.overlay_range, AMBIENT_OVERLAY)
            created = True
        if (self.actor_bkg_r is None and self.poly_r is not None
                and getattr(self, 'curv_r_out', None) is not None):
            self.actor_bkg_r = _new_actor(self.curv_r_out, self.lut_bkg, self.range_bkg, AMBIENT_UNDERLAY)
            created = True
        if self.actor_ov_r is None and self.scal_r is not None and self.poly_r is not None:
            self.actor_ov_r = _new_actor(self.poly_r, self.lut_overlay, self.overlay_range, AMBIENT_OVERLAY)
            created = True
        return created

    @staticmethod
    def is_flat_surface(poly) -> bool:
        """True for a flattened map, which has no extent across its plane.

        A patch is a cut-open, flattened hemisphere: rotating it into six views
        would draw the same sheet six times on top of itself.
        """
        if poly is None or poly.GetNumberOfPoints() == 0:
            return False
        bounds = poly.GetBounds()
        extents = [bounds[1] - bounds[0], bounds[3] - bounds[2],
                   bounds[5] - bounds[4]]
        largest = max(extents)
        return largest > 0.0 and min(extents) < 0.02 * largest

    def _montage_layout(self):
        """Where the copies of the hemispheres go: (order, x, y, rotX, rotZ).

        Six views of a folded surface — lateral, medial, superior, inferior —
        but a flat map is shown once per hemisphere, side by side.
        """
        if self.is_flat_surface(self.poly_l):
            # Both at the origin; _separate_flat_views() moves the right one
            # aside once its rotated bounds are known.  The two are turned the
            # opposite way (+90 and -90, the lateral pair cat_surf_results
            # uses for flatmaps), so the second map is the mirror image of the
            # first and the pair reads as one figure.
            return ((0, 1), [0.0, 0.0], [0.0, 0.0], [270, 270], [90, -90])
        return montage_layout(getattr(getattr(self, 'opts', None), 'views', 6))

    def _setup_lighting(self):
        """Light the surfaces like a figure rather than with a single headlight.

        A light kit (key, fill and back lights that move with the camera) gives
        the folds their shape; screen-space ambient occlusion darkens the sulci
        and FXAA smooths jagged edges, since multisampling stays off for the Qt
        widget.  Ambient occlusion is skipped with software OpenGL (headless
        Linux), where it would make the viewer slow.
        """
        kit = vtkLightKit()
        kit.SetKeyLightIntensity(0.95)
        kit.SetKeyToFillRatio(2.6)
        kit.SetKeyToHeadRatio(3.2)
        kit.SetKeyLightElevation(45)
        kit.SetKeyLightAzimuth(15)
        kit.AddLightsToRenderer(self.ren)
        software_gl = (sys.platform.startswith('linux')
                       and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1')
        try:
            if not software_gl:
                self.ren.UseSSAOOn()
                self.ren.SetSSAORadius(SSAO_RADIUS)
                self.ren.SetSSAOBias(SSAO_BIAS_MIN)
                self.ren.SetSSAOKernelSize(SSAO_KERNEL)
                self.ren.SSAOBlurOn()
                self.ren.AddObserver('StartEvent', self._adapt_ssao_bias)
            self.ren.UseFXAAOn()
        except AttributeError:   # VTK without these render passes
            pass

    @staticmethod
    def _adapt_ssao_bias(renderer, _event):
        """Scale the occlusion bias with the camera distance before each frame."""
        distance = renderer.GetActiveCamera().GetDistance()
        renderer.SetSSAOBias(max(SSAO_BIAS_MIN, SSAO_BIAS_PER_MM * distance))

    def _render(self):
        """Draw a frame, unless a :meth:`_batch_render` block is collecting them."""
        if self._render_depth > 0:
            self._render_pending = True
            return
        self.rw.Render()

    @contextmanager
    def _batch_render(self):
        """Coalesce a composite update into a single frame.

        Switching surface or overlay is not one operation but several, and each
        of them used to render: the meshes are replaced, the underlay
        re-shaded, the montage clones rebuilt, the camera re-framed and then
        restored.  Rendering in between publishes half-updated scenes -- the
        new surface at the old camera, or, when the new surface has a different
        vertex count, before its overlay has been re-attached, which is what
        showed as a flicker with the label briefly missing.  Inside this block
        :meth:`_render` only records that a frame is due, and the outermost
        block draws it once everything is in place.
        """
        self._render_depth += 1
        try:
            yield
        finally:
            self._render_depth -= 1
            if self._render_depth <= 0:
                self._render_depth = 0
                if self._render_pending:
                    self._render_pending = False
                    self.rw.Render()

    def _build_montage(self):
        """(Re)create the six-view montage from the current hemisphere actors.

        Clones of the left/right actors are what actually gets rendered; the
        actors themselves are only templates.  Rebuilding is required whenever
        the set of hemispheres changes (e.g. switching from a single-hemisphere
        overlay to a combined LH+RH one), so previous clones are removed first.
        """
        order, posx, posy, rotx, rotz = self._montage_layout()
        self._montage_order = order
        views = len(order)

        # The cursor markers are placed with the matrices of the old clones
        self._clear_surface_cursor()
        # Drop clones of a previous scene
        for attr in ('_montage_bkg', '_montage_ov', '_montage_border'):
            for actor in (getattr(self, attr, None) or []):
                if actor is not None:
                    self.ren.RemoveActor(actor)
        # Keep track of clones per view index for selective operations (e.g., key 'b')
        self._montage_bkg: List[Optional[vtkActor]] = [None] * views
        self._montage_ov: List[Optional[vtkActor]] = [None] * views
        self._montage_border: List[Optional[vtkActor]] = [None] * views

        def add_clone(actor: vtkActor, px, py, rx, rz) -> vtkActor:
            a = vtkActor(); a.ShallowCopy(actor); a.AddPosition(px, py, 0); a.RotateX(rx); a.RotateZ(rz); self.ren.AddActor(a); return a

        bkg_l = getattr(self, 'actor_bkg_l', None); bkg_r = getattr(self, 'actor_bkg_r', None)
        ov_l = getattr(self, 'actor_ov_l', None); ov_r = getattr(self, 'actor_ov_r', None)
        # Each view shows the hemisphere it stands for, and nothing else: an
        # overlay that covers only one hemisphere used to be cloned into the
        # views of the other, drawing one surface on top of a different one
        for i in range(views):
            if self.poly_r is None and (i % 2 == 1):
                continue
            src = bkg_r if order[i] == 1 else bkg_l
            if src is not None:
                self._montage_bkg[i] = add_clone(src, posx[i], posy[i], rotx[i], rotz[i])
        if ov_l is not None or ov_r is not None:
            for i in range(views):
                if self.poly_r is None and (i % 2 == 1):
                    continue
                src = ov_r if order[i] == 1 else ov_l
                if src is not None:
                    self._montage_ov[i] = add_clone(src, posx[i], posy[i], rotx[i], rotz[i])

        border_l = getattr(self, 'actor_border_l', None)
        border_r = getattr(self, 'actor_border_r', None)
        if border_l is not None or border_r is not None:
            for i in range(views):
                if self.poly_r is None and (i % 2 == 1):
                    continue
                src = border_r if order[i] == 1 else border_l
                if src is not None:
                    self._montage_border[i] = add_clone(src, posx[i], posy[i],
                                                        rotx[i], rotz[i])

        if self.is_flat_surface(self.poly_l):
            self._separate_flat_views()
        elif views != 6:
            self._arrange_in_grid()

    def _arrange_in_grid(self):
        """Put the views of a four- or two-view sheet into the cells of a grid.

        Where a turned hemisphere ends up depends on where the mesh lies in
        its space: its centre is not the point it is turned about, so the
        lateral and the medial view of one hemisphere land in different
        places.  The six-view sheet allows for that with fixed offsets and
        wide spacing; here the views are packed, so each is placed by its own
        bounds -- left hemisphere in the left column, right in the right,
        lateral views in the lower row and medial ones above.
        """
        def clone(group, index):
            return group[index] if group and index < len(group) else None

        groups = (self._montage_bkg, self._montage_ov,
                  getattr(self, '_montage_border', None))
        boxes = {}
        for index in range(len(self._montage_bkg)):
            actor = clone(self._montage_bkg, index) or clone(self._montage_ov, index)
            if actor is not None:
                boxes[index] = actor.GetBounds()
        if not boxes:
            return
        width = max(box[1] - box[0] for box in boxes.values())
        height = max(box[3] - box[2] for box in boxes.values())
        gap = 0.06 * width
        for index, box in boxes.items():
            shift_x = (index % 2) * (width + gap) - 0.5 * (box[0] + box[1])
            shift_y = (index // 2) * (height + gap) - 0.5 * (box[2] + box[3])
            for group in groups:
                actor = clone(group, index)
                if actor is not None:
                    actor.AddPosition(shift_x, shift_y, 0.0)

    def _separate_flat_views(self):
        """Move the right flat map clear of the left one.

        How wide a patch ends up on screen depends on where it was cut and on
        the Y normalization of each hemisphere, so the two are placed by their
        rotated bounds rather than by a guess from the mesh size — a guess is
        what let them overlap.
        """
        left, right = self._montage_bkg[0], self._montage_bkg[1]
        if left is None or right is None:
            return
        left_bounds, right_bounds = left.GetBounds(), right.GetBounds()
        width = max(left_bounds[1] - left_bounds[0],
                    right_bounds[1] - right_bounds[0])
        gap = 0.04 * width
        shift_x = (left_bounds[1] + gap) - right_bounds[0]
        # and level with each other, so the pair reads as one figure
        shift_y = (0.5 * (left_bounds[2] + left_bounds[3])
                   - 0.5 * (right_bounds[2] + right_bounds[3]))
        for actor in (self._montage_bkg[1], self._montage_ov[1],
                      (getattr(self, '_montage_border', None) or [None, None])[1]):
            if actor is not None:
                actor.AddPosition(shift_x, shift_y, 0.0)

    def _set_meshes(self, poly_l: vtkPolyData, poly_r: Optional[vtkPolyData]):
        """Install new hemisphere meshes and rewire everything that renders them.

        Recomputes curvature, re-attaches background scalars, points the
        existing mappers at the new geometry and rebuilds the montage when the
        number of hemispheres changed.  Used by every code path that replaces
        the displayed surface (mesh navigation, overlay-driven mesh switching,
        geometry embedded in an overlay file).
        """
        had_right = self.poly_r is not None
        self.poly_l = add_point_normals(poly_l)
        self.poly_r = add_point_normals(poly_r)
        self._y_shift_l = self._shift_y_to(self.poly_l) or 0.0
        self._y_shift_r = (self._shift_y_to(self.poly_r) or 0.0) if self.poly_r is not None else 0.0

        self._compute_curvature()

        # The overlay values belong to the vertices, not to the surface they
        # were loaded on: a switch from central to inflated keeps them, as
        # long as the two have the same number of vertices
        for poly, scalars in ((self.poly_l, getattr(self, 'scal_l', None)),
                              (self.poly_r, getattr(self, 'scal_r', None))):
            if poly is None or scalars is None:
                continue
            if scalars.GetNumberOfTuples() == poly.GetNumberOfPoints():
                poly.GetPointData().SetScalars(scalars)

        # Point existing mappers at the new geometry
        if getattr(self, 'actor_bkg_l', None) is not None:
            self.actor_bkg_l.GetMapper().SetInputData(self.curv_l_out)
        if getattr(self, 'actor_ov_l', None) is not None:
            self.actor_ov_l.GetMapper().SetInputData(self.poly_l)
        if getattr(self, 'actor_bkg_r', None) is not None and self.curv_r_out is not None:
            self.actor_bkg_r.GetMapper().SetInputData(self.curv_r_out)
        if getattr(self, 'actor_ov_r', None) is not None and self.poly_r is not None:
            self.actor_ov_r.GetMapper().SetInputData(self.poly_r)

        # A changed hemisphere layout invalidates the montage clones: without
        # this the right-hand views would keep showing the previous surface.
        if had_right != (self.poly_r is not None):
            self._build_montage()

        # The new curvature output has no atlas colours: paint them again, or
        # let the underlay show its shading when the atlas does not fit
        self._apply_atlas_colours()

        # Keep slider bounds in sync with the new data
        self._update_slider_bounds()

    def _show_view_context_menu(self, pos):
        """Right-click menu: what to look at, and what to look at it with."""
        menu = QtWidgets.QMenu(self)

        has_overlay = self.scal_l is not None or self.scal_r is not None
        peak = menu.addAction("Go to peak")
        peak.setEnabled(has_overlay)
        peak.triggered.connect(lambda: self.go_to_peak())
        clusters = menu.addAction("Clusters…")
        clusters.setEnabled(has_overlay)
        clusters.triggered.connect(self.show_cluster_table)

        # Naming a region only means something for a surface the atlas fits,
        # so it is chosen by hand rather than guessed
        atlas_menu = menu.addMenu("Atlas")
        none_action = atlas_menu.addAction("None")
        none_action.setCheckable(True)
        none_action.setChecked(self.atlas_path is None)
        none_action.triggered.connect(lambda: self.set_atlas(None))
        atlas_menu.addSeparator()
        for name, path in available_surface_atlases():
            action = atlas_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(self.atlas_path == path)
            action.triggered.connect(lambda _c=False, p=path: self.set_atlas(p))
        atlas_menu.addSeparator()
        atlas_menu.addAction("Other…").triggered.connect(self._choose_atlas)
        atlas_menu.addSeparator()
        colours = atlas_menu.addAction("Show region colors")
        colours.setCheckable(True)
        colours.setChecked(self.atlas_colours)
        colours.setEnabled(self._atlas is not None)
        colours.triggered.connect(
            lambda checked=False: self.set_atlas_colours(checked))
        borders = atlas_menu.addAction("Show region borders")
        borders.setCheckable(True)
        borders.setChecked(self.show_borders)
        borders.setEnabled(self._atlas is not None)
        borders.triggered.connect(
            lambda checked=False: self.set_atlas_borders(checked))

        surfaces = self.available_surface_types()
        if surfaces:
            surface_menu = menu.addMenu("Surface")
            current = self.current_surface_type()
            for mesh_type, path in surfaces:
                action = surface_menu.addAction(mesh_type)
                action.setCheckable(True)
                action.setChecked(mesh_type == current)
                action.triggered.connect(
                    lambda _c=False, p=path: self.switch_surface_type(p))

        # Which shape is shown and what is painted on it are two questions
        underlay_menu = menu.addMenu("Underlay")
        for label, token in self.available_underlays():
            action = underlay_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.underlay == token)
            action.triggered.connect(lambda _c=False, k=token: self.set_underlay(k))

        menu.addSeparator()
        lock = menu.addAction("Lock zoom (mouse and touchpad)")
        lock.setCheckable(True)
        lock.setChecked(self.lock_zoom)
        lock.triggered.connect(lambda checked=False: self.set_lock_zoom(checked))
        zoom_menu = menu.addMenu("Zoom")
        zoom_menu.addAction("Zoom in").triggered.connect(lambda: self.zoom_by(1.2))
        zoom_menu.addAction("Zoom out").triggered.connect(lambda: self.zoom_by(1 / 1.2))
        zoom_menu.addAction("Reset view").triggered.connect(
            lambda: (self._fit_camera(), self._render()))

        menu.addAction(self.act_show_controls)
        menu.addAction("Save screenshot…").triggered.connect(self._save_screenshot_dialog)
        menu.addAction("Keyboard shortcuts…").triggered.connect(self.show_shortcut_help)
        menu.exec(self.vtk_widget.mapToGlobal(pos))

    def _choose_atlas(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose a surface atlas", str(Path(self.opts.mesh_left or '.').parent),
            "FreeSurfer annotation (*.annot);;All files (*)")
        if path:
            self.set_atlas(path)

    def _save_screenshot_dialog(self):
        """Ask where to write a PNG of the montage and save it."""
        start = str(Path(self.opts.mesh_left or '.').with_suffix('.png'))
        ask_and_save_png(self, start, self.save_png)

    #: Keys, and what they do, for the help dialog
    SHORTCUTS = (
        ("u / d / l / r", "rotate up, down, left, right (shift: 1°, ctrl: 180°)"),
        ("b", "flip the view"),
        ("o", "reset the view"),
        ("m", "go to the strongest vertex of the overlay"),
        ("+ / -", "zoom in and out (the mouse does not zoom, see the menu)"),
        ("← / →", "step through overlays (or meshes)"),
        ("g", "save a screenshot"),
        ("w / s", "wireframe / shaded"),
        ("h", "this list"),
        ("Ctrl/Cmd+D", "show or hide the control panel"),
    )

    def show_shortcut_help(self):
        """List the keys in a dialog — printing them helps nobody in an app."""
        show_shortcuts(
            self, self.SHORTCUTS,
            "<p>Click the surface to mark a vertex; right-click for the "
            "display settings. Dropping a surface or an overlay on the window "
            "opens it.</p>")

    # ---------- drag and drop ----------
    def dragEnterEvent(self, event):
        if any(self._droppable(url) for url in event.mimeData().urls()):
            event.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    #: What this window can open when it is dropped on
    DROP_SUFFIXES = ('.gii', '.annot', '.txt')

    @staticmethod
    def _droppable(url) -> bool:
        return droppable_url(url, Viewer.DROP_SUFFIXES)

    def dropEvent(self, event):
        """A dropped mesh replaces the surface, anything else becomes overlay."""
        paths = dropped_files(event, self.DROP_SUFFIXES)
        if not paths:
            return
        event.acceptProposedAction()
        self.open_paths(paths)

    def _already_shown(self, path: str) -> bool:
        """Whether *path* is the atlas, or a surface or overlay ←/→ steps through.

        Every surface given counts, not only the one on screen: macOS sends
        each of them again, and the second one used to replace the first —
        under the intensities mapped for the first, which then fit nothing.
        """
        return any(same_file(path, shown) for shown in (
            self.opts.mesh_left, self.atlas_path, self.opts.overlay,
            *(self.overlay_list or []), *(self.mesh_list or [])))

    def open_paths(self, paths: List[str]):
        """Show *paths*: a mesh replaces the surface, an .annot becomes the atlas.

        Shared by the drop handler and the documents macOS sends when a file is
        double-clicked while the viewer is running.  What is already displayed
        is left alone: macOS sends an open-document event for the files given
        on the command line as well, and reloading them would throw away the
        view the user has set up.
        """
        paths = [p for p in paths
                 if os.path.exists(p) and not self._already_shown(p)]
        if not paths:
            return
        meshes = [p for p in paths if is_gifti_mesh_file(p)]
        others = [p for p in paths if p not in meshes]
        if meshes:
            self.switch_surface_type(meshes[0])
        annots = [p for p in others if is_annotation_file(p)]
        overlays = [p for p in others if p not in annots]
        if annots:
            self.set_atlas(annots[0], colours=True)
        if overlays:
            self._set_overlay_list(overlays)

    def _set_overlay_list(self, paths: List[str], index: int = 0):
        """Make *paths* the overlays ←/→ steps through, and show one of them."""
        self.overlay_list = list(paths)
        self.current_overlay_index = index
        with self._batch_render():
            # Filling the combo would load every entry it selects on the way
            combo = self.ctrl.overlay_combo
            combo.blockSignals(True)
            try:
                combo.clear()
                for path in self.overlay_list:
                    combo.addItem(path)
                combo.setCurrentIndex(index)
            finally:
                combo.blockSignals(False)
            self._set_overlay_from_path(self.overlay_list[index])
            self._update_overlay_info()

    def _fit_camera(self):
        """Frame the whole scene, keeping the direction it is viewed from.

        ResetCamera only moves the camera and adjusts the scale, so a rotated
        montage stays as the user left it.
        """
        self.ren.ResetCamera()
        if self.is_flat_surface(self.poly_l):
            # ResetCamera fits the bounding sphere, which leaves a wide flat
            # map small in the middle of the window
            self._zoom_to_fit()
        elif getattr(self.opts, 'views', 6) != 6:
            # The sheets of four and two views are made for a small picture:
            # they fill it, above the colour bar when there is one.  (The
            # fixed zoom below is tuned to the six views in a wide window.)
            self._zoom_to_fit(bottom=COLORBAR_STRIP if self.opts.colorbar else 0.0)
        else:
            self.ren.GetActiveCamera().Zoom(2.0)
        self._capture_camera_state()

    def _zoom_to_fit(self, margin: float = 0.92, bottom: float = 0.0):
        """Zoom so the scene fills the window, whatever shape it has.

        Args:
            margin: Share of the window the scene may take.
            bottom: Share of the window's height kept free below the scene.
        """
        bounds = self.ren.ComputeVisiblePropBounds()
        width = bounds[1] - bounds[0]
        height = bounds[3] - bounds[2]
        if width <= 0 or height <= 0:
            return
        camera = self.ren.GetActiveCamera()
        window = self.rw.GetSize()
        aspect = (window[0] / window[1]) if window[1] else 1.0

        def visible() -> float:
            if camera.GetParallelProjection():
                return 2.0 * camera.GetParallelScale()
            return 2.0 * camera.GetDistance() * math.tan(
                math.radians(camera.GetViewAngle() / 2.0))

        visible_height = visible()
        visible_width = visible_height * aspect
        camera.Zoom(margin * min((1.0 - bottom) * visible_height / height,
                                 visible_width / width))
        if bottom > 0:
            # Lower the camera by half the strip: the scene moves up by that
            lift = 0.5 * bottom * visible()
            up = camera.GetViewUp()
            for get, put in ((camera.GetPosition, camera.SetPosition),
                             (camera.GetFocalPoint, camera.SetFocalPoint)):
                put(*[value - lift * axis for value, axis in zip(get(), up)])
        self.ren.ResetCameraClippingRange()

    def _mesh_title(self, path: str) -> str:
        """Window title for a surface, numbered when several were given."""
        name = self.opts.title or _title_from_path(path)
        meshes = getattr(self, 'mesh_list', None) or []
        if self.opts.title or len(meshes) < 2:
            return name
        return f"{name} ({self.current_mesh_index + 1}/{len(meshes)})"

    def _post_init_render(self):
        self.vtk_widget.Initialize()
        self.vtk_widget.setFocus()
        self._fit_camera()
        if not self.opts.overlay:
            if self._startup_atlas and self.atlas_path:
                # the annotation given on the command line is what is shown
                self.setWindowTitle(self.opts.title or _title_from_path(self.atlas_path))
            else:
                self.setWindowTitle(self._mesh_title(self.opts.mesh_left or ""))
        self._render()
        # Batch mode: -output writes the rendered view and terminates, so the
        # viewer can be scripted over many files without user interaction.
        if self.opts.output:
            QTimer.singleShot(0, self._save_and_quit)

    def _save_and_quit(self):
        """Write the screenshot requested via -output and close the application.

        When something it was asked for cannot be shown there is no picture, as
        with CAT_VolView, and the exit status is 1.
        """
        status = 0
        try:
            if self.failed:
                raise RuntimeError("not everything asked for could be shown")
            self._render()
            self.save_png(self.opts.output)
        except Exception as e:
            print(f"Failed to save {self.opts.output}: {e}", file=sys.stderr)
            status = 1
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.exit(status)
        else:  # pragma: no cover - only when run without an event loop
            sys.exit(status)


    # -- Control panel integration --
    def _build_control_panel(self):
        """Create the control panel, fill it, wire it and show the window.

        Four steps, each in its own method: the dock and its toggle, the
        current settings written into the widgets, the signal wiring, and
        the state the viewer starts in (panel visibility, shading, menus).
        """
        self._build_controls_dock()
        self._fill_control_panel()
        self._wire_control_panel()
        self._apply_startup_state()
        self._build_menus()

    def _build_controls_dock(self):
        """The docked panel itself, floating beside the window."""
        self.ctrl = ControlPanel(self)
        dock = QtWidgets.QDockWidget("Controls", self)
        dock.setObjectName("ControlsDock")
        dock.setWidget(self.ctrl)
        # Expose as attribute for any external references
        self.dock_controls = dock
    
        # Dock features: PyQt6 compatibility
        DockFeature = getattr(QtWidgets.QDockWidget, "DockWidgetFeature", QtWidgets.QDockWidget)
        dock.setFeatures(
            getattr(DockFeature, "DockWidgetMovable")
            | getattr(DockFeature, "DockWidgetFloatable")
            | getattr(DockFeature, "DockWidgetClosable")
        )
        dock.setAllowedAreas(DOCK_RIGHT | DOCK_LEFT)
        # Float by default so the dock does not affect the render view layout
        dock.setFloating(True)
        
        # Position the floating dock on the right side of the main window
        def position_dock():
            if dock.isFloating():
                main_geometry = self.geometry()
                dock_width = dock.sizeHint().width()
                dock_height = dock.sizeHint().height()
                dock_x = main_geometry.x() + main_geometry.width() - dock_width
                dock_y = main_geometry.y()
                dock.setGeometry(dock_x, dock_y, dock_width, dock_height)

        # Connect to show event to position the dock with a proper void-returning handler
        def _dock_show_event(event):
            # Call the base implementation correctly, then position
            QtWidgets.QDockWidget.showEvent(dock, event)
            position_dock()
        dock.showEvent = _dock_show_event

        self.addDockWidget(DOCK_RIGHT, dock)
    
        # ---------- local helpers (closures) ----------
        # programmatic toggle (menu/shortcut)
        def _toggle_controls_local(checked: bool):
            if checked == dock.isVisible():
                return
            # Show/hide the dock as a floating window (no layout shift)
            if checked:
                dock.setFloating(True)
                dock.show()
                position_dock()
            else:
                dock.hide()
            # Update status bar hint
            self._update_status_message(checked)
    
        self._toggle_controls = _toggle_controls_local
    
        # user-driven visibility change (dock close button / drag)
        def _on_vis_changed_local(visible: bool):
            # sync menu action
            if hasattr(self, "act_show_controls"):
                self.act_show_controls.blockSignals(True)
                self.act_show_controls.setChecked(visible)
                self.act_show_controls.blockSignals(False)
    
            # No window resizing needed - dock overlays on the right side
            # Update status bar hint
            self._update_status_message(visible)
    
        dock.visibilityChanged.connect(_on_vis_changed_local)
        # ----------------------------------------------
    
        # Seed values
        # kept for the start-state block, which shows the dock
        self._position_dock = position_dock

    def _fill_control_panel(self):
        """Show the settings the viewer started with in the widgets."""
        if self.overlay_range[1] > self.overlay_range[0]:
            self.ctrl.range_min.setValue(float(self.overlay_range[0]))
            self.ctrl.range_max.setValue(float(self.overlay_range[1]))
        if self.opts.clip[1] > self.opts.clip[0]:
            self.ctrl.clip_min.setValue(float(self.opts.clip[0]))
            self.ctrl.clip_max.setValue(float(self.opts.clip[1]))
        self.ctrl.bkg_min.setValue(float(self.range_bkg[0]))
        self.ctrl.bkg_max.setValue(float(self.range_bkg[1]))
        self.ctrl.opacity.setValue(int(self.opts.opacity * 100))
        # Populate overlay selector with current overlays and selection
        self.ctrl.overlay_combo.clear()
        self.ctrl.overlay_combo.addItems(self.overlay_list)
        if self.overlay_list:
            self.ctrl.overlay_combo.setCurrentIndex(0)
            self._update_overlay_info()
        else:
            self.ctrl.overlay_combo.setEditText("")
        # Initialize control states (ensure clean ASCII spaces for indentation)
        self.ctrl.cb_colorbar.setChecked(self.opts.colorbar)
        self.ctrl.set_threshold_visible(self._uses_logp_scale())
        self.ctrl.set_threshold_from_clip(self.opts.clip)
        self.ctrl.title_mode.setCurrentText(self.opts.title_mode)
        self.ctrl.cb_inverse.setChecked(self.opts.inverse)
        self.ctrl.cb_fix_scaling.setChecked(self.opts.fix_scaling)
        # Histogram toggle initial state (off)
        self.ctrl.cb_histogram.setChecked(False)
        # Initialize colormap selector based on self.opts.colormap
        self.ctrl.colormap.setCurrentIndex(COLORMAP_ORDER.index(self.opts.colormap))
        # Initialize discrete checkbox from self.opts (consider non-zero as on)
        if hasattr(self.ctrl, 'cb_discrete'):
            disc = int(getattr(self.opts, 'discrete', 0) or 0)
            self.ctrl.cb_discrete.setChecked(disc > 0)
        # Enable/disable overlay controls based on whether overlay is loaded
        has_overlay = bool((self.overlay_list or self.opts.overlay)
                           and self._overlay_scalars() is not None)
        self.ctrl.set_overlay_controls_enabled(has_overlay)
        # Ensure fix scaling checkbox state reflects current overlay count/availability
        self._enforce_fix_scaling_policy()
        # Signals
        # Removed reset button; reset available via keyboard 'o' or menu if needed

    def _wire_control_panel(self):
        """Connect every widget to what it changes, group by group."""
        self._wire_overlay_picker()
        self._wire_appearance()
        self._wire_ranges()
        self._wire_clip_and_threshold()

    def _wire_overlay_picker(self):
        """The overlay combo and the button beside it."""
        self.ctrl.overlay_btn.clicked.connect(self._pick_overlay)
        # Open NIfTI volume in orthogonal view window
        self.ctrl.volume_btn.clicked.connect(self._open_volume_dialog)
        # Auto-load overlay when selection changes
        self.ctrl.overlay_combo.currentIndexChanged.connect(self._on_overlay_combo_changed)
        # Auto-load overlay when edit text changes (Enter or focus leave)
        self.ctrl.overlay_combo.lineEdit().editingFinished.connect(self._on_overlay_combo_edited)
        # Colormap selection handler

    def _wire_appearance(self):
        """Colormap, discrete levels, opacity, colorbar, inversion, histogram."""
        def _on_colormap_changed(idx: int):
            self.opts.colormap = COLORMAP_ORDER[idx]
            self._recolour_overlay()
            self._render()
        self.ctrl.colormap.currentIndexChanged.connect(_on_colormap_changed)
        if hasattr(self.ctrl, 'cb_discrete'):
            def _on_discrete_toggled(checked: bool):
                self.opts.discrete = 16 if checked else 0
                self._recolour_overlay()
                self._render()
            self.ctrl.cb_discrete.toggled.connect(_on_discrete_toggled)

        # Live: overlay range (spin + slider)

    def _wire_ranges(self):
        """The overlay range and the range of the surface underneath."""
        def _on_overlay_range_changed():
            r0 = float(self.ctrl.range_min.value()); r1 = float(self.ctrl.range_max.value())
            if r1 > r0:
                self.overlay_range = [r0, r1]
                self._recolour_overlay()
                self._render()
        self.ctrl.range_min.valueChanged.connect(lambda _=None: _on_overlay_range_changed())
        self.ctrl.range_max.valueChanged.connect(lambda _=None: _on_overlay_range_changed())
        self.ctrl.range_slider_min.valueChanged.connect(lambda _=None: _on_overlay_range_changed())
        self.ctrl.range_slider_max.valueChanged.connect(lambda _=None: _on_overlay_range_changed())

        # Live: background range (spin + slider)
        def _on_bkg_range_changed():
            b0 = float(self.ctrl.bkg_min.value()); b1 = float(self.ctrl.bkg_max.value())
            if b1 > b0:
                self.range_bkg = [b0, b1]
                for actor in (getattr(self, 'actor_bkg_l', None), getattr(self, 'actor_bkg_r', None)):
                    if actor:
                        actor.GetMapper().SetScalarRange(self.range_bkg)
                self._render()
        self.ctrl.bkg_min.valueChanged.connect(lambda _=None: _on_bkg_range_changed())
        self.ctrl.bkg_max.valueChanged.connect(lambda _=None: _on_bkg_range_changed())
        self.ctrl.bkg_slider_min.valueChanged.connect(lambda _=None: _on_bkg_range_changed())
        self.ctrl.bkg_slider_max.valueChanged.connect(lambda _=None: _on_bkg_range_changed())

        # Live: opacity
        def _on_opacity_changed(val: int):
            self.opts.opacity = max(0.0, min(1.0, float(val)/100.0))
            self._recolour_overlay()
            self._render()
        self.ctrl.opacity.valueChanged.connect(_on_opacity_changed)

        # Live: colorbar toggle
        def _on_colorbar_toggled(checked: bool):
            self.opts.colorbar = bool(checked)
            # Ensure the actor exists and is up to date, then attach/detach
            self._ensure_colorbar()
            if checked:
                self._attach_colorbar()
            else:
                self._detach_colorbar()
            # The title only matters when the colorbar is visible
            self.ctrl.title_mode.setEnabled(checked and self.ctrl.cb_colorbar.isEnabled())
            self._render()
        self.ctrl.cb_colorbar.toggled.connect(_on_colorbar_toggled)

        # Live: title mode change
        def _on_title_mode_changed(_text: str):
            self.opts.title_mode = _text
            if self.opts.colorbar:
                self._ensure_colorbar()
                self._render()
        self.ctrl.title_mode.currentTextChanged.connect(_on_title_mode_changed)

        # Live: inverse toggle
        def _on_inverse_toggled(checked: bool):
            if bool(self.opts.inverse) == bool(checked):
                return
            self.opts.inverse = bool(checked)
            self._recolour_overlay()
            self._render()
        self.ctrl.cb_inverse.toggled.connect(_on_inverse_toggled)

        # Live: fix scaling toggle
        def _on_fix_scaling_toggled(checked: bool):
            self.opts.fix_scaling = bool(checked)
            if self.opts.fix_scaling:
                # capture current as fixed
                self.fixed_overlay_range = list(self.overlay_range)
            else:
                # recompute from current data
                if self.scal_l is not None:
                    r = [0.0, 0.0]
                    self.poly_l.GetScalarRange(r)
                    self.overlay_range = [float(r[0]), float(r[1])] if r[1] > r[0] else self.overlay_range
            self._show_overlay_range()
            self._recolour_overlay()
            self._render()
        self.ctrl.cb_fix_scaling.toggled.connect(_on_fix_scaling_toggled)

        # Live: histogram toggle
        def _on_histogram_toggled(checked: bool):
            self._toggle_histogram(checked)
        self.ctrl.cb_histogram.toggled.connect(_on_histogram_toggled)

        # Live-ish: clip window — apply on slider release or editing finished

    def _wire_clip_and_threshold(self):
        """The clip window and the p-value thresholds that set it."""
        def _apply_clip_live():
            c0 = float(self.ctrl.clip_min.value()); c1 = float(self.ctrl.clip_max.value())
            # Treat (0,0) as disabled, same convention as _apply_controls
            self.opts.clip = (c0, c1) if c1 > c0 else (0.0, 0.0)
            # The colours span from the threshold to the maximum, so moving the
            # threshold moves the lower end with it, the way cat_surf_results
            # sets clim right after clip.  A range the user asked for is kept.
            self._rescale_overlay_to_clip()
            self._recolour_overlay()
            # Keep the threshold entry in sync when the clip is edited by hand
            self.ctrl.set_threshold_from_clip(self.opts.clip)
            self._render()
        self.ctrl.clip_slider_min.sliderReleased.connect(_apply_clip_live)
        self.ctrl.clip_slider_max.sliderReleased.connect(_apply_clip_live)
        self.ctrl.clip_min.editingFinished.connect(_apply_clip_live)
        self.ctrl.clip_max.editingFinished.connect(_apply_clip_live)

        # Threshold for -log10(p) overlays: hides everything below it, which is
        # the clip window the spin boxes above show
        def _on_threshold_changed(index: int):
            value = LOGP_THRESHOLDS[index][1]
            self.ctrl.clip_min.blockSignals(True); self.ctrl.clip_max.blockSignals(True)
            self.ctrl.clip_min.setValue(-value)
            self.ctrl.clip_max.setValue(value)
            self.ctrl.clip_min.blockSignals(False); self.ctrl.clip_max.blockSignals(False)
            self.ctrl._spin_to_slider('clip', 'min', -value)
            self.ctrl._spin_to_slider('clip', 'max', value)
            _apply_clip_live()
        self.ctrl.threshold.currentIndexChanged.connect(_on_threshold_changed)
    

    def _apply_startup_state(self):
        """Panel visibility, the readout, drops and the initial shading."""
        # Start state based on CLI flag --panel (default hidden)
        if self.opts.panel:
            self.dock_controls.setFloating(True)
            self.dock_controls.show()
            self._position_dock()
        else:
            self.dock_controls.hide()
        # Initial status hint, next to the readout for the marked vertex
        self._build_pick_label()
        self.setAcceptDrops(True)      # a dropped surface or overlay opens
        self._update_status_message(self.opts.panel)

        # Shade the surface the way the menu would, so switching surface or
        # underlay later changes only what was asked for.  A background given
        # with -bkg is the user's own and stays as it is.
        if not self.opts.overlay_bkg:
            self.set_underlay(self.underlay)
        if self._startup_atlas:
            self.set_atlas(self._startup_atlas, colours=True)

        # Initialize slider bounds from current data
        self._update_slider_bounds()
    

    def _build_menus(self):
        """Menu bar, the Ctrl/Cmd+D shortcut and a volume given on the CLI."""
        # View menu + keyboard shortcut
        menubar = self.menuBar()
        menu = menubar.addMenu("View")
        act = QAction("Show Controls", self)
        act.setCheckable(True)
        act.setChecked(self.opts.panel)
        # No direct shortcut on the QAction — QShortcuts handle the key bindings reliably
        act.triggered.connect(self._toggle_controls)
        menu.addAction(act)
        # Register action with the window so its shortcut is active
        self.addAction(act)
        self.act_show_controls = act
        # Volume menu: open a 3D NIfTI in a separate orthogonal view window
        vol_menu = menubar.addMenu("Volume")
        act_open_vol = QAction("Open NIfTI…", self)
        act_open_vol.triggered.connect(self._open_volume_dialog)
        vol_menu.addAction(act_open_vol)
        # How the volume is read onto a surface without an overlay
        sampling_menu = vol_menu.addMenu("Sampling on the surface")
        sampling_group = QActionGroup(self)
        for key, (label, *_grid) in VOL2SURF_SAMPLING.items():
            action = sampling_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(key == self.opts.sampling)
            sampling_group.addAction(action)
            action.triggered.connect(lambda _c=False, k=key: self.set_sampling(k))

        # Add a single QShortcut on the main window (Ctrl+D -> mapped to Cmd+D on macOS)
        self._dock_shortcut = QShortcut(QKeySequence("Ctrl+D"), self)
        self._dock_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._dock_shortcut.activated.connect(
            lambda: self._toggle_controls(not self.dock_controls.isVisible()))

        # Auto-open volume if provided via CLI
        if self.opts.volume:
            self._open_volume(self.opts.volume)

    # ---------- what is under the cursor ----------
    def _pick_value(self, side: int, vertex: int) -> Optional[float]:
        """Overlay value of a vertex, or None when there is no overlay."""
        scalars = self.scal_r if side == 1 else self.scal_l
        if scalars is None or vertex is None:
            return None
        if vertex >= scalars.GetNumberOfTuples():
            return None
        return float(scalars.GetTuple1(int(vertex)))

    def set_atlas(self, path: Optional[str], colours: Optional[bool] = None):
        """Name the region under the cursor using the annotation *path*.

        The right hemisphere is taken from the matching file next to it.  An
        atlas only fits a mesh with the same number of vertices, so a mismatch
        is reported rather than silently naming the wrong region.  None
        switches the lookup off.  *colours* paints the regions in the colours
        of the annotation (True) or not (False); None keeps the current choice.
        """
        if colours is not None:
            self.atlas_colours = bool(colours)
        self._atlas = None
        self.atlas_path = None
        if not path:
            if self.show_borders:
                self._build_border_actors()
                self._build_montage()
            self._apply_atlas_colours()
            self._render()
            self._update_pick_label()
            return
        try:
            templates.ensure(path)  # one of T1Prep's may not be here yet
            own, names = read_annotation(path)
            region_colours = read_annotation_colours(path)
            other_labels = None
            other = _hemi_counterpart(Path(path))
            if other is not None and other.exists():
                other_labels, _ = read_annotation(str(other))
            # An rh.* file names the right hemisphere, whichever of the two was
            # chosen: putting it on the left surface would draw every region in
            # the wrong place
            left, right = order_by_hemisphere(path, own, other_labels)
            labels = {0: left}
            if right is not None:
                labels[1] = right
        except RuntimeError as exc:
            self._warn("Atlas", str(exc))
            self._apply_atlas_colours()
            self._update_pick_label()
            return

        for side, poly in ((0, self.poly_l), (1, self.poly_r)):
            if poly is None or side not in labels:
                continue
            if poly.GetNumberOfPoints() != len(labels[side]):
                self._warn(
                    "Atlas",
                    f"{os.path.basename(path)} has {len(labels[side])} vertices, "
                    f"the surface {poly.GetNumberOfPoints()} — they do not match.")
                self._apply_atlas_colours()
                self._update_pick_label()
                return
        stem = os.path.basename(path)
        if stem.startswith(('lh.', 'rh.')):
            stem = stem[3:]
        self._atlas = {'labels': labels, 'names': names, 'colours': region_colours,
                       'name': stem[:-len('.annot')] if stem.endswith('.annot') else stem}
        self.atlas_path = path
        if self.show_borders:
            self._build_border_actors()
            self._build_montage()
        self._apply_atlas_colours()
        self._render()
        self._update_pick_label()

    def set_atlas_colours(self, visible: bool):
        """Show or hide the regions of the atlas in their own colours."""
        self.atlas_colours = bool(visible)
        self._apply_atlas_colours()
        self._render()

    #: Name of the per-vertex array that holds the atlas colours
    ATLAS_COLOUR_ARRAY = 'atlas_colours'

    def _apply_atlas_colours(self):
        """Paint the atlas regions in the colours of the annotation, or stop.

        The colours go into an array of their own and the underlay is drawn
        with it, so its shading values stay untouched and come back when the
        colours are switched off.  Their brightness follows the shading as it
        is shown, so the folds stay visible, as in cat_surf_render; vertices
        outside every region keep their grey.
        """
        atlas = self._atlas if self.atlas_colours else None
        plain = self.underlay is None
        for side, output, actor in ((0, getattr(self, 'curv_l_out', None),
                                     getattr(self, 'actor_bkg_l', None)),
                                    (1, getattr(self, 'curv_r_out', None),
                                     getattr(self, 'actor_bkg_r', None))):
            if output is None or actor is None:
                continue
            mapper = actor.GetMapper()
            labels = atlas['labels'].get(side) if atlas else None
            if labels is None or len(labels) != output.GetNumberOfPoints():
                output.GetPointData().RemoveArray(self.ATLAS_COLOUR_ARRAY)
                mapper.SetScalarModeToDefault()
                mapper.SetColorModeToDefault()
                if plain:
                    mapper.ScalarVisibilityOff()    # as _apply_underlay leaves it
                continue
            # The grey every vertex is shown with now: the shading through the
            # linear grey table of the underlay, or one grey without shading
            scalars = output.GetPointData().GetScalars()
            low, high = mapper.GetScalarRange()
            if plain or scalars is None or scalars.GetNumberOfComponents() != 1 or high <= low:
                grey = np.full(len(labels), 0.55)
            else:
                grey = np.clip((vtk_to_numpy(scalars).astype(float) - low) / (high - low), 0.0, 1.0)
            # gyri (light grey) in the full colour, sulci darker
            brightness = 1.0 if plain else np.clip(0.65 + 0.7 * (grey - UNDERLAY_GREYS[0]), 0.45, 1.0)
            colours = atlas['colours']
            labelled = (labels >= 0) & (labels < len(colours))
            rgb = np.repeat(grey[:, None], 3, axis=1)
            rgb[labelled] = (colours[labels[labelled]]
                             * np.broadcast_to(brightness, grey.shape)[labelled, None])
            array = numpy_to_vtk(np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8), deep=True)
            array.SetName(self.ATLAS_COLOUR_ARRAY)
            output.GetPointData().RemoveArray(self.ATLAS_COLOUR_ARRAY)
            output.GetPointData().AddArray(array)
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(self.ATLAS_COLOUR_ARRAY)
            mapper.SetColorModeToDirectScalars()
            mapper.ScalarVisibilityOn()

    def set_atlas_borders(self, visible: bool):
        """Show or hide the boundaries between the regions of the atlas."""
        self.show_borders = bool(visible)
        self._build_border_actors()
        self._build_montage()
        self._render()

    def _build_border_actors(self):
        """One actor per hemisphere holding the atlas boundaries."""
        for attribute in ('actor_border_l', 'actor_border_r'):
            setattr(self, attribute, None)
        if not (self.show_borders and self._atlas):
            return
        for side, poly, attribute in ((0, self.poly_l, 'actor_border_l'),
                                      (1, self.poly_r, 'actor_border_r')):
            labels = self._atlas['labels'].get(side)
            if poly is None or labels is None:
                continue
            border = atlas_border_lines(poly, labels)
            if border.GetNumberOfLines() == 0:
                continue
            mapper = vtkPolyDataMapper()
            mapper.SetInputData(border)
            mapper.ScalarVisibilityOff()
            # Just enough bias to win against the surface the lines lie on.
            # VTK's default for lines (-66000) is far larger and lets the
            # borders inside the sulci show through the gyri in front of them,
            # which fills the view with lines cat_surf_results does not draw.
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0.0, -1.0)
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(0.0, 0.0, 0.0)   # black, as in CAT12
            actor.GetProperty().SetLineWidth(2.0)
            actor.GetProperty().SetLighting(False)
            setattr(self, attribute, actor)

    def _atlas_region(self, side: int, vertex: int) -> Optional[str]:
        """Region name of the selected atlas at a vertex, if any."""
        if not self._atlas or vertex is None:
            return None
        labels = self._atlas['labels'].get(side)
        if labels is None or vertex >= len(labels):
            return None
        index = int(labels[vertex])
        if index < 0 or index >= len(self._atlas['names']):
            return None
        name = self._atlas['names'][index]
        return None if name.lower() in ('unknown', '???', 'none', '') else name

    def _pick_text(self) -> str:
        """The line describing the marked vertex."""
        if not getattr(self, '_cursor_vertex', None):
            return ""
        side, vertex = self._cursor_vertex
        poly = self.poly_r if side == 1 else self.poly_l
        if poly is None or vertex >= poly.GetNumberOfPoints():
            return ""
        shift = getattr(self, '_y_shift_r' if side == 1 else '_y_shift_l', 0.0)
        x, y, z = poly.GetPoint(int(vertex))
        parts = [f"{'rh' if side == 1 else 'lh'} vertex {int(vertex)}",
                 f"({x:.1f}, {y - float(shift):.1f}, {z:.1f}) mm"]
        value = self._pick_value(side, vertex)
        if value is not None:
            parts.append(f"value {value:g}")
            if self._uses_logp_scale():
                parts.append(f"p {format_p_value_label(value)}")
        region = self._atlas_region(side, vertex)
        if self._atlas:
            parts.append(f"{self._atlas['name']}: {region or '-'}")
        return "    ".join(parts)

    def _update_pick_label(self):
        """Put the description of the marked vertex into the status bar."""
        label = getattr(self, '_pick_label', None)
        if label is not None:
            label.setText(self._pick_text())

    def go_to_peak(self):
        """Mark the strongest vertex of the overlay and say where it is.

        The peak of a statistical map is the first thing to look at, and
        rotating a surface until it appears is no way to find it.
        """
        best = None    # (|value|, side, vertex)
        for side, scalars in ((0, self.scal_l), (1, self.scal_r)):
            if scalars is None:
                continue
            values = np.abs(vtk_to_numpy(scalars).astype(float))
            if values.size == 0:
                continue
            vertex = int(np.nanargmax(values))
            if best is None or values[vertex] > best[0]:
                best = (float(values[vertex]), side, vertex)
        if best is None:
            self.statusBar().showMessage("No overlay to find a peak in", 4000)
            return None
        _magnitude, side, vertex = best
        poly = self.poly_r if side == 1 else self.poly_l
        shift = getattr(self, '_y_shift_r' if side == 1 else '_y_shift_l', 0.0)
        x, y, z = poly.GetPoint(vertex)
        mm = (x, y - float(shift), z)
        self._set_surface_cursor(mm)
        self._broadcast_world_pick(mm)
        return mm

    def _build_pick_label(self):
        """The readout for the marked vertex, in the status bar.

        A permanent widget, because showMessage() hides the ordinary ones and
        the hints would otherwise wipe out what was just picked.
        """
        self._pick_label = QtWidgets.QLabel("")
        self._pick_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)   # copy a coordinate
        self.statusBar().addPermanentWidget(self._pick_label)

    def _rescale_overlay_to_clip(self):
        """Recompute the value range after the clip window changed.

        Unless the range was given on the command line or is held fixed across
        overlays: then it is the user's, and the clip only hides values.
        """
        if getattr(self, '_user_set_range', False) or self.opts.fix_scaling:
            return
        scaled = self._auto_overlay_range()
        if scaled is None or not scaled[1] > scaled[0]:
            return
        self.overlay_range = list(scaled)
        if hasattr(self, 'ctrl'):
            self.ctrl.set_overlay_bounds(*self.overlay_range)
            self._show_overlay_range()

    def _show_overlay_range(self):
        """Put ``overlay_range`` into the spin boxes and sliders of the panel.

        Quietly: each box reports a change on its own, and the first of the
        two was taken together with the other's old value — the maximum of
        the previous overlay — which the new overlay then kept as its range.
        """
        if not hasattr(self, 'ctrl') or not self.overlay_range[1] > self.overlay_range[0]:
            return
        for widget, value in ((self.ctrl.range_min, self.overlay_range[0]),
                              (self.ctrl.range_max, self.overlay_range[1])):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)
        self.ctrl._spin_to_slider('overlay', 'min', float(self.overlay_range[0]))
        self.ctrl._spin_to_slider('overlay', 'max', float(self.overlay_range[1]))

    def _auto_overlay_range(self) -> Optional[Tuple[float, float]]:
        """The default range for the overlay now loaded, both hemispheres.

        Intensities of one volume are scaled over every surface they were
        mapped onto, or the pial and the white surface would come out in the
        same colours whatever they read.
        """
        if self.is_mapped(self.opts.overlay):
            values = [part for pair in self._mapped.values()
                      for part in pair if part is not None]
        else:
            values = [vtk_to_numpy(scalars).astype(float)
                      for scalars in (self.scal_l, self.scal_r)
                      if scalars is not None]
        if not values:
            return None
        clip = tuple(self.opts.clip or (0.0, -1.0))
        threshold = float(clip[1]) if clip[1] > clip[0] else 0.0
        return default_overlay_range(np.concatenate(values), threshold,
                                     self._uses_logp_scale())

    # ---------- underlay ----------
    #: What can be shaded under the overlay, as (label, file token).  The
    #: files sit next to the surface: lh.mc.* is the mean curvature,
    #: lh.sqrtsulc.* the sulcal depth, as in cat_surf_results.
    UNDERLAYS = (("Mean curvature", "mc"),
                 ("Sulcal depth", "sqrtsulc"),
                 ("None", None))

    def _underlay_file(self, token: str) -> Optional[Path]:
        """``lh.<token>.<rest>`` next to the current surface, if it exists."""
        current = self.opts.mesh_left
        if not current or not token:
            return None
        return sibling_file(current, token)

    def available_underlays(self) -> List[Tuple[str, Optional[str]]]:
        """The shading options that can actually be shown.

        Mean curvature is always there — it is computed from the surface when
        no file sits next to it — the rest only with their file.
        """
        offered = []
        for label, token in self.UNDERLAYS:
            if token in (None, 'mc') or self._underlay_file(token) is not None:
                offered.append((label, token))
        return offered

    def set_underlay(self, token: Optional[str]):
        """Shade the surface with *token* ('mc', 'sqrtsulc' or None for plain).

        Separate from the surface itself: which shape is shown and what is
        painted on it are two questions, as in cat_surf_results.
        """
        self.underlay = token
        self.bkg_scalar_l = self.bkg_scalar_r = None
        if token:
            path = self._underlay_file(token)
            if path is not None:
                try:
                    self.bkg_scalar_l = read_scalars(str(path))
                    other = _hemi_counterpart(path)
                    if other is not None and other.exists():
                        self.bkg_scalar_l, self.bkg_scalar_r = order_by_hemisphere(
                            str(path), self.bkg_scalar_l, read_scalars(str(other)))
                except Exception as exc:
                    # Not a failure of the call: the curvature is computed then
                    self._warn("Underlay", f"Cannot read {path.name}:\n{exc}", failed=False)
                    self.bkg_scalar_l = self.bkg_scalar_r = None
        self._apply_underlay()

    @staticmethod
    def shade_from_curvature(values, invert: bool = False) -> "np.ndarray":
        """Turn curvature (or depth) into the grey level CAT12 shades with.

        The mapping of ``cat_surf_results.m``: a signed square root, which
        pulls in the long tails that otherwise make the surface all black and
        white, then normalised into a light band.  Sulcal depth has no negative
        side and is inverted, so its sulci go dark like the curvature ones.

        The square root alone is not enough for a curvature computed on the
        mesh, as it is whenever no ``mc`` file sits next to the surface: a few
        hundred nearly degenerate triangles reach a thousand times the
        curvature of the folds — one of these surfaces peaks at 700000 against
        folds of ±1 — and normalising to those spends the whole grey band on
        them.  Every fold then falls inside a hundredth of a grey level, which
        is what made surfaces come out an even bright grey with no sulci in
        it, at a brightness that differed from subject to subject because the
        largest spike did.  The band is therefore spread over
        ``UNDERLAY_PERCENTILES`` of the values and the rest saturates.

        Args:
            values: One curvature or depth value per vertex.
            invert: Flip the greys (sulcal depth).

        Returns:
            Grey levels inside :data:`UNDERLAY_GREYS`.
        """
        shaded = np.asarray(values, dtype=float).copy()
        negative = shaded < 0
        positive = shaded > 0
        shaded[negative] = -np.sqrt(-shaded[negative])
        shaded[positive] = np.sqrt(shaded[positive])
        low, high = UNDERLAY_GREYS
        middle = np.full(shaded.shape, 0.5 * (low + high))
        finite = shaded[np.isfinite(shaded)]
        if finite.size == 0:
            return middle
        first, last = (float(bound) for bound in
                       np.percentile(finite, UNDERLAY_PERCENTILES))
        if last <= first:       # flat, or all of it inside the percentiles
            first, last = float(finite.min()), float(finite.max())
        if last <= first:       # one value: no relief to show
            return middle
        shaded = np.clip(np.where(np.isfinite(shaded), shaded, first), first, last)
        shaded -= first
        shaded /= last - first
        if invert:
            shaded = 1.0 - shaded
        # Matlab draws these greys as they are; here they go through a light
        # that adds its own contrast, so they are kept inside a band instead
        # of spanning black to white
        return low + shaded * (high - low)

    def _folded_curvature(self) -> List[Optional["np.ndarray"]]:
        """Mean curvature of the folded surface, whatever surface is shown.

        An inflated or flattened surface is smooth by construction, so its own
        curvature carries no relief.  cat_surf_results shades every surface
        with the curvature of the folded one, which the shared vertices make
        possible — so that is what is computed here, from the central sibling
        when the displayed surface is not it.
        """
        source = [self.poly_l, self.poly_r]
        if self.current_surface_type() in ('inflated', 'patch'):
            siblings = dict(self.available_surface_types())
            central = siblings.get('central') or siblings.get(FOLDED_FALLBACK)
            if central:
                cached = getattr(self, '_folded_meshes', None) or {}
                if central not in cached:
                    try:
                        cached[central] = read_mesh_pair(central)
                    except Exception as exc:
                        note(f"shaded without the folds, {central} cannot be read: {exc}")
                        cached[central] = (None, None)
                    self._folded_meshes = cached
                left, right = cached[central]
                if left is not None:
                    source = [left, right]

        values: List[Optional["np.ndarray"]] = []
        filters = (getattr(self, 'curv_l', None), getattr(self, 'curv_r', None))
        for poly, shown, own in zip(source, (self.poly_l, self.poly_r), filters):
            if poly is None or shown is None:
                values.append(None)
                continue
            if poly.GetNumberOfPoints() != shown.GetNumberOfPoints():
                poly = shown          # not the same subject: use what is shown
            if poly is shown and Viewer._holds_curvature(own, shown):
                # The surface that is shown is the folded one, and its
                # curvature is what the viewer computed when it loaded it
                values.append(vtk_to_numpy(
                    own.GetOutput().GetPointData().GetScalars()).astype(float))
                continue
            values.append(vtk_to_numpy(
                Viewer._curvature(poly)[1].GetPointData().GetScalars()).astype(float))
        return values

    @staticmethod
    def _holds_curvature(filt, poly) -> bool:
        """Whether the output of the curvature filter *filt* still carries the
        curvature of *poly*.

        It does until a shading is written over it or the shape of the surface
        changes.  The shape, not the surface as a whole: an overlay attached
        to the surface makes it "modified" as far as VTK is concerned, and the
        curvature does not depend on it.
        """
        if filt is None or poly is None or filt.GetInput() is not poly:
            return False
        output, points, cells = filt.GetOutput(), poly.GetPoints(), poly.GetPolys()
        if output is None or points is None or cells is None:
            return False
        if filt.GetMTime() < max(points.GetMTime(), cells.GetMTime()):
            return False
        scalars = output.GetPointData().GetScalars()
        return (scalars is not None and scalars.GetName() == CURVATURE_ARRAY
                and scalars.GetNumberOfTuples() == poly.GetNumberOfPoints())

    def _apply_underlay(self):
        """Put the current shading on the surface and rescale its colours."""
        # Recompute the curvature where the previous shading overwrote it.
        # (It used to be recomputed in any case, and once more for the
        # shading: three times for a surface that had just been loaded.)
        for filt, poly in ((getattr(self, 'curv_l', None), self.poly_l),
                           (getattr(self, 'curv_r', None), self.poly_r)):
            if (filt is not None and poly is not None
                    and not Viewer._holds_curvature(filt, poly)):
                filt.SetInputData(poly)
                filt.Modified()
                filt.Update()
        self.curv_l_out = self.curv_l.GetOutput() if getattr(self, 'curv_l', None) else None
        self.curv_r_out = (self.curv_r.GetOutput()
                           if getattr(self, 'curv_r', None) is not None else None)
        # Both hemispheres are shaded on one scale, or they would not match
        computed = None
        raw = []
        for index, (output, scalars) in enumerate(
                ((self.curv_l_out, self.bkg_scalar_l),
                 (self.curv_r_out, self.bkg_scalar_r))):
            if output is None:
                raw.append(None)
                continue
            if scalars is not None and scalars.GetNumberOfTuples() == output.GetNumberOfPoints():
                raw.append(vtk_to_numpy(scalars).astype(float))
                continue
            # No file for this shading: take the curvature of the folded surface
            if computed is None:
                computed = self._folded_curvature()
            values = computed[index] if index < len(computed) else None
            if values is not None and len(values) != output.GetNumberOfPoints():
                values = None
            if values is not None:
                # Averaged over the neighbourhood, as CAT does: the curvature
                # of single triangles makes the shading speckled
                values = smooth_on_mesh(values, output, CURVATURE_SMOOTHING)
            raw.append(values)
        present = [values for values in raw if values is not None]
        if present:
            shaded = self.shade_from_curvature(
                np.concatenate(present), invert=(self.underlay == 'sqrtsulc'))
            at = 0
            for output, values in zip((self.curv_l_out, self.curv_r_out), raw):
                if output is None or values is None:
                    continue
                part = numpy_to_vtk(shaded[at:at + len(values)], deep=True)
                part.SetName('shading')
                output.GetPointData().SetScalars(part)
                at += len(values)

        plain = self.underlay is None
        for actor, output in ((getattr(self, 'actor_bkg_l', None), self.curv_l_out),
                              (getattr(self, 'actor_bkg_r', None), self.curv_r_out)):
            if actor is None or output is None:
                continue
            mapper = actor.GetMapper()
            mapper.SetInputData(output)
            # Nothing to shade with: an even mid-grey, so the overlay stands
            # alone.  cat_surf_results uses 0.5 and turns the lighting off,
            # which is what keeps it grey — lit, that value washes out white.
            if plain:
                mapper.ScalarVisibilityOff()
                actor.GetProperty().SetColor(*UNDERLAY_PLAIN_GREY)
                actor.GetProperty().SetLighting(False)
            else:
                mapper.ScalarVisibilityOn()
                actor.GetProperty().SetLighting(True)

        if not plain and self.curv_l_out is not None:
            # shade_from_curvature() already produced grey levels
            self.range_bkg = [0.0, 1.0]
            self.lut_bkg.SetTableRange(self.range_bkg)
            for actor in (getattr(self, 'actor_bkg_l', None),
                          getattr(self, 'actor_bkg_r', None)):
                if actor is not None:
                    actor.GetMapper().SetScalarRange(self.range_bkg)
            if hasattr(self, 'ctrl'):
                self.ctrl.set_bkg_bounds(self.range_bkg[0], self.range_bkg[1])
                for widget, value in ((self.ctrl.bkg_min, self.range_bkg[0]),
                                      (self.ctrl.bkg_max, self.range_bkg[1])):
                    widget.blockSignals(True)
                    widget.setValue(value)
                    widget.blockSignals(False)
        # The atlas colours follow the shading they are drawn with
        self._apply_atlas_colours()
        # The montage clones carry copies of the actors
        self._build_montage()
        self._render()

    # ---------- zoom ----------
    def set_lock_zoom(self, locked: bool):
        """Whether the mouse or trackpad may change the zoom.

        Switching it on also ends a zoom drag that lost its button release, so
        the view stops following the mouse.
        """
        self.lock_zoom = bool(locked)
        if self.lock_zoom:
            self.iren.GetInteractorStyle().EndDolly()   # a no-op unless a drag is still running

    def zoom_by(self, factor: float):
        """Zoom the view, which is what the mouse is no longer allowed to do."""
        camera = self.ren.GetActiveCamera()
        camera.Zoom(float(factor))
        self.ren.ResetCameraClippingRange()
        self._render()

    # ---------- surface type ----------
    def available_surface_types(self) -> List[Tuple[str, str]]:
        """Sibling surfaces of the current one, as (type, path) pairs.

        ``lh.central.sub-01.gii`` has ``lh.inflated.sub-01.gii`` next to it;
        results buried in a sulcus only become visible on the inflated one, so
        being able to switch without restarting is worth the lookup.

        Only the surfaces worth switching to are offered, and only when the
        file really holds a mesh: ``lh.mc.*`` and ``lh.sqrtsulc.*`` sit next to
        them with the same naming and hold scalars, not geometry.

        A FreeSurfer subject (``lh.pial``, ``lh.inflated``) has no central
        surface; its pial surface is offered in that place.
        """
        current = self.opts.mesh_left
        if not current:
            return []
        path = Path(current)
        parts = path.name.split('.')
        kinds = SWITCHABLE_SURFACES + (FOLDED_FALLBACK,)
        found: List[Tuple[str, str]] = []
        for index, part in enumerate(parts):
            if part not in kinds:
                continue
            for mesh_type in kinds:
                candidate = list(parts)
                candidate[index] = mesh_type
                sibling = path.with_name('.'.join(candidate))
                if sibling.exists() and is_gifti_mesh_file(str(sibling)):
                    found.append((mesh_type, str(sibling)))
            # pial only stands in for a missing central surface
            if part != FOLDED_FALLBACK and any(t == 'central' for t, _ in found):
                found = [f for f in found if f[0] != FOLDED_FALLBACK]
            break
        return found

    def current_surface_type(self) -> Optional[str]:
        """Which of those the viewer is showing."""
        for part in Path(self.opts.mesh_left or '').name.split('.'):
            if part in SWITCHABLE_SURFACES or part == FOLDED_FALLBACK:
                return part
        return None

    def switch_surface_type(self, path: str):
        """Show another surface of the same subject, keeping the overlay."""
        try:
            with self._batch_render():
                self._switch_mesh(path)
                self.opts.mesh_left = path
                self._update_pick_label()
        except Exception as exc:
            self._warn("Surface", f"Cannot show {os.path.basename(str(path))}:\n{exc}")

    # ---------- clusters ----------
    def _default_cluster_threshold(self) -> float:
        """Where to cut the map when the table is opened.

        The clip window if one is set — that is the threshold already being
        looked at — otherwise p<0.05 for a -log10(p) map, and half the range
        for anything else.
        """
        clip = tuple(self.opts.clip or (0.0, -1.0))
        if clip[1] > clip[0]:
            return float(clip[1])
        if self._uses_logp_scale():
            return float(LOG10_P005)
        low, high = self.overlay_range
        return float(low + 0.5 * (high - low)) if high > low else 0.0

    def collect_clusters(self, threshold: float, min_area: float = 0.0) -> List[dict]:
        """Clusters of both hemispheres, largest peak first."""
        found: List[dict] = []
        for side, poly, scalars in ((0, self.poly_l, self.scal_l),
                                    (1, self.poly_r, self.scal_r)):
            if poly is None or scalars is None:
                continue
            values = vtk_to_numpy(scalars).astype(float)
            if values.size != poly.GetNumberOfPoints():
                continue
            shift = getattr(self, '_y_shift_r' if side == 1 else '_y_shift_l', 0.0)
            for cluster in find_surface_clusters(poly, values, threshold, min_area):
                x, y, z = poly.GetPoint(cluster['peak_vertex'])
                cluster['side'] = side
                cluster['hemi'] = 'rh' if side == 1 else 'lh'
                cluster['mm'] = (x, y - float(shift), z)
                cluster['region'] = self._atlas_region(side, cluster['peak_vertex'])
                found.append(cluster)
        found.sort(key=lambda c: abs(c['peak_value']), reverse=True)
        return found

    def go_to_cluster(self, cluster: dict):
        """Mark the peak of *cluster* on the surface and in a linked volume."""
        self._set_surface_cursor(cluster['mm'])
        self._broadcast_world_pick(cluster['mm'])

    def show_cluster_table(self):
        """Open (or raise) the table of suprathreshold clusters."""
        if self.scal_l is None and self.scal_r is None:
            QtWidgets.QMessageBox.information(
                self, "Clusters", "There is no overlay to find clusters in.")
            return None
        table = getattr(self, '_cluster_table', None)
        if table is None:
            table = ClusterTableDialog(self, parent=self)
            self._cluster_table = table
        else:
            table.refresh()
        table.show()
        table.raise_()
        return table

    def _update_status_message(self, controls_visible: bool):
        """Show a small hint about the controls shortcut in the window status bar."""
        sb = self.statusBar()
        shortcut_hint = "Ctrl/Cmd+D"
        if controls_visible:
            sb.showMessage(f"Controls visible — press {shortcut_hint} to hide")
        else:
            sb.showMessage(f"Controls hidden — press {shortcut_hint} to show")
        # Single application-wide shortcut should suffice

    def _pressed_key(self) -> Optional[str]:
        """The key the interactor is reporting, or None."""
        return self.iren.GetKeySym()

    def _handle_key(self, sym: Optional[str]):
        if not sym:
            return
        # Normalize special names
        # sym can be like 'Left', 'Right', or single letters
        camera: vtkCamera = self.ren.GetActiveCamera()
        shift = self.iren.GetShiftKey(); ctrl = self.iren.GetControlKey()
        def do_render(): self.ren.ResetCameraClippingRange(); self._render()
        s = str(sym)
        # Overlay navigation
        if s == 'Left':
            if len(self.overlay_list) > 1:
                self._prev_overlay(); return
            if (not self.opts.overlay) and len(self.mesh_list) > 1:
                self._prev_mesh(); return
            return
        if s == 'Right':
            if len(self.overlay_list) > 1:
                self._next_overlay(); return
            if (not self.opts.overlay) and len(self.mesh_list) > 1:
                self._next_mesh(); return
            return
        if s in ('q','Q'):
            self.close()
            QtWidgets.QApplication.instance().quit()
            return
        # Camera/control keys (accept both upper/lower)
        if s in ('u','U'):
            camera.Elevation(180 if ctrl else (1.0 if shift else 45.0)); camera.OrthogonalizeViewUp(); do_render(); return
        if s in ('d','D'):
            camera.Elevation(-180 if ctrl else (-1.0 if shift else -45.0)); camera.OrthogonalizeViewUp(); do_render(); return
        if s in ('l','L'):
            camera.Azimuth(180 if ctrl else (1.0 if shift else 45.0)); camera.OrthogonalizeViewUp(); do_render(); return
        if s in ('r','R'):
            # Rotate right only; do not reset view. Keep small step with Shift, large with Ctrl.
            camera.Azimuth(180 if ctrl else (-1.0 if shift else -45.0)); camera.OrthogonalizeViewUp(); do_render(); return
        if s in ('o','O'):
            camera.OrthogonalizeViewUp(); self._fit_camera(); do_render(); return
        if s in ('b','B'):
            # Flip only the middle views (indices 4 and 5), which a sheet of
            # four or two views (--views) does not have: the surface, its
            # overlay and the borders of the atlas
            for group in (self._montage_bkg, self._montage_ov, self._montage_border):
                for actor in group[4:6]:
                    if actor is not None:
                        actor.RotateX(180)
            camera.OrthogonalizeViewUp(); self._render(); return
        if s in ('g','G'):
            name = Path(self.rw.GetWindowName() or 'screenshot').with_suffix('.png')
            self.save_png(str(name)); return
        if s in ('m','M'):
            self.go_to_peak(); return
        if s in ('plus', 'equal', 'KP_Add'):
            self.zoom_by(1.2); return
        if s in ('minus', 'KP_Subtract'):
            self.zoom_by(1.0 / 1.2); return
        if s in ('h','H'):
            self.show_shortcut_help(); return

    

    # --- Geometry normalization helper ---
    def _shift_y_to(self, poly: vtkPolyData, to_value: float = -100.0):
        """Shift mesh in Y so its minimum Y aligns with to_value.

        Keeps montage layout consistent across mesh switches by anchoring meshes
        to a common Y-origin. This mirrors the normalization used at startup.
        """
        if poly is None:
            return 0.0
        b = [0.0]*6
        poly.GetBounds(b)
        y_shift = to_value - b[2]
        if abs(y_shift) < 1e-9:
            return 0.0
        pts = poly.GetPoints()
        if pts is None:
            return 0.0
        # On the array of the points itself, not point by point (which took
        # 80 ms per hemisphere).  Added in double precision and stored at the
        # precision of the points, as setting them one by one did.
        coords = vtk_to_numpy(pts.GetData())
        coords[:, 1] = (coords[:, 1].astype(np.float64) + y_shift).astype(coords.dtype)
        pts.GetData().Modified()
        # The points were moved in place, so VTK has to be told: bounds are
        # cached, and everything framed from them — the cameras, the placement
        # of the flat maps — would otherwise use the position before the shift
        pts.Modified()
        poly.Modified()
        return float(y_shift)

    # --- LUT helpers ---
    def _rebuild_overlay_lut(self):
        """Build the table both hemispheres are coloured with, from the options."""
        self.lut_overlay = build_overlay_lut(
            self.opts.colormap, self.opts.opacity, self.overlay_range, self.opts.clip,
            inverse=self.opts.inverse, discrete=self.opts.discrete)

    def _recolour_overlay(self):
        """Show the overlay and the colorbar in the colours and the range set now."""
        self._rebuild_overlay_lut()
        for actor in (self.actor_ov_l, self.actor_ov_r):
            if actor is not None:
                actor.GetMapper().SetLookupTable(self.lut_overlay)
                if self.overlay_range[1] > self.overlay_range[0]:
                    actor.GetMapper().SetScalarRange(self.overlay_range)
        if self.opts.colorbar:
            self._ensure_colorbar()

    def _colorbar_lut(self) -> vtkLookupTable:
        """The table the colorbar shows: that of the overlay, with the clipped
        values in grey and, with discrete levels, a gap between two bands."""
        lut = build_overlay_lut(self.opts.colormap, self.opts.opacity,
                                inverse=self.opts.inverse, discrete=self.opts.discrete)
        low, high = (float(v) for v in self.overlay_range)
        if high > low:
            lut.SetTableRange(low, high)
            n = int(lut.GetNumberOfTableValues())
            # Empty unless the clip window is set; opaque, so the bar shows grey
            for i in clipped_lut_indices(n, low, high, *self.opts.clip):
                lut.SetTableValue(i, 0.5, 0.5, 0.5, lut.GetTableValue(i)[3])
        self._draw_colorbar_gaps(lut)
        return lut

    def _draw_colorbar_gaps(self, lut: vtkLookupTable):
        """Separate the opts.discrete bands of the colorbar by the background colour.

        The last entries of a band make the gap: three of them, which is what
        it takes to be visible in the bar, but at most a third of the band.
        """
        levels = int(getattr(self.opts, 'discrete', 0) or 0)
        n = int(lut.GetNumberOfTableValues())
        gap = min(3, n // levels // 3) if levels > 0 else 0
        color = (1.0, 1.0, 1.0, 1.0) if self.opts.white else (0.0, 0.0, 0.0, 1.0)
        for band in range(1, levels):
            start = int(band * n / levels)      # where apply_discrete() puts it
            for i in range(start - gap, start):
                lut.SetTableValue(i, *color)

    # --- Camera state helpers to preserve view across overlay/mesh changes ---
    def _capture_camera_state(self):
        cam = self.ren.GetActiveCamera()
        self._cam_state = {
            'position': cam.GetPosition(),
            'focal_point': cam.GetFocalPoint(),
            'view_up': cam.GetViewUp(),
            'window_center': cam.GetWindowCenter(),
            'view_angle': cam.GetViewAngle(),
            'parallel_projection': bool(cam.GetParallelProjection()),
            'parallel_scale': cam.GetParallelScale(),
        }

    def _apply_camera_state(self):
        if not getattr(self, '_cam_state', None):
            return
        cam = self.ren.GetActiveCamera()
        st = self._cam_state
        cam.SetPosition(*st['position'])
        cam.SetFocalPoint(*st['focal_point'])
        cam.SetViewUp(*st['view_up'])
        # Keep the same window center to avoid subtle panning shifts
        cam.SetWindowCenter(*st['window_center'])
        # Preserve projection mode and scale/view angle
        cam.SetParallelProjection(st['parallel_projection'])
        if st['parallel_projection']:
            cam.SetParallelScale(st['parallel_scale'])
        else:
            cam.SetViewAngle(st['view_angle'])
        # Ensure proper rendering (avoid ResetCameraClippingRange to prevent subtle shifts)
        self._render()

    def _pick_overlay(self):
        start_dir = self.ctrl.overlay_combo.currentText().strip()
        # Intensities mapped from a volume are listed under a name, not a file
        if not start_dir or not Path(start_dir).exists():
            start_dir = str(Path(self.opts.mesh_left or '.').parent)
        dlg = QtWidgets.QFileDialog(self, "Choose overlay(s)", start_dir)
        dlg.setFileMode(QtWidgets.QFileDialog.ExistingFiles)
        if dlg.exec():
            paths = dlg.selectedFiles()
            if not paths:
                return
            # If the user picked an SPM overlay, auto-discover siblings
            self._set_overlay_list(self._expand_spm_overlays(paths))

    def _expand_spm_overlays(self, paths: List[str]) -> List[str]:
        """If any selected path is an SPM analysis overlay, expand the list
        to include all sibling SPM overlays from the same directory.

        The initially selected files are placed first, followed by any
        additional discoveries not already in the list.

        Args:
            paths: Overlay paths chosen by the user.

        Returns:
            Expanded (and deduplicated) overlay list.
        """
        seen: set = set()
        result: List[str] = []
        for p in paths:
            rp = str(Path(p).resolve())
            if rp not in seen:
                seen.add(rp)
                result.append(p)
        dirs_checked: set = set()
        for p in list(paths):
            pp = Path(p)
            parent = str(pp.parent.resolve())
            if parent in dirs_checked:
                continue
            dirs_checked.add(parent)
            if is_spm_surface_overlay(p):
                siblings = discover_spm_overlays(str(pp.parent))
                for s in siblings:
                    rs = str(Path(s).resolve())
                    if rs not in seen:
                        seen.add(rs)
                        result.append(s)
        return result

    def _on_overlay_combo_changed(self, _idx: int):
        path = self.ctrl.overlay_combo.currentText().strip()
        if path:
            self._show_from_combo(path)

    def _on_overlay_combo_edited(self):
        edit = self.ctrl.overlay_combo.lineEdit()
        # Also called when the focus leaves it and nothing was typed
        if edit.isModified():
            edit.setModified(False)
            self._show_from_combo(edit.text().strip())

    def _show_from_combo(self, path: str):
        """Show the overlay the combo names, and let ←/→ go on from there."""
        if path in self.overlay_list:
            self.current_overlay_index = self.overlay_list.index(path)
        self._set_overlay_from_path(path)

    def _set_overlay_from_path(self, new_overlay: str):
        """Load or clear overlay based on provided path, updating UI and actors.

        - If path is non-empty and different from current, switch meshes if needed and load overlay.
        - If empty and an overlay is present, clear overlay and detach colorbar.
        """
        if new_overlay and new_overlay != (self.opts.overlay or ""):
            self._capture_camera_state()
            self._maybe_switch_mesh_for_overlay(new_overlay)
            self._load_overlay(new_overlay)
            self._apply_camera_state()
            # Ensure fix scaling policy reflects current overlays
            self._enforce_fix_scaling_policy()
            # Update title to current overlay
            self.setWindowTitle(_title_from_path(new_overlay))
            return
        if not new_overlay and self.opts.overlay:
            # Clear overlay and disable controls
            self.opts.overlay = None
            self.scal_l = None
            self.scal_r = None
            self._toggle_histogram(False)
            # Remove overlay actors
            for actor in (self.actor_ov_l, self.actor_ov_r):
                if actor:
                    self.ren.RemoveActor(actor)
            self.actor_ov_l = None
            self.actor_ov_r = None
            # Disable overlay controls
            if hasattr(self, 'ctrl'):
                self.ctrl.set_overlay_controls_enabled(False)
            # Detach colorbar if present
            self._detach_colorbar()
            # Enforce fix scaling policy for zero overlays
            self._enforce_fix_scaling_policy()
            # Revert window title to mesh name when overlay cleared
            self.setWindowTitle(self.opts.title or _title_from_path(self.opts.mesh_left))
            self._render()

    def _step_overlay(self, step: int):
        """Show the overlay *step* places along the list, in a single frame.

        Changing overlay can also change the surface underneath it, so this is
        several updates in a row; :meth:`_batch_render` keeps the half-finished
        states off the screen.
        """
        if len(self.overlay_list) <= 1:
            return
        self._capture_camera_state()
        self.current_overlay_index = (
            self.current_overlay_index + step) % len(self.overlay_list)
        with self._batch_render():
            overlay = self.overlay_list[self.current_overlay_index]
            self._maybe_switch_mesh_for_overlay(overlay)
            self._load_overlay(overlay)
            self._update_overlay_info()
            # Update control panel with current overlay range
            self._show_overlay_range()
            # Restore camera state
            self._apply_camera_state()

    def _next_overlay(self):
        """Switch to next overlay in the list."""
        self._step_overlay(1)

    def _prev_overlay(self):
        """Switch to previous overlay in the list."""
        self._step_overlay(-1)

    def _update_overlay_info(self):
        """Show in the combo and in the title which overlay of the list is on."""
        current_overlay = self.overlay_list[self.current_overlay_index]
        if self.ctrl.overlay_combo.findText(current_overlay) < 0:
            self.ctrl.overlay_combo.addItem(current_overlay)
        self.ctrl.overlay_combo.setCurrentText(current_overlay)
        # A single overlay is not numbered
        number = (f" ({self.current_overlay_index + 1}/{len(self.overlay_list)})"
                  if len(self.overlay_list) > 1 else "")
        self.setWindowTitle(_title_from_path(current_overlay) + number)
        # Also enforce fix scaling policy based on overlay count
        self._enforce_fix_scaling_policy()

    # --- Mesh navigation (when no overlay) ---
    def _switch_mesh(self, new_mesh_path: str):
        """Switch the underlying mesh to a new file path and update actors.

        Keeps the Y-origin normalization and the direction the scene is viewed
        from, but re-frames it for the new surface.  Overlay actors are
        preserved as-is (this entrypoint is used when there is no overlay).
        """
        if not new_mesh_path:
            return
        p = Path(new_mesh_path)
        if not p.exists():
            return
        # Update index to the matching entry if present
        if str(p) in self.mesh_list:
            self.current_mesh_index = self.mesh_list.index(str(p))
        # Capture camera before changing geometry
        self._capture_camera_state()
        # Load left mesh plus its opposite hemisphere (sibling file or, for
        # combined mesh.* surfaces, the second half of the same file)
        poly_l, poly_r = read_mesh_pair(str(p))
        # Re-shading, montage rebuild and re-framing are separate updates; the
        # screen only sees the finished result of all of them.
        with self._batch_render():
            self._set_meshes(poly_l, poly_r)
            self.opts.mesh_left = str(p)
            # Update window title to mesh name if no overlay is active
            if not self.opts.overlay:
                self.setWindowTitle(self._mesh_title(new_mesh_path))
            # The shading belongs to the surface now shown: its curvature has
            # to be recomputed and put back through the grey mapping
            if getattr(self, 'actor_bkg_l', None) is not None:
                self._apply_underlay()
            if self.show_borders:
                self._build_border_actors()
                self._build_montage()

            # Surfaces differ in size and position, so the view is framed for
            # the new one instead of keeping the framing of the previous one
            self._fit_camera()
            self._render()

    def _next_mesh(self):
        if not getattr(self, 'mesh_list', None) or len(self.mesh_list) <= 1:
            return
        self.current_mesh_index = (self.current_mesh_index + 1) % len(self.mesh_list)
        self._switch_mesh(self.mesh_list[self.current_mesh_index])

    def _prev_mesh(self):
        if not getattr(self, 'mesh_list', None) or len(self.mesh_list) <= 1:
            return
        self.current_mesh_index = (self.current_mesh_index - 1) % len(self.mesh_list)
        self._switch_mesh(self.mesh_list[self.current_mesh_index])

    def _enforce_fix_scaling_policy(self):
        """Disable fix scaling when only one overlay is available.

        - If len(overlay_list) <= 1: uncheck and disable the checkbox, clear fixed range, and force opts.fix_scaling=False.
        - If multiple overlays: enable the checkbox (only when overlay controls are enabled).
        """
        multiple = len(self.overlay_list) > 1
        has_overlay = (self.overlay_list or self.opts.overlay) and (getattr(self, 'scal_l', None) is not None)
        if hasattr(self, 'ctrl'):
            # Enable only when multiple overlays and overlay controls are enabled
            self.ctrl.cb_fix_scaling.setEnabled(multiple and has_overlay)
            if not multiple:
                # Uncheck visually without emitting signals
                try:
                    self.ctrl.cb_fix_scaling.blockSignals(True)
                    self.ctrl.cb_fix_scaling.setChecked(False)
                finally:
                    self.ctrl.cb_fix_scaling.blockSignals(False)
        if not multiple:
            self.opts.fix_scaling = False
            self.fixed_overlay_range = None

    def _find_mesh_for_overlay(self, overlay_path: str) -> Optional[Path]:
        """Locate the central/midthickness mesh that corresponds to an overlay.

        Strategy:
          0) SPM analysis overlays use the template LH mesh.
          1) Use convert_filename_to_mesh.
          2) Search overlay directory for likely meshes (central/midthickness) with matching hemi tokens.
        """
        ov_path = Path(overlay_path)

        # SPM surface analysis overlays → template LH mesh
        if is_spm_surface_overlay(str(ov_path)):
            template_dir = _get_template_surface_dir()
            lh_template = template_dir / 'lh.central.freesurfer.gii'
            if lh_template.exists():
                return lh_template

        ov_dir = ov_path.parent
        ov_name = ov_path.name.lower()
        hemi = None
        if 'lh.' in ov_name or '_hemi-l_' in ov_name or 'left' in ov_name:
            hemi = 'lh'
        elif 'rh.' in ov_name or '_hemi-r_' in ov_name or 'right' in ov_name:
            hemi = 'rh'

        # Step 1: convert_filename_to_mesh
        # The path already sits next to the overlay; joining a relative one
        # onto ov_dir again would repeat the folder (sub/surf/sub/surf/lh.pial)
        cand = Path(convert_filename_to_mesh(str(ov_path)))
        if is_gifti_mesh_file(str(cand)):
            return cand

        # Step 2: glob for meshes near the overlay
        patterns = []
        if hemi:
            # ``lh``/``rh`` never appear in a BIDS name; that side is spelled
            # ``_hemi-L_`` / ``_hemi-R_``.
            bids_hemi = 'L' if hemi == 'lh' else 'R'
            patterns.append(f"{hemi}.central*.gii")
            patterns.append(f"*_hemi-{bids_hemi}_*midthickness*.surf.gii")
            patterns.append(f"*_hemi-{bids_hemi}_*midthickness*.gii")
            patterns.append(f"*{hemi}*midthickness*.surf.gii")
            patterns.append(f"*{hemi}*midthickness*.gii")
            patterns.append(f"*{hemi}*central*.gii")
        else:
            patterns.extend([
                "*.central*.gii",
                "*midthickness*.surf.gii",
                "*midthickness*.gii",
            ])
        candidates: List[Path] = []
        if ov_dir.exists():
            for pat in patterns:
                candidates.extend(ov_dir.glob(pat))
        # Deduplicate while preserving order
        seen = set(); uniq: List[Path] = []
        for c in candidates:
            if c not in seen:
                seen.add(c); uniq.append(c)
        candidates = uniq
        if not candidates:
            return None

        # Token-based scoring: prefer central/midthickness and higher token overlap
        stem_tokens = [t for t in re.split(r"[._-]+", ov_path.stem.lower()) if t]
        def score(path: Path) -> Tuple[int, int, int]:
            name_tokens = [t for t in re.split(r"[._-]+", path.stem.lower()) if t]
            common = len(set(stem_tokens) & set(name_tokens))
            is_central = int('central' in path.stem.lower())
            is_mid = int('midthickness' in path.stem.lower())
            return (common, is_central + is_mid, -len(name_tokens))

        best = max(candidates, key=score)
        return best if is_gifti_mesh_file(str(best)) else None

    def _mesh_fits_scalars(self, n_scal: int) -> bool:
        """True when the loaded mesh(es) have exactly *n_scal* vertices in total."""
        if self.poly_l is None or n_scal <= 0:
            return False
        n_l = self.poly_l.GetNumberOfPoints()
        if self.poly_r is None:
            return n_scal == n_l
        # A right-hemisphere overlay fits the right surface alone
        n_r = self.poly_r.GetNumberOfPoints()
        return n_scal in (n_l, n_r, n_l + n_r)

    def _use_embedded_mesh(self, ov_path: Path, n_scal: int) -> bool:
        """Display the geometry stored inside an overlay ``.gii``, if it fits.

        CAT12 writes combined-hemisphere overlays (``mesh.thickness.*``) and
        statistic results with the surface included in the same file, which is
        the most reliable source: no filename guessing involved.

        Returns:
            True when the embedded mesh was adopted.
        """
        if ov_path.suffix.lower() != '.gii':
            return False
        try:
            poly = read_gifti_mesh(str(ov_path))
        except Exception:       # values alone
            return False
        if poly.GetNumberOfPoints() != n_scal:
            return False
        # Split when the file holds both hemispheres back to back
        pair = split_hemispheres(poly, str(ov_path))
        poly_l, poly_r = pair if pair is not None else (poly, None)
        self._set_meshes(poly_l, poly_r)
        return True

    def _ensure_mesh_for_scalars(self, ov_path: Path, n_scal: int):
        """Make the displayed surface match the number of overlay values.

        Overlay files carry no reference to their surface, so it is normally
        derived from the filename.  That heuristic fails for free-form names —
        most notably CAT12/SPM statistic results (``logP_*.gii``,
        ``TFCE_*.gii``) — and when overlays from several folders are passed in
        one call.  The value count is the one unambiguous clue, so when the current
        mesh does not fit, candidates are tried in order of reliability:

        1. geometry embedded in the overlay file itself,
        2. the mesh derived from the overlay name or found next to it,
        3. the shipped resampling template (4k/32k/164k) of matching size.
        """
        if n_scal <= 0 or self.poly_l is None:
            return
        if self._mesh_fits_scalars(n_scal):
            return

        if self._use_embedded_mesh(ov_path, n_scal):
            # Remember that this overlay brings its own geometry, so navigating
            # back to it does not switch to a guessed mesh first.
            self._remember_mesh_for_overlay(ov_path, '')
            return

        cand = self._find_mesh_for_overlay(str(ov_path))
        if cand is not None and n_scal in _mesh_point_capacity(cand):
            self._switch_mesh(str(cand))
            if self._mesh_fits_scalars(n_scal):
                self._remember_mesh_for_overlay(ov_path, self.opts.mesh_left)
                return

        tpl = _template_mesh_for_points(n_scal, hemisphere_of(ov_path) or 'lh')
        if tpl is not None:
            self._switch_mesh(str(tpl))
            if self._mesh_fits_scalars(n_scal):
                self._remember_mesh_for_overlay(ov_path, self.opts.mesh_left)
        if not self._mesh_fits_scalars(n_scal):
            print(
                f"Warning: no surface with {n_scal} vertices found for "
                f"{ov_path.name}; the overlay may not be displayed correctly.",
                file=sys.stderr,
            )

    @staticmethod
    def _overlay_cache_key(ov_path: Path) -> str:
        return os.path.realpath(ov_path)

    def _remember_mesh_for_overlay(self, ov_path: Path, mesh: str):
        """Record which mesh belongs to an overlay ('' = geometry is in the file)."""
        self._overlay_mesh_cache[self._overlay_cache_key(ov_path)] = mesh or ''

    def _maybe_switch_mesh_for_overlay(self, overlay_path: str):
        """Switch to the mesh that belongs to *overlay_path*, if it is another one.

        Overlays selected from different folders (subjects, smoothing levels,
        statistic directories) usually sit next to their own surface, so the
        mesh is re-resolved on every switch.  Results are cached per overlay to
        keep the pairing stable when cycling back and forth: without the cache
        an ambiguous directory could otherwise "stick" to the mesh resolved for
        a previous overlay.
        """
        ov_path = Path(overlay_path)
        overlay_key = self._overlay_cache_key(ov_path)

        if overlay_key in self._overlay_mesh_cache:
            cached_mesh = self._overlay_mesh_cache[overlay_key]
            if not cached_mesh:
                # The overlay carries its own geometry; _load_overlay installs it
                return
            new_mesh_path = Path(cached_mesh)
        else:
            new_mesh_path = self._find_mesh_for_overlay(str(ov_path))
            if new_mesh_path is None:
                # Nothing conclusive from the filename; _load_overlay still
                # reconciles the mesh via the value count.
                return
            # Absolute, but not through symlinks: FreeSurfer's lh.pial links to
            # lh.pial.T1, whose name finds no lh.inflated sibling
            self._overlay_mesh_cache[overlay_key] = os.path.abspath(new_mesh_path)

        # If the target mesh is the file already shown, do nothing
        if not same_file(new_mesh_path, self.opts.mesh_left):
            self._switch_mesh(str(new_mesh_path))

    def _uses_logp_scale(self) -> bool:
        """True when the current overlay should be labelled with p-values."""
        # A mapped volume is named after its files, which say nothing about p
        return bool(getattr(self.opts, 'log', False)) or (
            not self.is_mapped(self.opts.overlay)
            and is_logp_overlay(self.opts.overlay))

    def _apply_logp_labels(self, sb: vtkScalarBarActor, lut_cb: vtkLookupTable):
        """Label the colorbar with p-values for -log10(p) overlays, else with numbers."""
        ticks = []
        if self._uses_logp_scale():
            ticks = logp_colorbar_ticks(
                self.overlay_range[0], self.overlay_range[1], self.opts.clip
            )
        show_p_values(sb, lut_cb, ticks)
        labels, p_values = sb.GetLabelTextProperty(), sb.GetAnnotationTextProperty()
        p_values.SetFontSize(labels.GetFontSize())
        p_values.SetColor(labels.GetColor())
        p_values.SetItalic(False)

    def _ensure_colorbar(self):
        """Create the scalar bar if needed and bring it up to date.

        Does not show it; callers attach and detach it.
        """
        if self.scalar_bar is None:
            self.scalar_bar = vtkScalarBarActor()
            self.scalar_bar.SetOrientationToHorizontal()
            self.scalar_bar.SetWidth(0.3)
            self.scalar_bar.SetHeight(0.05)
            self.scalar_bar.SetPosition(0.35, 0.05)
            self.scalar_bar.SetAnnotationTextScaling(False)
        sb = self.scalar_bar
        lut_cb = self._colorbar_lut()
        sb.SetLookupTable(lut_cb)

        values = self._overlay_scalars()
        if self.opts.title_mode == 'none':
            sb.SetTitle(" ")
        elif self.opts.title_mode == 'stats' or (self.opts.stats and values is not None):
            sb.SetTitle("" if values is None else
                        f"Mean={get_mean(values):.3f} Median={get_median(values):.3f} "
                        f"SD={get_std(values):.3f}")
        else:
            sb.SetTitle(Path(self.opts.overlay or self.opts.mesh_left).name)

        for text in (sb.GetLabelTextProperty(), sb.GetTitleTextProperty()):
            text.SetFontSize(self.opts.fontsize or 12)
        # Statistic overlays (logP_*) are labelled with p-values
        self._apply_logp_labels(sb, lut_cb)
        sb.Modified()

    def _attach_colorbar(self):
        """Show the scalar bar, if there is one and it is not shown already."""
        if self.scalar_bar is not None and not self._scalar_bar_added:
            self.ren_ui.AddViewProp(self.scalar_bar)
            self._scalar_bar_added = True

    def _detach_colorbar(self):
        """Take the scalar bar off the screen."""
        if self._scalar_bar_added:
            self.ren_ui.RemoveViewProp(self.scalar_bar)
            self._scalar_bar_added = False

    def _load_overlay(self, overlay_path: str):
        with self._batch_render():
            self._load_overlay_body(overlay_path)

    def _load_overlay_body(self, overlay_path: str):
        # Capture camera before modifying actors/ranges
        self._capture_camera_state()
        self.opts.overlay = overlay_path
        mapped = self.is_mapped(overlay_path)
        try:
            if mapped:
                scal_l, scal_r = self._mapped_scalars(overlay_path)
            else:
                scal_l, scal_r = self._read_overlay_scalars(Path(overlay_path))
        except Exception as exc:
            # If loading fails, clear the overlay and disable controls
            self._warn("Overlay", f"Cannot load {overlay_path}:\n{exc}")
            self.opts.overlay = None
            if hasattr(self, 'ctrl'):
                self.ctrl.set_overlay_controls_enabled(False)
            return
        # Do not invert scalars; inversion is handled by flipping LUTs
        # Clip is rendered via LUT alpha; do not mutate scalar arrays
        # attach
        self.scal_l = scal_l; self.scal_r = scal_r
        if scal_l is not None: self.poly_l.GetPointData().SetScalars(scal_l)
        if scal_r is not None and self.poly_r is not None: self.poly_r.GetPointData().SetScalars(scal_r)
        # Predefined ranges for recognized overlays (thickness, pbt)
        kind = None if mapped else detect_overlay_kind(overlay_path)
        if kind in ('thickness', 'pbt') and not self.opts.fix_scaling:
            # Apply requested defaults: overlay 0.5..5; clip 0..0; bkg -1..1,
            # but never override values the user gave on the command line.
            if not getattr(self, '_user_set_range', False):
                self.overlay_range = [0.5, 5.0]
            if not getattr(self, '_user_set_clip', False):
                self.opts.clip = (0.0, 0.0)
            if not getattr(self, '_user_set_range_bkg', False):
                self.range_bkg = [-1.0, 1.0]
        elif self.opts.fix_scaling and self.fixed_overlay_range is not None:
            # Use the fixed range across all overlays
            self.overlay_range = list(self.fixed_overlay_range)
        elif getattr(self, '_user_set_range', False):
            # User explicitly provided a range via CLI; keep it
            pass
        else:
            # Auto-scale: recompute the range from the data, the way
            # cat_surf_results does it
            scaled = self._auto_overlay_range()
            if scaled is not None:
                self.overlay_range = list(scaled)
        # The new overlay may cover a hemisphere that had no actor yet
        if self._ensure_hemisphere_actors() and hasattr(self, '_montage_ov'):
            self._build_montage()
        # Apply background range to background actors when set (if already created)
        if self.range_bkg[1] > self.range_bkg[0]:
            for actor in (getattr(self, 'actor_bkg_l', None), getattr(self, 'actor_bkg_r', None)):
                if actor:
                    actor.GetMapper().SetScalarRange(self.range_bkg)
        self._recolour_overlay()
        # Update histogram window if visible
        self._update_histogram_window()
        
        # Enable overlay controls since we now have an overlay loaded
        if hasattr(self, 'ctrl'):
            self.ctrl.set_overlay_controls_enabled(True)
            # Update spin boxes to current overlay range
            self._show_overlay_range()
            # If we applied predefined defaults, reflect them in the UI
            if kind in ('thickness', 'pbt') and not self.opts.fix_scaling:
                if not getattr(self, '_user_set_clip', False):
                    self.ctrl.clip_min.setValue(0.0); self.ctrl.clip_max.setValue(0.0)
                if not getattr(self, '_user_set_range_bkg', False):
                    self.ctrl.bkg_min.setValue(-1.0); self.ctrl.bkg_max.setValue(1.0)
            # The p-value thresholds only make sense for -log10(p) overlays
            self.ctrl.set_threshold_visible(self._uses_logp_scale())
            self.ctrl.set_threshold_from_clip(self.opts.clip)
            # Update slider bounds from data and align to spins
            self._update_slider_bounds()
            # Enforce fix scaling enable/disable based on overlay count and availability
            self._enforce_fix_scaling_policy()
            # Auto-show colorbar if user requested it initially
            if self._colorbar_intent and not self._scalar_bar_added:
                self._ensure_colorbar()
                self._attach_colorbar()
                self.opts.colorbar = True
                self.ctrl.cb_colorbar.blockSignals(True)
                self.ctrl.cb_colorbar.setChecked(True)
                self.ctrl.cb_colorbar.blockSignals(False)
                self.ctrl.title_mode.setEnabled(True)

        # Restore camera and render
        self._apply_camera_state()
        self._render()

    def _read_overlay_scalars(self, ov_path: Path):
        """The values of an overlay file as (left, right), on a mesh they fit."""
        scal_l = read_scalars(str(ov_path))
        scal_r = None
        n_scal = scal_l.GetNumberOfTuples() if scal_l is not None else 0

        # An overlay file does not say which surface it belongs to, so
        # make sure the displayed mesh has room for exactly these values.
        self._ensure_mesh_for_scalars(ov_path, n_scal)

        # Prefer the overlay of the other hemisphere sitting next to the
        # selected file — an rh.* file finds its lh.* partner just as well
        other_path = _hemi_counterpart(ov_path)
        if other_path is not None and other_path.exists() and self.poly_r is not None:
            scal_l, scal_r = order_by_hemisphere(
                ov_path, scal_l, read_scalars(str(other_path)))
        # Or: a single overlay holds LH and RH values back to back
        elif self.poly_r is not None and scal_l is not None and n_scal == (
            self.poly_l.GetNumberOfPoints() + self.poly_r.GetNumberOfPoints()
        ):
            scal_l, scal_r = _split_scalars(
                scal_l,
                self.poly_l.GetNumberOfPoints(),
                self.poly_r.GetNumberOfPoints(),
            )
        elif (hemisphere_of(ov_path) == 'rh' and self.poly_r is not None
              and scal_l is not None
              and n_scal == self.poly_r.GetNumberOfPoints()):
            # A right-hemisphere overlay without its left partner: show it
            # on the right surface rather than on the left one
            scal_l, scal_r = None, scal_l
        return scal_l, scal_r

    # ---------- intensities of a volume on the surface ----------
    def is_mapped(self, overlay: Optional[str]) -> bool:
        """Whether *overlay* names intensities mapped from a volume."""
        return bool(overlay) and overlay in self._mapped

    def can_map_volume(self) -> bool:
        """Whether a volume opened now is also mapped onto the surface.

        Only a bare surface is: values that are already on it — an overlay,
        or a surface file carrying its own — are not replaced.  Intensities of
        a volume opened before are.
        """
        if self.poly_l is None:
            return False
        shown = list(self.overlay_list or [])
        if self.opts.overlay:
            shown.append(self.opts.overlay)
        return all(self.is_mapped(overlay) for overlay in shown)

    def _meshes_to_map(self) -> List[str]:
        """The surfaces a volume is mapped onto: every one given, or the one shown.

        ``lh.`` and ``rh.`` of the same surface are one pair on the screen, so
        a wildcard that caught both is mapped once.  A surface opened in
        between (dropped, or picked from the menu) is not in the list and is
        mapped on its own, unless it replaced one that was mapped already.
        """
        current = self.opts.mesh_left
        listed = [mesh for mesh in (self.mesh_list or []) if mesh]
        if not (listed and (self._mapped or any(
                same_file(current, mesh) for mesh in listed))):
            return [current] if current else []
        meshes: List[str] = []
        for mesh in listed:
            other = _hemi_counterpart(Path(mesh))
            if any(same_file(mesh, m) or same_file(other, m) for m in meshes):
                continue
            meshes.append(mesh)
        return meshes

    def map_volume(self, volume_path: str) -> List[str]:
        """Show the intensities of *volume_path* where each surface meets it.

        Every surface given on the command line gets its own values, read at
        its own vertices the way ``opts.sampling`` says, and they become the
        overlays ←/→ steps through — each with its surface, as overlays of
        several subjects are.  They replace what a volume mapped before had
        left there; mapping the same volume again stays on the surface shown.

        Returns:
            The names the new overlays are listed under; empty when nothing
            could be mapped.
        """
        meshes = self._meshes_to_map()
        if not meshes:
            return []
        sampling = self.opts.sampling
        name = Path(volume_path).name
        try:
            volume = load_volume_for_mapping(volume_path)
        except Exception as exc:
            self._warn("Volume", f"Cannot read {name}:\n{exc}")
            return []
        mapped: dict = {}
        for mesh in meshes:
            try:
                values = map_volume_to_mesh(volume, mesh, sampling)
            except Exception as exc:
                self._warn("Volume", f"Cannot map {name} onto "
                                     f"{Path(mesh).name}:\n{exc}")
                continue
            # The name is what the title and the colorbar show, so it says
            # how the values were read unless it was at the crossing
            base = label = f"{name} on {Path(mesh).name}" + (
                "" if sampling == 'crossing' else " (±0.5 mm)")
            count = 2
            while label in mapped:          # the same file name in two folders
                label = f"{base} ({count})"
                count += 1
            mapped[label] = (mesh, values)
        if not mapped:
            return []
        index = 0
        if (same_file(volume_path, self.mapped_volume)
                and self.is_mapped(self.opts.overlay)):
            index = min(self.current_overlay_index, len(mapped) - 1)
        self._mapped = {label: values for label, (_mesh, values) in mapped.items()}
        self.mapped_volume = volume_path
        for label, (mesh, _values) in mapped.items():
            self._remember_mesh_for_overlay(Path(label), os.path.abspath(mesh))
        # A volume mapped under the name already on screen still has to show
        self.opts.overlay = None
        self._set_overlay_list(list(mapped), index)
        return list(mapped)

    def set_sampling(self, sampling: str):
        """Read volumes as *sampling* says, and the one mapped now again."""
        if sampling not in VOL2SURF_SAMPLING or sampling == self.opts.sampling:
            return
        self.opts.sampling = sampling
        if self.mapped_volume and self.can_map_volume():
            self.map_volume(self.mapped_volume)

    def _mapped_scalars(self, overlay: str):
        """The mapped values of *overlay*, as (left, right) arrays.

        They were read on the surface _maybe_switch_mesh_for_overlay has
        just put up, so they fit it; anything else is an error rather than
        colours on the wrong vertices.
        """
        arrays = []
        for values, poly in zip(self._mapped[overlay], (self.poly_l, self.poly_r)):
            if values is None or poly is None:
                arrays.append(None)
                continue
            if len(values) != poly.GetNumberOfPoints():
                raise RuntimeError(
                    f"{overlay} has {len(values)} values, the surface "
                    f"{poly.GetNumberOfPoints()} vertices")
            arrays.append(numpy_to_vtk(
                np.ascontiguousarray(values, dtype=np.float64), deep=True))
        return tuple(arrays)

    def _warn(self, title: str, text: str, failed: bool = True):
        """Report a problem: in a dialog, or on stderr when rendering a PNG.

        *failed* says that something asked for is missing now, so there is no
        PNG either.
        """
        self.failed = self.failed or failed
        if self.opts.output:
            print(f"{title}: {text}", file=sys.stderr)
        else:
            QtWidgets.QMessageBox.warning(self, title, text)

    def _toggle_histogram(self, checked: bool):
        """Show/hide histogram window for current overlay scalars."""
        if checked and self._overlay_scalars() is not None:
            if self._hist_win is None:
                self._hist_win = HistogramWindow(parent=self)
            self._update_histogram_window()
            self._hist_win.show()
        elif self._hist_win is not None:
            self._hist_win.close()
            self._hist_win = None

    def _overlay_scalars(self):
        """The overlay values, from whichever hemisphere carries them."""
        return self.scal_l if self.scal_l is not None else self.scal_r

    def _update_histogram_window(self):
        """If histogram window is open, refresh with current overlay scalars."""
        values = [vtk_to_numpy(scalars).astype(float)
                  for scalars in (self.scal_l, self.scal_r) if scalars is not None]
        if self._hist_win is None or not values:
            return
        data = np.concatenate(values)
        # Determine range: prefer overlay_range if valid
        low, high = float(self.overlay_range[0]) + 0.5, float(self.overlay_range[1]) - 1.0
        self._hist_win.set_data(data[np.isfinite(data)], (low, high) if high > low else None)

    def _update_slider_bounds(self):
        """Compute data-driven bounds and apply to control panel sliders.

        - Overlay/Clip sliders span the current overlay data range (from left hemi).
        - Background sliders span the current background data range.
        """
        if not hasattr(self, 'ctrl'):
            return

        def bounds(data) -> Tuple[float, float]:
            """The range of the values shown on *data*, -1 to 1 without any."""
            span = [0.0, 0.0]
            if data is not None and data.GetPointData().GetScalars() is not None:
                data.GetScalarRange(span)
            return (span[0], span[1]) if span[1] > span[0] else (-1.0, 1.0)

        overlay = bounds(self.poly_l)
        self.ctrl.set_overlay_bounds(*overlay)
        self.ctrl.set_clip_bounds(*overlay)
        self.ctrl.set_bkg_bounds(*bounds(self.curv_l_out))

    # -- Save PNG --
    def save_png(self, path: str):
        """Write the current view to a PNG file.

        The scene is re-rendered with buffer swapping disabled and captured
        from the back buffer.  Reading the front buffer (the VTK default)
        returns whatever the window server happens to hold, which on a
        freshly-shown window can be just the topmost layer — the colorbar —
        instead of the rendered surfaces.

        The edges are smoothed by averaging SCREENSHOT_SAMPLES x
        SCREENSHOT_SAMPLES renders, each with the view shifted by a fraction
        of a pixel; the file has the size of the window.
        """
        self.rw.SwapBuffersOff()
        camera = self.ren.GetActiveCamera()
        center = camera.GetWindowCenter()
        fxaa = self.ren.GetUseFXAA()
        try:
            self.rw.Render()
            frame, (width, height) = self._grab_frame()
            n = max(1, int(SCREENSHOT_SAMPLES))
            if n > 1:
                self.ren.UseFXAAOff()          # the samples smooth the edges themselves
                viewport = self.ren.GetViewport()
                pixel_x = 2.0 / max(1.0, width * (viewport[2] - viewport[0]))
                pixel_y = 2.0 / max(1.0, height * (viewport[3] - viewport[1]))
                frame = np.zeros_like(frame)
                for i in range(n):
                    for j in range(n):
                        camera.SetWindowCenter(center[0] + ((i + 0.5) / n - 0.5) * pixel_x,
                                               center[1] + ((j + 0.5) / n - 0.5) * pixel_y)
                        self.rw.Render()
                        frame += self._grab_frame()[0]
                frame /= n * n
            image = vtkImageData()
            image.SetDimensions(width, height, 1)
            image.GetPointData().SetScalars(
                numpy_to_vtk(np.clip(np.rint(frame), 0, 255).astype(np.uint8), deep=True))
            write_image(image, path)
        finally:
            camera.SetWindowCenter(*center)
            self.ren.SetUseFXAA(fxaa)
            self.rw.SwapBuffersOn()
        print(f"Saved {path}")

    def _grab_frame(self) -> Tuple["np.ndarray", Tuple[int, int]]:
        """The rendered window as (width*height, 3) floats, rows from the bottom."""
        w2i = vtkWindowToImageFilter()
        w2i.SetInput(self.rw)
        w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.Modified()
        w2i.Update()
        output = w2i.GetOutput()
        width, height, _ = output.GetDimensions()
        pixels = vtk_to_numpy(output.GetPointData().GetScalars()).astype(np.float64)
        return pixels.reshape(width * height, -1)[:, :3], (width, height)

    # -- Volume Integration --
    def _open_volume_dialog(self):
        start_dir = str(Path(self.opts.mesh_left).parent) if self.opts.mesh_left else str(Path.cwd())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open 3D NIfTI volume", start_dir, "NIfTI (*.nii *.nii.gz);;All files (*)")
        if path:
            self._open_volume(path)

    def _open_volume(self, volume_path: str):
        """Show *volume_path* in a linked slice window.

        A bare surface also gets the intensities it passes through (see
        map_volume) — first, so the outlines on the slices carry the same
        colours as the surface.
        """
        if self.can_map_volume():
            self.map_volume(volume_path)
        try:
            win = VolumeViewerWindow(volume_path, parent=self,
                                     on_position_changed=self._on_volume_pick,
                                     surfaces=self._surface_outlines())
        except Exception as exc:
            self._warn("Volume", f"Cannot open {volume_path}:\n{exc}")
            return
        report_surface_colors(win.viewer.surfaces)
        self._volume_windows.append(win)     # a reference, or it is collected
        win.show()

    def _surface_outlines(self) -> List[dict]:
        """The displayed hemispheres, in the mm space of a volume.

        Drawn as outlines on the slices of the volume window, with the colours
        this viewer draws them in: an overlay travels with the mesh — the values
        are on the polydata and the lookup table comes along with them — so the
        outline of a thickness or statistics map is read against the slices in
        the same colours as against the surface.  Without an overlay each
        hemisphere keeps the single colour the volume window hands out, which is
        what tells the two of them apart.

        The viewer normalizes the Y origin of every mesh it displays, which has
        to be undone first.  This is a snapshot taken when the window opens;
        switching the surface afterwards does not redraw the outlines.
        """
        out: List[dict] = []
        hemis = (('left hemisphere', self.poly_l, self._y_shift_l, self.scal_l),
                 ('right hemisphere', self.poly_r, self._y_shift_r, self.scal_r))
        for name, poly, y_shift, scalars in hemis:
            if poly is None or poly.GetNumberOfPoints() == 0:
                continue
            transform = vtkTransform()
            transform.Translate(0.0, -float(y_shift), 0.0)
            filt = vtkTransformPolyDataFilter()
            filt.SetInputData(poly)
            filt.SetTransform(transform)
            filt.Update()
            entry = {'poly': filt.GetOutput(), 'name': name}
            if scalars is not None:
                entry['lut'] = self.lut_overlay
                entry['range'] = tuple(self.overlay_range)
            out.append(entry)
        return out

    def _broadcast_world_pick(self, world_xyz: Tuple[float, float, float], exclude=None):
        """Send a picked world coordinate to all open volume windows.

        *exclude* skips the window a position came from, so a click in one
        slice viewer moves the others without echoing back into itself.
        """
        self._volume_windows = [w for w in self._volume_windows if w.isVisible()]
        for window in self._volume_windows:
            if window is not exclude:
                window.set_world_position(world_xyz)

    def _on_volume_pick(self, world_xyz: Tuple[float, float, float], source=None):
        """Handle a position picked in a slice viewer (volume -> surface)."""
        self._set_surface_cursor(world_xyz)
        self._broadcast_world_pick(world_xyz, exclude=source)

    def _clear_surface_cursor(self):
        """Remove the cursor markers from the montage."""
        self._cursor_vertex = None
        for actor in self._cursor_actors:
            self.ren.RemoveActor(actor)
        self._cursor_actors = []

    def _set_surface_cursor(self, world_xyz: Optional[Tuple[float, float, float]]):
        """Mark the surface vertex closest to a world (mm) position.

        The marker is what links the two windows visually: it is placed by a
        click on the surface as well as by a click in the volume viewer, and it
        is repeated in every montage view that shows the hemisphere it belongs
        to.

        Returns:
            The mm position of the marked vertex, or None when nothing was
            close enough (or no surface is loaded).
        """
        self._clear_surface_cursor()
        if world_xyz is None or self.poly_l is None:
            return None

        best = None  # (squared distance, side, vertex id, mesh coordinates)
        hemis = ((0, self.poly_l, getattr(self, '_y_shift_l', 0.0)),
                 (1, self.poly_r, getattr(self, '_y_shift_r', 0.0)))
        for side, poly, y_shift in hemis:
            if poly is None or poly.GetNumberOfPoints() == 0:
                continue
            points = vtk_to_numpy(poly.GetPoints().GetData())
            # Mesh coordinates are the mm position plus the Y normalization
            target = np.array([world_xyz[0], world_xyz[1] + float(y_shift), world_xyz[2]])
            d2 = ((points - target) ** 2).sum(axis=1)
            idx = int(np.argmin(d2))
            if best is None or d2[idx] < best[0]:
                best = (float(d2[idx]), side, idx, tuple(float(v) for v in points[idx]))
        if best is None:
            return None
        dist2, side, vertex_id, vertex = best
        if dist2 > self._CURSOR_MAX_DIST ** 2:
            # The point is nowhere near the surface (e.g. deep white matter);
            # showing a marker on the closest vertex would be misleading.
            return None
        # Which vertex was marked is what the readout, the atlas lookup and the
        # cluster table all work from
        self._cursor_vertex = (side, vertex_id)
        self._update_pick_label()

        sphere = vtkSphereSource()
        sphere.SetCenter(*vertex)
        sphere.SetRadius(self._CURSOR_RADIUS)
        sphere.SetThetaResolution(16)
        sphere.SetPhiResolution(16)
        sphere.Update()
        marker = sphere.GetOutput()

        # One marker per montage view showing this hemisphere; the clone's
        # matrix places it exactly like the surface it sits on.
        for i, clone in enumerate(getattr(self, '_montage_bkg', None) or []):
            if clone is None or self._montage_order[i] != side:
                continue
            mapper = vtkPolyDataMapper(); mapper.SetInputData(marker)
            actor = vtkActor(); actor.SetMapper(mapper)
            actor.GetProperty().SetColor(0.0, 1.0, 0.0)
            actor.GetProperty().SetAmbient(0.6)
            matrix = vtkMatrix4x4(); matrix.DeepCopy(clone.GetMatrix())
            actor.SetUserMatrix(matrix)
            self.ren.AddActor(actor)
            self._cursor_actors.append(actor)
        self._render()
        y_shift = self._y_shift_r if side == 1 else self._y_shift_l
        return (vertex[0], vertex[1] - float(y_shift), vertex[2])

    def _surface_click_to_mm(self, x: int, y: int) -> Optional[Tuple[float, float, float]]:
        """Pick a point on the surface and convert to original mm coordinates (undo actor transforms and Y-shift)."""
        picker = vtkCellPicker(); picker.SetTolerance(0.0005)
        if not picker.Pick(int(x), int(y), 0, self.ren):
            return None
        actor, position = picker.GetActor(), picker.GetPickPosition()
        if actor is None:
            return position
        inverse = vtkMatrix4x4(); vtkMatrix4x4.Invert(actor.GetMatrix(), inverse)
        ox, oy, oz, _ = inverse.MultiplyPoint((*position, 1.0))
        # The view the actor belongs to says which hemisphere it is
        side = next((self._montage_order[view]
                     for group in (self._montage_bkg, self._montage_ov, self._montage_border)
                     for view, clone in enumerate(group) if clone is actor), 0)
        y_shift = self._y_shift_r if side == 1 else self._y_shift_l
        # Undo Y normalization to return mesh point in original mm space
        return (ox, oy - float(y_shift), oz)


# ---- Entrypoint ----
def main(argv: Optional[List[str]] = None):
    if argv is None:
        argv = sys.argv[1:]
    install_qt_message_filter()
    if not argv and running_as_app():
        # Double-clicked in Finder: ask for a surface or overlay rather than
        # printing the command-line help into nowhere
        ensure_apps_exist()
        app = qt_application()
        argv = ask_for_files(app, "Open surface or overlay",
                             "Surfaces and overlays (*.gii *.annot *.txt);;All files (*)")
        if not argv:
            return
    opts = parse_args(argv)
    # --output writes a picture and ends: a batch call, often one of many in
    # a row.  It leaves nothing behind and stays off the desktop -- no icon in
    # the Dock, no window, and the keyboard stays where the user is typing.
    batch = bool(opts.output)
    if batch:
        stay_in_the_background()
    else:
        ensure_apps_exist()      # macOS: leaves the app bundles behind, once
    QtWidgets.QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = qt_application()
    win = Viewer(opts)
    if batch:
        # Shown as far as Qt is concerned, so the scene is laid out and drawn
        # as in the window, but never put on the screen
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.show()
    # Finder keeps sending documents while the viewer runs: a file
    # double-clicked now belongs in this window, not in the void
    finder_open_files(app).set_handler(win.open_paths)
    sys.exit(app.exec())

if __name__ == '__main__':
    main(sys.argv[1:])
