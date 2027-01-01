"""A sheet of slices through a volume, as a window or as a picture."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtWidgets
from vtkmodules.vtkCommonCore import vtkLookupTable
from vtkmodules.vtkImagingColor import vtkImageMapToWindowLevelColors
from vtkmodules.vtkImagingCore import vtkImageMapToColors
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
from vtkmodules.vtkRenderingCore import (
    vtkActor, vtkImageActor, vtkRenderer, vtkRenderWindow, vtkTextActor,
)

from .colormaps import logp_colorbar_ticks, show_p_values
from .viewer_common import ask_and_save_png, is_logp_overlay, write_png
from .vol_data import VIEW_AXIAL, VIEW_CORONAL, VIEW_SAGITTAL
from .vtk_widget import QVTKRenderWindowInteractor

if TYPE_CHECKING:
    from .cat_vol_view import CatImageViewer


class Montage:
    """A row-and-column sheet of slices through the volume.

    One slice at a time answers a question about a place; a montage answers one
    about the whole volume — which is what goes into a QC report, and what
    ``cat_vol_slice_overlay`` produces in CAT12.  The image is taken from a
    :class:`CatImageViewer` with its display range, overlay and colours, and
    with the contours and surface outlines drawn on it, so the sheet looks like
    the slices it was made from.

    The class draws into a render window and knows nothing about Qt, so the
    same code serves :class:`MontageWindow` and the batch call that writes a
    PNG without opening a window (``--montage --screenshot``).
    """

    #: Slice orientations offered, as (label, pane of the ortho viewer)
    AXES = (("Axial", VIEW_AXIAL),
            ("Coronal", VIEW_CORONAL),
            ("Sagittal", VIEW_SAGITTAL))

    #: Never build more tiles than this, whatever step is asked for
    MAX_SLICES = 100

    #: Height of the colorbar strip, as a fraction of the window
    COLORBAR_HEIGHT = 0.13

    def __init__(self, viewer: CatImageViewer, render_window: vtkRenderWindow,
                 pane: int = VIEW_AXIAL,
                 slices_mm: Optional[Tuple[float, float, float]] = None,
                 slices: Optional[Sequence[float]] = None,
                 columns: int = 0, rows: int = 0, labels: bool = True,
                 colorbar: bool = False, on_message=None):
        """Prepare a montage; :meth:`build` draws it.

        Args:
            slices_mm: ``(start, step, stop)`` in millimetres along the axis
                being cut, as in ``cat_vol_slice_overlay``; derived from the
                volume when omitted.
            slices: Explicit millimetre positions, which take precedence over
                *slices_mm* — the slices of a figure are usually a hand-picked
                list rather than a regular series.
            columns, rows: Layout of the sheet; 0 means "work it out", and
                giving both fixes the sheet to that many tiles.
            labels: Write the position of each slice into its tile.
            colorbar: Add a colour bar for the overlay (or for the image when
                there is none), labelled with p-values for -log10(p) maps.
            on_message: Called with a line about what the sheet shows.
        """
        self.source = viewer
        self.render_window = render_window
        self.pane = int(pane)
        self.columns = int(columns)
        self.rows = int(rows)
        self.labels = bool(labels)
        self.colorbar = bool(colorbar)
        self.on_message = on_message
        self.slices = [float(v) for v in slices] if slices else None
        self.start_mm, self.step_mm, self.stop_mm = (
            tuple(float(v) for v in slices_mm) if slices_mm
            else self._default_range())

        self._renderers: List[vtkRenderer] = []
        self._keep_alive: List = []
        self._colorbar_renderer: Optional[vtkRenderer] = None
        self.colorbar_actor: Optional[vtkScalarBarActor] = None
        # Each renderer only clears its own viewport, so a sheet with fewer
        # tiles than before would keep the old ones in the empty corner.  This
        # one covers the whole window and is never removed.
        self._background = vtkRenderer()
        self._background.SetViewport(0.0, 0.0, 1.0, 1.0)
        self._background.SetBackground(0, 0, 0)
        self._background.SetInteractive(0)
        self.render_window.AddRenderer(self._background)

    # -------- where the slices are --------
    def _world_axis(self) -> int:
        """World axis the slices step along (x, y or z)."""
        axis = self.source._pane_axis[self.pane]
        direction = self.source._voxel_axis_directions()[axis]
        return max(range(3), key=lambda a: abs(direction[a]))

    def axis_letter(self) -> str:
        """Name of that axis, for labels and for the toolbar."""
        return "xyz"[self._world_axis()]

    def _mm_for_index(self, index: int) -> float:
        """Millimetre position of a slice, along the axis it cuts."""
        axis = self.source._pane_axis[self.pane]
        position = list(self.source._ijk or [0, 0, 0])
        position[axis] = index
        return self.source._world_from_index(tuple(position))[self._world_axis()]

    def _index_for_mm(self, value: float) -> int:
        """Slice that sits at *value* millimetres (rounded to the voxel grid)."""
        axis = self.source._pane_axis[self.pane]
        world = list(self.source.get_world_position() or (0.0, 0.0, 0.0))
        world[self._world_axis()] = float(value)
        return int(round(self.source._index_from_world(tuple(world))[axis]))

    def _extent_mm(self) -> Tuple[float, float]:
        """First and last millimetre position the volume covers on this axis."""
        axis = self.source._pane_axis[self.pane]
        extent = self.source._image.GetExtent()
        ends = (self._mm_for_index(extent[2 * axis]),
                self._mm_for_index(extent[2 * axis + 1]))
        return (min(ends), max(ends))

    def _default_range(self) -> Tuple[float, float, float]:
        """A dozen slices across the volume, in whole millimetres.

        Only a starting point: start, step and stop are what the toolbar edits,
        the way the ``slices`` vector is written in ``cat_vol_slice_overlay``.
        """
        low, high = self._extent_mm()
        margin = 0.12 * (high - low)
        start = round(low + margin)
        stop = round(high - margin)
        step = max(1.0, round((stop - start) / 11.0))
        return (float(start), float(step), float(stop))

    def set_slices(self, slices: Optional[Sequence[float]]):
        """Use an explicit list of millimetre positions (None: back to the series)."""
        self.slices = [float(v) for v in slices] if slices else None

    def slice_positions(self) -> List[float]:
        """The millimetre positions to show.

        An explicit list is taken as it is; otherwise the series start,
        start+step, … up to stop.  Positions outside the volume are dropped
        either way — clamping them would repeat the end slice.
        """
        low, high = self._extent_mm()

        def inside(value: float) -> bool:
            return low - 1e-6 <= value <= high + 1e-6

        if self.slices is not None:
            return [round(v, 3) for v in self.slices if inside(v)][:self.MAX_SLICES]

        step = abs(self.step_mm)
        if step <= 0:
            return []
        start, stop = self.start_mm, self.stop_mm
        if stop < start:
            start, stop = stop, start
        positions = []
        # A hair over stop, so a stop that lands exactly on a step is included
        while start <= stop + 1e-6 and len(positions) < self.MAX_SLICES:
            if inside(start):
                positions.append(round(start, 3))
            start += step
        return positions

    def _slice_indices(self) -> List[int]:
        """Voxel slices for the millimetre positions, in the volume."""
        axis = self.source._pane_axis[self.pane]
        extent = self.source._image.GetExtent()
        indices = []
        for position in self.slice_positions():
            index = self._index_for_mm(position)
            if extent[2 * axis] <= index <= extent[2 * axis + 1]:
                indices.append(index)
        return indices

    def _grid(self, count: Optional[int] = None) -> Tuple[int, int]:
        """Columns and rows of the sheet.

        Fixed where asked for, worked out for the rest: with neither given the
        sheet is kept roughly square, and one of the two determines the other.
        """
        count = len(self._slice_indices()) if count is None else int(count)
        count = max(1, count)
        if self.columns > 0 and self.rows > 0:
            return self.columns, self.rows
        if self.columns > 0:
            return self.columns, int(math.ceil(count / self.columns))
        if self.rows > 0:
            return int(math.ceil(count / self.rows)), self.rows
        columns = max(1, int(math.ceil(math.sqrt(count))))
        return columns, int(math.ceil(count / columns))

    def _slice_label(self, index: int) -> str:
        """Where the slice is, in millimetres along the axis it cuts."""
        return f"{self.axis_letter()} = {self._mm_for_index(index):.0f}"

    # -------- building --------
    def build(self):
        """Lay the slices out, one renderer each."""
        for renderer in self._renderers:
            self.render_window.RemoveRenderer(renderer)
        self._renderers = []
        self._keep_alive = []
        if self._colorbar_renderer is not None:
            self.render_window.RemoveRenderer(self._colorbar_renderer)
            self._colorbar_renderer = None
            self.colorbar_actor = None

        source = self.source
        indices = self._slice_indices()
        columns, rows = self._grid(len(indices))
        dropped = max(0, len(indices) - columns * rows)
        if dropped:
            # Both columns and rows were given, and they do not hold every
            # slice; showing the first ones beats silently changing the layout
            indices = indices[:columns * rows]
        self._report(len(indices), dropped)
        axis = source._pane_axis[self.pane]
        extent = list(source._image.GetExtent())
        template = source.renderers[self.pane].GetActiveCamera()
        floor = self.COLORBAR_HEIGHT if self.colorbar else 0.0

        for position, index in enumerate(indices):
            renderer = vtkRenderer()
            renderer.SetBackground(0, 0, 0)
            column = position % columns
            row = position // columns
            height = (1.0 - floor) / rows
            renderer.SetViewport(column / columns, 1.0 - (row + 1) * height,
                                 (column + 1) / columns, 1.0 - row * height)

            display = list(extent)
            display[2 * axis] = display[2 * axis + 1] = index
            for actor in self._slice_actors(display):
                renderer.AddActor(actor)
                self._keep_alive.append(actor)

            if self.labels:
                label = vtkTextActor()
                label.SetInput(self._slice_label(index))
                prop = label.GetTextProperty()
                prop.SetFontFamilyToArial()
                prop.SetFontSize(12)
                prop.SetColor(0.9, 0.9, 0.6)
                coordinate = label.GetPositionCoordinate()
                coordinate.SetCoordinateSystemToNormalizedViewport()
                coordinate.SetValue(0.04, 0.04)
                renderer.AddViewProp(label)
                self._keep_alive.append(label)

            camera = renderer.GetActiveCamera()
            camera.SetParallelProjection(1)
            # Same view direction as the pane this montage cuts along
            focal = template.GetFocalPoint()
            position_3d = template.GetPosition()
            camera.SetFocalPoint(*focal)
            camera.SetPosition(*position_3d)
            camera.SetViewUp(*template.GetViewUp())
            renderer.ResetCamera()

            # After the camera is set: the image alone frames the tile, as the
            # volume frames a pane, so a surface reaching beyond the image does
            # not shrink this slice against the others.  The outlines sit off
            # the slice plane, which the clipping range has to take in.
            for actor in self._outline_actors(display):
                renderer.AddActor(actor)
                self._keep_alive.append(actor)
            renderer.ResetCameraClippingRange()
            self.render_window.AddRenderer(renderer)
            self._renderers.append(renderer)

        # Every tile at the same scale, so the slices are comparable
        scales = [r.GetActiveCamera().GetParallelScale() for r in self._renderers]
        if scales:
            for renderer in self._renderers:
                renderer.GetActiveCamera().SetParallelScale(max(scales))
        if self.colorbar:
            self._build_colorbar()
        self.render_window.Render()

    def _report(self, shown: int, dropped: int = 0):
        """Say what the sheet ended up showing, and why it is not more."""
        if not shown:
            low, high = self._extent_mm()
            message = (f"No slice in that range — the volume covers "
                       f"{low:.0f} … {high:.0f} mm")
        elif self.slices is not None:
            message = f"{shown} slices"
            if len(self.slices) > shown:
                message += f" ({len(self.slices) - shown} outside the volume)"
        else:
            message = f"{shown} slices, {self.step_mm:g} mm apart"
            if dropped:
                message += f" ({dropped} more do not fit the sheet)"
            elif len(self.slice_positions()) >= self.MAX_SLICES:
                message += f" (at most {self.MAX_SLICES})"
        if self.on_message is not None:
            self.on_message(message)
        return message

    def _colorbar_lut(self):
        """Lookup table and value range the bar should show."""
        source = self.source
        if source._overlay_image is not None:
            return source._overlay_lut(), tuple(source.overlay_range)
        window, level = source.get_window_level()
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetTableRange(level - 0.5 * window, level + 0.5 * window)
        for i in range(256):
            grey = i / 255.0
            lut.SetTableValue(i, grey, grey, grey, 1.0)
        lut.Build()
        return lut, (level - 0.5 * window, level + 0.5 * window)

    def _build_colorbar(self):
        """A colour bar under the sheet, in p-values for a -log10(p) overlay."""
        lut, value_range = self._colorbar_lut()
        bar = vtkScalarBarActor()
        bar.SetLookupTable(lut)
        bar.SetOrientationToHorizontal()
        bar.SetPosition(0.3, 0.25)
        bar.SetWidth(0.4)
        bar.SetHeight(0.55)
        bar.SetTitle(" ")
        try:
            bar.SetAnnotationTextScaling(False)
            bar.UnconstrainedFontSizeOn()
        except Exception:
            pass
        for prop in (bar.GetLabelTextProperty(), bar.GetAnnotationTextProperty()):
            prop.SetFontFamilyToArial()
            prop.SetFontSize(14)
            prop.SetColor(0.92, 0.92, 0.92)
            prop.SetItalic(False)
            prop.SetBold(False)

        # A statistic map is read as p-values, exactly as in the surface viewer
        ticks = []
        if is_logp_overlay(self.source.overlay_path):
            ticks = logp_colorbar_ticks(value_range[0], value_range[1],
                                        self.source.overlay_clip)
        show_p_values(bar, lut, ticks)
        if not ticks:
            bar.SetNumberOfLabels(5)
            # VTK's default format prints '170.' for 170
            bar.SetLabelFormat("%.4g")

        renderer = vtkRenderer()
        renderer.SetViewport(0.0, 0.0, 1.0, self.COLORBAR_HEIGHT)
        renderer.SetBackground(0, 0, 0)
        renderer.SetInteractive(0)
        renderer.AddViewProp(bar)
        self.render_window.AddRenderer(renderer)
        self._colorbar_renderer = renderer
        #: The bar itself, so its labelling can be inspected
        self.colorbar_actor = bar
        self._keep_alive.append(bar)

    def _slice_actors(self, display_extent: Sequence[int]) -> List[vtkImageActor]:
        """Image (and overlay) actor for one slice of the montage."""
        source = self.source
        actors = []
        window, level = source.get_window_level()

        colours = vtkImageMapToWindowLevelColors()
        colours.SetInputData(source._image)
        colours.SetWindow(window)
        colours.SetLevel(level)
        image_actor = vtkImageActor()
        image_actor.GetMapper().SetInputConnection(colours.GetOutputPort())
        image_actor.SetInterpolate(1 if source.interpolate else 0)
        self._keep_alive.append(colours)
        actors.append(image_actor)

        if source._overlay_image is not None:
            overlay_colours = vtkImageMapToColors()
            overlay_colours.SetInputData(source._overlay_image)
            overlay_colours.SetLookupTable(source._overlay_lut())
            overlay_colours.SetOutputFormatToRGBA()
            overlay_actor = vtkImageActor()
            overlay_actor.GetMapper().SetInputConnection(
                overlay_colours.GetOutputPort())
            overlay_actor.SetInterpolate(0)
            self._keep_alive.append(overlay_colours)
            actors.append(overlay_actor)

        for offset, actor in enumerate(actors):
            actor.SetDisplayExtent(*display_extent)
            if source._world_from_header:
                matrix = source._world_matrix()
                if offset:      # lift the overlay off the image plane
                    shift = source._camera_offset(self.pane, 0.25)
                    for row in range(3):
                        matrix.SetElement(row, 3,
                                          matrix.GetElement(row, 3) + shift[row])
                actor.SetUserMatrix(matrix)
        return actors

    def _outline_actors(self, display_extent: Sequence[int]) -> List[vtkActor]:
        """Volume contours and surface outlines for one slice of the montage.

        A sheet that left them out would show bare slices where the viewer it
        was made from shows a segmentation or a surface on them — and that
        figure is what a montage is usually made for.  The lines come out of
        the pipelines of the source viewer's panes, so level, colour, width,
        the colouring by per-vertex values and the lift towards the camera are
        the pane's; only the slice is the tile's.  What is hidden in the pane
        is hidden here as well.
        """
        source = self.source
        actors: List[vtkActor] = []

        def add(actor, in_pane):
            if in_pane is not None:
                actor.SetVisibility(in_pane.GetVisibility())
            actors.append(actor)

        for entry in source.contours:
            squares, actor = source._contour_outline(entry, self.pane)
            squares.SetImageRange(*display_extent)
            add(actor, entry['actors'][self.pane])

        if source.surfaces:
            # Any point of the slice places the cutting plane; the one used is
            # where the cursor of the viewer would be on this slice
            axis = source._pane_axis[self.pane]
            position = list(source._ijk or [0, 0, 0])
            position[axis] = display_extent[2 * axis]
            origin = source._world_from_index(tuple(position))
            shown = source._surface_contours[self.pane]
            for number, surface in enumerate(source.surfaces):
                outline = source._surface_outline(surface, self.pane, origin)
                in_pane = shown[number]['actors'] if number < len(shown) else ()
                for line, actor in enumerate(outline['actors']):
                    add(actor, in_pane[line] if line < len(in_pane) else None)
        return actors


def render_montage(viewer: CatImageViewer, path: str,
                   size: Tuple[int, int] = (1200, 900), scale: int = 1,
                   **montage_kwargs) -> str:
    """Write a montage of *viewer* to a PNG without opening a window."""
    window = vtkRenderWindow()
    try:
        window.SetOffScreenRendering(1)
        window.SetMultiSamples(0)
    except Exception:
        pass
    window.SetSize(int(size[0]), int(size[1]))
    montage = Montage(viewer, window, **montage_kwargs)
    montage.build()
    return write_png(window, path, scale=scale)


class MontageWindow(QtWidgets.QMainWindow):
    """Window around :class:`Montage`, with the sheet settings in a toolbar."""

    AXES = Montage.AXES
    MAX_SLICES = Montage.MAX_SLICES

    def __init__(self, viewer: CatImageViewer, title: str = "Montage",
                 pane: int = VIEW_AXIAL,
                 slices_mm: Optional[Tuple[float, float, float]] = None,
                 slices: Optional[Sequence[float]] = None,
                 columns: int = 0, rows: int = 0, labels: bool = True,
                 colorbar: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{title} — montage")

        central = QtWidgets.QWidget(self)
        box = QtWidgets.QVBoxLayout(central)
        box.setContentsMargins(0, 0, 0, 0)
        self.setCentralWidget(central)
        self.vtk_widget = QVTKRenderWindowInteractor(central)
        box.addWidget(self.vtk_widget, 1)
        self.render_window = self.vtk_widget.GetRenderWindow()

        self.montage = Montage(
            viewer, self.render_window, pane=pane, slices_mm=slices_mm,
            slices=slices, columns=columns, rows=rows, labels=labels,
            colorbar=colorbar,
            on_message=lambda text: self.statusBar().showMessage(text))

        bar = self.addToolBar("Montage")
        bar.setMovable(False)
        self.axis_combo = QtWidgets.QComboBox()
        self.axis_combo.addItems([label for label, _ in Montage.AXES])
        self.axis_combo.setCurrentIndex(
            [p for _, p in Montage.AXES].index(self.montage.pane))
        self.axis_combo.currentIndexChanged.connect(self._axis_changed)
        bar.addWidget(QtWidgets.QLabel(" Slices "))
        bar.addWidget(self.axis_combo)

        # start : step : stop in mm, as the slices are written down in
        # cat_vol_slice_overlay
        self.range_label = QtWidgets.QLabel(
            f"  {self.montage.axis_letter()} mm (start step stop) ")
        bar.addWidget(self.range_label)
        self.range_spins: List[QtWidgets.QDoubleSpinBox] = []
        for value, low in ((self.montage.start_mm, -9999.0),
                           (self.montage.step_mm, 0.1),
                           (self.montage.stop_mm, -9999.0)):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(low, 9999.0)
            spin.setDecimals(1)
            spin.setValue(value)
            spin.setKeyboardTracking(False)
            spin.setFixedWidth(76)
            spin.valueChanged.connect(self._range_changed)
            self.range_spins.append(spin)
            bar.addWidget(spin)
        reset = bar.addAction("Fit")
        reset.setToolTip("Start, step and stop across the whole volume")
        reset.triggered.connect(self.fit_range)

        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Columns "))
        self.columns_spin = QtWidgets.QSpinBox()
        self.columns_spin.setRange(0, 20)
        self.columns_spin.setSpecialValueText("auto")
        self.columns_spin.setValue(self.montage.columns)
        self.columns_spin.valueChanged.connect(self._layout_changed)
        bar.addWidget(self.columns_spin)
        bar.addWidget(QtWidgets.QLabel(" Rows "))
        self.rows_spin = QtWidgets.QSpinBox()
        self.rows_spin.setRange(0, 20)
        self.rows_spin.setSpecialValueText("auto")
        self.rows_spin.setValue(self.montage.rows)
        self.rows_spin.valueChanged.connect(self._layout_changed)
        bar.addWidget(self.rows_spin)

        self.colorbar_box = QtWidgets.QCheckBox("Colorbar")
        self.colorbar_box.setChecked(self.montage.colorbar)
        self.colorbar_box.toggled.connect(self._colorbar_changed)
        bar.addSeparator()
        bar.addWidget(self.colorbar_box)

        bar.addSeparator()
        save = bar.addAction("Save…")
        save.triggered.connect(self.save_screenshot_dialog)

        self.resize(900, 700)
        self.montage.build()
        QtCore.QTimer.singleShot(0, self._post_show)

    # -------- interaction --------
    def _axis_changed(self, index: int):
        """Another orientation: its millimetres are different ones."""
        self.montage.pane = Montage.AXES[int(index)][1]
        self.fit_range()

    def _range_changed(self, _value=None):
        # Typing a series replaces a list that was passed in
        self.montage.set_slices(None)
        (self.montage.start_mm, self.montage.step_mm,
         self.montage.stop_mm) = (spin.value() for spin in self.range_spins)
        self.montage.build()

    def _layout_changed(self, _value=None):
        self.montage.columns = self.columns_spin.value()
        self.montage.rows = self.rows_spin.value()
        self.montage.build()

    def _colorbar_changed(self, checked: bool):
        self.montage.colorbar = bool(checked)
        self.montage.build()

    def fit_range(self):
        """Put start, step and stop back across the whole volume."""
        self.montage.set_slices(None)
        (self.montage.start_mm, self.montage.step_mm,
         self.montage.stop_mm) = self.montage._default_range()
        for spin, value in zip(self.range_spins,
                               (self.montage.start_mm, self.montage.step_mm,
                                self.montage.stop_mm)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.range_label.setText(
            f"  {self.montage.axis_letter()} mm (start step stop) ")
        self.montage.build()

    def _post_show(self):
        try:
            self.vtk_widget.Initialize()
            self.render_window.Render()
        except Exception:
            pass

    def save_screenshot_dialog(self):
        """Ask where to write the sheet and save it."""
        path = ask_and_save_png(
            self, "montage.png", lambda p: write_png(self.render_window, p, scale=2))
        if path:
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}", 4000)


def parse_slices(text: str) -> Tuple[Optional[List[float]], Optional[Tuple[float, float, float]]]:
    """Read a slice specification into either a list or a start/step/stop series.

    Two forms, both in millimetres, as they are written in
    ``cat_vol_slice_overlay``::

        "25 30 40 80"      an explicit list (commas work as well)
        "-40:10:60"        start:step:stop, or start:stop for 1 mm steps

    Returns:
        ``(list, None)`` or ``(None, (start, step, stop))``.

    Raises:
        ValueError: when the text is neither.
    """
    text = str(text).strip()
    if not text:
        raise ValueError("no slices given")
    if ":" in text:
        parts = [p for p in text.split(":") if p.strip()]
        try:
            values = [float(p) for p in parts]
        except ValueError:
            raise ValueError(f"cannot read the slice range {text!r}")
        if len(values) == 2:
            return None, (values[0], 1.0, values[1])
        if len(values) == 3:
            return None, (values[0], values[1], values[2])
        raise ValueError("a slice range is start:step:stop or start:stop")
    try:
        values = [float(p) for p in text.replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"cannot read the slice list {text!r}")
    if not values:
        raise ValueError("no slices given")
    return values, None
