"""The windows CAT_SurfView opens beside the surface: cluster table, histogram."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen

from .colormaps import format_p_value_label

if TYPE_CHECKING:
    from .cat_surf_view import Viewer


class ClusterTableDialog(QtWidgets.QDialog):
    """The suprathreshold clusters of an overlay, as a table.

    What a statistical map is finally reported as: where the peaks are, how
    big they are and — with an atlas selected — what they are called.  Picking
    a row marks that peak on the surface, so the table and the view stay
    together.
    """

    def __init__(self, viewer: "Viewer", parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.setWindowTitle("Clusters")
        self.resize(760, 420)
        self.clusters: List[dict] = []

        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Threshold |value| >"))
        self.threshold = QtWidgets.QDoubleSpinBox()
        self.threshold.setDecimals(3)
        self.threshold.setRange(0.0, 1e6)
        self.threshold.setSingleStep(0.1)
        self.threshold.setValue(viewer._default_cluster_threshold())
        self.threshold.setKeyboardTracking(False)
        self.threshold.valueChanged.connect(lambda _v: self.refresh())
        row.addWidget(self.threshold)
        row.addWidget(QtWidgets.QLabel("   Smallest cluster (mm²)"))
        self.min_area = QtWidgets.QDoubleSpinBox()
        self.min_area.setDecimals(1)
        self.min_area.setRange(0.0, 1e6)
        self.min_area.setValue(10.0)
        self.min_area.setKeyboardTracking(False)
        self.min_area.valueChanged.connect(lambda _v: self.refresh())
        row.addWidget(self.min_area)
        row.addStretch(1)
        self.save_button = QtWidgets.QPushButton("Save CSV…")
        self.save_button.clicked.connect(self.save_csv)
        row.addWidget(self.save_button)
        layout.addLayout(row)

        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._row_selected)
        layout.addWidget(self.table, 1)

        self.summary = QtWidgets.QLabel("")
        layout.addWidget(self.summary)
        self.refresh()

    def columns(self) -> List[str]:
        names = ["hemi", "peak", "vertex", "x", "y", "z", "vertices", "area (mm²)"]
        if self.viewer._uses_logp_scale():
            names.insert(2, "p")
        if self.viewer._atlas:
            names.append(self.viewer._atlas['name'])
        return names

    def refresh(self):
        """Find the clusters again and fill the table."""
        self.clusters = self.viewer.collect_clusters(self.threshold.value(),
                                                     self.min_area.value())
        columns = self.columns()
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setRowCount(len(self.clusters))
        for row, cluster in enumerate(self.clusters):
            for column, text in enumerate(self._cells(cluster)):
                item = QtWidgets.QTableWidgetItem()
                # Numbers have to sort as numbers, not as text
                try:
                    item.setData(Qt.ItemDataRole.DisplayRole, float(text))
                except (TypeError, ValueError):
                    item.setText(str(text))
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        area = sum(c['area'] for c in self.clusters)
        self.summary.setText(
            f"{len(self.clusters)} clusters, {area:.0f} mm² in total"
            if self.clusters else "No cluster above the threshold")

    def _cells(self, cluster: dict) -> List:
        cells = [cluster['hemi'], round(cluster['peak_value'], 4),
                 cluster['peak_vertex'],
                 round(cluster['mm'][0], 1), round(cluster['mm'][1], 1),
                 round(cluster['mm'][2], 1),
                 cluster['vertices'], round(cluster['area'], 1)]
        if self.viewer._uses_logp_scale():
            cells.insert(2, format_p_value_label(cluster['peak_value']))
        if self.viewer._atlas:
            cells.append(cluster.get('region') or '-')
        return cells

    def _row_selected(self):
        """Mark the peak of the selected cluster on the surface."""
        rows = {index.row() for index in self.table.selectedIndexes()}
        if len(rows) != 1:
            return
        row, columns = rows.pop(), self.columns()
        hemi_item = self.table.item(row, columns.index("hemi"))
        vertex_item = self.table.item(row, columns.index("vertex"))
        if hemi_item is None or vertex_item is None:
            return
        # Both hemispheres count their vertices from zero
        peak = (hemi_item.text(), int(vertex_item.data(Qt.ItemDataRole.DisplayRole)))
        for cluster in self.clusters:
            if (cluster['hemi'], cluster['peak_vertex']) == peak:
                self.viewer.go_to_cluster(cluster)
                return

    def save_csv(self):
        """Write the table as it stands, for the paper or the supplement."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save cluster table", "clusters.csv", "CSV (*.csv)")
        if not path:
            return
        import csv
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.columns())
            for cluster in self.clusters:
                writer.writerow(self._cells(cluster))


class HistogramCanvas(QtWidgets.QWidget):
    """Simple widget to draw a histogram of given data using QPainter."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = np.array([], dtype=float)
        self._range = None  # optional (min, max)
        self.setMinimumSize(400, 250)

    def set_data(self, data: np.ndarray, value_range: Optional[Tuple[float, float]] = None):
        self._data = np.asarray(data, dtype=float)
        self._range = value_range if (value_range and value_range[1] > value_range[0]) else None
        self.update()

    def paintEvent(self, event):
        if self.rect().isEmpty():
            return
        p = QPainter(self)
        if not p.isActive():
            return
        p.fillRect(self.rect(), QColor(30, 30, 30))
        rect = self.rect().adjusted(40, 10, -10, -30)
        # Border
        p.setPen(QPen(QColor(200, 200, 200), 1))
        p.drawRect(rect)
        if self._data.size == 0:
            p.drawText(rect, Qt.AlignCenter, "No data")
            p.end(); return
        # Build histogram
        data = self._data
        if self._range is not None:
            lo, hi = self._range
            data = data[(data >= lo) & (data <= hi)]
        if data.size == 0:
            p.drawText(rect, Qt.AlignCenter, "No data in range")
            p.end(); return
        bins = 64
        lo = np.nanmin(data)
        hi = np.nanmax(data)
        if self._range is not None:
            lo, hi = self._range
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            p.drawText(rect, Qt.AlignCenter, "Invalid range")
            p.end(); return
        hist, edges = np.histogram(data, bins=bins, range=(lo, hi))
        hmax = hist.max() if hist.size else 1
        if hmax <= 0:
            p.drawText(rect, Qt.AlignCenter, "Empty histogram")
            p.end(); return
        # Draw bars
        bw = rect.width() / bins
        for i, h in enumerate(hist):
            x = rect.left() + i * bw
            w = max(1.0, bw - 1.0)
            hpx = int(round((h / hmax) * rect.height()))
            y = rect.bottom() - hpx
            p.fillRect(int(x), int(y), int(w), int(hpx), QBrush(QColor(80, 170, 255)))
        # X-axis ticks (min/mid/max)
        p.setPen(QPen(QColor(220, 220, 220), 1))
        labels = [(lo, rect.left()), ((lo + hi) / 2.0, rect.left() + rect.width() / 2.0), (hi, rect.right())]
        for val, xpos in labels:
            s = f"{val:.3g}"
            p.drawText(int(xpos) - 20, rect.bottom() + 18, 40, 16, Qt.AlignCenter, s)
        # Y-axis label for max count
        p.drawText(rect.left() - 35, rect.top(), 30, 16, Qt.AlignRight | Qt.AlignVCenter, str(int(hmax)))
        p.end()


class HistogramWindow(QtWidgets.QMainWindow):
    """A small window displaying a histogram of current overlay scalars."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Overlay histogram")
        self.resize(520, 340)
        central = QtWidgets.QWidget(self)
        vbox = QtWidgets.QVBoxLayout(central)
        vbox.setContentsMargins(6, 6, 6, 6)
        self._canvas = HistogramCanvas(central)
        vbox.addWidget(self._canvas, 1)
        self.setCentralWidget(central)

    def set_data(self, data: np.ndarray, value_range: Optional[Tuple[float, float]] = None):
        self._canvas.set_data(data, value_range)
