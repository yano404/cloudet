"""The markers of the plane shown on the Mark map."""

from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np
from PySide6.QtCore import QRectF, QSignalBlocker, QSize, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QGraphicsEllipseItem, QHeaderView, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
)

from cloudet.registration.stickers import is_marker_circle
from cloudet.ui.feature_panel import sigma_text
from cloudet.ui.plane_labels import circle_label

__all__ = ["FaceMarkers"]

_SIGMA_NOTE = ("Largest in-plane scatter of the centre from fits to halves of the rim band. "
               "An outlier indicator, not a weight.")


@dataclass(frozen=True)
class _Marker:
    index: int
    name: str
    export: str | None
    u: float
    v: float
    radius: float
    sigma: float | None
    warnings: tuple[str, ...]


class _SortCell(QTableWidgetItem):
    def __init__(self, text, key):
        super().__init__(text)
        self.key = key

    def __lt__(self, other):
        return self.key < other.key if isinstance(other, _SortCell) else super().__lt__(other)


class _NameDelegate(QStyledItemDelegate):
    def setEditorData(self, editor, index):  # noqa: N802 (Qt)
        editor.setText(index.data(Qt.UserRole + 1))

    def setModelData(self, editor, model, index):  # noqa: N802 (Qt)
        self.parent().rename(index.data(Qt.UserRole), editor.text())


class FaceMarkers(QTableWidget):
    def __init__(self, panel):
        super().__init__(0, 4)
        self.panel = panel
        self.host = panel.win
        self.face = None
        self.markers = ()
        self.setHorizontalHeaderLabels(("name", "u, v (mm)", "center σ (µm)", "status"))
        self.horizontalHeaderItem(2).setToolTip(_SIGMA_NOTE)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(23)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setItemDelegateForColumn(0, _NameDelegate(self))
        self.setSortingEnabled(True)
        self.sortByColumn(0, Qt.AscendingOrder)
        self.itemSelectionChanged.connect(self._select_row)
        self.setMinimumHeight(74)

        import pyqtgraph as pg

        self.highlight = QGraphicsEllipseItem()
        self.highlight.setPen(pg.mkPen("#286dcc", width=3))
        self.highlight.setZValue(20)
        self.highlight.hide()
        self.host._uv_plot.addItem(self.highlight, ignoreBounds=True)

    def sizeHint(self):  # noqa: N802 (Qt)
        return QSize(310, 27 + 23 * max(2, min(6, self.rowCount())))

    def _current_markers(self):
        host = self.host
        view = host._uv_view
        if view is None or view.get("kind") != "plane" or not self.panel._uv_current:
            return None, ()
        group = host.active_group()
        plane = self.panel.active_plane_entry()
        if group is None or plane is None:
            return None, ()
        basis = host.aux_peek(plane).get("uv_basis")
        if basis is None:
            return None, ()
        gid, pi = group["id"], int(plane.get("plane_index", 0))
        face = host.open_scan, gid, pi
        scan_rows = (host.scans_panel._mk_rows or ((), None))[0]
        by_circle = {r.circle_index: r for r in scan_rows if r.scan == face[0] and r.group_id == gid}
        result = []
        for circle in group["fit"].get("circles") or ():
            if int(circle.get("support_plane_index", -1)) != pi or not is_marker_circle(circle):
                continue
            index = int(circle.get("circle_index", 0))
            delta = np.asarray(circle["center"]) - basis["center"]
            quality = circle.get("feature_quality") or {}
            sigma = quality.get("center_sigma_mm", circle.get("center_sigma_mm"))
            sigma = None if sigma is None or not isfinite(sigma) else float(sigma)
            row = by_circle.get(index)
            warnings = list(row.warnings if row is not None else quality.get("warnings") or ())
            if status := circle.get("status"):
                if status != "ok":
                    warnings.append(f"Fit status: {status}")
            result.append(_Marker(index, circle_label(circle), row.export_name if row is not None else None,
                                  float(delta @ basis["u"]), float(delta @ basis["v"]),
                                  float(circle["diameter_mm"]) / 2, sigma, tuple(dict.fromkeys(warnings))))
        return face, tuple(result)

    def refresh(self):
        face, markers = self._current_markers()
        selected = self.host._active_circle_index if self.host._tree_focus == "circle" else None
        self.highlight.hide()
        with QSignalBlocker(self):
            if (face, markers) != (self.face, self.markers):
                self.face, self.markers = face, markers
                self._fill()
            for row in range(self.rowCount()):
                if self.item(row, 0).data(Qt.UserRole) == selected:
                    if not self.selectionModel().isRowSelected(row):
                        self.selectRow(row)
                    marker = next(m for m in markers if m.index == selected)
                    self.highlight.setRect(QRectF(marker.u - marker.radius, marker.v - marker.radius,
                                                 2 * marker.radius, 2 * marker.radius))
                    self.highlight.show()
                    break
            else:
                self.clearSelection()
                self.setCurrentCell(-1, -1)

    def _fill(self):
        self.setSortingEnabled(False)
        self.setRowCount(len(self.markers))
        for row, marker in enumerate(self.markers):
            text = marker.name
            if marker.export and marker.export != marker.name:
                text += f" → {marker.export}"
            name = QTableWidgetItem(text)
            name.setData(Qt.UserRole, marker.index)
            name.setData(Qt.UserRole + 1, marker.name)
            name.setToolTip(f"{marker.name}\nSave as {marker.export}" if marker.export else marker.name)
            pos = _SortCell(f"{marker.u:.1f}, {marker.v:.1f}", (marker.u, marker.v))
            sigma = _SortCell(sigma_text(marker.sigma).replace("<", "< ") or "—",
                              marker.sigma if marker.sigma is not None else float("-inf"))
            sigma.setToolTip(_SIGMA_NOTE)
            status = QTableWidgetItem("Warning" if marker.warnings else "OK")
            if marker.warnings:
                status.setForeground(QColor("#9a5700"))
                status.setToolTip("\n".join(marker.warnings))
            self.setItem(row, 0, name)
            for column, cell in enumerate((pos, sigma, status), 1):
                cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                self.setItem(row, column, cell)
        self.setSortingEnabled(True)
        self.updateGeometry()

    def _select_row(self):
        rows = self.selectionModel().selectedRows()
        if rows:
            self._select_circle(rows[0].data(Qt.UserRole))

    def _select_circle(self, index):
        if self.face is None:
            return
        if self.host._tree_focus == "circle" and self.host._active_circle_index == index:
            return
        self.host.guard(lambda: self.host.model.select(self.face[1], "circle", index), busy=False)

    def choose_at(self, u, v):
        if not self.markers:
            return False
        view = self.host._uv_plot.getViewBox()
        padding = 4 * max(view.viewPixelSize())
        marker = min(self.markers, key=lambda m: hypot(u - m.u, v - m.v))
        if hypot(u - marker.u, v - marker.v) > marker.radius + padding:
            return False
        self._select_circle(marker.index)
        return True

    def rename(self, index, text):
        face = self.face

        def rename_current():
            if self.face == face and face is not None and not self.host.closed:
                self.host.guard(lambda: self.host.groups_panel._rename_circle(text, face[1], index), busy=False)

        QTimer.singleShot(0, self, rename_current)
