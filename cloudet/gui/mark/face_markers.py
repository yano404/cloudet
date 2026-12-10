"""The markers of the plane shown on the Mark map."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import count
from math import hypot, isfinite
from weakref import ref

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QRectF, QSignalBlocker, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QContextMenuEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QGraphicsEllipseItem, QHeaderView, QMenu, QMessageBox, QSizePolicy,
    QStyledItemDelegate, QTableWidget, QTableWidgetItem,
)

from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.errors import report_exception
from cloudet.core.circular_feature import FeatureFrame
from cloudet.data.schema import plane_from_json
from cloudet.mark.stickers import is_marker_circle
from cloudet.gui.mark.marker_quality import sigma_text
from cloudet.gui.mark.marker_view_glyphs import MarkerViewDelegate, SECTOR_DEGREES
from cloudet.mark.marker_views import MarkerLocation, SECTOR_COUNT, measure_marker_views
from cloudet.gui.common.one_at_a_time import OneAtATime
from cloudet.gui.mark.entity_labels import circle_label

__all__ = ["FaceMarkers"]

_SIGMA_NOTE = ("Centre spread from point noise only. Values below 10 µm cannot be resolved. "
               "Excludes bias from uneven rim visibility (about 0.2 mm). An outlier indicator, not a weight.")
_NAME_COLUMN = 1
_DELETE_KEYS = (Qt.Key_Delete, Qt.Key_Backspace)
_READING_VIEWS = "Calculating marker views …"
_VIEW_EXPLANATION = (
    "Inner ring: sticker edge (0.6–1.0 × radius).\n"
    "Outer ring: surrounding face (1.3–2.1 × radius).\n"
    "24 directions of 15° each. Up is +v and right is +u, as on the map.\n"
    "A darker sector has points in more of its four radial cells.\n"
    "Click to sort by least visible first, by sticker edge then surrounding face."
)


@dataclass(frozen=True)
class _Marker:
    index: int
    name: str
    export: str | None
    u: float
    v: float
    radius: float
    sigma: float | None
    up: tuple | None
    feature_coverage: float | None
    ring_coverage: float | None
    warnings: tuple[str, ...]

    @property
    def geometry(self):
        return MarkerLocation(self.index, self.u, self.v, self.radius, self.up)


@dataclass(frozen=True)
class _ViewRequest:
    key: tuple
    points: np.ndarray = field(compare=False, repr=False)
    indices: np.ndarray = field(compare=False, repr=False)
    frame: FeatureFrame = field(compare=False, repr=False)
    params: object = field(compare=False)
    markers: tuple[_Marker, ...] = field(compare=False)


def _compute_views(request, cancelled):
    return measure_marker_views(
        request.points, request.indices, request.frame, request.params,
        tuple(marker.geometry for marker in request.markers), cancelled,
    )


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
    """Show the markers of the active map and follow its selection."""

    _delete_requested = Signal(object)
    _rename_requested = Signal(object, int, str)

    def __init__(self, panel):
        super().__init__(0, 4)
        self.panel = panel
        self.host = panel.win
        self.face = None
        self.markers = ()
        self._view_inputs = None
        self._height_budget = None
        self._view_jobs = OneAtATime(self._start_views)
        self._view_cache = OrderedDict()
        self._cloud_versions = {}
        self._next_cloud_version = count()
        self._index_versions = OrderedDict()
        self.setHorizontalHeaderLabels(("view", "name", "u, v (mm)", "status"))
        view_header = self.horizontalHeaderItem(0)
        view_header.setData(Qt.InitialSortOrderRole, Qt.AscendingOrder)
        view_header.setToolTip(_VIEW_EXPLANATION)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(28)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.resizeSection(0, 50)
        header.setSectionResizeMode(_NAME_COLUMN, QHeaderView.Stretch)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setItemDelegateForColumn(0, MarkerViewDelegate(self))
        self.setItemDelegateForColumn(_NAME_COLUMN, _NameDelegate(self))
        self.setSortingEnabled(True)
        self.sortByColumn(_NAME_COLUMN, Qt.AscendingOrder)
        self.itemSelectionChanged.connect(self._select_row)
        # Editing can rebuild the table, so let the delegate finish using its row first.
        self._rename_requested.connect(self._rename_current, Qt.QueuedConnection)
        self._delete_requested.connect(self._delete_selected, Qt.QueuedConnection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self._resize_to_rows()

        import pyqtgraph as pg

        self.highlight = QGraphicsEllipseItem()
        self.highlight.setPen(pg.mkPen("#286dcc", width=3))
        self.highlight.setZValue(20)
        self.highlight.hide()
        self.host.uv_panel.map_plot.addItem(self.highlight, ignoreBounds=True)

    def sizeHint(self):  # noqa: N802 (Qt)
        return QSize(320, self.maximumHeight())

    def _resize_to_rows(self, face_rows=0):
        header = self.horizontalHeader().sizeHint().height() + 2 * self.frameWidth()
        row_height = self.verticalHeader().defaultSectionSize()
        preferred_rows = max(3, min(8, max(self.rowCount(), face_rows)))
        self._preferred_height = header + preferred_rows * row_height
        self.setMinimumHeight(header + 3 * row_height)
        self._apply_height_budget()

    def set_height_budget(self, height):
        if height != self._height_budget:
            self._height_budget = height
            self._apply_height_budget()

    def _apply_height_budget(self):
        height = self._preferred_height
        if self._height_budget is not None:
            minimum = self.minimumHeight()
            row = self.verticalHeader().defaultSectionSize()
            extra_rows = max(0, self._height_budget - minimum) // row
            height = min(height, minimum + extra_rows * row)
        self.setMaximumHeight(height)
        self.updateGeometry()

    def _face_row_capacity(self):
        # Reserve the source face's table space while a region refit is shown.
        # The rows shown still belong to the active plane.
        target = self.panel.current_target()
        if isinstance(target, str) or target[2] != "plane":
            return 0
        group, plane, _ = target
        plane_index = int(plane.get("plane_index", 0))
        planes = {plane_index}
        while "selection_refit" in (plane.get("reasons") or ()):
            source_index = int(plane.get("source_plane_index", 0))
            if source_index in planes:
                break
            plane = self.panel.find_plane(group, source_index)
            if plane is None:
                break
            planes.add(source_index)

        counts = Counter(int(circle.get("support_plane_index", -1))
                         for circle in group["fit"].get("circles") or () if is_marker_circle(circle))
        return max(counts[index] for index in planes)

    def _current_markers(self):
        host = self.host
        view = host.uv_panel.data
        if view is None or view.get("kind") != "plane" or not self.panel.has_current_map:
            return None, ()
        group = host.edits.active_group()
        plane = self.panel.active_plane_entry()
        if group is None or plane is None:
            return None, ()
        basis = host.edits.aux_peek(plane).get("uv_basis")
        if basis is None:
            return None, ()
        gid, pi = group["id"], int(plane.get("plane_index", 0))
        face = host.state.open_scan, gid, pi
        scan_rows = host.stickers.marker_rows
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
            up = circle.get("feature_normal")
            result.append(_Marker(index, circle_label(circle), row.export_name if row is not None else None,
                                  float(delta @ basis["u"]), float(delta @ basis["v"]),
                                  float(circle["diameter_mm"]) / 2, sigma, tuple(up) if up is not None else None,
                                  quality.get("feature_coverage"), quality.get("ring_coverage"),
                                  tuple(dict.fromkeys(warnings))))
        return face, tuple(result)

    def refresh(self):
        face, markers = self._current_markers()
        selected = self.host.edits.selected_circle
        self.highlight.hide()
        with QSignalBlocker(self):
            request = self._view_request(face, markers) if markers else None
            inputs = request.key if request is not None else None
            if (face, markers, inputs) != (self.face, self.markers, self._view_inputs):
                selected_rows = {i.data(Qt.UserRole) for i in self.selectionModel().selectedRows(_NAME_COLUMN)}
                if face != self.face:
                    selected_rows.clear()
                self.face, self.markers, self._view_inputs = face, markers, inputs
                self._fill()
                self.clearSelection()
                for row in range(self.rowCount()):
                    item = self.item(row, _NAME_COLUMN)
                    if item.data(Qt.UserRole) in selected_rows:
                        self.selectionModel().select(self.indexFromItem(item),
                                                     QItemSelectionModel.Select | QItemSelectionModel.Rows)
                if request is not None and inputs in self._view_cache:
                    self._view_jobs.cancel()
                    self._view_cache.move_to_end(inputs)
                    self._apply_views(self._view_cache[inputs])
                elif request is not None:
                    self._view_jobs.request(request)
                else:
                    self._view_jobs.cancel()
            for row in range(self.rowCount()):
                if self.item(row, _NAME_COLUMN).data(Qt.UserRole) == selected:
                    if not self.selectionModel().isRowSelected(row):
                        self.selectRow(row)
                    self.setCurrentCell(row, _NAME_COLUMN, QItemSelectionModel.NoUpdate)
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
            view = _SortCell("", (SECTOR_COUNT + 1, SECTOR_COUNT + 1))
            view.setFlags(view.flags() & ~Qt.ItemIsEditable)
            self.setItem(row, 0, view)
            status = QTableWidgetItem("Warning" if marker.warnings else "OK")
            if marker.warnings:
                status.setForeground(QColor("#9a5700"))
                status.setToolTip("\n".join(marker.warnings))
            self.setItem(row, _NAME_COLUMN, name)
            for column, cell in enumerate((pos, status), 2):
                cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                self.setItem(row, column, cell)
        self.setSortingEnabled(True)
        self._resize_to_rows(self._face_row_capacity())

    def _view_request(self, face, markers):
        entry = self.panel.active_plane_entry()
        basis = self.host.edits.aux_peek(entry)["uv_basis"]
        plane = plane_from_json(entry)
        center = np.asarray(basis["center"])
        origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
        frame = FeatureFrame.from_axes(origin, basis["u"], basis["v"], plane.normal)
        params = self.host.state.settings.features
        points = self.host.state.full_points
        cloud_ref, version = self._cloud_versions.get(face[0], (None, None))
        if cloud_ref is None or cloud_ref() is not points:
            version = next(self._next_cloud_version)
            self._cloud_versions[face[0]] = (ref(points), version)
        indices = self.host.edits.active_group()["indices"]
        group_key = face[:2]
        index_ref, digest = self._index_versions.get(group_key, (None, None))
        if index_ref is None or index_ref() is not indices:
            digest = blake2b(np.ascontiguousarray(indices), digest_size=16).digest()
            self._index_versions[group_key] = (ref(indices), digest)
        self._index_versions.move_to_end(group_key)
        if len(self._index_versions) > 64:
            self._index_versions.popitem(last=False)
        key = (face, version, digest, tuple(plane.as_array()), tuple(center), tuple(basis["u"]), tuple(basis["v"]),
               params, tuple(marker.geometry for marker in markers))
        return _ViewRequest(key, points, indices, frame, params, markers)

    def _start_views(self, request):
        self.host.outer.status(_READING_VIEWS, workspace="mark")
        self.host.outer.job_queue.launch(
            JobPurpose.MARKER_VIEWS, lambda cancelled: _compute_views(request, cancelled),
            lambda worker: self._views_finished(request, worker),
        )

    def _views_finished(self, request, worker):
        if not self._view_jobs.done(request) or self.host.closed or request.key != self._view_inputs:
            if self._view_jobs.running is None and self.host.outer.status_message(workspace="mark") == _READING_VIEWS:
                self.host.outer.status("Marker views cancelled", workspace="mark")
            return
        if worker.error is not None:
            report_exception(worker.error, "marker views")
            self.host.outer.status(f"error: marker view could not be calculated: {worker.error}", workspace="mark")
            return
        self._view_cache[request.key] = worker.result
        if len(self._view_cache) > 32:
            self._view_cache.popitem(last=False)
        self._apply_views(worker.result)
        if self.host.outer.status_message(workspace="mark") == _READING_VIEWS:
            self.host.outer.status("Marker views ready", workspace="mark")

    def stop_views(self):
        self._view_jobs.cancel()

    def _apply_views(self, result):
        by_index = {marker.index: marker for marker in self.markers}
        with QSignalBlocker(self):
            self.setSortingEnabled(False)
            for row in range(self.rowCount()):
                marker = by_index[self.item(row, _NAME_COLUMN).data(Qt.UserRole)]
                bands = result[marker.index]
                rim, ring = (sum(value > 0 for value in band) for band in bands)
                cell = self.item(row, 0)
                cell.key = (rim, ring)
                cell.setData(Qt.UserRole, bands)
                cell.setToolTip(self._view_tip(marker, rim, ring))
            self.setSortingEnabled(True)

    @staticmethod
    def _view_tip(marker, rim, ring):
        def coverage(value):
            return "—" if value is None else f"{value:.0%}"

        sigma = sigma_text(marker.sigma)
        return (f"Visible marker rim · {rim * SECTOR_DEGREES}°\n"
                f"Visible surrounding face · {ring * SECTOR_DEGREES}°\n"
                f"Fit feature coverage · {coverage(marker.feature_coverage)}\n"
                f"Fit ring coverage · {coverage(marker.ring_coverage)}\n"
                f"Center σ · {sigma + ' µm' if sigma else '—'}\n{_SIGMA_NOTE}")

    def _select_row(self):
        rows = self.selectionModel().selectedRows(_NAME_COLUMN)
        if rows:
            current = next((index for index in rows if index.row() == self.currentRow()), rows[0])
            self._select_circle(current.data(Qt.UserRole))

    def event(self, event):
        # Keep the outer window's Browser Backspace shortcut out of the table.
        if (event.type() == QEvent.ShortcutOverride and event.key() in _DELETE_KEYS
                and self.state() != QAbstractItemView.EditingState):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):  # noqa: N802 (Qt)
        if event.key() in _DELETE_KEYS and self.state() != QAbstractItemView.EditingState:
            event.accept()
            if not event.isAutoRepeat():
                self._delete_selected()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event):  # noqa: N802 (Qt)
        if event.reason() == QContextMenuEvent.Keyboard:
            target = self.currentIndex()
        else:
            target = self.indexAt(self.viewport().mapFromGlobal(event.globalPos()))
        if not target.isValid() or self.state() == QAbstractItemView.EditingState:
            return super().contextMenuEvent(event)
        if not self.selectionModel().isRowSelected(target.row()):
            self.selectRow(target.row())
        menu = QMenu(self.host.outer)
        delete = menu.addAction("Delete marker")
        face = self.face
        delete.triggered.connect(lambda: self._delete_requested.emit(face))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(event.globalPos())
        event.accept()

    def _delete_selected(self, expected_face=None):
        face = self.face
        if face is None or self.host.closed or self.host.outer.job_queue.sequence.busy:
            return
        if expected_face is not None and face != expected_face:
            return
        indices = {index.data(Qt.UserRole) for index in self.selectionModel().selectedRows(_NAME_COLUMN)}
        markers = [marker for marker in self.markers if marker.index in indices]
        if not markers:
            return
        prompt = f"Delete {markers[0].name}?" if len(markers) == 1 else (
            f"Delete {len(markers)} markers?\n" + ", ".join(marker.name for marker in markers)
        )
        box = QMessageBox(QMessageBox.Question, "Delete marker", prompt,
                          QMessageBox.Yes | QMessageBox.Cancel, self)
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        follow_button_colours(box)
        reply = self.host.outer.run_dialog(box)
        box.deleteLater()
        if reply == QMessageBox.Yes and self.face == face and not self.host.closed:
            targets = [(face[1], marker.index) for marker in markers]
            self.host.outer.guard(lambda: self.host.groups_panel.delete_circles(targets), workspace="mark")

    def _select_circle(self, index):
        if self.face is None:
            return
        if self.host.edits.selected_circle == index:
            return
        self.host.outer.guard(lambda: self.host.outer.project_state.mark.select(self.face[1], "circle", index), workspace="mark")

    def choose_at(self, u, v):
        if not self.markers:
            return False
        view = self.host.uv_panel.map_plot.getViewBox()
        padding = 4 * max(view.viewPixelSize())
        marker = min(self.markers, key=lambda m: hypot(u - m.u, v - m.v))
        if hypot(u - marker.u, v - marker.v) > marker.radius + padding:
            return False
        self._select_circle(marker.index)
        return True

    def rename(self, index, text):
        """Apply name changes after the editor returns control to the table."""
        self._rename_requested.emit(self.face, index, text)

    @Slot(object, int, str)
    def _rename_current(self, face, index, text):
        if self.face == face and face is not None and not self.host.closed:
            self.host.outer.guard(lambda: self.host.groups_panel.rename_circle(text, face[1], index), workspace="mark")
