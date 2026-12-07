"""The markers of the plane shown on the Mark map."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import count
from math import hypot, isfinite
from weakref import ref

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QRectF, QSignalBlocker, QSize, QTimer, Qt
from PySide6.QtGui import QColor, QContextMenuEvent, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QAbstractItemView, QGraphicsEllipseItem, QHeaderView, QLabel, QMenu, QMessageBox, QSizePolicy,
    QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
)

from cloudet.app2.button_colours import follow_button_colours
from cloudet.app2.jobs import Job
from cloudet.core.circular_feature import FaceCloud, FeatureFrame, _ring_plane
from cloudet.project.schema import plane_from_json
from cloudet.registration.stickers import is_marker_circle
from cloudet.ui.feature_panel import sigma_text
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.plane_labels import circle_label

__all__ = ["FaceMarkers", "FaceViewLegend"]

_SIGMA_NOTE = ("Centre spread from point noise only. Values below 10 µm cannot be resolved. "
               "Excludes bias from uneven rim visibility (about 0.2 mm). An outlier indicator, not a weight.")
_ANGLES = 24
_RADII = 4
_SECTOR_DEGREES = 360 // _ANGLES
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
_LEGEND_BANDS = ((0,) * 6 + (2,) * 4 + (4,) * 14, (4,) * _ANGLES)


def _direction_counts(distance, angle, inner, outer):
    """The fit's occupancy grid, reduced to the occupied radii in each direction."""
    keep = (distance >= inner) & (distance < outer)
    sectors = np.floor((angle[keep] + np.pi) / (2 * np.pi / _ANGLES)).astype(np.int64) % _ANGLES
    radii = np.clip(((distance[keep] - inner) / (outer - inner) * _RADII).astype(np.int64), 0, _RADII - 1)
    cells = np.bincount(sectors * _RADII + radii, minlength=_ANGLES * _RADII)
    return tuple(map(int, np.count_nonzero(cells.reshape(_ANGLES, _RADII), axis=1)))


def _marker_view(cloud, marker, params):
    radius = marker.radius
    center = np.array([marker.u, marker.v])
    ring_inner = params.ring_inner_ratio * radius
    ring_outer = params.ring_outer_ratio * radius
    points = cloud.near(center, ring_outer)
    u, v = (points[:, :2] - center).T
    distance = np.hypot(u, v)
    angle = np.arctan2(v, u)
    ring = _direction_counts(distance, angle, ring_inner, ring_outer)
    datum = _ring_plane(points, center, ring_inner, ring_outer)
    if datum is None:
        return (0,) * _ANGLES, ring

    a, b, c = datum[0]
    height = points[:, 2] - (a * points[:, 0] + b * points[:, 1] + c)
    inner = params.band_inner_ratio * radius
    threshold = params.height_mm
    if marker.up is not None:
        side = 1 if np.dot(marker.up, cloud.frame.normal) >= 0 else -1
        feature = side * np.sign(threshold if threshold else 1) * height > abs(threshold)
        return _direction_counts(distance[feature], angle[feature], inner, radius), ring

    # Older rim fits may lack a signed feature normal. Compare both face sides.
    positive = height > abs(threshold)
    negative = height < -abs(threshold)
    counts = [_direction_counts(distance[mask], angle[mask], inner, radius) for mask in (positive, negative)]
    return max(counts, key=sum), ring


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
        return self.index, self.u, self.v, self.radius, self.up


@dataclass(frozen=True)
class _ViewRequest:
    key: tuple
    points: np.ndarray = field(compare=False, repr=False)
    indices: np.ndarray = field(compare=False, repr=False)
    frame: FeatureFrame = field(compare=False, repr=False)
    params: object = field(compare=False)
    markers: tuple[_Marker, ...] = field(compare=False)


def _compute_views(request, cancelled):
    if cancelled():
        return {}
    cloud = FaceCloud(request.points[request.indices], request.frame, request.params.slab_mm)
    result = {}
    for marker in request.markers:
        if cancelled():
            break
        result[marker.index] = _marker_view(cloud, marker, request.params)
    return result


class _SortCell(QTableWidgetItem):
    def __init__(self, text, key):
        super().__init__(text)
        self.key = key

    def __lt__(self, other):
        return self.key < other.key if isinstance(other, _SortCell) else super().__lt__(other)


class _ViewDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        self.initStyleOption(option, index)
        style = option.widget.style()
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        bands = index.data(Qt.UserRole)
        if bands is None:
            return
        _paint_view(painter, QRectF(option.rect), bands)


def _paint_view(painter, rect, bands):
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.translate(rect.center())
    scale = min(rect.width(), rect.height()) / 4.6
    painter.scale(scale, scale)
    for counts, inner, outer, color in zip(bands, (0.6, 1.3), (1.0, 2.1), ("#205f9e", "#4e5660")):
        inner_box = QRectF(-inner, -inner, 2 * inner, 2 * inner)
        outer_box = QRectF(-outer, -outer, 2 * outer, 2 * outer)
        for sector, count in enumerate(counts):
            # Qt angles run CCW from right, with positive v pointing up as in the map.
            start = -180 + sector * _SECTOR_DEGREES
            path = QPainterPath()
            path.arcMoveTo(outer_box, start)
            path.arcTo(outer_box, start, _SECTOR_DEGREES)
            path.arcTo(inner_box, start + _SECTOR_DEGREES, -_SECTOR_DEGREES)
            path.closeSubpath()
            fill = QColor(color)
            fill.setAlpha(25 + 55 * count)
            painter.fillPath(path, fill)
    painter.restore()


class FaceViewLegend(QLabel):
    """Show the same rings as the table alongside their labels."""

    def __init__(self):
        super().__init__("inner: sticker edge · outer: face around · filled: points seen")
        self.setStyleSheet("font-size: 11px; color: palette(text);")
        self.setContentsMargins(24, 0, 0, 0)
        self.setMinimumHeight(20)

    def paintEvent(self, event):  # noqa: N802 (Qt)
        super().paintEvent(event)
        with QPainter(self) as painter:
            _paint_view(painter, QRectF(0, (self.height() - 20) / 2, 20, 20), _LEGEND_BANDS)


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
        self.setItemDelegateForColumn(0, _ViewDelegate(self))
        self.setItemDelegateForColumn(_NAME_COLUMN, _NameDelegate(self))
        self.setSortingEnabled(True)
        self.sortByColumn(_NAME_COLUMN, Qt.AscendingOrder)
        self.itemSelectionChanged.connect(self._select_row)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self._resize_to_rows()

        import pyqtgraph as pg

        self.highlight = QGraphicsEllipseItem()
        self.highlight.setPen(pg.mkPen("#286dcc", width=3))
        self.highlight.setZValue(20)
        self.highlight.hide()
        self.host._uv_plot.addItem(self.highlight, ignoreBounds=True)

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
        target = self.panel._uv_target()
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
            up = circle.get("feature_normal")
            result.append(_Marker(index, circle_label(circle), row.export_name if row is not None else None,
                                  float(delta @ basis["u"]), float(delta @ basis["v"]),
                                  float(circle["diameter_mm"]) / 2, sigma, tuple(up) if up is not None else None,
                                  quality.get("feature_coverage"), quality.get("ring_coverage"),
                                  tuple(dict.fromkeys(warnings))))
        return face, tuple(result)

    def refresh(self):
        face, markers = self._current_markers()
        selected = self.host._active_circle_index if self.host._tree_focus == "circle" else None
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
            view = _SortCell("", (_ANGLES + 1, _ANGLES + 1))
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
        basis = self.host.aux_peek(entry)["uv_basis"]
        plane = plane_from_json(entry)
        center = np.asarray(basis["center"])
        origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
        frame = FeatureFrame.from_axes(origin, basis["u"], basis["v"], plane.normal)
        params = self.host.settings.features
        points = self.host.full_points
        cloud_ref, version = self._cloud_versions.get(face[0], (None, None))
        if cloud_ref is None or cloud_ref() is not points:
            version = next(self._next_cloud_version)
            self._cloud_versions[face[0]] = (ref(points), version)
        indices = self.host.active_group()["indices"]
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
        self.host.status(_READING_VIEWS)
        worker = Job(lambda cancelled: _compute_views(request, cancelled), self.host)
        worker.finished.connect(self._views_finished)
        worker.start()

    def _views_finished(self):
        worker = self.sender()
        try:
            request = self._view_jobs.running
            if not self._view_jobs.done(request) or self.host.closed or request.key != self._view_inputs:
                if self._view_jobs.running is None and self.host.statusBar().currentMessage() == _READING_VIEWS:
                    self.host.status("Marker views cancelled")
                return
            if worker.error is not None:
                self.host.status(f"error: marker view could not be calculated: {worker.error}")
                return
            self._view_cache[request.key] = worker.result
            if len(self._view_cache) > 32:
                self._view_cache.popitem(last=False)
            self._apply_views(worker.result)
            if self.host.statusBar().currentMessage() == _READING_VIEWS:
                self.host.status("Marker views ready")
        finally:
            worker.deleteLater()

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
        return (f"Visible marker rim · {rim * _SECTOR_DEGREES}°\n"
                f"Visible surrounding face · {ring * _SECTOR_DEGREES}°\n"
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
        delete.triggered.connect(lambda: QTimer.singleShot(0, self, lambda: self._delete_selected(face)))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(event.globalPos())
        event.accept()

    def _delete_selected(self, expected_face=None):
        face = self.face
        if face is None or self.host.closed or self.host.pumping:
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
            self.host.guard(lambda: self.host.groups_panel._delete_circles(targets), busy=False)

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
