"""The markers of the plane shown on the Mark map."""

from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import count
from math import hypot, isfinite
from time import monotonic
from weakref import ref

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QModelIndex, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QContextMenuEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QGraphicsEllipseItem, QHeaderView, QSizePolicy,
)
import pyqtgraph as pg

from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.commands import command
from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, RecordTable, RecordTableModel
from cloudet.core.circle_feature import FeatureFrame
from cloudet.data.schema import plane_from_json
from cloudet.mark.stickers import is_marker_circle
from cloudet.gui.mark.marker_quality import sigma_text
from cloudet.gui.mark.marker_view_glyphs import BANDS_ROLE, MarkerViewDelegate, SECTOR_DEGREES
from cloudet.core.constants import ANNULUS_SECTORS
from cloudet.mark.marker_views import MarkerLocation, measure_marker_views
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.gui.project_selection import CircleKey

__all__ = ["PlaneMarkers"]

_SIGMA_NOTE = ("Centre spread from point noise only. Values below 10 µm cannot be resolved. "
               "Excludes bias from uneven rim visibility (about 0.2 mm). An outlier indicator, not a weight.")
_NAME_COLUMN = 1
_DELETE_KEYS = (Qt.Key_Delete, Qt.Key_Backspace)
_READING_VIEWS = "Calculating marker views …"
# Keep a bounded number of previously calculated marker views for quick face changes.
_VIEW_CACHE_ENTRIES = 32
_VIEW_EXPLANATION = (
    "Inner ring: sticker edge (0.6–1.0 × radius).\n"
    "Outer ring: surrounding face (1.3–2.1 × radius).\n"
    "24 directions of 15° each. Up is +v and right is +u, as on the map.\n"
    "A darker sector has points in more of its four radial cells.\n"
    "Click to sort by least visible first, by sticker edge then surrounding face."
)


@dataclass(frozen=True)
class _Marker:
    """A fitted circle and the observation displayed for it in the face table."""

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
        """Provide the location and scale needed to calculate its coverage."""
        return MarkerLocation(self.index, self.u, self.v, self.radius, self.up)


@dataclass(frozen=True)
class _ViewRequest:
    """Capture the active face's inputs while the worker calculates coverage."""

    key: tuple
    points: np.ndarray = field(compare=False, repr=False)
    indices: np.ndarray = field(compare=False, repr=False)
    frame: FeatureFrame = field(compare=False, repr=False)
    params: object = field(compare=False)
    markers: tuple[_Marker, ...] = field(compare=False)
    started: float = field(default_factory=monotonic, compare=False)


def _compute_views(request, cancelled):
    return measure_marker_views(
        request.points, request.indices, request.frame, request.params,
        tuple(marker.geometry for marker in request.markers), cancelled,
    )


class PlaneMarkers(RecordTable):
    """Show the markers of the active map and follow its selection."""

    _delete_requested = Signal(object)

    def __init__(self, panel):
        records = RecordTableModel(("view", "name", "u, v (mm)", "status"), header_help={0: _VIEW_EXPLANATION},
                                   first_sort={0: Qt.AscendingOrder})
        super().__init__(records, sortable=True)
        self.panel = panel
        self.page = panel.page
        self.face = None
        self.markers = ()
        self._view_inputs = None
        self._height_budget = None
        self._view_jobs = self.page.window().job_queue.latest(
            JobPurpose.MARKER_VIEWS, lambda request: lambda context: _compute_views(request, context.cancelled),
            self._views_finished, options=RequestOptions(
                current=lambda request: request.key == self._view_inputs,
                began=self._views_began,
                report_as="marker views",
            ),
        )
        self._view_cache = OrderedDict()
        self._cloud_versions = {}
        self._next_cloud_version = count()
        self._index_versions = OrderedDict()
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
        self.sortByColumn(_NAME_COLUMN, Qt.AscendingOrder)
        self.selectionModel().selectionChanged.connect(self._select_row)
        records.edited.connect(self._rename_current)
        self._delete_requested.connect(self._delete_selected, Qt.QueuedConnection)
        self.delete_marker = command(self, "Delete marker", lambda: self._delete_requested.emit(self.face))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self._resize_to_rows()

        self.highlight = QGraphicsEllipseItem()
        self.highlight.setPen(pg.mkPen("#286dcc", width=3))
        self.highlight.setZValue(20)
        self.highlight.hide()
        self.panel.plots.map.addItem(self.highlight, ignoreBounds=True)

    def sizeHint(self):  # noqa: N802 (Qt)
        """Use the available number of marker rows as the preferred height."""
        return QSize(320, self.maximumHeight())

    def _resize_to_rows(self, face_rows=0):
        header = self.horizontalHeader().sizeHint().height() + 2 * self.frameWidth()
        row_height = self.verticalHeader().defaultSectionSize()
        preferred_rows = max(3, min(8, max(self.model().rowCount(), face_rows)))
        self._preferred_height = header + preferred_rows * row_height
        self.setMinimumHeight(header + 3 * row_height)
        self._apply_height_budget()

    def set_height_budget(self, height):
        """Fit whole rows in the height allocated by the enclosing pane."""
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
        region = self.page.edits.active_plane()
        circles = () if region is None else (region.get("fit") or {}).get("circles") or ()
        return sum(is_marker_circle(circle) for circle in circles)

    def _current_markers(self):
        page = self.page
        if not self.panel.has_current_map:
            return None, ()
        region = page.edits.active_plane()
        geometry = self.panel.active_plane_entry()
        if region is None or geometry is None:
            return None, ()
        basis = page.edits.aux_peek(geometry).get("uv_basis")
        if basis is None:
            return None, ()
        plane_id = region["id"]
        face = page.state.open_scan, plane_id
        scan_rows = page.stickers.sticker_panel_rows
        by_circle = {row.circle_index: row for row in scan_rows if row.scan == face[0] and row.plane_id == plane_id}
        result = []
        for circle in region["fit"].get("circles") or ():
            if not is_marker_circle(circle):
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
        """Display the active face's circles and request coverage when needed."""
        face, markers = self._current_markers()
        marker = self.page.edits.selected_marker
        selected = marker[2] if marker is not None and marker[:2] == face else None
        self.highlight.hide()
        request = self._view_request(face, markers) if markers else None
        inputs = request.key if request is not None else None
        if (face, markers, inputs) != (self.face, self.markers, self._view_inputs):
            self.face, self.markers, self._view_inputs = face, markers, inputs
            self._present_markers()
            if request is not None and inputs in self._view_cache:
                self._view_jobs.cancel()
                self._view_cache.move_to_end(inputs)
                self._apply_views(self._view_cache[inputs])
            elif request is not None:
                self._view_jobs.request(request)
            else:
                self._view_jobs.cancel()
        self._present_circles(selected)

    def _present_circles(self, primary):
        selected = self._visible_circle_ids()
        active = self.index_for_row(CircleKey(*self.face, primary), _NAME_COLUMN) if primary is not None else QModelIndex()
        selection = self.selectionModel()
        selection.setCurrentIndex(active, QItemSelectionModel.NoUpdate)
        visible = {index.data(KEY_ROLE).index for index in selection.selectedRows(_NAME_COLUMN)}
        if visible != selected:
            select_rows(selection, (self.index_for_row(CircleKey(*self.face, index)) for index in selected))
        if active.isValid():
            marker = self.record_at(active)
            self.highlight.setRect(QRectF(marker.u - marker.radius, marker.v - marker.radius,
                                         2 * marker.radius, 2 * marker.radius))
            self.highlight.show()

    def _visible_circle_ids(self):
        selection = self.page.window().project_state.selection
        available = {marker.index for marker in self.markers}
        return {key.index for key in selection.of_type(CircleKey)
                if (key.scan, key.plane) == self.face and key.index in available}

    def _present_markers(self, views=None):
        self.records.present_records(self._marker_row(marker, views.get(marker.index) if views is not None else None)
                                     for marker in self.markers)
        self._resize_to_rows(self._face_row_capacity())

    def _marker_row(self, marker, bands):
        name = marker.name
        if marker.export and marker.export != marker.name:
            name = f"{marker.name} → {marker.export}"
        name_tip = f"{marker.name}\nSave as {marker.export}" if marker.export else marker.name
        invisible = ANNULUS_SECTORS + 1
        visibility = (invisible, invisible) if bands is None else tuple(sum(value > 0 for value in band) for band in bands)
        view = RecordCell(tooltip=self._view_tip(marker, *visibility) if bands is not None else "",
                          sort_value=visibility, other_roles=((BANDS_ROLE, bands),))
        cells = (
            view,
            RecordCell(name, name_tip, editable=True, other_roles=((Qt.EditRole, marker.name),)),
            RecordCell(f"{marker.u:.1f}, {marker.v:.1f}", sort_value=(marker.u, marker.v)),
            RecordCell("Warning" if marker.warnings else "OK", "\n".join(marker.warnings),
                       colour=QColor("#9a5700") if marker.warnings else None),
        )
        return RecordRow(CircleKey(*self.face, marker.index), cells, marker)

    def _view_request(self, face, markers):
        entry = self.panel.active_plane_entry()
        basis = self.page.edits.aux_peek(entry)["uv_basis"]
        plane = plane_from_json(entry)
        center = np.asarray(basis["center"])
        origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
        frame = FeatureFrame.from_axes(origin, basis["u"], basis["v"], plane.normal)
        params = self.page.state.settings.features
        points = self.page.state.full_points
        cloud_ref, version = self._cloud_versions.get(face[0], (None, None))
        if cloud_ref is None or cloud_ref() is not points:
            version = next(self._next_cloud_version)
            self._cloud_versions[face[0]] = (ref(points), version)
        indices = self.page.edits.active_plane()["indices"]
        plane_key = face[:2]
        index_ref, digest = self._index_versions.get(plane_key, (None, None))
        if index_ref is None or index_ref() is not indices:
            digest = blake2b(np.ascontiguousarray(indices), digest_size=16).digest()
            self._index_versions[plane_key] = (ref(indices), digest)
        self._index_versions.move_to_end(plane_key)
        if len(self._index_versions) > 64:
            self._index_versions.popitem(last=False)
        key = (face, version, digest, tuple(plane.as_array()), tuple(center), tuple(basis["u"]), tuple(basis["v"]),
               params, tuple(marker.geometry for marker in markers))
        return _ViewRequest(key, points, indices, frame, params, markers)

    def _views_began(self, request):
        self.page.window().status(_READING_VIEWS, workspace="mark", started=request.started)

    def _views_finished(self, view_request, worker):
        if worker.error is not None:
            self.page.window().status(f"error: marker view could not be calculated: {worker.error}",
                                   workspace="mark", started=view_request.started)
            return
        self._view_cache[view_request.key] = worker.result
        if len(self._view_cache) > _VIEW_CACHE_ENTRIES:
            self._view_cache.popitem(last=False)
        self._apply_views(worker.result)
        self.page.window().status("Marker views ready", workspace="mark", started=view_request.started)

    def stop_views(self):
        """Cancel coverage work when the face or the workspace is retired."""
        self._view_jobs.cancel()

    def _apply_views(self, result):
        self._present_markers(result)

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
        if self.face is None or self.records.presenting:
            return
        selected_rows = self.selectionModel().selectedRows(_NAME_COLUMN)
        chosen = tuple(index.data(KEY_ROLE) for index in selected_rows)
        if {key.index for key in chosen} == self._visible_circle_ids():
            return
        current = self.currentIndex().siblingAtColumn(_NAME_COLUMN)
        primary = current.data(KEY_ROLE) if current in selected_rows else next(iter(chosen), None)
        project = self.page.window().project_state
        self.page.window().guard(lambda: project.select_mark_circles(chosen, primary=primary), workspace="mark")

    def event(self, event):
        """Reserve Backspace and Delete for the selected marker rows."""
        # Keep the project window's Browser Backspace shortcut out of the table.
        if (event.type() == QEvent.ShortcutOverride and event.key() in _DELETE_KEYS
                and self.state() != QAbstractItemView.EditingState):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):  # noqa: N802 (Qt)
        """Request one deletion for a deliberate key press outside an editor."""
        if event.key() in _DELETE_KEYS and self.state() != QAbstractItemView.EditingState:
            event.accept()
            if not event.isAutoRepeat():
                self.delete_marker.trigger()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event):  # noqa: N802 (Qt)
        """Offer marker actions for a visible row in the table."""
        if event.reason() == QContextMenuEvent.Keyboard:
            target = self.currentIndex()
        else:
            target = self.indexAt(self.viewport().mapFromGlobal(event.globalPos()))
        if not target.isValid() or self.state() == QAbstractItemView.EditingState:
            return super().contextMenuEvent(event)
        if not self.selectionModel().isRowSelected(target.row()):
            self.selectRow(target.row())
        menu = action_menu(self, event.globalPos(), (self.delete_marker,))
        self.selectionModel().selectionChanged.connect(menu.close)
        event.accept()

    def _delete_selected(self, expected_face=None):
        face = self.face
        if face is None or self.page.closed or self.page.window().job_queue.sequence.busy:
            return
        if expected_face is not None and face != expected_face:
            return
        indices = self._visible_circle_ids()
        targets = [(face[1], marker.index) for marker in self.markers if marker.index in indices]
        edits = self.page.browser.plane_tree.edits
        self.page.window().guard(lambda: edits.confirm_delete_circles(face[0], targets), workspace="mark")

    def _select_circle(self, index):
        if self.face is not None:
            marker = (*self.face, index)
            self.page.window().guard(lambda: self.page.edits.select_marker(marker), workspace="mark")

    def choose_at(self, u, v):
        """Select the nearest marker within its ring and screen tolerance."""
        if not self.markers:
            return False
        view = self.panel.plots.map.getViewBox()
        padding = 4 * max(view.viewPixelSize())
        marker = min(self.markers, key=lambda candidate: hypot(u - candidate.u, v - candidate.v))
        if hypot(u - marker.u, v - marker.v) > marker.radius + padding:
            return False
        self._select_circle(marker.index)
        return True

    def _rename_current(self, key, column, text, _role):
        if column == _NAME_COLUMN and self.face == (key.scan, key.plane) and not self.page.closed:
            self.page.window().guard(
                lambda: self.page.browser.plane_tree.edits.rename_circle(text, key.plane, key.index), workspace="mark")
