"""Render the scan and plane hierarchy and translate edits from the tree."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, QModelIndex, Qt
from PySide6.QtGui import QBrush, QColor, QFont

from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.record_items import RecordCell, RecordTreeModel, TreeRecord
from cloudet.gui.common.scan_row import scan_dot
from cloudet.gui.common.selection import selected_marks
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.gui.mark.plane_tree_edits import PlaneTreeEdits
from cloudet.gui.project_selection import CircleKey, PlaneKey, ScanKey
from cloudet.mark.stickers import is_marker_circle


class PlaneTree:
    """One tree backed by the project's Mark documents."""


    def __init__(self, page, tree, update_actions):
        self.page = page
        self.tree = tree
        self.update_actions = update_actions
        self.edits = PlaneTreeEdits(page, self.selected_plane_ids, self.refresh_tree)
        self.model = RecordTreeModel(
            ("name", "fit", "face points", "markers"), tree,
            header_help=("", "", "All points belonging to the face, including points outside a fitted region."),
        )
        self.tree.setModel(self.model)
        self.model.edited.connect(self._edit_mark_row)
        self.tree.selectionModel().selectionChanged.connect(self._choose_mark_rows)
        self.plane_keys = set()
        self.sticker_records = {}
        self.scan_icons = {}

    def selected_plane_ids(self) -> list[int]:
        """Read the planes selected through either the tree or the canvas."""
        project = self.page.window().project_state
        scan = project.mark.open_sid if project.mark is not None else None
        return sorted(project.selection.mark_plane_ids(scan))

    def pick_planes(self, keys, modifiers, *, rectangle=False):
        """Use the viewport's plane keys in the same selection as the Browser."""
        project = self.page.window().project_state
        scan = project.mark.open_sid
        valid = tuple(key for key in keys if key.scan == scan and self.page.edits.get_plane(key.identity) is not None)
        if keys and not valid:
            return
        previous = (PlaneKey(scan, identity) for identity in self.selected_plane_ids())
        selection = selected_marks(previous, valid, modifiers, rectangle=rectangle)
        project.select_mark_planes(selection, primary=valid[0] if len(valid) == 1 else None)

    def refresh_tree(self):
        """Publish scan and plane records while leaving their expanded branches in place."""
        usage = self.page.stickers.sticker_usage()
        self.plane_keys.clear()
        self.sticker_records.clear()
        active_scan = self.page.state.open_scan
        opened = tuple(self._active_plane_row(active_scan, plane, usage)
                       for plane in sorted(self.page.edits.planes, key=lambda plane: plane["id"]))
        if self.page.window().project_state.mark is None:
            branches = opened
        else:
            branches = tuple(self._scan_branch(scan, opened if scan == active_scan else None, usage)
                             for scan in self.page.scans.project_scan_ids())
        self.model.present_branches(branches)
        if active_scan is not None:
            self.tree.expand(self.model.index_for_branch(("scan", active_scan)))
        self._restore_tree_selection()
        self.update_actions()

    def _scan_branch(self, scan, open_planes, usage):
        page = self.page
        opened = open_planes is not None
        count = page.scan_markers.count(scan)
        mark = page.window().project_state.mark
        detail = f"{count} markers" + (" · unsaved" if mark.is_dirty(scan) else "")
        colour = page.window().placed_view.colour(scan)
        if scan not in self.scan_icons or self.scan_icons[scan][0] != colour:
            self.scan_icons[scan] = colour, scan_dot(colour)
        captions = (RecordCell(f"{scan}  (open)" if opened else scan, decoration=self.scan_icons[scan][1],
                               other_roles=((Qt.FontRole, _row_font(opened)),)),
                    RecordCell(detail), RecordCell(), RecordCell())
        planes = open_planes if opened else tuple(
            self._saved_plane_row(scan, summary, usage) for summary in mark.summaries(scan))
        return TreeRecord(("scan", scan), captions, planes)

    def _active_plane_row(self, scan, plane, usage):
        identity = plane["id"]
        fit = plane.get("fit") or {}
        markers = self._sticker_branches(scan, identity, fit.get("circles") or (), usage, editable=True)
        colour = tuple(map(float, plane["color"]))
        light = sum(weight * channel for weight, channel in zip((0.299, 0.587, 0.114), colour))
        style = ((Qt.BackgroundRole, QBrush(QColor.fromRgbF(*colour))),
                 (Qt.FontRole, _row_font(identity == self.page.edits.active_plane_id)))
        name = RecordCell(plane["name"], colour=Qt.black if light > 0.55 else Qt.white,
                          checked=plane["visible"], editable=True, other_roles=style)
        geometry = fit.get("plane") or {}
        sigma = geometry.get("mad_sigma_mm")
        spread = RecordCell() if sigma is None else RecordCell(
            f"{sigma * 1000:.0f} µm", f"{geometry.get('status', '')} · MAD {sigma * 1000:.0f} µm")
        captions = (name, spread, RecordCell(f"{len(plane['indices']):,}"), RecordCell(str(len(markers))))
        self.plane_keys.add((scan, identity))
        return TreeRecord(PlaneKey(scan, identity), captions, markers, selection=("plane", identity))

    def _saved_plane_row(self, scan, summary, usage):
        identity = summary.id
        markers = self._sticker_branches(scan, identity, summary.entities("circle"), usage, editable=False)
        captions = (RecordCell(summary.name, colour=QColor(120, 120, 120)), RecordCell(f"{len(markers)} markers"),
                    RecordCell(), RecordCell())
        return TreeRecord(PlaneKey(scan, identity), captions, markers, selection=("disk_plane", scan, identity))

    def _sticker_branches(self, scan, plane, circles, usage, *, editable):
        rows = []
        for circle in circles:
            if not is_marker_circle(circle):
                continue
            index = int(circle.get("circle_index", 0))
            key = CircleKey(scan, plane, index)
            self.sticker_records[key] = circle
            name, detail = _sticker_cells(circle, usage.get(key.record_key), editable)
            view_key = ("sticker" if editable else "disk_sticker", scan, plane, index)
            rows.append(TreeRecord(key, (name, detail, RecordCell(), RecordCell()), selection=view_key))
        return tuple(rows)

    def refresh_sticker_rows(self):
        """Update names and status from the same usage as the Markers table."""
        usage = self.page.stickers.sticker_usage()
        for key, circle in self.sticker_records.items():
            name, detail = _sticker_cells(circle, usage.get(key.record_key), False)
            index = self.model.index_for_branch(key)
            self.model.publish_cell(index, name.text, Qt.DisplayRole)
            self.model.publish_cell(index.siblingAtColumn(1), detail.text, Qt.DisplayRole)
            self.model.publish_cell(index.siblingAtColumn(1), detail.tooltip, Qt.ToolTipRole)

    def _selection_rows(self, scan, active_plane):
        sticker = self.page.edits.selected_marker
        active = self.model.index_for_branch(CircleKey(*sticker)) if sticker is not None else QModelIndex()
        has_sticker = active.isValid()
        if not has_sticker and active_plane is not None:
            active = self.model.index_for_branch(PlaneKey(scan, active_plane))
        keys = (PlaneKey(scan, identity) for identity in self.selected_plane_ids()
                if identity != active_plane or not has_sticker)
        rows = [row for key in keys if (row := self.model.index_for_branch(key)).isValid()]
        selection = self.page.window().project_state.selection
        rows.extend(row for key in selection.of_type(CircleKey)
                    if key.scan == scan and (row := self.model.index_for_branch(key)).isValid())
        return rows, active if active in rows else QModelIndex()

    def _restore_tree_selection(self, *, reveal_sticker=False):
        model = self.page.window().project_state.mark
        if model is None:
            return
        view = model.view()
        rows, active = self._selection_rows(model.open_sid, view.active_plane_id)
        for scan, plane in self.plane_keys:
            if scan == model.open_sid:
                index = self.model.index_for_branch(PlaneKey(scan, plane))
                self.model.publish_cell(index, Qt.Unchecked if plane in view.hidden else Qt.Checked, Qt.CheckStateRole)
                self.model.publish_cell(index, _row_font(plane == view.active_plane_id), Qt.FontRole)
        if active.isValid() and active != self.tree.currentIndex().siblingAtColumn(0):
            if reveal_sticker and self.page.edits.selected_marker is not None:
                self.tree.expand(active.parent())
            self.tree.selectionModel().setCurrentIndex(active, QItemSelectionModel.NoUpdate)
        if set(rows) != set(self.tree.selectionModel().selectedRows()):
            select_rows(self.tree.selectionModel(), rows)

    def reflect_view(self):
        """Update live rows after a selection or visibility change."""
        self._restore_tree_selection(reveal_sticker=True)

    def _choose_mark_rows(self):
        if self.model.presenting:
            return
        project = self.page.window().project_state
        model = project.mark
        if model is None or model.open_sid is None:
            return
        selected = self.tree.selectionModel().selectedRows()
        scan = model.open_sid
        projected, active = self._selection_rows(scan, model.view().active_plane_id)
        current = self.tree.currentIndex().siblingAtColumn(0)
        if set(selected) == set(projected) and (current == active or current not in selected):
            return
        data = [index.data(Qt.UserRole) for index in selected]
        rows = {PlaneKey(scan, key[1]) for key in data if key and key[0] == "plane"}
        key = current.data(Qt.UserRole) if current in selected else None
        if key and key[0] == "sticker":
            circles = (CircleKey(*row[1:]) for row in data if row and row[0] == "sticker")
            project.select_mark_circles(circles, primary=CircleKey(*key[1:]))
        elif key and key[0] == "disk_sticker":
            marker = key[1:]
            self.page.window().guard(
                lambda: self.page.scans.open_scan(marker[0], lambda: self.page.edits.select_marker(marker)),
                workspace="mark")
        else:
            if key and key[0] == "scan":
                project.update_selection(ScanKey, (ScanKey(key[1]),))
            primary = PlaneKey(scan, key[1]) if key and key[0] == "plane" else None
            project.select_mark_planes(rows, primary=primary)

    def _edit_mark_row(self, key, column, value, role):
        page = self.page
        if column != 0 or page.state.open_scan != key.scan:
            return
        if isinstance(key, PlaneKey):
            plane = page.edits.get_plane(key.identity)
            if plane is None:
                return
            if role == Qt.CheckStateRole:
                visible = value in (Qt.Checked, Qt.Checked.value)
                action = lambda: self.edits.edit_plane_row(key.identity, visible, plane["name"])
            else:
                action = lambda: self.edits.edit_plane_row(key.identity, plane["visible"], str(value).strip())
        elif isinstance(key, CircleKey):
            action = lambda: self.edits.rename_circle(str(value), key.plane, key.index)
        else:
            return
        page.window().guard(action, workspace="mark")


def _row_font(bold):
    font = QFont()
    font.setBold(bold)
    return font


def _sticker_cells(circle, usage, editable):
    row, used = usage or (None, False)
    name = circle_label(circle)
    if row is not None and not circle.get("name") and row.export_name:
        name = row.export_name
    height = (circle.get("dot") or {}).get("height_mm") if row is None else row.dot_height_mm
    details = ["use" if used else "not used"]
    if not used and row is not None and row.warnings:
        details.append("warned")
    if height is not None:
        details.append(f"h {height:.2f} mm")
    tip = "\n".join(row.warnings) if row is not None else ""
    return RecordCell(name, editable=editable), RecordCell(" · ".join(details), tip)
