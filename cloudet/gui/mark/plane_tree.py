"""Render the scan and plane hierarchy and translate edits from the tree."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, QObject, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTreeWidgetItem

from cloudet.data.marker_types import circle_key
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.selection import selected_marks
from cloudet.gui.common.tree_updates import rebuild_tree
from cloudet.gui.common.widgets import set_visibility_checkbox
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.gui.mark.plane_tree_edits import PlaneTreeEdits
from cloudet.gui.project_selection import CircleKey, PlaneKey, ScanKey
from cloudet.mark.stickers import is_marker_circle


class PlaneTree(QObject):
    """One tree backed by the project's Mark documents."""

    edit_requested = Signal(object)

    def __init__(self, page, tree, update_actions):
        super().__init__(page)
        self.page = page
        self.tree = tree
        self.update_actions = update_actions
        self.edits = PlaneTreeEdits(page, self.selected_plane_ids, self.refresh_tree)
        self.plane_rows = {}
        self.sticker_rows = {}
        self.edit_requested.connect(self._apply_edit, Qt.QueuedConnection)

    @Slot(object)
    def _apply_edit(self, edit):
        self.page.window().guard(edit, workspace="mark")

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
        """Rebuild the plane tree (the Browser in a multi-scan project) from the model; selection kept."""
        expanded = {key for key, item in self.plane_rows.items() if item.isExpanded()}
        self.plane_rows.clear()
        self.sticker_rows.clear()
        with rebuild_tree(self.tree):
            # Planes are shown directly beneath their scan.
            open_parent = self._add_scan_items()
            for plane in sorted(self.page.edits.planes, key=lambda x: x["id"]):
                item = self._plane_item(plane)
                if open_parent is not None:
                    open_parent.addChild(item)
                else:
                    self.tree.addTopLevelItem(item)
                self._add_stickers(item, self.page.state.open_scan, plane["id"],
                                   (plane.get("fit") or {}).get("circles") or (), editable=True)
            for key in expanded & self.plane_rows.keys():
                self.plane_rows[key].setExpanded(True)
            self._restore_tree_selection()
        self.refresh_sticker_rows()
        self.update_actions()

    def _scan_summary(self, scan_id):
        """Summarise the stickers and cones associated with one scan."""
        count = self.page.scan_markers.count(scan_id)
        dirty = self.page.window().project_state.mark.is_dirty(scan_id)
        return f"{count} markers" + (" · unsaved" if dirty else "")

    def _add_scan_items(self):
        """Multi-scan Browser: a row per scan (closed ones with their saved planes); returns the open scan's row."""
        open_parent = None
        if self.page.window().project_state.mark is not None:
            # Use cached disk docs (invalidated on save / explicit Refresh).
            for scan_id in self.page.scans.project_scan_ids():
                opened = scan_id == self.page.state.open_scan
                detail = self._scan_summary(scan_id)
                scan_item = QTreeWidgetItem(
                    [f"{scan_id}  (open)" if opened else scan_id, detail, "", ""]
                )
                scan_item.setData(0, Qt.UserRole, ("scan", scan_id))
                set_scan_dot(scan_item, scan_id, self.page.window().placed_view.colour)
                scan_item.setFlags(
                    scan_item.flags()
                    & ~Qt.ItemIsUserCheckable
                    & ~Qt.ItemIsEditable
                )
                if opened:
                    font = scan_item.font(0)
                    font.setBold(True)
                    scan_item.setFont(0, font)
                    open_parent = scan_item
                else:
                    # Read-only preview from disk so counts are not the only cue.
                    self._append_closed_scan_planes(scan_item, scan_id)
                self.tree.addTopLevelItem(scan_item)
                if opened:
                    scan_item.setExpanded(True)

        return open_parent

    def _plane_item(self, plane) -> QTreeWidgetItem:
        """Show a single row for the picked plane and its fit."""
        fit = plane.get("fit") or {}
        markers = sum(is_marker_circle(circle) for circle in fit.get("circles") or ())
        item = QTreeWidgetItem([plane["name"], "", f"{len(plane['indices']):,}", str(markers)])
        item.setData(0, Qt.UserRole, ("plane", plane["id"]))
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        set_visibility_checkbox(item, 0, plane["visible"])
        color = plane["color"]
        item.setBackground(
            0, QColor.fromRgbF(float(color[0]), float(color[1]), float(color[2]))
        )
        # Keep name readable on saturated plane colors.
        luminance = 0.299 * float(color[0]) + 0.587 * float(color[1]) + 0.114 * float(color[2])
        item.setForeground(
            0, QColor(0, 0, 0) if luminance > 0.55 else QColor(255, 255, 255)
        )
        if plane["id"] == self.page.edits.active_plane_id:
            font = item.font(0)
            font.setBold(True)
            item.setFont(0, font)
        geometry = fit.get("plane")
        if geometry is not None:
            sigma = geometry.get("mad_sigma_mm")
            if sigma is not None:
                item.setText(1, f"{sigma * 1000:.0f} µm")
                item.setToolTip(1, f"{geometry.get('status', '')} · MAD {sigma * 1000:.0f} µm")
        return item

    def _append_closed_scan_planes(self, scan_item: QTreeWidgetItem, scan_id: str) -> None:
        """Attach plane names of a non-open scan (its edits if visited, else disk)."""
        for summary in self.page.window().project_state.mark.summaries(scan_id):
            n_circles = sum(is_marker_circle(circle) for circle in summary.entities("circle"))
            child = QTreeWidgetItem(
                [summary.name, f"{n_circles} markers", "", ""]
            )
            child.setData(0, Qt.UserRole, ("disk_plane", scan_id, summary.id))
            child.setFlags(
                child.flags() & ~Qt.ItemIsUserCheckable & ~Qt.ItemIsEditable
            )
            child.setForeground(0, QColor(120, 120, 120))
            scan_item.addChild(child)

            self._add_stickers(child, scan_id, summary.id, summary.entities("circle"), editable=False)

    def _add_stickers(self, parent, scan, plane_id, circles, *, editable):
        self.plane_rows[scan, plane_id] = parent
        for circle in circles:
            if not is_marker_circle(circle):
                continue
            index = int(circle.get("circle_index", 0))
            key = circle_key(scan, plane_id, index)
            item = QTreeWidgetItem(parent, [circle_label(circle), "", "", ""])
            item.setData(0, Qt.UserRole, ("sticker" if editable else "disk_sticker", scan, plane_id, index))
            if editable:
                item.setFlags(item.flags() | Qt.ItemIsEditable)
            self.sticker_rows[key] = item, circle

    def refresh_sticker_rows(self):
        """Reflect the same usage and height as the Markers table."""
        usage = self.page.stickers.sticker_usage()
        with QSignalBlocker(self.tree):
            for key, (item, circle) in self.sticker_rows.items():
                row, used = usage.get(key, (None, False))
                name = circle_label(circle)
                if row is not None and not circle.get("name") and row.export_name:
                    name = row.export_name
                height = (circle.get("dot") or {}).get("height_mm") if row is None else row.dot_height_mm
                details = ["use" if used else "not used"]
                if not used and row is not None and row.warnings:
                    details.append("warned")
                if height is not None:
                    details.append(f"h {height:.2f} mm")
                item.setText(0, name)
                item.setText(1, " · ".join(details))
                item.setToolTip(1, "\n".join(row.warnings) if row is not None else "")

    def _selection_rows(self, scan, active_plane):
        sticker = self.sticker_rows.get(self.page.edits.selected_marker)
        active = sticker[0] if sticker is not None else self.plane_rows.get((scan, active_plane))
        rows = [row for identity in self.selected_plane_ids()
                if identity != active_plane or sticker is None
                if (row := self.plane_rows.get((scan, identity))) is not None]
        selection = self.page.window().project_state.selection
        rows.extend(stored[0] for key in selection.of_type(CircleKey) if key.scan == scan
                    and (stored := self.sticker_rows.get(key.record_key)) is not None)
        return rows, active if active in rows else None

    def _restore_tree_selection(self, *, reveal_sticker=False):
        """Reflect the model's current selection without issuing a command."""
        model = self.page.window().project_state.mark
        if model is None:
            return
        view = model.view()
        rows, active = self._selection_rows(model.open_sid, view.active_plane_id)
        # Painting the existing checkboxes must not invoke their edit command.
        with QSignalBlocker(self.tree):
            for (scan, plane_id), row in self.plane_rows.items():
                if scan == model.open_sid:
                    row.setCheckState(0, Qt.Unchecked if plane_id in view.hidden else Qt.Checked)
                    font = row.font(0)
                    font.setBold(plane_id == view.active_plane_id)
                    row.setFont(0, font)
        if active is not None and active is not self.tree.currentItem():
            if reveal_sticker and self.page.edits.selected_marker in self.sticker_rows:
                active.parent().setExpanded(True)
            self.tree.setCurrentItem(active, 0, QItemSelectionModel.NoUpdate)
        if set(rows) != set(self.tree.selectedItems()):
            select_rows(self.tree.selectionModel(), (self.tree.indexFromItem(row) for row in rows))

    def reflect_view(self):
        """Update live rows after a selection or visibility change."""
        self._restore_tree_selection(reveal_sticker=True)

    def select_item(self):
        """Publish one tree selection, keeping Qt rows alive during the event."""
        project = self.page.window().project_state
        model = project.mark
        if model is None or model.open_sid is None:
            return
        selected = self.tree.selectedItems()
        scan = model.open_sid
        projected, active = self._selection_rows(scan, model.view().active_plane_id)
        current = self.tree.currentItem()
        if set(selected) == set(projected) and (current is active or current not in selected):
            return
        data = [item.data(0, Qt.UserRole) for item in selected]
        rows = {PlaneKey(scan, key[1]) for key in data if key and key[0] == "plane"}
        key = current.data(0, Qt.UserRole) if current is not None else None
        if key and current.isSelected() and key[0] == "sticker":
            circles = (CircleKey(*row[1:]) for row in data if row and row[0] == "sticker")
            project.select_mark_circles(circles, primary=CircleKey(*key[1:]))
        elif key and current.isSelected() and key[0] == "disk_sticker":
            self._select_sticker(key)
        else:
            if key and key[0] == "scan" and current in selected:
                project.update_selection(ScanKey, (ScanKey(key[1]),))
            primary = PlaneKey(scan, key[1]) if key and key[0] == "plane" and current in selected else None
            project.select_mark_planes(rows, primary=primary)

    def _select_sticker(self, key):
        self.edit_requested.emit(lambda: self._open_sticker_scan(key, key[1:]))

    def _open_sticker_scan(self, key, marker):
        current = self.tree.currentItem()
        if current is not None and current.isSelected() and current.data(0, Qt.UserRole) == key:
            self.page.scans.open_scan(marker[0], lambda: self.page.edits.select_marker(marker))

    def edit_item(self, item, column):
        """Edits in the tree become model commands after the signal returns.

        The command redraws the tree, which must not happen while Qt is still
        delivering the edit of one of its rows.
        """
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        if data[0] == "plane" and column == 0:
            plane_id = data[1]
            visible = item.checkState(0) == Qt.Checked
            name = item.text(0).strip()
            self.edit_requested.emit(lambda: self.edits.edit_plane_row(plane_id, visible, name))
        elif data[0] == "sticker" and column == 0:
            _, scan, plane_id, index = data
            name = item.text(0)
            self.edit_requested.emit(lambda: self._rename_sticker(scan, plane_id, index, name))

    def _rename_sticker(self, scan, plane_id, index, name):
        if self.page.state.open_scan == scan:
            self.edits.rename_circle(name, plane_id, index)
