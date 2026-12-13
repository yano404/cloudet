"""Render the scan and plane hierarchy and translate edits from the tree."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, QObject, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTreeWidgetItem

from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.selection import selected_marks
from cloudet.gui.common.tree_updates import rebuild_tree
from cloudet.gui.common.widgets import set_visibility_checkbox
from cloudet.gui.mark.plane_tree_edits import PlaneTreeEdits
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
        self.edit_requested.connect(self._apply_edit, Qt.QueuedConnection)

    @Slot(object)
    def _apply_edit(self, edit):
        self.page.window().guard(edit, workspace="mark")

    def selected_plane_ids(self) -> list[int]:
        """Read the planes selected through either the tree or the canvas."""
        model = self.page.window().project_state.mark
        return sorted(model.view().selected_planes) if model is not None else []

    def pick_planes(self, plane_ids, modifiers, *, rectangle=False):
        """Use a 3D click or rectangle to select planes in the shared scan view."""
        model = self.page.window().project_state.mark
        valid = tuple(identity for identity in plane_ids if self.page.edits.get_plane(identity) is not None)
        selection = selected_marks(model.view().selected_planes, valid, modifiers, rectangle=rectangle)
        model.select_planes(selection, valid[0] if len(valid) == 1 else None)

    def refresh_tree(self):
        """Rebuild the plane tree (the Browser in a multi-scan project) from the model; selection kept."""
        with rebuild_tree(self.tree):
            # Planes are shown directly beneath their scan.
            open_parent = self._add_scan_items()
            for plane in sorted(self.page.edits.planes, key=lambda x: x["id"]):
                item = self._plane_item(plane)
                if open_parent is not None:
                    open_parent.addChild(item)
                else:
                    self.tree.addTopLevelItem(item)
                item.setExpanded(True)
            self._restore_tree_selection()
        self.update_actions()
        # Marker table refresh is owned by switch / save paths — not every
        # tree rebuild (that was re-reading every scan's JSON twice).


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

    def _iter_plane_rows(self):
        """Yield live plane rows whether flat (single-scan) or under a scan parent."""
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            data = item.data(0, Qt.UserRole)
            if data and data[0] == "scan":
                for j in range(item.childCount()):
                    child = item.child(j)
                    child_data = child.data(0, Qt.UserRole)
                    if child_data and child_data[0] == "plane":
                        yield child
            elif data and data[0] == "plane":
                yield item

    def _restore_tree_selection(self):
        """Reflect the model's current selection without issuing a command."""
        model = self.page.window().project_state.mark
        if model is None:
            return
        view = model.view()
        for row in self._iter_plane_rows():
            plane_id = row.data(0, Qt.UserRole)[1]
            selected = plane_id in view.selected_planes
            row.setSelected(selected)
            row.setCheckState(0, Qt.Unchecked if plane_id in view.hidden else Qt.Checked)
            font = row.font(0)
            font.setBold(plane_id == view.active_plane_id)
            row.setFont(0, font)
            if selected and plane_id == view.active_plane_id and row is not self.tree.currentItem():
                self.tree.setCurrentItem(row, 0, QItemSelectionModel.NoUpdate)

    def reflect_view(self):
        """Update live rows after a selection or visibility change."""
        with QSignalBlocker(self.tree):
            self._restore_tree_selection()

    def select_item(self, *_items):
        """Publish one tree selection, keeping Qt rows alive during the event."""
        model = self.page.window().project_state.mark
        if model is None or model.open_sid is None:
            return
        data = [item.data(0, Qt.UserRole) for item in self.tree.selectedItems()]
        rows = {key[1] for key in data if key and key[0] == "plane"}
        current = self.tree.currentItem()
        key = current.data(0, Qt.UserRole) if current is not None else None
        if key and key[0] == "plane" and key[1] in rows:
            model.select_planes(rows, key[1])
        else:
            model.select_planes(rows)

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
