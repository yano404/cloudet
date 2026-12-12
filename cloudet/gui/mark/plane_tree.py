"""Render the scan and plane hierarchy and translate edits from the tree."""

from __future__ import annotations

from functools import partial

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QTreeWidgetItem

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.tree_updates import rebuild_tree, select_tree_key
from cloudet.gui.common.widgets import set_visibility_checkbox
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.mark.plane_merge import merge_opening, merge_supports
from cloudet.mark.stickers import is_marker_circle


class PlaneTree(QObject):
    """One tree backed by the project's Mark documents."""

    edit_requested = Signal(object)

    def __init__(self, page, tree, update_actions):
        super().__init__(page)
        self.page = page
        self.tree = tree
        self.update_actions = update_actions
        self.edit_requested.connect(self._apply_edit, Qt.QueuedConnection)

    @Slot(object)
    def _apply_edit(self, edit):
        self.page.window().guard(edit, workspace="mark")

    def selected_plane_ids(self) -> list[int]:
        """Return the distinct planes selected in the tree."""
        ids: list[int] = []
        for item in self.tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data and data[0] == "plane" and data[1] not in ids:
                ids.append(data[1])
        return sorted(ids)

    def merge_selected(self):
        """Fuse planes that cover one physical face into a single plane."""
        ids = self.selected_plane_ids()
        if len(ids) < 2:
            raise UserError(
                "select two or more planes in the tree (Ctrl/Shift+click) to merge"
            )
        planes = [self.page.edits.get_plane(plane_id) for plane_id in ids]
        if any(plane is None for plane in planes):
            raise UserError("The selected planes changed. Select them again.")
        supports = merge_supports(planes)
        if len(supports) < 2:
            self._merge_planes(planes)
            return
        compare = partial(merge_opening, self.page.state.full_points, supports,
                          self.page.state.settings.rules.mark_merge_opening_mm)
        self.page.window().status_now("Checking how far the planes open …", workspace="mark")
        self.page.run_mark_operation(self._check_merge(ids, planes, compare))
        self.update_actions()

    def _check_merge(self, ids, planes, compare):
        opening = yield compare
        if self.selected_plane_ids() != ids:
            self.page.window().status("The selected planes changed. Choose the planes to merge again.", workspace="mark")
            return
        if opening is not None:
            summary = f"The planes open by up to {opening.distance_mm:.3g} mm. Merge them?"
            dialog = LongMessage(self.page, "Merge planes", summary, "", ok="Merge")
            if self.page.window().dialogs.run(dialog) != QDialog.Accepted:
                self.page.window().status("Merge cancelled.", workspace="mark")
                return
        self._merge_planes(planes)

    def _merge_planes(self, planes):
        target, *others = planes
        merged = target["indices"]
        for other in others:
            merged = np.union1d(merged, other["indices"])
        with self.page.window().project_state.mark.transaction():
            self.page.window().project_state.mark.update_plane(target["id"], indices=merged, fit=None)
            self.page.window().project_state.mark.delete_planes([g["id"] for g in others])
            self.page.window().project_state.mark.select(target["id"])
        self.page.window().status(
            f"merged {len(planes)} planes into {target['name']} "
            f"({len(merged):,} pts) — press Fit to refit", workspace="mark"
        )

    def delete_active_selection(self):
        """Delete the active item according to the selection and workspace."""
        ids = self.selected_plane_ids()
        if not ids and self.page.edits.active_plane_id is not None:
            ids = [self.page.edits.active_plane_id]
        self.delete_planes(ids)

    def delete_circles(self, targets: list[tuple[int, int]]):
        """Remove the selected circles and refresh the edit selection."""
        by_plane: dict[int, set[int]] = {}
        for plane_id, circle_index in targets:
            by_plane.setdefault(plane_id, set()).add(int(circle_index))
        labels = []
        with self.page.window().project_state.mark.transaction():
            for plane_id, circle_indices in by_plane.items():
                plane = self.page.edits.get_plane(plane_id)
                if plane is None or not plane.get("fit"):
                    continue
                gone = self.page.edits.remove_entities(plane_id, "circle", sorted(circle_indices))
                labels.extend(
                    f"{plane['name']}/cir{int(c.get('circle_index', 0))}" for c in gone
                )
                if gone:
                    self.page.window().project_state.mark.set_active(plane_id)
        if labels:
            self.page.window().status("deleted " + ", ".join(labels), workspace="mark")

    def delete_planes(self, gids: list[int]):
        """Remove planes by identifier."""
        gids = sorted({gid for gid in gids if self.page.edits.get_plane(gid) is not None})
        if not gids:
            raise UserError("no active plane")
        names = [self.page.edits.get_plane(gid)["name"] for gid in gids]
        self.page.window().project_state.mark.delete_planes(gids)
        self.page.window().status("deleted " + ", ".join(names), workspace="mark")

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
        """Select the model's current row (signals blocked: this is a redraw)."""
        plane_id = self.page.edits.active_plane_id
        if plane_id is None:
            return
        key = ("plane", plane_id)
        rows = {row.data(0, Qt.UserRole): row for row in self._iter_plane_rows()}
        select_tree_key(self.tree, rows, key)

    def select_item(self, current, _prev):
        """Select a live plane when the current row changes."""
        data = None if current is None else current.data(0, Qt.UserRole)
        if data and data[0] == "plane":
            model = self.page.window().project_state.mark
            if model.view().active_plane_id != data[1] or model.view().focus != "plane":
                model.select(data[1])
                return
        self.update_actions()
        if current is None:
            self.page.face.show_uv_for_selection()

    def rename_circle(self, text: str, plane_id, circle_index: int):
        """Circle names are marker labels: the same sticker gets the same name in every scan."""
        plane = self.page.edits.get_plane(plane_id)
        circle = None if plane is None else self.page.window().project_state.mark.plane(plane_id).entity("circle", circle_index)
        if circle is None:
            return
        default = f"cir{circle_index}"
        new_name = text.strip().replace("/", "-") or default
        clash = [
            (other_plane["name"], circle_label(other))
            for other_plane in self.page.edits.planes
            for other in ((other_plane.get("fit") or {}).get("circles") or [])
            if other is not circle and new_name != default and circle_label(other) == new_name
        ]
        if clash:
            self.page.window().status(f"name {new_name!r} already used on {clash[0][0]}", workspace="mark")
            self.refresh_tree()
            return
        if new_name == circle_label(circle):
            return
        self.page.edits.edit_entity(
            plane_id, "circle", circle_index,
            name=None if new_name == default else new_name, name_auto=None,
        )
        self.page.window().status(f"circle {default} → {new_name}", workspace="mark")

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
            self.edit_requested.emit(lambda: self._edit_plane_row(plane_id, visible, name))

    def _edit_plane_row(self, plane_id: int, visible: bool, new_name: str) -> None:
        plane = self.page.edits.get_plane(plane_id)
        if plane is None:
            return
        with self.page.window().project_state.mark.transaction():
            if visible != plane["visible"]:
                self.page.window().project_state.mark.set_hidden([plane_id], not visible)
            if new_name and new_name != plane["name"]:
                self.page.window().project_state.mark.update_plane(plane_id, name=new_name)
