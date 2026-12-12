"""Render the scan and plane hierarchy and translate edits from the tree."""

from __future__ import annotations

from functools import partial

import numpy as np
from PySide6.QtCore import QItemSelectionModel, QObject, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QTreeWidgetItem

from cloudet.gui.common.edit_history import UndoRecord
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.tree_updates import rebuild_tree
from cloudet.gui.common.widgets import set_visibility_checkbox
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.gui.mark.edit_state import entity_signature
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
        """Read the planes selected through either the tree or the canvas."""
        model = self.page.window().project_state.mark
        return sorted(model.view().selected_planes) if model is not None else []

    def pick_plane(self, plane_id, *, extend):
        """Use a 3D click to select or toggle a plane in the shared scan view."""
        model = self.page.window().project_state.mark
        if self.page.edits.get_plane(plane_id) is None:
            return
        indices = set(model.view().selected_planes) ^ {plane_id} if extend else {plane_id}
        model.select_planes(indices, plane_id)

    def merge_selected(self):
        """Fuse planes that cover one physical face into a single plane."""
        ids = self.selected_plane_ids()
        if len(ids) < 2:
            raise UserError(
                "Select two planes in 3D or in the tree. Hold Shift to add a plane in 3D."
            )
        planes = [self.page.edits.get_plane(plane_id) for plane_id in ids]
        if any(plane is None for plane in planes):
            raise UserError("The selected planes changed. Select them again.")
        self.page.merge_preview.refresh(ids)
        openings = self.page.merge_preview.result
        if openings is None:
            return
        warning = openings.above(self.page.state.settings.rules.mark_merge_opening_mm)
        reason = self.page.merge_preview.unchecked_reason()
        if reason is not None or warning is not None:
            measured = "" if warning is None else f"The measured opening reaches {warning.distance_mm:.3g} mm."
            summary = (f"The opening could not be checked: {reason}. Merge anyway?" if reason is not None
                       else f"The planes open by up to {warning.distance_mm:.3g} mm. Merge them?")
            dialog = LongMessage(self.page, "Merge planes", summary, measured if reason is not None else "", ok="Merge")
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
        window = self.page.window()
        model = window.project_state.mark
        scan = model.open_sid
        before = circle.get("name"), circle.get("name_auto")
        after = None if new_name == default else new_name, None
        self.page.edits.edit_entity(plane_id, "circle", circle_index, name=after[0], name_auto=after[1])
        undo = partial(self._undo_circle_name, scan, plane_id, circle_index, entity_signature(circle), before, after)
        window.edit_history.record(UndoRecord(
            "Sticker name", window.project_state.view.root, undo,
            lambda _result, workspace: window.status("Sticker name restored · Save in Mark to export it.",
                                                     workspace=workspace),
        ))
        window.status(f"Sticker renamed to {new_name} · Undo", workspace="mark")

    def _undo_circle_name(self, scan, plane_id, circle_index, signature, before, after, _root):
        window = self.page.window()
        try:
            circle = window.project_state.mark.plane(plane_id, scan).entity("circle", circle_index)
        except KeyError:
            circle = None
        if (circle is None or entity_signature(circle) != signature
                or (circle.get("name"), circle.get("name_auto")) != after):
            raise UserError("This sticker changed after it was renamed.")
        self.page.edits.edit_entity(plane_id, "circle", circle_index, sid=scan, name=before[0], name_auto=before[1])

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
        window = self.page.window()
        model = window.project_state.mark
        previous_name = plane["name"]
        renamed = bool(new_name and new_name != previous_name)
        with model.transaction():
            if visible != plane["visible"]:
                model.set_hidden([plane_id], not visible)
            if renamed:
                model.update_plane(plane_id, name=new_name)
        if renamed:
            key = model.open_sid, plane_id
            undo = partial(self._undo_plane_name, key, model.plane(plane_id).digest, previous_name)
            window.edit_history.record(UndoRecord("Plane name", window.project_state.view.root, undo))

    def _undo_plane_name(self, key, digest, previous_name, _root):
        model = self.page.window().project_state.mark
        scan, plane_id = key
        try:
            current = model.plane(plane_id, scan)
        except KeyError as error:
            raise UserError("This plane was removed after it was renamed.") from error
        if current.digest != digest:
            raise UserError("This plane changed after it was renamed.")
        model.update_plane(plane_id, sid=scan, name=previous_name)
