"""Render the scan and group hierarchy and translate edits from the tree."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSignalBlocker, QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTreeWidgetItem

from cloudet.data.schema import plane_from_json
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.tree_updates import rebuild_tree, select_tree_key
from cloudet.gui.common.widgets import set_visibility_checkbox
from cloudet.gui.mark.entity_labels import circle_label, plane_label
from cloudet.gui.mark.marker_quality import feature_quality_text


class GroupTree(QObject):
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

    def selected_group_ids(self) -> list[int]:
        """Return the distinct groups selected in the tree."""
        ids: list[int] = []
        for item in self.tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data and data[0] in ("group", "plane") and data[1] not in ids:
                ids.append(data[1])
        return sorted(ids)

    def merge_selected(self):
        """Fuse groups that cover one physical face into a single group."""
        ids = self.selected_group_ids()
        if len(ids) < 2:
            raise UserError(
                "select two or more groups in the tree (Ctrl/Shift+click) to merge"
            )
        target = self.page.edits.get_group(ids[0])
        others = [g for g in (self.page.edits.get_group(gid) for gid in ids[1:]) if g is not None]
        merged = target["indices"]
        for other in others:
            merged = np.union1d(merged, other["indices"])
        with self.page.window().project_state.mark.transaction():
            self.page.window().project_state.mark.update_group(target["id"], indices=merged, fit=None)
            self.page.window().project_state.mark.delete_groups([g["id"] for g in others])
            self.page.window().project_state.mark.select(target["id"])
        self.page.window().status(
            f"merged {len(ids)} groups into {target['name']} "
            f"({len(merged):,} pts) — press Fit to refit", workspace="mark"
        )

    def delete_active_selection(self):
        """Delete the active item according to the selection and workspace."""
        plane_sel: list[tuple[int, int]] = []
        circle_sel: list[tuple[int, int]] = []
        group_sel: list[int] = []
        for item in self.tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if not data:
                continue
            if data[0] == "plane":
                plane_sel.append((int(data[1]), int(data[2])))
            elif data[0] == "circle":
                circle_sel.append((int(data[1]), int(data[2])))
            elif data[0] == "group":
                group_sel.append(int(data[1]))
        if circle_sel:
            self.delete_circles(circle_sel)
            return
        if plane_sel:
            self._delete_planes(plane_sel)
            return
        gids = group_sel or (
            [self.page.edits.active_group_id] if self.page.edits.active_group_id is not None else []
        )
        if not gids:
            raise UserError("no active group")
        self.delete_groups(gids)

    def delete_circles(self, targets: list[tuple[int, int]]):
        """Remove the selected circles and refresh the edit selection."""
        by_group: dict[int, set[int]] = {}
        for group_id, circle_index in targets:
            by_group.setdefault(group_id, set()).add(int(circle_index))
        labels = []
        with self.page.window().project_state.mark.transaction():
            for group_id, circle_indices in by_group.items():
                group = self.page.edits.get_group(group_id)
                if group is None or not group.get("fit"):
                    continue
                gone = self.page.edits.remove_entities(group_id, "circle", sorted(circle_indices))
                labels.extend(
                    f"{group['name']}/cir{int(c.get('circle_index', 0))}" for c in gone
                )
                if gone:
                    self.page.window().project_state.mark.set_active(group_id)
        if labels:
            self.page.window().status("deleted " + ", ".join(labels), workspace="mark")

    def _delete_planes(self, targets: list[tuple[int, int]]):
        by_group: dict[int, set[int]] = {}
        for group_id, plane_index in targets:
            by_group.setdefault(group_id, set()).add(int(plane_index))
        labels = []
        with self.page.window().project_state.mark.transaction():
            for group_id, plane_indices in by_group.items():
                group = self.page.edits.get_group(group_id)
                if group is None or not group.get("fit"):
                    continue
                gone = self.page.edits.remove_entities(group_id, "plane", sorted(plane_indices))
                labels.extend(f"{group['name']}/{plane_label(p)}" for p in gone)
                if gone:
                    self.page.window().project_state.mark.set_active(group_id)
        if labels:
            self.page.window().status("deleted " + ", ".join(labels), workspace="mark")

    def delete_groups(self, gids: list[int]):
        """Remove groups by identifier."""
        gids = sorted({gid for gid in gids if self.page.edits.get_group(gid) is not None})
        if not gids:
            raise UserError("no active group")
        names = [self.page.edits.get_group(gid)["name"] for gid in gids]
        self.page.window().project_state.mark.delete_groups(gids)
        self.page.window().status("deleted " + ", ".join(names), workspace="mark")

    def refresh_tree(self):
        """Rebuild the group tree (the Browser in a multi-scan project) from the model; selection kept."""
        with rebuild_tree(self.tree):
            # Multi-scan Browser: one tree scan → group → plane/circle.
            open_parent = self._add_scan_items()
            for group in sorted(self.page.edits.groups, key=lambda x: x["id"]):
                item = self._group_item(group)
                if open_parent is not None:
                    open_parent.addChild(item)
                else:
                    self.tree.addTopLevelItem(item)
                item.setExpanded(True)
            self._restore_tree_selection()
        self.tree.setColumnWidth(0, max(self.tree.columnWidth(0), self.tree.sizeHintForColumn(0)))
        self.update_actions()
        # Marker table refresh is owned by switch / save paths — not every
        # tree rebuild (that was re-reading every scan's JSON twice).


    def _scan_summary(self, scan_id):
        """Summarise the stickers and cones associated with one scan."""
        count = self.page.scan_markers.count(scan_id)
        dirty = self.page.window().project_state.mark.is_dirty(scan_id)
        return f"{count} markers" + (" · unsaved" if dirty else "")

    def _add_scan_items(self):
        """Multi-scan Browser: a row per scan (closed ones with their saved groups); returns the open scan's row."""
        open_parent = None
        if self.page.window().project_state.mark is not None:
            # Use cached disk docs (invalidated on save / explicit Refresh).
            for scan_id in self.page.scans_panel.project_scan_ids():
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
                    self._append_closed_scan_groups(scan_item, scan_id)
                self.tree.addTopLevelItem(scan_item)
                if opened:
                    scan_item.setExpanded(True)

        return open_parent

    def _group_item(self, group) -> QTreeWidgetItem:
        """The row of group ``g`` with a child row per plane and circle of its fit."""
        item = QTreeWidgetItem([group["name"], "", f"{len(group['indices']):,}", ""])
        item.setData(0, Qt.UserRole, ("group", group["id"]))
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        set_visibility_checkbox(item, 0, group["visible"])
        color = group["color"]
        item.setBackground(
            0, QColor.fromRgbF(float(color[0]), float(color[1]), float(color[2]))
        )
        # Keep name readable on saturated group colors.
        luminance = 0.299 * float(color[0]) + 0.587 * float(color[1]) + 0.114 * float(color[2])
        item.setForeground(
            0, QColor(0, 0, 0) if luminance > 0.55 else QColor(255, 255, 255)
        )
        if group["id"] == self.page.edits.active_group_id:
            font = item.font(0)
            font.setBold(True)
            item.setFont(0, font)
        if group["fit"] is not None:
            fit = group["fit"] if isinstance(group["fit"], dict) else {}
            for plane in fit.get("planes") or []:
                item.addChild(self._plane_item(group, plane))
            for circle_index, circle in enumerate(fit.get("circles") or []):
                item.addChild(self._circle_item(group, circle_index, circle))
        return item

    def _plane_item(self, group, entry) -> QTreeWidgetItem:
        """A plane's row: label, n and d, points, quality."""
        abcd = plane_from_json(entry).as_array()
        label = plane_label(entry)
        nxyz = (
            f"n=({abcd[0]:+.4f}, {abcd[1]:+.4f}, {abcd[2]:+.4f})  "
            f"d={abcd[3]:+.3f}"
        )
        qflag = "PASS" if entry["status"] == "ok" else "WARN"
        quality = (
            f"{qflag}  {entry['mad_sigma_mm']*1e3:.0f}um"
            + (" BIMODAL" if entry.get("bimodal") else "")
        )
        if "selection_refit" in (entry.get("reasons") or []):
            source_index = entry.get("source_plane_index")
            source_plane = self.page.uv_panel.find_plane(group, source_index) if source_index is not None else None
            source_label = plane_label(source_plane) if source_plane is not None else (
                f"p{source_index}" if source_index is not None else "selection"
            )
            quality += f"  ·  from {source_label}"
        child = QTreeWidgetItem(
            [label, nxyz, f"{entry['n_points']:,}", quality]
        )
        child.setData(0, Qt.UserRole, ("plane", group["id"], entry["plane_index"]))
        child.setFlags(
            (child.flags() | Qt.ItemIsEditable) & ~Qt.ItemIsUserCheckable
        )
        for col in range(4):
            child.setToolTip(col, nxyz)
        if qflag == "PASS":
            child.setForeground(3, QColor(31, 122, 31))
        else:
            child.setForeground(3, QColor(160, 90, 0))
        return child

    def _circle_item(self, group, circle_index, circle) -> QTreeWidgetItem:
        """A circle's row: label, Φ and centre, points, quality."""
        diam = float(circle.get("diameter_mm", 0.0))
        mad = float(circle.get("mad_sigma_mm") or 0.0)
        qflag = "PASS" if circle.get("status") == "ok" else "WARN"
        feature_quality = feature_quality_text(circle)
        if feature_quality is not None:
            quality = f"{qflag}  {feature_quality}"
        else:
            quality = f"{qflag}  radial {mad*1e3:.0f}um"
            if circle.get("diameter_fixed"):
                quality += "  Φ fixed"
            if circle.get("center_sigma_mm") is not None:
                quality += f"  center σ {float(circle['center_sigma_mm'])*1e3:.0f}um"
            if circle.get("normal_offset_mm") is not None:
                quality += f"  h {float(circle['normal_offset_mm'])*1e3:+.0f}um"
        warnings = (circle.get("feature_quality") or {}).get("warnings") or []
        center = np.asarray(
            circle.get("center", [0, 0, 0]), dtype=np.float64
        ).reshape(3)
        geom = (
            f"Φ={diam:.3f}  "
            f"c=({center[0]:+.3f}, {center[1]:+.3f}, {center[2]:+.3f})"
        )
        child = QTreeWidgetItem(
            [
                circle_label(circle),
                geom,
                f"{int(circle.get('n_points', 0)):,}",
                quality,
            ]
        )
        child.setData(
            0,
            Qt.UserRole,
            ("circle", group["id"], int(circle.get("circle_index", circle_index))),
        )
        child.setFlags(
            (child.flags() | Qt.ItemIsEditable) & ~Qt.ItemIsUserCheckable
        )
        for col in range(4):
            child.setToolTip(col, geom)
        if warnings:
            child.setToolTip(3, "\n".join(warnings))
        if (
            group["id"] == self.page.edits.active_group_id
            and int(circle.get("circle_index", circle_index))
            == int(self.page.window().project_state.mark.view().circle_index)
        ):
            font = child.font(0)
            font.setBold(True)
            child.setFont(0, font)
            child.setForeground(0, QColor(196, 92, 38))
        if qflag == "PASS":
            child.setForeground(3, QColor(31, 122, 31))
        else:
            child.setForeground(3, QColor(160, 90, 0))
        return child

    def _append_closed_scan_groups(self, scan_item: QTreeWidgetItem, scan_id: str) -> None:
        """Attach group names of a non-open scan (its edits if visited, else disk)."""
        for summary in self.page.window().project_state.mark.summaries(scan_id):
            n_planes = len(summary.entities("plane"))
            n_circles = len(summary.entities("circle"))
            child = QTreeWidgetItem(
                [summary.name, f"{n_planes} faces · {n_circles} circles", "", ""]
            )
            child.setData(0, Qt.UserRole, ("disk_group", scan_id, summary.id))
            child.setFlags(
                child.flags() & ~Qt.ItemIsUserCheckable & ~Qt.ItemIsEditable
            )
            child.setForeground(0, QColor(120, 120, 120))
            # Plane/circle leaves appear after the scan is opened (live tree).
            scan_item.addChild(child)

    def _iter_group_tree_items(self):
        """Yield live group rows whether flat (single-scan) or under a scan parent."""
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            data = item.data(0, Qt.UserRole)
            if data and data[0] == "scan":
                for j in range(item.childCount()):
                    child = item.child(j)
                    child_data = child.data(0, Qt.UserRole)
                    if child_data and child_data[0] == "group":
                        yield child
            elif data and data[0] == "group":
                yield item

    def _restore_tree_selection(self):
        """Select the model's current row (signals blocked: this is a redraw)."""
        group_id = self.page.edits.active_group_id
        if group_id is None:
            return
        focus = self.page.window().project_state.mark.view().focus
        group_key = ("group", group_id)
        item = next((row for row in self._iter_group_tree_items() if row.data(0, Qt.UserRole) == group_key), None)
        if item is None:
            return
        items = {group_key: item}
        for index in range(item.childCount()):
            child = item.child(index)
            kind, identifier, entity_index = child.data(0, Qt.UserRole)
            items[kind, identifier, int(entity_index)] = child
        focus_key = group_key
        if focus != "group":
            focus_index = int(self.page.window().project_state.mark.view().index(focus))
            focus_key = (focus, group_id, focus_index)
        select_tree_key(self.tree, items, focus_key if focus_key in items else group_key)

    def select_item(self, current, _prev):
        """Pass the selected tree item to the edit model."""
        if current is None:
            self.update_actions()
            self.page.uv_panel.show_uv_for_selection()
            return
        data = current.data(0, Qt.UserRole)
        if data and data[0] in ("group", "plane", "circle"):
            group_id = data[1]
            kind = data[0]
            index = None if kind == "group" else int(data[2])
            same = (
                group_id == self.page.edits.active_group_id
                and kind == self.page.window().project_state.mark.view().focus
                and (index is None or index == int(self.page.window().project_state.mark.view().index(kind)))
            )
            if not same:
                self.page.window().project_state.mark.select(group_id, kind, index)  # redraws
                return
        self.update_actions()

    def rename_circle(self, text: str, group_id, circle_index: int):
        """Circle names are marker labels: the same sticker gets the same name in every scan."""
        group = self.page.edits.get_group(group_id)
        circle = None if group is None else self.page.window().project_state.mark.group(group_id).entity("circle", circle_index)
        if circle is None:
            return
        default = f"cir{circle_index}"
        new_name = text.strip().replace("/", "-") or default
        clash = [
            (other_group["name"], circle_label(other))
            for other_group in self.page.edits.groups
            for other in ((other_group.get("fit") or {}).get("circles") or [])
            if other is not circle and new_name != default and circle_label(other) == new_name
        ]
        if clash:
            self.page.window().status(f"name {new_name!r} already used on {clash[0][0]}", workspace="mark")
            self.refresh_tree()
            return
        if new_name == circle_label(circle):
            return
        self.page.edits.edit_entity(
            group_id, "circle", circle_index,
            name=None if new_name == default else new_name, name_auto=None,
        )
        self.page.window().status(f"circle {default} → {new_name}", workspace="mark")

    def _rename_plane(self, text: str, group_id, plane_index: int):
        group = self.page.edits.get_group(group_id)
        plane = self.page.uv_panel.find_plane(group, plane_index)
        if group is None or plane is None:
            return
        default = f"p{int(plane.get('plane_index', 0))}"
        new_name = text.strip().replace("/", "-") or default
        for other in (group.get("fit") or {}).get("planes") or []:
            if other is not plane and plane_label(other) == new_name:
                self.page.window().status(f"name {new_name!r} already used on {group['name']}", workspace="mark")
                self.refresh_tree()
                return
        if new_name == plane_label(plane):
            return
        self.page.edits.edit_entity(group_id, "plane", plane_index, name=None if new_name == default else new_name)

    def edit_item(self, item, column):
        """Edits in the tree become model commands after the signal returns.

        The command redraws the tree, which must not happen while Qt is still
        delivering the edit of one of its rows.
        """
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        kind = data[0]
        text = item.text(0)  # the row may be gone when the deferred command runs
        if kind == "plane" and column == 0:
            gid, idx = data[1], int(data[2])
            self.edit_requested.emit(lambda: self._rename_plane(text, gid, idx))
        elif kind == "plane" and column == 1:
            self.edit_requested.emit(self.refresh_tree)
        elif kind == "circle" and column == 0:
            gid, idx = data[1], int(data[2])
            self.edit_requested.emit(lambda: self.rename_circle(text, gid, idx))
        elif kind == "group":
            gid = data[1]
            visible = item.checkState(0) == Qt.Checked
            new_name = text.strip()
            self.edit_requested.emit(lambda: self._edit_group_row(gid, visible, new_name))

    def _edit_group_row(self, group_id: int, visible: bool, new_name: str) -> None:
        group = self.page.edits.get_group(group_id)
        if group is None:
            return
        with self.page.window().project_state.mark.transaction():
            if visible != group["visible"]:
                self.page.window().project_state.mark.set_hidden([group_id], not visible)
            if new_name and new_name != group["name"]:
                self.page.window().project_state.mark.update_group(group_id, name=new_name)
