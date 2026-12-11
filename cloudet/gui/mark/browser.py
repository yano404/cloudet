"""Build the Mark Browser and connect its controls to commands."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QDockWidget, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMenu, QPushButton, QScrollArea, QTabWidget, QToolTip,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.gui.common.widgets import UI_STYLE, make_collapsible_card
from cloudet.gui.mark.cloud_access import CloudAccess
from cloudet.gui.mark.constants import DEPTH_TIP
from cloudet.gui.mark.group_tree import GroupTree
from cloudet.gui.mark.plane_actions import PlaneActions

class Browser:
    """The Mark controls, cloud access and tree for one project window."""

    use_wait_cursor = False

    def __init__(self, page, settings_widget, *, on_grid_cache_read=None, save_pending_export=None):
        self.page = page
        self.cloud = CloudAccess(page, on_grid_cache_read)
        self.tree = QTreeWidget()
        self.groups = GroupTree(page, self.tree, self.sync_action_states)
        self.planes = PlaneActions(page, self, self.cloud, save_pending_export)
        self.dock = self._build_dock(settings_widget)

    def pick_point(self, point, *picker):
        """Pick a surface at the hit reported by the 3D view."""
        return self.planes.pick_point(point, *picker)

    def cycle_pick_depth(self, delta):
        """Move the last pick to an adjacent depth candidate."""
        return self.planes.cycle_pick_depth(delta)

    def camera_ray_through(self, world):
        """Read the view ray through a world point."""
        return self.planes.camera_ray_through(world)

    def reset_pick_tools(self):
        """Clear the previous depth candidates."""
        self.planes.reset_pick_tools()

    def fit_active_group(self):
        """Fit the selected group."""
        self.planes.fit_active_group()

    def save_all_groups(self):
        """Save the edited groups and refresh their exported stickers."""
        self.planes.save_all_groups()

    def selected_group_ids(self):
        """Read the identifiers of the selected groups."""
        return self.groups.selected_group_ids()

    def refresh_tree(self):
        """Synchronize the tree with the edit model."""
        self.groups.refresh_tree()

    def delete_active_selection(self):
        """Remove the selected Mark entities."""
        self.groups.delete_active_selection()

    def delete_circles(self, targets):
        """Remove the identified circles from their groups."""
        self.groups.delete_circles(targets)

    def delete_groups(self, group_ids):
        """Remove the identified groups."""
        self.groups.delete_groups(group_ids)

    def rename_circle(self, text, group_id, circle_index):
        """Rename a circle after checking for another marker with that name."""
        self.groups.rename_circle(text, group_id, circle_index)

    def load_cloud(self, *, prepared=None):
        """Open the selected point cloud and publish its display."""
        self.cloud.load_cloud(prepared=prepared)

    def source_cloud_path(self):
        """Return the path of the selected point cloud."""
        return self.cloud.source_cloud_path()

    def prepare_display_points(self):
        """Read or prepare the points used in the 3D view."""
        return self.cloud.prepare_display_points()

    def cancel_grid_build(self):
        """Discard the index request for the previous cloud."""
        self.cloud.cancel_grid_build()

    def schedule_grid_build(self):
        """Ensure that the open scan has an index for Pick."""
        self.cloud.schedule_grid_build()

    def finish_background(self):
        """Wait for outstanding cloud work before closing."""
        self.cloud.finish_background()

    def reset_scan_view(self):
        """Forget per-scan drawing state before another scan (or project) is shown.

        Groups (the model) and reduction steps (kept per scan by
        ``enter_scan``) are not touched.
        """
        self.page.state.view_inputs_changed()
        self.reset_pick_tools()
        self.page.uv_panel.features.reset_cloud_candidates()
        self.page.uv_panel.uv_fit_circle_btn.setChecked(False)
        self.page.render_panel.reset_plane_box()

    def _build_dock(self, settings_widget):
        dock = QDockWidget("Browser", self.page.window())
        dock.setObjectName("dockGroups")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        dock.setStyleSheet(UI_STYLE)
        tabs = QTabWidget()
        tabs.addTab(self._build_groups_tab(), "Groups")
        tabs.addTab(settings_widget, "Settings")
        scroll = QScrollArea(dock)
        scroll.setWidget(tabs)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        dock.setWidget(scroll)
        dock.setMinimumWidth(380)
        return dock

    def sync_action_states(self):
        """Update the Browser commands for the selected scan and groups."""
        group_count = len(self.page.edits.groups)
        has_cloud = len(self.page.state.full_points) > 0
        active = self.page.edits.active_group() is not None
        selected = len(self.groups.selected_group_ids())
        self.fit_btn.setEnabled(active and has_cloud)
        self.fit_all_btn.setEnabled(bool(group_count) and has_cloud)
        self.merge_btn.setEnabled(selected >= 2 and has_cloud)
        self.delete_btn.setEnabled(active)
        can_save = self.page.scans_panel.has_dirty_groups() or self.page.stickers.export_pending
        self.save_all_btn.setEnabled(can_save and not self.page.window().files.read_only)

    def _build_groups_tab(self) -> QWidget:
        """The Groups tab: PICK and DEPTH cards, the group tree and its buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        layout.addWidget(self._scan_controls())
        self._build_pick_card(layout)
        self._build_depth_card(layout)
        self._build_group_list(layout)
        return page

    def _scan_controls(self):
        # Compact bar: Add scans. The group tree itself lists scans as roots.
        bar = QWidget()
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Double-click a scan to open. Groups hang under the open scan.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        bar_lay.addWidget(hint, stretch=1)
        add_scans_button = QPushButton("Add scans")
        add_scans_button.setObjectName("secondaryBtn")
        add_scans_button.setToolTip(
            "Add point clouds (PLY) as scans. Files are referenced, not copied."
        )
        menu = QMenu(add_scans_button)
        menu.addAction("PLY files…", lambda: self.page.window().guard(self.page.scan_import.add_files, workspace="mark"))
        menu.addAction(
            "All PLY files in a folder…",
            lambda: self.page.window().guard(self.page.scan_import.add_folder, workspace="mark"),
        )
        add_scans_button.setMenu(menu)
        bar_lay.addWidget(add_scans_button)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        project_path = QLineEdit(str(self.page.window().project_state.view.root))
        project_path.setReadOnly(True)
        project_path.setFocusPolicy(Qt.ClickFocus)
        project_path.setFrame(False)
        project_path.setToolTip(str(self.page.window().project_state.view.root))
        controls_layout.addWidget(project_path)
        controls_layout.addWidget(bar)
        return controls

    def tooltip_event(self, watched, event):
        """Show the full diagnostic for a plane in the Browser."""
        tree = self.tree
        if watched is not tree.viewport():
            return False
        if event.type() == QEvent.ToolTip and isinstance(event, QHelpEvent):
            item = tree.itemAt(event.pos())
            data = item.data(0, Qt.UserRole) if item is not None else None
            tip = item.text(1).strip() if data and data[0] == "plane" else ""
            if tip:
                QToolTip.showText(event.globalPos(), tip, tree)
            else:
                QToolTip.hideText()
            return True
        if event.type() == QEvent.Leave:
            QToolTip.hideText()
        return False

    def _open_scan_row(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data or data[0] != "scan":
            return
        self.page.window().guard(lambda: self.page.scans_panel.open_scan(data[1]), workspace="mark")

    def _build_pick_card(self, layout: QVBoxLayout) -> None:
        """PICK: pick mode and plane fit controls."""
        pick_card, pick_layout = make_collapsible_card("PICK")
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode"))
        self.mode_new_rb = QCheckBox("New")
        self.mode_append_rb = QCheckBox("Append")
        self.mode_group = QButtonGroup(self.page)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.mode_new_rb)
        self.mode_group.addButton(self.mode_append_rb)
        self.mode_new_rb.setChecked(True)
        self.mode_new_rb.toggled.connect(
            lambda checked: self.append_cb.setChecked(not checked)
        )
        self.mode_append_rb.toggled.connect(
            lambda checked: self.append_cb.setChecked(checked)
        )
        mode_row.addWidget(self.mode_new_rb)
        mode_row.addWidget(self.mode_append_rb)
        mode_row.addStretch()
        pick_layout.addLayout(mode_row)

        self.append_cb = QCheckBox("Append picks to active group")
        self.append_cb.hide()
        self.append_cb.toggled.connect(
            lambda checked: (
                self.mode_append_rb.setChecked(checked),
                self.mode_new_rb.setChecked(not checked),
            )
        )
        pick_layout.addWidget(self.append_cb)
        self.solo_cb = QCheckBox("Show only active group")
        self.solo_cb.toggled.connect(lambda _: self.page.state.view_inputs_changed())
        pick_layout.addWidget(self.solo_cb)
        self.autofit_cb = QCheckBox("Auto-fit after pick")
        self.autofit_cb.setChecked(True)
        self.autofit_cb.setToolTip(
            "Run fit + QC right after each pick. Large faces can take a while; "
            "turn off for faster picking, then press Fit when ready."
        )
        pick_layout.addWidget(self.autofit_cb)
        self.multiplane_cb = QCheckBox("Extract multiple planes (p0, p1, …)")
        self.multiplane_cb.setChecked(False)
        self.multiplane_cb.setToolTip(
            "Split one picked group into several planes (near-parallel faces). "
            "Each plane appears as p0, p1, … under the group and can be imported "
            "into Reduction as G6_p1, etc. Keep off for one-click one-face."
        )
        pick_layout.addWidget(self.multiplane_cb)

        self.snap_front_cb = QCheckBox("Pick nearer surface")
        self.snap_front_cb.setChecked(True)
        self.snap_front_cb.setToolTip(
            "Point clouds have visual gaps, so a pick can land on a farther "
            "surface. When on, re-snap to the nearer surface on the view ray. "
            "Use > / < after P to step farther / nearer."
        )
        pick_layout.addWidget(self.snap_front_cb)
        layout.addWidget(pick_card)
        self.pick_card = pick_card

    def _build_depth_card(self, layout: QVBoxLayout) -> None:
        """DEPTH: stepping a pick nearer / farther on the view ray."""
        pick_badge = QLabel(" P  PICK ")
        pick_badge.setStyleSheet(
            "border: 1px solid palette(mid); border-radius: 4px; "
            "font-size: 10px; font-weight: 600;"
        )
        pick_badge.setToolTip("Hover the 3D view and press P")
        depth_card, depth_box = make_collapsible_card(
            "DEPTH", header_extra=pick_badge
        )
        depth_card.setToolTip(DEPTH_TIP)
        depth_box.setSpacing(2)

        depth_row = QHBoxLayout()
        self.depth_prev_btn = QPushButton("<")
        self.depth_prev_btn.setObjectName("depthArrow")
        self.depth_prev_btn.setToolTip("Nearer surface on the view ray (key <)")
        self.depth_prev_btn.clicked.connect(
            lambda: self.page.window().guard(lambda: self.cycle_pick_depth(-1), workspace="mark")
        )
        depth_row.addWidget(self.depth_prev_btn)
        self.depth_label = QLabel("— / —")
        self.depth_label.setObjectName("depthCount")
        self.depth_label.setAlignment(Qt.AlignCenter)
        self.depth_label.setToolTip(DEPTH_TIP)
        depth_row.addWidget(self.depth_label, stretch=1)
        self.depth_next_btn = QPushButton(">")
        self.depth_next_btn.setObjectName("depthArrow")
        self.depth_next_btn.setToolTip("Farther surface on the view ray (key >)")
        self.depth_next_btn.clicked.connect(
            lambda: self.page.window().guard(lambda: self.cycle_pick_depth(+1), workspace="mark")
        )
        depth_row.addWidget(self.depth_next_btn)
        depth_box.addLayout(depth_row)
        self.depth_dots = QLabel("○")
        self.depth_dots.setObjectName("depthDots")
        self.depth_dots.setAlignment(Qt.AlignCenter)
        depth_box.addWidget(self.depth_dots)
        self.depth_meta = QLabel("P")
        self.depth_meta.setObjectName("depthMeta")
        self.depth_meta.setAlignment(Qt.AlignCenter)
        depth_box.addWidget(self.depth_meta)
        layout.addWidget(depth_card)
        self.depth_card = depth_card
        self.show_depth([], 0)

    def _build_group_list(self, layout: QVBoxLayout) -> None:
        """GROUPS: the group tree, Fit / Fit All / Merge / Delete and Save All (in one box: Register
        hides it)."""
        box = QWidget()
        window, layout = layout, QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        window.addWidget(box, stretch=1)
        self.group_list_box = box
        heading = QHBoxLayout()
        groups_title = QLabel("GROUPS")
        groups_title.setObjectName("sectionTitle")
        heading.addWidget(groups_title)
        groups_title.hide()
        heading.addStretch()
        group_count_label = QLabel("0")
        group_count_label.setObjectName("muted")
        heading.addWidget(group_count_label)
        group_count_label.hide()
        layout.addLayout(heading)
        self.tree.setHeaderLabels(["name", "geometry", "points", "quality"])
        self.tree.setColumnWidth(0, 100)
        self.tree.setColumnWidth(1, 320)
        self.tree.setToolTip(
            "Planes: n, d. Circles: Φ and center."
        )
        self.tree.setAlternatingRowColors(True)
        self.tree.setMouseTracking(True)
        self.tree.viewport().setMouseTracking(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.itemChanged.connect(self.groups.edit_item)
        self.tree.currentItemChanged.connect(self.groups.select_item)
        layout.addWidget(self.tree, stretch=1)
        self.tree.setRootIsDecorated(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.itemDoubleClicked.connect(self._open_scan_row)
        self.tree.itemSelectionChanged.connect(self.sync_action_states)

        toolbar = QGridLayout()
        toolbar.setHorizontalSpacing(6)
        self.fit_btn = QPushButton("Fit")
        self.fit_btn.setObjectName("primaryBtn")
        self.fit_btn.setToolTip(
            "Fit a plane to the active group (key F). Needed when Auto-fit after pick is off, "
            "or to re-fit after changing settings."
        )
        self.fit_btn.clicked.connect(lambda: self.page.window().guard(self.fit_active_group, workspace="mark"))
        toolbar.addWidget(self.fit_btn, 0, 0)
        self.fit_all_btn = QPushButton("Fit All")
        self.fit_all_btn.setObjectName("secondaryBtn")
        self.fit_all_btn.setToolTip("Fit every group (e.g. after changing fit settings).")
        self.fit_all_btn.clicked.connect(lambda: self.page.window().guard(self.planes.fit_all, workspace="mark"))
        toolbar.addWidget(self.fit_all_btn, 0, 1)
        self.merge_btn = QPushButton("Merge")
        self.merge_btn.setObjectName("secondaryBtn")
        self.merge_btn.clicked.connect(lambda: self.page.window().guard(self.groups.merge_selected, workspace="mark"))
        toolbar.addWidget(self.merge_btn, 0, 2)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("dangerBtn")
        self.delete_btn.setToolTip(
            "Delete the selected plane or circle, or the whole group if a "
            "group row is selected. Backspace does the same. Double-click a "
            "name to rename."
        )
        self.delete_btn.clicked.connect(lambda: self.page.window().guard(self.delete_active_selection, workspace="mark"))
        toolbar.addWidget(self.delete_btn, 0, 3)
        layout.addLayout(toolbar)
        self.save_all_btn = QPushButton("Save All")
        self.save_all_btn.setObjectName("primaryBtn")
        self.save_all_btn.setToolTip(
            "Save groups for every scan with unsaved changes (Ctrl+S). "
            "In a multi-scan project, visited scans kept in the session are "
            "written too — not only the open one."
        )
        self.save_all_btn.clicked.connect(lambda: self.page.window().guard(self.save_all_groups, workspace="mark"))
        layout.addWidget(self.save_all_btn)

    def show_depth(self, layers, selected_index):
        """Update the depth controls from the operation's current candidates."""
        count = len(layers)
        self.depth_prev_btn.setEnabled(count > 1 and selected_index > 0)
        self.depth_next_btn.setEnabled(count > 1 and selected_index < count - 1)
        if count == 0:
            self.depth_label.setText("— / —")
            self.depth_dots.setText("○")
            self.depth_meta.setText("P")
            self.depth_label.setToolTip(DEPTH_TIP)
            return
        self.depth_label.setText(f"{selected_index + 1} / {count}")
        dots = "  ".join("●" if index == selected_index else "○" for index in range(count))
        self.depth_dots.setText(dots)
        current = layers[selected_index]
        gap = layers[selected_index + 1].depth_mm - current.depth_mm if selected_index + 1 < count else None
        self.depth_meta.setText("" if gap is None else f"+{gap:.0f} mm")
        descriptions = [
            f"{index + 1}: {layer.depth_mm:.0f} mm from camera, {layer.n_points:,} pts"
            + (" <- current" if count > 1 and index == selected_index else "")
            for index, layer in enumerate(layers)
        ]
        self.depth_label.setToolTip(DEPTH_TIP + "\n\n" + "\n".join(descriptions))
