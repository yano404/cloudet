"""Build the Mark Browser and connect its controls to commands."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDockWidget, QGridLayout, QHBoxLayout,
    QLabel, QPushButton, QTabWidget, QTreeWidget, QVBoxLayout, QWidget,
)

from cloudet.gui.common.widgets import UI_STYLE, make_collapsible_card
from cloudet.gui.mark.cloud_access import CloudAccess
from cloudet.gui.mark.constants import DEPTH_TIP
from cloudet.gui.mark.group_tree import GroupTree
from cloudet.gui.mark.plane_actions import PlaneActions


class Browser:
    """The Mark controls, cloud access and tree for one project window."""

    use_wait_cursor = False
    project_label = None
    fit_kind_label = None
    fit_kind_cb = None
    multiplane_cb = None
    autofit_cb = None
    snap_front_cb = None

    def __init__(self, win, *, on_grid_cache_read=None, save_pending_export=None, operations=None, scan_accent=None):
        self.win = win
        self.operations = operations
        self.cloud = CloudAccess(win, self, on_grid_cache_read)
        self.groups = GroupTree(win, scan_accent)
        self.planes = PlaneActions(win, self, self.cloud, save_pending_export)

    def build_dock(self):
        """Build the Mark Browser for the hosting window."""
        self._build_dock()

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

    def run_steps(self, steps):
        """Submit an operation driven by background results."""
        self.planes.run_steps(steps)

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

    def update_project_labels(self):
        """Update the displayed scan and point counts."""
        self.cloud.update_project_labels()

    def browse_project(self):
        """Ask the user for a project folder."""
        self.cloud.browse_project()

    def load_cloud(self, *, ensure_grid=None, prepared=None):
        """Open the selected point cloud and publish its display."""
        self.cloud.load_cloud(ensure_grid=ensure_grid, prepared=prepared)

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

    def _ensure_grid(self):
        return self.cloud.ensure_grid()

    def reset_scan_view(self):
        """Forget per-scan drawing state before another scan (or project) is shown.

        Groups (the model) and reduction steps (kept per scan by
        ``enter_scan``) are not touched.
        """
        self.win.frame_panel.replace_view_frame(None)  # the 3D view follows its notification
        if self.win.reduction is not None:
            self.win.reduction_panel.clear_reduction_preview()
            self.win.reduction_panel.clear_reduction_actors()
            self.win.measure_panel.clear_overlays()
        self.reset_pick_tools()
        self.win.feature_panel.reset_cloud_candidates()
        self.win.uv_panel.uv_fit_circle_btn.setChecked(False)
        self.win.render_panel.reset_plane_box()

    def _build_dock(self):
        dock = QDockWidget("Groups", self.win)
        dock.setObjectName("dockGroups")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        dock.setStyleSheet(UI_STYLE)
        tabs = QTabWidget()
        tabs.addTab(self._build_groups_tab(), "Groups")
        tabs.addTab(self.win.settings_panel.build_tab(), "Settings")
        dock.setWidget(tabs)
        dock.setMinimumWidth(380)
        self.win.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.win.groups_dock = dock
        self.win.sync_action_states()

    def _build_groups_tab(self) -> QWidget:
        """The Groups tab: PROJECT, SOURCE, PICK and DEPTH cards, the group tree and its buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        self._build_project_card(layout)
        self._build_source_card(layout)
        self._build_pick_card(layout)
        self._build_depth_card(layout)
        self._build_group_list(layout)
        return page

    def _build_project_card(self, layout: QVBoxLayout) -> None:
        """PROJECT: the project folder and the scan row."""
        project_card, project_layout = make_collapsible_card("PROJECT")
        self.win.project_card = project_card
        self.project_label = QLabel(self.win.project_dir.name)
        self.project_label.setWordWrap(True)
        self.project_label.setToolTip(str(self.win.project_dir.resolve()))
        project_layout.addWidget(self.project_label)
        self.project_meta_label = QLabel(str(self.win.project_dir.resolve()))
        self.project_meta_label.setObjectName("muted")
        self.project_meta_label.setWordWrap(True)
        project_layout.addWidget(self.project_meta_label)
        project_row = QHBoxLayout()
        self.browse_project_btn = QPushButton("Browse...")
        self.browse_project_btn.setObjectName("secondaryBtn")
        self.browse_project_btn.setToolTip(
            "Open a project folder, or choose an empty folder to start a new project "
            "(then add point clouds with Add scans)."
        )
        self.browse_project_btn.clicked.connect(
            lambda: self.win.guard(self.browse_project, busy=False)
        )
        project_row.addWidget(self.browse_project_btn)
        project_layout.addLayout(project_row)
        self.win.scans_panel.build_scan_row(project_layout)
        layout.addWidget(project_card)

    def _build_source_card(self, layout: QVBoxLayout) -> None:
        """SOURCE: the loaded cloud, Open and Load."""
        source_card, source_layout = make_collapsible_card("SOURCE")
        self.win.cloud_label = QLabel("(no cloud loaded)")
        self.win.cloud_label.setWordWrap(True)
        source_layout.addWidget(self.win.cloud_label)
        self.win.source_meta_label = QLabel("0 pts displayed")
        self.win.source_meta_label.setObjectName("muted")
        source_layout.addWidget(self.win.source_meta_label)
        source_row = QHBoxLayout()
        self.open_cloud_btn = QPushButton("Open...")
        self.open_cloud_btn.setObjectName("secondaryBtn")
        self.open_cloud_btn.clicked.connect(self.cloud.browse_cloud)
        source_row.addWidget(self.open_cloud_btn)
        self.load_cloud_btn = QPushButton("Load")
        self.load_cloud_btn.setObjectName("primaryBtn")
        self.load_cloud_btn.clicked.connect(lambda: self.win.guard(self.load_cloud))
        source_row.addWidget(self.load_cloud_btn)
        source_layout.addLayout(source_row)
        layout.addWidget(source_card)
        self.win.source_card = source_card

    def _build_pick_card(self, layout: QVBoxLayout) -> None:
        """PICK: pick mode and plane fit controls."""
        pick_card, pick_layout = make_collapsible_card("PICK")
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode"))
        self.mode_new_rb = QCheckBox("New")
        self.mode_append_rb = QCheckBox("Append")
        self.mode_group = QButtonGroup(self.win)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.mode_new_rb)
        self.mode_group.addButton(self.mode_append_rb)
        self.mode_new_rb.setChecked(True)
        self.mode_new_rb.toggled.connect(
            lambda checked: self.win.append_cb.setChecked(not checked)
        )
        self.mode_append_rb.toggled.connect(
            lambda checked: self.win.append_cb.setChecked(checked)
        )
        mode_row.addWidget(self.mode_new_rb)
        mode_row.addWidget(self.mode_append_rb)
        mode_row.addStretch()
        pick_layout.addLayout(mode_row)

        self.win.append_cb = QCheckBox("Append picks to active group")
        self.win.append_cb.hide()
        self.win.append_cb.toggled.connect(
            lambda checked: (
                self.mode_append_rb.setChecked(checked),
                self.mode_new_rb.setChecked(not checked),
            )
        )
        pick_layout.addWidget(self.win.append_cb)
        self.win.solo_cb = QCheckBox("Show only active group")
        self.win.solo_cb.toggled.connect(lambda _: self.win.view_inputs_changed())
        pick_layout.addWidget(self.win.solo_cb)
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

        if self.operations is None:
            fit_kind_row = QHBoxLayout()
            self.fit_kind_label = QLabel("Fit kind")
            fit_kind_row.addWidget(self.fit_kind_label)
            self.fit_kind_cb = QComboBox()
            self.fit_kind_cb.addItem("plane", "plane")
            self.fit_kind_cb.setToolTip("Pick and fit planar faces.")
            fit_kind_row.addWidget(self.fit_kind_cb, stretch=1)
            pick_layout.addLayout(fit_kind_row)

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


    def show_measure_pick(self, measure: bool) -> None:
        """Show Mark-specific plane fit options only in Mark."""
        for control in (self.fit_kind_label, self.fit_kind_cb, self.multiplane_cb, self.autofit_cb, self.snap_front_cb):
            if control is not None:
                control.setVisible(not measure)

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
            lambda: self.win.guard(lambda: self.cycle_pick_depth(-1))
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
            lambda: self.win.guard(lambda: self.cycle_pick_depth(+1))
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
        outer, layout = layout, QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(box, stretch=1)
        self.group_list_box = box
        heading = QHBoxLayout()
        self.win.groups_title = QLabel("GROUPS")
        self.win.groups_title.setObjectName("sectionTitle")
        heading.addWidget(self.win.groups_title)
        heading.addStretch()
        self.win.group_count_label = QLabel("0")
        self.win.group_count_label.setObjectName("muted")
        heading.addWidget(self.win.group_count_label)
        layout.addLayout(heading)
        self.win.tree = QTreeWidget()
        self.win.tree.setHeaderLabels(["name", "geometry", "points", "quality"])
        self.win.tree.setColumnWidth(0, 100)
        self.win.tree.setColumnWidth(1, 320)
        self.win.tree.setToolTip(
            "Planes: n, d. Circles: Φ and center."
        )
        self.win.tree.setAlternatingRowColors(True)
        self.win.tree.setMouseTracking(True)
        self.win.tree.viewport().setMouseTracking(True)
        self.win.tree.viewport().installEventFilter(self.win)
        self.win.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.win.tree.itemChanged.connect(self.groups.edit_item)
        self.win.tree.currentItemChanged.connect(self.groups.select_item)
        layout.addWidget(self.win.tree, stretch=1)
        self.win.tree.itemSelectionChanged.connect(self.win.sync_action_states)

        toolbar = QGridLayout()
        toolbar.setHorizontalSpacing(6)
        self.win.fit_btn = QPushButton("Fit")
        self.win.fit_btn.setObjectName("primaryBtn")
        self.win.fit_btn.setToolTip(
            "Fit a plane to the active group (key F). Needed when Auto-fit after pick is off, "
            "or to re-fit after changing settings."
        )
        self.win.fit_btn.clicked.connect(lambda: self.win.guard(self.fit_active_group))
        toolbar.addWidget(self.win.fit_btn, 0, 0)
        self.win.fit_all_btn = QPushButton("Fit All")
        self.win.fit_all_btn.setObjectName("secondaryBtn")
        self.win.fit_all_btn.setToolTip("Fit every group (e.g. after changing fit settings).")
        self.win.fit_all_btn.clicked.connect(lambda: self.win.guard(self.planes.fit_all))
        toolbar.addWidget(self.win.fit_all_btn, 0, 1)
        self.win.merge_btn = QPushButton("Merge")
        self.win.merge_btn.setObjectName("secondaryBtn")
        self.win.merge_btn.clicked.connect(lambda: self.win.guard(self.groups.merge_selected))
        toolbar.addWidget(self.win.merge_btn, 0, 2)
        self.win.delete_btn = QPushButton("Delete")
        self.win.delete_btn.setObjectName("dangerBtn")
        self.win.delete_btn.setToolTip(
            "Delete the selected plane or circle, or the whole group if a "
            "group row is selected. Backspace does the same. Double-click a "
            "name to rename."
        )
        self.win.delete_btn.clicked.connect(lambda: self.win.guard(self.delete_active_selection))
        toolbar.addWidget(self.win.delete_btn, 0, 3)
        layout.addLayout(toolbar)
        self.win.save_all_btn = QPushButton("Save All")
        self.win.save_all_btn.setObjectName("primaryBtn")
        self.win.save_all_btn.setToolTip(
            "Save groups for every dirty scan in this phase (Ctrl+S). "
            "In a multi-scan project, visited scans kept in the session are "
            "written too — not only the open one."
        )
        self.win.save_all_btn.clicked.connect(lambda: self.win.guard(self.save_all_groups))
        layout.addWidget(self.win.save_all_btn)

    def show_depth(self, layers, selected_index):
        """Update the depth controls from the operation's current candidates."""
        count = len(layers)
        self._update_pick_hint(count)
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

    def _update_pick_hint(self, n_layers: int):
        """Keep the 3D overlay minimal until depth navigation is available."""
        text = "P : Pick"
        if n_layers > 1:
            text += "\n< : Nearer\n> : Farther"
        actor = (getattr(self.win.plotter, "actors", None) or {}).get(
            "_point_picking_message"
        )
        if actor is not None:
            # add_text uses vtkCornerAnnotation; slot 2 is upper-left.
            actor.SetText(2, text)
