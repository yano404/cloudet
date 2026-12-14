"""Build the Mark Browser and connect its controls to commands."""

from __future__ import annotations

from functools import partial

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QHelpEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QGridLayout, QHeaderView, QHBoxLayout,
    QLabel, QLineEdit, QMenu, QPushButton, QTabWidget, QToolTip,
    QTreeView, QVBoxLayout, QWidget,
)

from cloudet.gui.common.cards import make_collapsible_card
from cloudet.gui.common.commands import CommandButton, command, shortcut_text
from cloudet.gui.mark.cloud_access import CloudAccess
from cloudet.gui.mark.constants import DEPTH_TIP
from cloudet.gui.mark.plane_tree import PlaneTree
from cloudet.gui.mark.plane_actions import PlaneActions

class Browser:
    """The Mark controls, cloud access and tree for one project window."""

    def __init__(self, page, settings_widget, *, on_grid_cache_read=None, save_pending_export=None):
        self.page = page
        self.cloud = CloudAccess(page, on_grid_cache_read)
        self.tree = QTreeView()
        self.plane_tree = PlaneTree(page, self.tree, self.sync_action_states)
        self.plane_actions = PlaneActions(page, self, self.cloud, save_pending_export)
        self._build_plane_commands()
        self.dock = self._build_dock(settings_widget)

    def _build_plane_commands(self):
        window = self.page.window()

        def edit(title, run, **presentation):
            return command(self.page, title, partial(window.guard, run, workspace="mark"), **presentation)

        self.fit_plane = edit("Fit", self.plane_actions.fit_active_plane, shortcuts=[QKeySequence("F")],
                              tip="Fit a plane to the active plane (key F). Needed when Auto-fit after pick is off, "
                                  "or to re-fit after changing settings.")
        self.fit_planes = edit("Fit All", self.plane_actions.fit_all,
                               tip="Fit every plane (e.g. after changing fit settings).")
        self.merge_planes = edit("Merge", self.plane_tree.edits.merge_selected)
        self.delete_selection = edit("Delete", self.plane_tree.edits.delete_active_selection,
                                     shortcuts=QKeySequence.Delete)
        backspace = QKeySequence(Qt.Key_Backspace)
        delete_keys = self.delete_selection.shortcuts()
        if backspace not in delete_keys:
            self.delete_selection.setShortcuts([*delete_keys, backspace])
        self.save_planes = edit("Save All", self.plane_actions.save_all_planes, shortcuts=QKeySequence.Save)
        save_key = shortcut_text(self.save_planes.shortcut())
        self.save_planes.setToolTip(
            f"Save planes for every scan with unsaved changes ({save_key}). "
            "In a multi-scan project, visited scans kept in the session are "
            "written too — not only the open one."
        )

    def bind_keys(self, keys, plotter):
        """Use the same plane commands from the Browser and its shortcuts."""
        window = self.page.window()
        window.job_queue.sequence.finished.connect(self.sync_action_states)
        keys.add("mark", (
            self.fit_plane, self.delete_selection, self.save_planes,
            command(self.page, "Add to selected plane", self.append_cb.toggle, shortcuts=[QKeySequence("M")]),
            command(self.page, "Show only active plane", self.solo_cb.toggle, shortcuts=[QKeySequence("V")]),
        ))
        keys.add_view_keys("mark", plotter, {
            "greater": self.depth_next.trigger, ">": self.depth_next.trigger,
            "less": self.depth_prev.trigger, "<": self.depth_prev.trigger,
        })

    def reset_scan_view(self):
        """Forget per-scan drawing state before another scan (or project) is shown.

        Groups (the model) and reduction steps (kept per scan by
        ``enter_scan``) are not touched.
        """
        self.page.state.view_inputs_changed()
        self.plane_actions.reset_pick_tools()
        self.page.face.features.reset_cloud_candidates()
        self.page.face.uv_fit_circle_btn.setChecked(False)
        self.page.render_panel.reset_plane_box()

    def _build_dock(self, settings_widget):
        tabs = QTabWidget()
        tabs.addTab(self._build_planes_tab(), "Planes")
        tabs.addTab(settings_widget, "Settings")
        dock = self.page.window().dockset.add("mark_browser", tabs)
        dock.setMinimumWidth(380)
        return dock

    def sync_action_states(self):
        """Update the Browser commands for the selected scan and planes."""
        if self.page.closed:
            return
        plane_count = len(self.page.edits.planes)
        has_cloud = len(self.page.state.full_points) > 0
        active = self.page.edits.active_plane() is not None
        selected = len(self.plane_tree.selected_plane_ids())
        self.fit_plane.setEnabled(active and has_cloud)
        self.fit_planes.setEnabled(bool(plane_count) and has_cloud)
        self.page.merge_preview.refresh(self.plane_tree.selected_plane_ids())
        self.merge_planes.setEnabled(selected >= 2 and has_cloud and self.page.merge_preview.result is not None
                                  and not self.page.window().job_queue.sequence.busy)
        self.delete_selection.setEnabled(active)
        target = "marker" if self.page.edits.selected_circle is not None else "planes"
        keys = " / ".join(shortcut_text(key) for key in self.delete_selection.shortcuts())
        self.delete_selection.setToolTip(f"Delete the selected {target} ({keys}).")
        can_save = self.page.scans.has_dirty_planes() or self.page.sticker_recording.export_pending
        self.save_planes.setEnabled(can_save and not self.page.window().files.read_only)

    def _build_planes_tab(self) -> QWidget:
        """The Planes tab: PICK and DEPTH cards, the plane tree and its buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        layout.addWidget(self._scan_controls())
        self._build_pick_card(layout)
        self._build_depth_card(layout)
        self._build_plane_list(layout)
        return page

    def _scan_controls(self):
        # Compact bar: Add scans. The plane tree itself lists scans as roots.
        bar = QWidget()
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Double-click a scan to open. Select one of its planes to see the fit.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        bar_lay.addWidget(hint, stretch=1)
        add_scans_button = QPushButton("Add scans")
        add_scans_button.setToolTip(
            "Add point clouds (PLY) as scans. Files are referenced, not copied."
        )
        menu = QMenu(add_scans_button)
        window = self.page.window()
        menu.addActions((window.add_ply_files_action, window.add_ply_folder_action))
        add_scans_button.setMenu(menu)
        bar_lay.addWidget(add_scans_button)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        root = self.page.window().project_state.view.root
        project_path = QLineEdit(root.name)
        project_path.setReadOnly(True)
        project_path.setFocusPolicy(Qt.ClickFocus)
        project_path.setFrame(False)
        project_path.setToolTip(str(root))
        controls_layout.addWidget(project_path)
        controls_layout.addWidget(bar)
        return controls

    def tooltip_event(self, watched, event):
        """Show the full diagnostic for a plane in the Browser."""
        tree = self.tree
        if watched is not tree.viewport():
            return False
        if event.type() == QEvent.ToolTip and isinstance(event, QHelpEvent):
            index = tree.indexAt(event.pos())
            data = index.siblingAtColumn(0).data(Qt.UserRole)
            tip = index.siblingAtColumn(1).data(Qt.ToolTipRole) if data and data[0] == "plane" else ""
            if tip:
                QToolTip.showText(event.globalPos(), tip, tree)
            else:
                QToolTip.hideText()
            return True
        if event.type() == QEvent.Leave:
            QToolTip.hideText()
        return False

    def _open_scan_row(self, index) -> None:
        data = index.siblingAtColumn(0).data(Qt.UserRole)
        if not data or data[0] != "scan":
            return
        self.page.window().guard(lambda: self.page.scans.open_scan(data[1]), workspace="mark")

    def _build_pick_card(self, layout: QVBoxLayout) -> None:
        """PICK: pick mode and plane fit controls."""
        pick_card, pick_layout = make_collapsible_card("PICK")
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode"))
        self.mode_new_rb = QCheckBox("New plane")
        self.mode_append_rb = QCheckBox("Add to selected plane")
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

        self.append_cb = QCheckBox("Add to selected plane")
        self.append_cb.hide()
        self.append_cb.toggled.connect(
            lambda checked: (
                self.mode_append_rb.setChecked(checked),
                self.mode_new_rb.setChecked(not checked),
            )
        )
        pick_layout.addWidget(self.append_cb)
        self.solo_cb = QCheckBox("Show only active plane")
        self.solo_cb.toggled.connect(lambda _: self.page.state.view_inputs_changed())
        pick_layout.addWidget(self.solo_cb)
        self.autofit_cb = QCheckBox("Auto-fit after pick")
        self.autofit_cb.setChecked(True)
        self.autofit_cb.setToolTip(
            "Run fit + QC right after each pick. Large faces can take a while; "
            "turn off for faster picking, then press Fit when ready."
        )
        pick_layout.addWidget(self.autofit_cb)
        self.multiplane_cb = QCheckBox("Separate nearby planes")
        self.multiplane_cb.setChecked(False)
        self.multiplane_cb.setToolTip(
            "Create one plane for each surface found in a new pick. "
            "Each plane has its own colour and can be selected separately."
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
        pick_badge.setObjectName("keyBadge")
        pick_badge.setToolTip("Hover the 3D view and press P")
        depth_card, depth_box = make_collapsible_card(
            "DEPTH", header_extra=pick_badge
        )
        depth_card.setToolTip(DEPTH_TIP)
        depth_box.setSpacing(2)

        depth_row = QHBoxLayout()
        window = self.page.window()
        self.depth_prev = command(self.page, "<", partial(window.guard, partial(self.plane_actions.cycle_pick_depth, -1),
                                  workspace="mark"), tip="Nearer surface on the view ray (key <)")
        self.depth_prev_btn = CommandButton(self.depth_prev)
        self.depth_prev_btn.setObjectName("depthArrow")
        depth_row.addWidget(self.depth_prev_btn)
        self.depth_label = QLabel("— / —")
        self.depth_label.setObjectName("depthCount")
        self.depth_label.setAlignment(Qt.AlignCenter)
        self.depth_label.setToolTip(DEPTH_TIP)
        depth_row.addWidget(self.depth_label, stretch=1)
        self.depth_next = command(self.page, ">", partial(window.guard, partial(self.plane_actions.cycle_pick_depth, 1),
                                  workspace="mark"), tip="Farther surface on the view ray (key >)")
        self.depth_next_btn = CommandButton(self.depth_next)
        self.depth_next_btn.setObjectName("depthArrow")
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

    def _build_plane_list(self, layout: QVBoxLayout) -> None:
        """PLANES: the plane tree, Fit / Fit All / Merge / Delete and Save All (in one box: Register
        hides it)."""
        box = QWidget()
        window, layout = layout, QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        window.addWidget(box, stretch=1)
        self.plane_list_box = box
        heading = QHBoxLayout()
        planes_title = QLabel("PLANES")
        planes_title.setObjectName("sectionTitle")
        heading.addWidget(planes_title)
        planes_title.hide()
        heading.addStretch()
        plane_count_label = QLabel("0")
        plane_count_label.setObjectName("muted")
        heading.addWidget(plane_count_label)
        plane_count_label.hide()
        layout.addLayout(heading)
        self.tree.header().setStretchLastSection(False)
        for column in range(4):
            self.tree.header().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tree.setToolTip("Select a plane here or in 3D. Hold Shift in 3D to add or remove another plane.")
        self.tree.setAlternatingRowColors(True)
        self.tree.setMouseTracking(True)
        self.tree.viewport().setMouseTracking(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        layout.addWidget(self.tree, stretch=1)
        self.tree.setRootIsDecorated(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.doubleClicked.connect(self._open_scan_row)

        toolbar = QGridLayout()
        toolbar.setHorizontalSpacing(6)
        self.fit_btn = CommandButton(self.fit_plane)
        self.fit_all_btn = CommandButton(self.fit_planes)
        self.merge_btn = CommandButton(self.merge_planes)
        self.delete_btn = CommandButton(self.delete_selection)
        for column, button in enumerate((self.fit_btn, self.fit_all_btn, self.merge_btn, self.delete_btn)):
            toolbar.addWidget(button, 0, column)
        layout.addLayout(toolbar)
        layout.addWidget(self.page.merge_preview.label)
        self.save_all_btn = CommandButton(self.save_planes)
        layout.addWidget(self.save_all_btn)

    def show_depth(self, layers, selected_index):
        """Update the depth controls from the operation's current candidates."""
        count = len(layers)
        self.depth_prev.setEnabled(count > 1 and selected_index > 0)
        self.depth_next.setEnabled(count > 1 and selected_index < count - 1)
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
