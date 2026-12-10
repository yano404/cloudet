"""Top workspace switcher, per-workspace toolbar, browser tree, dock layout.

Skeleton for the Fusion-style redesign. Toolbar actions are placeholders until
step 2 (wire to existing Pick/Fit/…). The left browser lists scans; group
children are filled from the open scan's in-memory groups.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QToolBar,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.data.markers import markers_path
from cloudet.data.registration_files import transforms_path
from cloudet.ui.workspace import (
    WORKSPACE_INFO,
    WORKSPACES,
    LAYOUT_VERSION,
    WS_LAYOUT_APP,
    WS_LAYOUT_KEY,
    WS_LAYOUT_ORG,
    WS_MARK,
    WS_MEASURE,
    WS_REGISTER,
)


# Docks that scroll their parts themselves (their plots keep the dock's size).
_OWN_SCROLLING = ("review_dock",)

# Dock attributes controlled by the workspace (right-side tables / maps).
_WS_RIGHT_DOCKS = (
    "uv_dock",
    "markers_dock",
    "registration_dock",
    "review_dock",
    "measure_dock",
    "reduction_dock",
    "measure_uv_dock",
)


class WorkspacePanel:
    """Chrome: workspace combo, toolbar, browser dock, layout memory."""

    _ws_tree_dbl_wired: bool = False
    ws_add_btn = None
    ws_bar = None
    ws_badge = None
    ws_combo = None
    ws_stale_label = None
    ws_toolbar = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        win.signals.listen(win.signals.project_changed, self.ws_on_project_changed)

    workspace: str = WS_MARK
    _ws_switching: bool = False
    _ws_layouts: dict  # workspace -> QByteArray
    _ws_actions: dict  # action_id -> QAction
    _ws_toolbar_sep: object | None = None

    def name_docks(self):
        self._name_docks()

    def build_browser_dock(self):
        self._build_browser_dock()

    def build_workspace_chrome(self):
        self._build_workspace_chrome()

    def arrange_workspace(self):
        self._ws_arrange()

    def restore_workspace_layout(self, workspace):
        return self._ws_restore_layout(workspace)

    def _build_workspace_chrome(self) -> None:
        self._ws_layouts = {}
        self._ws_actions = {}
        self.win.workspace = WS_MARK
        self._name_docks()
        self._build_browser_dock()
        self._build_workspace_toolbar()
        self._build_workspace_shortcuts()
        self._ws_wire_view_menu()
        self.make_docks_scrollable()
        # First paint after docks exist; no save yet.
        self._ws_apply(self.win.workspace, restore_layout=False, confirm=False)

    def _name_docks(self) -> None:
        """Stable objectNames for saveState / restoreState."""
        mapping = {
            "uv_dock": "dockFace",
            "markers_dock": "dockMarkers",
            "registration_dock": "dockRegistration",
            "review_dock": "dockReview",
            "measure_dock": "dockMeasure",
            "reduction_dock": "dockReduction",
            "measure_uv_dock": "dockMeasureResiduals",
        }
        for attr, name in mapping.items():
            dock = getattr(self.win, attr, None)
            if dock is not None:
                dock.setObjectName(name)
        # Face title (display only; internal uv_dock kept).
        if self.win.uv_dock is not None:
            self.win.uv_dock.setWindowTitle("Face")

    # ------------------------------------------------------------------
    # Toolbar + workspace combo
    # ------------------------------------------------------------------

    def _build_workspace_toolbar(self) -> None:
        tb = QToolBar("Workspace")
        tb.setObjectName("workspaceToolbar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setIconSize(tb.iconSize())
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.win.addToolBar(Qt.TopToolBarArea, tb)
        self.ws_toolbar = tb

        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(4, 0, 8, 0)
        row.setSpacing(6)
        lab = QLabel("Workspace")
        lab.setObjectName("muted")
        row.addWidget(lab)
        self.ws_combo = QComboBox()
        self.ws_combo.setMinimumWidth(120)
        self.ws_combo.setToolTip(
            "Mark: stickers per scan. Register: edges & adjust. "
            "Measure: detector faces. Reduce: merge geometry."
        )
        for key in WORKSPACES:
            info = WORKSPACE_INFO[key]
            self.ws_combo.addItem(info.title, key)
        self.ws_combo.currentIndexChanged.connect(self._ws_on_combo)
        row.addWidget(self.ws_combo)
        self.ws_badge = QLabel("")
        self.ws_badge.setObjectName("workspaceBadge")
        self.ws_badge.setMinimumWidth(160)
        row.addWidget(self.ws_badge)
        self.ws_stale_label = QLabel("")
        self.ws_stale_label.setObjectName("badgeWarn")
        self.ws_stale_label.setVisible(False)
        self.ws_stale_label.setToolTip(
            "markers.json is newer than transforms.json — registration may be stale."
        )
        row.addWidget(self.ws_stale_label)
        wrap.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        tb.addWidget(wrap)
        self._ws_toolbar_sep = tb.addSeparator()

        # Placeholder actions (wired in step 2).
        for info in WORKSPACE_INFO.values():
            for action_id, label in info.toolbar:
                if action_id in self._ws_actions:
                    continue
                act = QAction(label, self.win)
                act.setObjectName(f"wsAct_{action_id}")
                act.setEnabled(False)  # skeleton: visible but not wired
                act.setToolTip(f"{label} (not wired yet — skeleton)")
                self._ws_actions[action_id] = act

        self._ws_refresh_combo_items()

    def _build_workspace_shortcuts(self) -> None:
        for i, key in enumerate(WORKSPACES, start=1):
            QShortcut(
                QKeySequence(f"Ctrl+{i}"),
                self.win,
                lambda k=key: self.win.guard(lambda: self._ws_set(k), busy=False),
            )

    def _ws_on_combo(self, index: int) -> None:
        if self._ws_switching:
            return
        key = self.ws_combo.itemData(index)
        if key:
            self.win.guard(lambda: self._ws_set(str(key)), busy=False)

    def _ws_refresh_combo_items(self) -> None:
        """All four workspaces (a project of one scan simply skips Mark and Register)."""
        allowed = WORKSPACES
        self._ws_switching = True
        try:
            current = self.ws_combo.currentData()
            self.ws_combo.clear()
            for key in allowed:
                info = WORKSPACE_INFO[key]
                self.ws_combo.addItem(info.title, key)
            # Restore selection if still valid.
            idx = self.ws_combo.findData(current if current in allowed else WS_MARK)
            if idx < 0:
                idx = 0
            self.ws_combo.setCurrentIndex(idx)
            self.ws_combo.setVisible(True)
            # Single-scan still shows the combo (Mark / Measure).
        finally:
            self._ws_switching = False

    # ------------------------------------------------------------------
    # Browser (left tree)
    # ------------------------------------------------------------------

    def _build_browser_dock(self) -> None:
        """Turn the existing Groups dock into Browser (scans + real group tree).

        Do not invent a second tree for planes — reuse ``self.tree`` (geometry /
        quality columns, selection, Fit/Save). Only the scan switcher is new.
        """
        dock = self.win.groups_dock
        if dock is None:  # a window without the Groups dock
            dock = QDockWidget("Browser", self.win)
            self.win.addDockWidget(Qt.LeftDockWidgetArea, dock)
        dock.setWindowTitle("Browser")
        dock.setObjectName("dockBrowser")
        self.win.browser_dock = dock

        # Compact bar: Add scans. The group tree itself lists scans as roots.
        bar = QWidget()
        self.ws_bar = bar  # Mark's only: Add scans (stage 5)
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Double-click a scan to open. Groups hang under the open scan.")
        self.ws_hint = hint
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        bar_lay.addWidget(hint, stretch=1)
        self.ws_add_btn = QPushButton("Add scans")
        self.ws_add_btn.setObjectName("secondaryBtn")
        self.ws_add_btn.setToolTip(
            "Add point clouds (PLY) as scans. Files are referenced, not copied."
        )
        menu = QMenu(self.ws_add_btn)
        menu.addAction("PLY files…", lambda: self.win.guard(self.win.scans_panel.ms_add_files))
        menu.addAction(
            "All PLY files in a folder…",
            lambda: self.win.guard(self.win.scans_panel.ms_add_folder),
        )
        self.ws_add_btn.setMenu(menu)
        bar_lay.addWidget(self.ws_add_btn)

        tabs = dock.widget()
        if isinstance(tabs, QTabWidget) and tabs.count() > 0:
            gw = tabs.widget(0)
            gl = gw.layout() if gw is not None else None
            if gl is not None:
                gl.insertWidget(0, bar)
                self.win.faces_panel.build_browser(gl)  # the Faces / Scans tabs (Measure, Register)
            else:
                dock.setWidget(bar)
        else:
            host = QWidget()
            host_lay = QVBoxLayout(host)
            host_lay.setContentsMargins(8, 6, 8, 6)
            host_lay.addWidget(bar)
            if self.win.tree is not None:
                host_lay.addWidget(self.win.tree, stretch=1)
            dock.setWidget(host)

        # Unified tree = self.tree (scan → group → plane). Alias for callers.
        self.ws_browser = self.win.tree
        if self.win.tree is not None:
            self.win.tree.setRootIsDecorated(True)
            self.win.tree.setExpandsOnDoubleClick(False)
            if not self._ws_tree_dbl_wired:
                self.win.tree.itemDoubleClicked.connect(self._ws_tree_double_clicked)
                self._ws_tree_dbl_wired = True

        if self.win.project_card is not None:
            self.win.project_card.hide()
        if self.win.source_card is not None:
            self.win.source_card.hide()
        if self.win.ms_row is not None:
            self.win.ms_row.hide()
        if self.win.groups_title is not None:
            self.win.groups_title.hide()
        if self.win.group_count_label is not None:
            self.win.group_count_label.hide()
        dock.setVisible(True)
        self.win.groups_panel.refresh_tree()

    def _ws_tree_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data or data[0] != "scan":
            return
        sid = data[1]
        if sid == self.win.open_scan:
            return
        self.win.guard(lambda: self.win.scans_panel.choose_browser_scan(sid))

    def ws_fill_browser(self) -> None:
        """Rebuild the unified scan/group tree."""
        mark = self.win.workspace == WS_MARK  # scans are added in Mark (stage 5)
        if self.ws_add_btn is not None:
            self.ws_add_btn.setVisible(mark)
        if self.ws_bar is not None:
            self.ws_bar.setVisible(mark)
        for act in (getattr(self.win.scans_panel, "ms_add_files_act", None),
                    getattr(self.win.scans_panel, "ms_add_folder_act", None)):
            if act is not None:
                act.setVisible(mark)
        if self.win.tree is not None:
            self.win.groups_panel.refresh_tree()

    def ws_scan_info(self, sid: str) -> str:
        ws = self.win.workspace
        if ws in (WS_MARK, WS_REGISTER):
            n = int(self.win.scans_panel.ms_marker_count(sid))
            dirty = ""
            if (
                ws == WS_MARK
                and sid == self.win.open_scan
                and self.win.scans_panel.ms_dirty()
            ):
                dirty = " · dirty"
            return f"{n} markers{dirty}"
        if ws == WS_MEASURE:
            # Groups count from measure folder is not cheap here; show open-scan live.
            if sid == self.win.open_scan:
                return f"{len(self.win.groups)} groups"
            return ""
        return ""

    # ------------------------------------------------------------------
    # Switch + docks + layout
    # ------------------------------------------------------------------

    def _ws_set(self, workspace: str, *, confirm: bool = True) -> None:
        if workspace not in WORKSPACE_INFO:
            return
        # The view is synced once, at the end, with the workspace it switched to (not on the way, while the
        # data phase has changed and the workspace not yet: leaving Measure drew Measure's layer again; and once
        # per listener call: switch_timing.md).
        with self.win._view_batch():
            self._ws_set_now(workspace, confirm=confirm)

    def _ws_set_now(self, workspace: str, *, confirm: bool) -> None:
        if workspace == self.win.workspace and confirm:
            # Still refresh chrome (e.g. after project open).
            self._ws_apply(workspace, restore_layout=False, confirm=False)
            return

        info = WORKSPACE_INFO[workspace]
        # Data-phase change (Mark/Register share register; Measure switches folder).
        target_phase = info.data_phase
        if target_phase is not None:
            if target_phase != self.win.phase:
                # ms_set_phase asks Save/Discard/Cancel when dirty.
                self.win.scans_panel.ms_set_phase(target_phase)
                if self.win.phase != target_phase:
                    # User cancelled — snap combo back.
                    self._ws_sync_combo()
                    return
                # If phase actually changed, ms_set_phase already ran sync;
                # avoid double confirm by not calling again.

        self._ws_apply(workspace, restore_layout=True, confirm=False)

    def _ws_apply(self, workspace: str, *, restore_layout: bool, confirm: bool) -> None:
        del confirm  # reserved for future leave-hooks on Reduce
        self.win.across_scans_panel.sync_project()  # its result may have gone stale meanwhile
        prev = self.win.workspace
        if restore_layout and prev in WORKSPACE_INFO:
            self._ws_save_layout(prev)

        self.win.workspace = workspace
        self.win.faces_panel.on_workspace(workspace)
        self._ws_sync_combo()
        self._ws_apply_toolbar()
        self.ws_apply_docks()
        if not (restore_layout and self._ws_restore_layout(workspace)):
            self._ws_arrange()  # no saved layout of this composition: the workspace's own
        self._ws_apply_chrome()
        self.ws_fill_browser()
        self._ws_update_stale()
        self.win.groups_panel.update_project_labels()
        self.win.review_panel.on_workspace(workspace)

    def _ws_sync_combo(self) -> None:
        if self.ws_combo is None:
            return
        self._ws_switching = True
        try:
            idx = self.ws_combo.findData(self.win.workspace)
            if idx >= 0:
                self.ws_combo.setCurrentIndex(idx)
        finally:
            self._ws_switching = False

    def _ws_apply_toolbar(self) -> None:
        tb = self.ws_toolbar
        if tb is None:
            return
        # Remove previous workspace actions (keep combo widget + separator).
        for act in list(self._ws_actions.values()):
            if act in tb.actions():
                tb.removeAction(act)
        info = WORKSPACE_INFO[self.win.workspace]
        for action_id, _label in info.toolbar:
            act = self._ws_actions.get(action_id)
            if act is not None:
                tb.addAction(act)

    def ws_apply_docks(self) -> None:
        info = WORKSPACE_INFO.get(self.win.workspace, WORKSPACE_INFO[WS_MARK])
        show = set(info.docks) | set(info.bottom_docks)
        for attr in _WS_RIGHT_DOCKS:
            dock = getattr(self.win, attr, None)
            if dock is None:
                continue
            dock.setVisible(attr in show)
        # Raise primary dock.
        if info.docks:
            primary = getattr(self.win, info.docks[0], None)
            if primary is not None:
                primary.raise_()
        # Left: Browser (= groups dock with scan switcher + real group tree).
        left = self.win.browser_dock or self.win.groups_dock
        if left is not None:
            left.setVisible(True)
        if self.win.ms_row is not None:
            self.win.ms_row.setVisible(False)

    def _ws_arrange(self) -> None:
        """The workspace's own layout: its right docks tabbed in the right area (the first raised), its
        bottom docks tabbed in the bottom area, none floating, nothing stacked."""
        info = WORKSPACE_INFO.get(self.win.workspace, WORKSPACE_INFO[WS_MARK])
        review = self.win.review_dock is not None and "review_dock" in info.bottom_docks
        # Register (v2.3): the right docks run the window's full height (the Registration dock's tables
        # take its rest), the Review band lies under the Browser and the view
        self.win.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea if review else Qt.BottomDockWidgetArea)
        for area, names in ((Qt.RightDockWidgetArea, info.docks), (Qt.BottomDockWidgetArea, info.bottom_docks)):
            docks = [d for d in (getattr(self.win, a, None) for a in names) if d is not None]
            for k, d in enumerate(docks):  # each tabbed as it is added: never stacked (their minimum heights
                d.setFloating(False)  # summed would grow the window; Measure's Review, stage 5)
                self.win.addDockWidget(area, d)
                if k:
                    self.win.tabifyDockWidget(docks[0], d)
            if docks:
                docks[0].raise_()
            if docks and area == Qt.BottomDockWidgetArea:  # the bottom band: about 40 % of the window
                # (Review: 55 %: its projection, two sections and zoomed view are what Register is read on)
                share = 0.55 if docks[0] is self.win.review_dock else 0.4
                self.win.resizeDocks([docks[0]], [max(220, int(self.win.height() * share))], Qt.Vertical)
            if docks and area == Qt.RightDockWidgetArea and not review and self.win.workspace == WS_MEASURE:
                # Measure (stage 5): its right docks (Review among them) about 40 % of the width, the view the rest
                self.win.resizeDocks([docks[0]], [max(480, int(self.win.width() * 0.40))], Qt.Horizontal)
            if docks and area == Qt.RightDockWidgetArea and review:
                # 40 % of the width, as far as the Review band keeps its own minimum beside it (at 1240 px
                # the tables' name, judgement and main residual fit; the boundary can be dragged)
                room = self.win.width() - self.win.review_dock.minimumSizeHint().width() - 8
                self.win.resizeDocks([docks[0]], [max(320, min(int(self.win.width() * 0.40), room))], Qt.Horizontal)
        self.ws_apply_docks()

    def reset_layout(self) -> None:
        """View → Reset layout: forget the current workspace's saved layout and take its own."""
        ws = self.win.workspace
        self._ws_layouts.pop(ws, None)
        settings = QSettings(WS_LAYOUT_ORG, WS_LAYOUT_APP)
        settings.remove(WS_LAYOUT_KEY.format(workspace=ws))
        settings.sync()
        self._ws_arrange()

    def make_docks_scrollable(self) -> None:
        """Every dock's content in a scroll area (a dock never pushes the window's controls off screen)."""
        from PySide6.QtWidgets import QFrame, QScrollArea

        for attr in (*_WS_RIGHT_DOCKS, "browser_dock", "groups_dock"):
            dock = getattr(self.win, attr, None)
            if attr in _OWN_SCROLLING or dock is None or dock.widget() is None or isinstance(dock.widget(), QScrollArea):
                continue
            inner = dock.widget()
            scroll = QScrollArea()
            scroll.setWidget(inner)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            dock.setWidget(scroll)

    def _ws_apply_chrome(self) -> None:
        info = WORKSPACE_INFO[self.win.workspace]
        if self.ws_badge is not None:
            self.ws_badge.setText(f"{info.title}  ·  {info.folder_hint}")
            self.ws_badge.setStyleSheet(
                f"QLabel#workspaceBadge {{ color: {info.color}; font-weight: 700; }}"
            )
        if self.ws_toolbar is not None:
            self.ws_toolbar.setStyleSheet(
                f"QToolBar#workspaceToolbar {{ border-bottom: 3px solid {info.color}; }}"
            )
        # The window title (with the workspace) is rebuilt by update_project_labels.

    def title_suffix(self) -> str:
        """The window title's suffix naming the current workspace (" [Mark]" …)."""
        info = WORKSPACE_INFO.get(self.win.workspace)
        return f" [{info.title}]" if info else ""

    def _ws_save_layout(self, workspace: str) -> None:
        """Remember the dock layout as ``workspace``'s, written to disk now (sync)."""
        state = self.win.saveState(LAYOUT_VERSION)
        self._ws_layouts[workspace] = state
        settings = QSettings(WS_LAYOUT_ORG, WS_LAYOUT_APP)
        settings.setValue(WS_LAYOUT_KEY.format(workspace=workspace), state)
        settings.sync()

    def save_current_layout(self) -> None:
        """Keep the current workspace's dock layout (the window is closing: on disk before the
        process ends, see main_window.exit_without_qt_teardown)."""
        if self.win.workspace in WORKSPACE_INFO:
            self._ws_save_layout(self.win.workspace)

    def _ws_restore_layout(self, workspace: str) -> bool:
        state = self._ws_layouts.get(workspace)
        if state is None:
            settings = QSettings(WS_LAYOUT_ORG, WS_LAYOUT_APP)
            state = settings.value(WS_LAYOUT_KEY.format(workspace=workspace))
            if state is not None:
                self._ws_layouts[workspace] = state
        restored = bool(state is not None and self.win.restoreState(state, LAYOUT_VERSION))
        # restoreState can re-show docks we want hidden — re-apply visibility.
        self.ws_apply_docks()
        return restored

    def _ws_update_stale(self) -> None:
        """Warn when markers.json is newer than transforms.json (non-blocking)."""
        label = self.ws_stale_label
        if label is None:
            return
        root = self.win.project_root
        if root is None:
            label.setVisible(False)
            return
        markers = markers_path(root)
        transforms = transforms_path(root)
        stale = False
        if markers.is_file() and self.win.workspace in (WS_MEASURE, WS_REGISTER):
            if not transforms.is_file():
                stale = self.win.workspace == WS_MEASURE
            else:
                stale = markers.stat().st_mtime > transforms.stat().st_mtime + 1.0
        if stale:
            label.setText("Registration may be stale")
            label.setVisible(True)
        else:
            label.setVisible(False)
        self.win.review_panel.sync_stale()

    def _ws_wire_view_menu(self) -> None:
        menu = self.win.menuBar().addMenu("View")
        seen: set[int] = set()
        for attr, title in (
            ("browser_dock", "Browser"),
            ("uv_dock", "Face"),
            ("markers_dock", "Markers"),
            ("registration_dock", "Registration"),
            ("review_dock", "Review"),
            ("measure_dock", "Dimensions"),
            ("reduction_dock", "Reduction"),
            ("measure_uv_dock", "Residuals"),
        ):
            dock = getattr(self.win, attr, None)
            if dock is None:
                continue
            ident = id(dock)
            if ident in seen:
                continue
            seen.add(ident)
            act = dock.toggleViewAction()
            act.setText(title)
            menu.addAction(act)
        menu.addSeparator()
        reset = menu.addAction("Reset layout")
        reset.setToolTip("Forget this workspace's saved layout and arrange its docks as initially")
        reset.triggered.connect(lambda: self.win.guard(self.reset_layout, busy=False))
        self.reset_layout_action = reset

    def ws_on_project_changed(self) -> None:
        """Call after multi-scan setup / browse so combo and browser refresh."""
        self.win.across_scans_panel.sync_project()
        self.win.review_panel.fill_scan_list()
        self.win.faces_panel.sync_project()
        if self.ws_combo is None:
            return
        self._ws_refresh_combo_items()
        self._ws_apply(self.win.workspace, restore_layout=False, confirm=False)
