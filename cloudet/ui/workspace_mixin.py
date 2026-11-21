"""Top workspace switcher, per-workspace toolbar, browser tree, dock layout.

Skeleton for the Fusion-style redesign. Toolbar actions are placeholders until
step 2 (wire to existing Pick/Fit/…). The left browser lists scans; group
children are filled from the open scan's in-memory groups.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QAction, QColor, QKeySequence, QBrush, QFont, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.registration.multiscan import PHASE_REGISTER
from cloudet.ui.widgets import UI_STYLE
from cloudet.ui.workspace import (
    SINGLE_SCAN_WORKSPACES,
    WORKSPACE_INFO,
    WORKSPACES,
    WS_LAYOUT_APP,
    WS_LAYOUT_KEY,
    WS_LAYOUT_ORG,
    WS_MARK,
    WS_MEASURE,
    WS_REDUCE,
    WS_REGISTER,
)


# Dock attributes controlled by the workspace (right-side tables / maps).
_WS_RIGHT_DOCKS = (
    "uv_dock",
    "markers_dock",
    "registration_dock",
    "measure_dock",
    "reduction_dock",
)


class WorkspaceMixin:
    """Chrome: workspace combo, toolbar, browser dock, layout memory."""

    _ws_current: str = WS_MARK
    _ws_switching: bool = False
    _ws_layouts: dict  # workspace -> QByteArray
    _ws_actions: dict  # action_id -> QAction
    _ws_toolbar_sep: object | None = None

    def _build_workspace_chrome(self) -> None:
        self._ws_layouts = {}
        self._ws_actions = {}
        self._ws_current = WS_MARK
        self._name_docks()
        self._build_browser_dock()
        self._build_workspace_toolbar()
        self._build_workspace_shortcuts()
        self._ws_wire_view_menu()
        # First paint after docks exist; no save yet.
        self._ws_apply(self._ws_current, restore_layout=False, confirm=False)

    def _name_docks(self) -> None:
        """Stable objectNames for saveState / restoreState."""
        mapping = {
            "groups_dock": "dockGroups",
            "browser_dock": "dockBrowser",
            "uv_dock": "dockFace",
            "markers_dock": "dockMarkers",
            "registration_dock": "dockRegistration",
            "measure_dock": "dockMeasure",
            "reduction_dock": "dockReduction",
        }
        for attr, name in mapping.items():
            dock = getattr(self, attr, None)
            if dock is not None:
                dock.setObjectName(name)
        # Face title (display only; internal uv_dock kept).
        if hasattr(self, "uv_dock"):
            self.uv_dock.setWindowTitle("Face")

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
        self.addToolBar(Qt.TopToolBarArea, tb)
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
                act = QAction(label, self)
                act.setObjectName(f"wsAct_{action_id}")
                act.setEnabled(False)  # skeleton: visible but not wired
                act.setToolTip(f"{label} (not wired yet — skeleton)")
                self._ws_actions[action_id] = act

        self._ws_refresh_combo_items()

    def _build_workspace_shortcuts(self) -> None:
        for i, key in enumerate(WORKSPACES, start=1):
            QShortcut(
                QKeySequence(f"Ctrl+{i}"),
                self,
                lambda k=key: self._guard(lambda: self._ws_set(k), busy=False),
            )

    def _ws_on_combo(self, index: int) -> None:
        if self._ws_switching:
            return
        key = self.ws_combo.itemData(index)
        if key:
            self._guard(lambda: self._ws_set(str(key)), busy=False)

    def _ws_refresh_combo_items(self) -> None:
        """Multi-scan: all four. Single-scan: Mark + Measure only."""
        multi = getattr(self, "_ms_root", None) is not None
        allowed = WORKSPACES if multi else SINGLE_SCAN_WORKSPACES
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
        dock = QDockWidget("Browser", self)
        dock.setObjectName("dockBrowser")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)
        hint = QLabel(
            "One tree: scan → group → face / circle. "
            "Double-click a scan to open its cloud."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.ws_browser = QTreeWidget()
        self.ws_browser.setHeaderLabels(["Name", "Info"])
        self.ws_browser.setAlternatingRowColors(True)
        self.ws_browser.setRootIsDecorated(True)
        self.ws_browser.setExpandsOnDoubleClick(False)
        self.ws_browser.itemDoubleClicked.connect(self._ws_browser_activated)
        lay.addWidget(self.ws_browser, stretch=1)
        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        self.ws_add_btn = QPushButton("Add scans")
        self.ws_add_btn.setObjectName("secondaryBtn")
        self.ws_add_btn.setToolTip(
            "Add point clouds (PLY) as scans. Files are referenced, not copied."
        )
        menu = QMenu(self.ws_add_btn)
        if hasattr(self, "_ms_add_files"):
            menu.addAction("PLY files…", lambda: self._guard(self._ms_add_files))
        if hasattr(self, "_ms_add_folder"):
            menu.addAction(
                "All PLY files in a folder…",
                lambda: self._guard(self._ms_add_folder),
            )
        self.ws_add_btn.setMenu(menu)
        foot.addWidget(self.ws_add_btn)
        foot.addStretch(1)
        lay.addLayout(foot)
        dock.setWidget(w)
        dock.setMinimumWidth(220)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.browser_dock = dock
        # Do not tabify with Groups: that duplicated the scan list.
        # Groups (Pick / Fit / Save) stays available from View until step 2.
        if hasattr(self, "groups_dock"):
            self.groups_dock.setVisible(False)

    def _ws_browser_activated(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        kind, payload = data
        if kind == "scan" and hasattr(self, "_ms_choose"):
            self._guard(lambda: self._ms_choose(payload))

    def _ws_fill_browser(self) -> None:
        if not hasattr(self, "ws_browser"):
            return
        tree = self.ws_browser
        tree.clear()
        multi = getattr(self, "_ms_root", None) is not None
        info = WORKSPACE_INFO[self._ws_current]
        if multi:
            sids = self._ms_scan_ids() if hasattr(self, "_ms_scan_ids") else []
            for sid in sids:
                open_ = sid == getattr(self, "_ms_current", None)
                row = QTreeWidgetItem([sid + ("  (open)" if open_ else ""), ""])
                row.setData(0, Qt.UserRole, ("scan", sid))
                if open_:
                    font = QFont(row.font(0))
                    font.setBold(True)
                    row.setFont(0, font)
                row.setForeground(0, QBrush(QColor(info.color)))
                # Workspace-specific info column (counts are best-effort).
                row.setText(1, self._ws_scan_info(sid))
                if open_:
                    self._ws_fill_group_children(row)
                    row.setExpanded(True)
                tree.addTopLevelItem(row)
        else:
            # Single-scan: one root for the project cloud.
            proj = getattr(self, "project_dir", None)
            name = Path(proj).name if proj is not None else "project"
            root = QTreeWidgetItem([name or "project", "single-scan"])
            root.setData(0, Qt.UserRole, ("project", None))
            self._ws_fill_group_children(root)
            root.setExpanded(True)
            tree.addTopLevelItem(root)
        if hasattr(self, "ws_add_btn"):
            self.ws_add_btn.setVisible(multi)
        tree.resizeColumnToContents(0)

    def _ws_fill_group_children(self, parent: QTreeWidgetItem) -> None:
        """Attach group → face / circle nodes under a scan (or project) row."""
        for g in getattr(self, "groups", []) or []:
            name = g.get("name") or f"G{g.get('id', '?')}"
            fit = g.get("fit") or {}
            planes = fit.get("planes") or []
            circles = fit.get("circles") or []
            child = QTreeWidgetItem(
                [name, f"{len(planes)} faces · {len(circles)} circles"]
            )
            child.setData(0, Qt.UserRole, ("group", g.get("id")))
            for i, p in enumerate(planes):
                label = p.get("name") or f"p{p.get('plane_index', i)}"
                leaf = QTreeWidgetItem([label, "face"])
                leaf.setData(0, Qt.UserRole, ("plane", g.get("id"), p.get("plane_index", i)))
                child.addChild(leaf)
            for i, c in enumerate(circles):
                label = c.get("name") or f"c{c.get('circle_index', i)}"
                leaf = QTreeWidgetItem([label, "circle"])
                leaf.setData(
                    0, Qt.UserRole, ("circle", g.get("id"), c.get("circle_index", i))
                )
                child.addChild(leaf)
            child.setExpanded(True)
            parent.addChild(child)

    def _ws_scan_info(self, sid: str) -> str:
        ws = self._ws_current
        if ws == WS_MARK:
            n = 0
            if hasattr(self, "_ms_marker_count"):
                try:
                    n = int(self._ms_marker_count(sid))
                except Exception:
                    n = 0
            dirty = ""
            if sid == getattr(self, "_ms_current", None) and hasattr(self, "_ms_dirty"):
                try:
                    dirty = " · dirty" if self._ms_dirty() else ""
                except Exception:
                    pass
            return f"{n} markers{dirty}"
        if ws == WS_REGISTER:
            n = 0
            if hasattr(self, "_ms_marker_count"):
                try:
                    n = int(self._ms_marker_count(sid))
                except Exception:
                    n = 0
            return f"{n} markers"
        if ws == WS_MEASURE:
            # Groups count from measure folder is not cheap here; show open-scan live.
            if sid == getattr(self, "_ms_current", None):
                return f"{len(getattr(self, 'groups', []) or [])} groups"
            return ""
        return ""

    # ------------------------------------------------------------------
    # Switch + docks + layout
    # ------------------------------------------------------------------

    def _ws_set(self, workspace: str, *, confirm: bool = True) -> None:
        if workspace not in WORKSPACE_INFO:
            return
        multi = getattr(self, "_ms_root", None) is not None
        allowed = WORKSPACES if multi else SINGLE_SCAN_WORKSPACES
        if workspace not in allowed:
            workspace = WS_MARK
        if workspace == self._ws_current and confirm:
            # Still refresh chrome (e.g. after project open).
            self._ws_apply(workspace, restore_layout=False, confirm=False)
            return

        info = WORKSPACE_INFO[workspace]
        # Data-phase change (Mark/Register share register; Measure switches folder).
        target_phase = info.data_phase
        if target_phase is not None and hasattr(self, "_ms_set_phase"):
            cur = getattr(self, "_ms_phase", PHASE_REGISTER)
            if target_phase != cur:
                # _ms_set_phase asks Save/Discard/Cancel when dirty.
                before = self._ms_phase
                self._ms_set_phase(target_phase)
                if self._ms_phase != target_phase:
                    # User cancelled — snap combo back.
                    self._ws_sync_combo()
                    return
                # If phase actually changed, _ms_set_phase already ran sync;
                # avoid double confirm by not calling again.

        self._ws_apply(workspace, restore_layout=True, confirm=False)

    def _ws_apply(self, workspace: str, *, restore_layout: bool, confirm: bool) -> None:
        del confirm  # reserved for future leave-hooks on Reduce
        prev = self._ws_current
        if restore_layout and prev in WORKSPACE_INFO:
            self._ws_save_layout(prev)

        self._ws_current = workspace
        self._ws_sync_combo()
        self._ws_apply_toolbar()
        self._ws_apply_docks()
        if restore_layout:
            self._ws_restore_layout(workspace)
        self._ws_apply_chrome()
        self._ws_fill_browser()
        self._ws_update_stale()
        if hasattr(self, "_update_project_labels"):
            self._update_project_labels()

    def _ws_sync_combo(self) -> None:
        if not hasattr(self, "ws_combo"):
            return
        self._ws_switching = True
        try:
            idx = self.ws_combo.findData(self._ws_current)
            if idx >= 0:
                self.ws_combo.setCurrentIndex(idx)
        finally:
            self._ws_switching = False

    def _ws_apply_toolbar(self) -> None:
        tb = getattr(self, "ws_toolbar", None)
        if tb is None:
            return
        # Remove previous workspace actions (keep combo widget + separator).
        for act in list(self._ws_actions.values()):
            if act in tb.actions():
                tb.removeAction(act)
        info = WORKSPACE_INFO[self._ws_current]
        for action_id, _label in info.toolbar:
            act = self._ws_actions.get(action_id)
            if act is not None:
                tb.addAction(act)

    def _ws_apply_docks(self) -> None:
        info = WORKSPACE_INFO.get(self._ws_current, WORKSPACE_INFO[WS_MARK])
        show = set(info.docks)
        for attr in _WS_RIGHT_DOCKS:
            dock = getattr(self, attr, None)
            if dock is None:
                continue
            dock.setVisible(attr in show)
        # Raise primary dock.
        if info.docks:
            primary = getattr(self, info.docks[0], None)
            if primary is not None:
                primary.raise_()
        # Browser is the only left navigator. Groups (legacy Pick/Fit/Save)
        # stays hidden unless the user opens it from View.
        if hasattr(self, "browser_dock"):
            self.browser_dock.setVisible(True)
        if hasattr(self, "groups_dock"):
            # Never force-show; only hide on workspace switch if it was closed.
            # (User may have opened it from View — leave that alone when already visible.)
            pass
        # Hide the duplicate PROJECT scan list; Browser owns that role.
        if hasattr(self, "ms_row") and hasattr(self, "browser_dock"):
            self.ms_row.setVisible(False)

    def _ws_apply_chrome(self) -> None:
        info = WORKSPACE_INFO[self._ws_current]
        if hasattr(self, "ws_badge"):
            self.ws_badge.setText(f"{info.title}  ·  {info.folder_hint}")
            self.ws_badge.setStyleSheet(
                f"QLabel#workspaceBadge {{ color: {info.color}; font-weight: 700; }}"
            )
        if hasattr(self, "ws_toolbar"):
            self.ws_toolbar.setStyleSheet(
                f"QToolBar#workspaceToolbar {{ border-bottom: 3px solid {info.color}; }}"
            )
        # Window title includes workspace colour cue via text.
        if hasattr(self, "_update_project_labels"):
            pass  # title rebuilt there via _ms_project_label / _ws_title_suffix
        else:
            self.setWindowTitle(f"cloudet — {info.title}")

    def _ws_title_suffix(self) -> str:
        info = WORKSPACE_INFO.get(self._ws_current)
        return f" [{info.title}]" if info else ""

    def _ws_save_layout(self, workspace: str) -> None:
        state = self.saveState()
        self._ws_layouts[workspace] = state
        settings = QSettings(WS_LAYOUT_ORG, WS_LAYOUT_APP)
        settings.setValue(WS_LAYOUT_KEY.format(workspace=workspace), state)

    def _ws_restore_layout(self, workspace: str) -> None:
        state = self._ws_layouts.get(workspace)
        if state is None:
            settings = QSettings(WS_LAYOUT_ORG, WS_LAYOUT_APP)
            state = settings.value(WS_LAYOUT_KEY.format(workspace=workspace))
            if state is not None:
                self._ws_layouts[workspace] = state
        if state is not None:
            self.restoreState(state)
        # restoreState can re-show docks we want hidden — re-apply visibility.
        self._ws_apply_docks()

    def _ws_update_stale(self) -> None:
        """Warn when markers.json is newer than transforms.json (non-blocking)."""
        label = getattr(self, "ws_stale_label", None)
        if label is None:
            return
        root = getattr(self, "_ms_root", None)
        if root is None:
            label.setVisible(False)
            return
        markers = root / "registration" / "markers.json"
        transforms = root / "registration" / "transforms.json"
        stale = False
        if markers.is_file() and self._ws_current in (WS_MEASURE, WS_REDUCE, WS_REGISTER):
            if not transforms.is_file():
                stale = self._ws_current in (WS_MEASURE, WS_REDUCE)
            else:
                stale = markers.stat().st_mtime > transforms.stat().st_mtime + 1.0
        if stale:
            label.setText("Registration may be stale")
            label.setVisible(True)
        else:
            label.setVisible(False)

    def _ws_wire_view_menu(self) -> None:
        menu = self.menuBar().addMenu("View")
        for attr, title in (
            ("browser_dock", "Browser"),
            ("groups_dock", "Groups (legacy)"),
            ("uv_dock", "Face"),
            ("markers_dock", "Markers"),
            ("registration_dock", "Registration"),
            ("measure_dock", "Measure"),
            ("reduction_dock", "Reduction"),
        ):
            dock = getattr(self, attr, None)
            if dock is None:
                continue
            act = dock.toggleViewAction()
            act.setText(title)
            menu.addAction(act)

    def _ws_on_project_changed(self) -> None:
        """Call after multi-scan setup / browse so combo and browser refresh."""
        if not hasattr(self, "ws_combo"):
            return
        self._ws_refresh_combo_items()
        multi = getattr(self, "_ms_root", None) is not None
        if not multi and self._ws_current not in SINGLE_SCAN_WORKSPACES:
            self._ws_current = WS_MARK
        self._ws_apply(self._ws_current, restore_layout=False, confirm=False)
