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
    QTabWidget,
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
        """Turn the existing Groups dock into Browser (scans + real group tree).

        Do not invent a second tree for planes — reuse ``self.tree`` (geometry /
        quality columns, selection, Fit/Save). Only the scan switcher is new.
        """
        dock = getattr(self, "groups_dock", None)
        if dock is None:
            dock = QDockWidget("Browser", self)
            self.addDockWidget(Qt.LeftDockWidgetArea, dock)
            self.groups_dock = dock
        dock.setWindowTitle("Browser")
        dock.setObjectName("dockBrowser")
        self.browser_dock = dock

        # Scan switcher above PROJECT / PICK / groups tree.
        scan_panel = QWidget()
        scan_lay = QVBoxLayout(scan_panel)
        scan_lay.setContentsMargins(0, 0, 0, 0)
        scan_lay.setSpacing(4)
        hint = QLabel(
            "Scans (double-click to open). Groups / planes of the open scan "
            "are in the tree below — same as before."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        scan_lay.addWidget(hint)
        self.ws_browser = QTreeWidget()
        self.ws_browser.setHeaderLabels(["Scan", "Info"])
        self.ws_browser.setAlternatingRowColors(True)
        self.ws_browser.setRootIsDecorated(False)
        self.ws_browser.setExpandsOnDoubleClick(False)
        self.ws_browser.setMinimumHeight(90)
        self.ws_browser.setMaximumHeight(160)
        self.ws_browser.itemDoubleClicked.connect(self._ws_browser_activated)
        scan_lay.addWidget(self.ws_browser)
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
        scan_lay.addLayout(foot)

        tabs = dock.widget()
        if isinstance(tabs, QTabWidget) and tabs.count() > 0:
            gw = tabs.widget(0)
            gl = gw.layout() if gw is not None else None
            if gl is not None:
                gl.insertWidget(0, scan_panel)
            else:
                dock.setWidget(scan_panel)
        else:
            # Harness / minimal docks: browser is the whole left pane.
            host = QWidget()
            host_lay = QVBoxLayout(host)
            host_lay.setContentsMargins(8, 6, 8, 6)
            host_lay.addWidget(scan_panel)
            if getattr(self, "tree", None) is not None:
                host_lay.addWidget(self.tree, stretch=1)
            dock.setWidget(host)

        # PROJECT / SOURCE cards are redundant: project open is Project menu,
        # scan switch + Add scans are above, cloud status is the window title /
        # status bar. Keep the widgets for harnesses; do not show them.
        if hasattr(self, "project_card"):
            self.project_card.hide()
        if hasattr(self, "source_card"):
            self.source_card.hide()
        if hasattr(self, "ms_row"):
            self.ms_row.hide()
        if hasattr(self, "groups_title"):
            self.groups_title.setText("GROUPS")
        dock.setVisible(True)

    def _ws_browser_activated(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        kind, payload = data
        if kind == "scan" and hasattr(self, "_ms_choose"):
            self._guard(lambda: self._ms_choose(payload))

    def _ws_fill_browser(self) -> None:
        """Fill the scan switcher only. Planes stay in ``self.tree``."""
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
                row.setText(1, self._ws_scan_info(sid))
                tree.addTopLevelItem(row)
        else:
            proj = getattr(self, "project_dir", None)
            name = Path(proj).name if proj is not None else "project"
            root = QTreeWidgetItem([name or "project", "single-scan"])
            root.setData(0, Qt.UserRole, ("project", None))
            tree.addTopLevelItem(root)
        if hasattr(self, "ws_add_btn"):
            self.ws_add_btn.setVisible(multi)
        tree.resizeColumnToContents(0)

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
        # Left: Browser (= groups dock with scan switcher + real group tree).
        left = getattr(self, "browser_dock", None) or getattr(self, "groups_dock", None)
        if left is not None:
            left.setVisible(True)
        if hasattr(self, "ms_row"):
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
        seen: set[int] = set()
        for attr, title in (
            ("browser_dock", "Browser"),
            ("uv_dock", "Face"),
            ("markers_dock", "Markers"),
            ("registration_dock", "Registration"),
            ("measure_dock", "Measure"),
            ("reduction_dock", "Reduction"),
        ):
            dock = getattr(self, attr, None)
            if dock is None:
                continue
            ident = id(dock)
            if ident in seen:
                continue
            seen.add(ident)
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
