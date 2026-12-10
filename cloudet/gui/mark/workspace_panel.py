"""Lay out the Mark workspace and its scan Browser."""

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDockWidget, QHBoxLayout, QLabel, QMenu, QPushButton, QTabWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from cloudet.gui.common import docks
from cloudet.gui.mark.face_layout import FacePane


class MarkWorkspace:
    """Arrange Mark's Browser, Face and Markers panes and keep their layout."""

    def __init__(self, window):
        self.win = window
        self.ws_add_btn = None
        self.ws_bar = None

    def name_docks(self):
        """Keep the dock identities used by saved layouts."""
        self.win.uv_dock.setObjectName("dockFace")
        self.win.markers_dock.setObjectName("dockMarkers")

    def arrange_workspace(self):
        """Arrange the workspace with its default dock sizes."""
        self._arrange()

    def restore_workspace_layout(self, workspace):
        """Restore the workspace's saved arrangement if it has one."""
        return self._restore(workspace)

    def save_current_layout(self):
        """Keep the workspace's current layout before leaving it."""
        self._save("mark")

    def title_suffix(self):
        """Identify the Mark workspace in its page title."""
        return " [Mark]"

    def ws_apply_docks(self):
        """Show the Mark panes with the Face in front."""
        for dock in self.docks:
            dock.setVisible(True)
        self.win.uv_dock.raise_()

    def ws_fill_browser(self):
        """Refresh the scan and group tree from the current project."""
        if self.win.tree is not None:
            self.win.groups_panel.refresh_tree()

    def ws_scan_info(self, scan_id):
        """Summarise the stickers and cones associated with one scan."""
        count = self.win.scans_panel.ms_marker_count(scan_id)
        dirty = self.win.open_scan == scan_id and self.win.scans_panel.ms_dirty()
        return f"{count} markers" + (" · dirty" if dirty else "")

    @property
    def docks(self):
        return self.win.browser_dock, self.win.uv_dock, self.win.markers_dock

    def build_workspace_chrome(self) -> None:
        self.name_docks()
        self.build_browser_dock()
        for dock in self.docks:
            # The Face and Markers docks contain Qt plots and tables. The
            # native VTK view is in the centre and stays there when they close.
            dock.setFeatures(dock.features() | QDockWidget.DockWidgetClosable)
        # Face has its own sizing rules. Only wrap the Browser in a scroll area.
        from PySide6.QtWidgets import QFrame, QScrollArea

        browser = self.win.browser_dock
        scroll = QScrollArea()
        scroll.setWidget(browser.widget())
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        browser.setWidget(scroll)

    def _arrange(self) -> None:
        win = self.win
        # Face keeps the full height for the u–v map and histogram. The table
        # can use the width under the Browser as well as the central view.
        win.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
        win.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        for area, dock in ((Qt.LeftDockWidgetArea, win.browser_dock), (Qt.RightDockWidgetArea, win.uv_dock),
                           (Qt.BottomDockWidgetArea, win.markers_dock)):
            dock.setFloating(False)
            win.addDockWidget(area, dock)
        self.ws_apply_docks()
        self.apply_sizes()

    def apply_sizes(self):
        win = self.win
        # Redocking a wide floating Face can leave the horizontal minimum
        # width in the main window's layout until Qt processes the change.
        if isinstance(pane := win.uv_dock.widget(), FacePane):
            pane.orient_plots()
            QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        win.resizeDocks([win.browser_dock, win.uv_dock], [380, 390], Qt.Horizontal)
        win.resizeDocks([win.markers_dock], [round(win.height() * 0.30)], Qt.Vertical)

    def settle_layout(self, *, restore: bool) -> None:
        """Size or restore the docks once Qt has placed the newly shown page."""
        win = self.win
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        if restore and self.restore_workspace_layout("mark"):
            self.bring_back_lost()
            win.layout().activate()
            # A layout saved on another screen can crowd out the 3D pane.
            side_docks = (win.browser_dock, win.uv_dock)
            if win.centralWidget().width() < 300 and all(not dock.isFloating() for dock in side_docks):
                self.apply_sizes()
        else:
            self.apply_sizes()
        win.layout().activate()

    def _save(self, workspace: str) -> None:
        settings = docks.layout_settings()
        settings.setValue(docks.KEY.format(workspace=workspace), self.win.saveState(docks.LAYOUT_VERSION))
        settings.sync()

    def _restore(self, workspace: str) -> bool:
        state = docks.layout_settings().value(docks.KEY.format(workspace=workspace))
        return bool(state is not None and self.win.restoreState(state, docks.LAYOUT_VERSION))

    def reset_layout(self) -> None:
        settings = docks.layout_settings()
        settings.remove(docks.KEY.format(workspace="mark"))
        settings.sync()
        self._arrange()
        self.settle_layout(restore=False)

    def hide_floating(self) -> None:
        for dock in self.docks:
            if dock.isFloating():
                dock.hide()

    def bring_back_lost(self) -> None:
        screens = [screen.availableGeometry() for screen in QGuiApplication.screens()]
        for dock in self.docks:
            if dock.isFloating() and not any(dock.frameGeometry().intersects(area) for area in screens):
                dock.setFloating(False)

    def build_browser_dock(self) -> None:
        """Place the scan controls above the group's editable tree."""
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
            self.win.tree.itemDoubleClicked.connect(self._open_scan_row)

        if self.win.project_card is not None:
            self.win.project_card.hide()
        if self.win.source_card is not None:
            self.win.source_card.hide()
        if self.win.groups_title is not None:
            self.win.groups_title.hide()
        if self.win.group_count_label is not None:
            self.win.group_count_label.hide()
        dock.setVisible(True)
        self.win.groups_panel.refresh_tree()

    def _open_scan_row(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data or data[0] != "scan":
            return
        sid = data[1]
        if sid == self.win.open_scan:
            return
        self.win.guard(lambda: self.win.scans_panel.choose_browser_scan(sid))
