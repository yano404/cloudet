"""Add scan controls to the Mark Browser."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QScrollArea, QTabWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

class BrowserControls:
    """Connect commands and the scan tree to the Mark Browser."""

    def __init__(self, window):
        self.win = window

    def refresh_browser(self):
        """Refresh the scan and group tree from the current project."""
        if self.win.tree is not None:
            self.win.groups_panel.refresh_tree()

    def scan_summary(self, scan_id):
        """Summarise the stickers and cones associated with one scan."""
        count = self.win.scan_markers.count(scan_id)
        dirty = self.win.open_scan == scan_id and self.win.scans_panel.has_dirty_groups()
        return f"{count} markers" + (" · dirty" if dirty else "")

    def build(self) -> None:
        """Place the scan controls above the group's editable tree."""
        dock = self.win.groups_dock
        dock.setWindowTitle("Browser")
        self.win.browser_dock = dock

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
        menu.addAction("PLY files…", lambda: self.win.guard(self.win.scan_import.add_files))
        menu.addAction(
            "All PLY files in a folder…",
            lambda: self.win.guard(self.win.scan_import.add_folder),
        )
        add_scans_button.setMenu(menu)
        bar_lay.addWidget(add_scans_button)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        project_path = QLineEdit(str(self.win.project_root))
        project_path.setReadOnly(True)
        project_path.setFocusPolicy(Qt.ClickFocus)
        project_path.setFrame(False)
        project_path.setToolTip(str(self.win.project_root))
        controls_layout.addWidget(project_path)
        controls_layout.addWidget(bar)

        tabs = dock.widget()
        if isinstance(tabs, QTabWidget) and tabs.count() > 0:
            gw = tabs.widget(0)
            gl = gw.layout() if gw is not None else None
            if gl is not None:
                gl.insertWidget(0, controls)
            else:
                dock.setWidget(controls)
        else:
            host = QWidget()
            host_lay = QVBoxLayout(host)
            host_lay.setContentsMargins(8, 6, 8, 6)
            host_lay.addWidget(controls)
            if self.win.tree is not None:
                host_lay.addWidget(self.win.tree, stretch=1)
            dock.setWidget(host)

        if self.win.tree is not None:
            self.win.tree.setRootIsDecorated(True)
            self.win.tree.setExpandsOnDoubleClick(False)
            self.win.tree.itemDoubleClicked.connect(self._open_scan_row)

        if self.win.groups_title is not None:
            self.win.groups_title.hide()
        if self.win.group_count_label is not None:
            self.win.group_count_label.hide()
        scroll = QScrollArea(dock)
        scroll.setWidget(dock.widget())
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        dock.setWidget(scroll)
        self.win.groups_panel.refresh_tree()

    def _open_scan_row(self, item: QTreeWidgetItem, _column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data or data[0] != "scan":
            return
        self.win.guard(lambda: self.win.scans_panel.open_scan(data[1]))
