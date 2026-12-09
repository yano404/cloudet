"""Build the shared window frame and manage workspace layout transitions."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QDockWidget, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QToolBar, QWidget,
)

WORKSPACES = ("mark", "register", "measure")

CARD_STYLE = (
    "QLabel#card, QFrame#card { background: #fafafa; border: 1px solid #ddd; border-radius: 4px; }"
    "QLabel#card { padding: 6px; }"
)
# Make dock handles visible and easy to grab without compressing the panes.
DOCK_SEPARATOR_STYLE = ("QMainWindow::separator { width: 7px; height: 7px; background: #eceff3; } "
                        "QMainWindow::separator:hover { background: #93c5fd; }")


class WorkspacePages(QStackedWidget):
    """Size the window against the current page's minimum, not hidden pages."""

    def __init__(self):
        super().__init__()
        self.currentChanged.connect(self.updateGeometry)

    def minimumSizeHint(self):  # noqa: N802 (Qt)
        page = self.currentWidget()
        return super().minimumSizeHint() if page is None else page.minimumSizeHint().expandedTo(page.minimumSize())


class WindowToolbar:
    """Show the workspace controls and the frame of the data on display."""

    def __init__(self, window, select_workspace):
        self.buttons = {}
        self.group = QButtonGroup(window)
        toolbar = QToolBar("Workspace")
        toolbar.setObjectName("n2_top")  # Retain keys in existing saved layouts.
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.toggleViewAction().setVisible(False)
        contents = QWidget()
        row = QHBoxLayout(contents)
        row.addWidget(QLabel("<b>Workspace</b>"))
        for number, workspace in enumerate(WORKSPACES, 1):
            button = QPushButton(workspace.capitalize())
            button.setCheckable(True)
            button.setFlat(True)
            button.clicked.connect(lambda _checked=False, workspace=workspace: select_workspace(workspace))
            QShortcut(QKeySequence(f"Ctrl+{number}"), window,
                      lambda workspace=workspace: select_workspace(workspace))
            self.group.addButton(button)
            self.buttons[workspace] = button
            row.addWidget(button)
        self.buttons["register"].setChecked(True)
        row.addStretch()
        self.mark_path = QLabel("")
        self.mark_path.setObjectName("muted")
        self.mark_path.hide()
        row.addWidget(self.mark_path)
        self.solution = QLabel("")
        row.addWidget(self.solution)
        self.frame = QLabel("")
        self.frame.setObjectName("muted")
        self.frame.hide()
        row.addWidget(self.frame)
        toolbar.addWidget(contents)
        window.addToolBar(Qt.TopToolBarArea, toolbar)


class ViewMenu:
    """Offer dock visibility and a reset for the workspace on display."""

    def __init__(self, window, docks, titles, reset_layout):
        self.menu = window.menuBar().addMenu("View")
        self.actions = {}
        for name, title in titles.items():
            dock = docks.docks[name]
            if dock.features() & QDockWidget.DockWidgetClosable:
                action = dock.toggleViewAction()
                action.setText(title)
                self.menu.addAction(action)
            else:
                action = self.menu.addAction(title)
                action.triggered.connect(lambda _checked=False, name=name: docks.raise_(name))
            self.actions[name] = action
        self.separator = self.menu.addSeparator()
        self.reset_action = self.menu.addAction("Reset layout")
        self.reset_action.setToolTip("Restore the panes to the default layout (this workspace's layout forgotten)")
        self.reset_action.triggered.connect(reset_layout)


class WorkspaceLayout:
    """Restore saved docks or settle the defaults after Qt lays out the window."""

    def __init__(self, window, docks, default_layout):
        self.window = window
        self.docks = docks
        self.default = default_layout
        self.ready = False
        self._size_after_show = False

    def initialize(self, workspace):
        """Load the first workspace's layout before the first show."""
        self._size_after_show = not self.docks.restore(workspace)
        if self._size_after_show:
            self.reset(workspace)
        self.docks.show_workspace(workspace)
        self.ready = True

    def arrange(self, workspace):
        """Apply the default layout while preserving the outer window size."""
        size = self.window.size()
        self.docks.arrange(self.default)
        self.docks.show_workspace(workspace)
        self.window.resize(size)

    def reset(self, workspace):
        """Forget a saved arrangement and put its docks back in place."""
        self.docks.forget(workspace)
        self.arrange(workspace)

    def shown(self):
        """Complete placement once the native window has its real bounds."""
        from PySide6.QtCore import QTimer

        # Qt allocates final dock sizes and floating window bounds after Show.
        QTimer.singleShot(0, self.window, self.docks.bring_back_lost)
        if self._size_after_show:
            self._size_after_show = False
            QTimer.singleShot(0, self.window, lambda: self.docks.apply_sizes(self.default))


class WorkspaceNavigation:
    """Apply a workspace transition after the outgoing page accepts it."""

    def __init__(self, selected, activate, may_enter, leave, pages):
        self.selected = selected
        self.activate = activate
        self.may_enter = may_enter
        self.leave = leave
        self.pages = pages

    def select(self, current, requested):
        """Switch once, leaving the outgoing page active if the user cancels."""
        self.selected(current)
        if not self.may_enter(requested):
            return
        if current == requested:
            self.activate(requested, changed=False)
            self.pages[requested](changed=False)
            return
        if self.leave(current):
            self.activate(requested, changed=True)
            self.pages[requested](changed=True)
