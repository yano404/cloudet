"""Build the shared window frame and manage workspace layout transitions."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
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
        self._default_before_show = False
        self._active = None
        self._placement = 0

    def initialize(self, workspace, *, captured=None):
        """Load the first workspace's layout before the first show."""
        self.activate(workspace)
        self._default_before_show = not self.docks.restore(workspace, captured=captured)
        if self._default_before_show:
            self.arrange(workspace)
        self.docks.show_workspace(workspace)
        self.ready = True

    def activate(self, workspace):
        """Limit queued placement to the workspace currently shown."""
        if workspace != self._active:
            self._active = workspace
            self._placement += 1

    def restore(self, workspace):
        """Restore a saved layout and invalidate earlier placement requests."""
        self._placement += 1
        return self.docks.restore(workspace)

    def arrange(self, workspace):
        """Apply the default layout while preserving the outer window size."""
        self._placement += 1
        size = self.window.size()
        self.docks.arrange(self.default)
        self.docks.show_workspace(workspace)
        self.window.resize(size)

    def reset(self, workspace):
        """Forget a saved arrangement and put its docks back in place."""
        self.docks.forget(workspace)
        self.arrange(workspace)

    def shown(self, workspace):
        """Complete placement once the native window has its real bounds."""
        revision = self._placement
        use_default_sizes = self._default_before_show
        self._default_before_show = False

        def settle():
            if self._active != workspace or self._placement != revision or not self.window.isVisible():
                return
            self.docks.bring_back_lost(workspace)
            if use_default_sizes:
                self.docks.apply_sizes(self.default)

        # Qt assigns floating-window bounds and dock sizes after Show.
        QTimer.singleShot(0, self.window, settle)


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
