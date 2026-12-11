"""Build the shared window frame and manage workspace layout transitions."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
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
        self.docks = docks
        self.actions = {}
        self.separator = self.menu.addSeparator()
        self.reset_action = self.menu.addAction("Reset layout")
        self.reset_action.setToolTip("Restore the panes to the default layout (this workspace's layout forgotten)")
        self.reset_action.triggered.connect(reset_layout)
        for name, title in titles.items():
            self.add_dock(name, title)

    def add_dock(self, name, title):
        """Expose a newly added pane through the sole View menu."""
        dock = self.docks.docks[name]
        if dock.features() & QDockWidget.DockWidgetClosable:
            action = dock.toggleViewAction()
            action.setText(title)
        else:
            action = self._raise_action(name, title, dock)
        self.menu.insertAction(self.separator, action)
        self.actions[name] = action

    def _raise_action(self, name, title, dock):
        action = QAction(title, self.menu)
        action.setCheckable(True)

        def follow_visibility(*_):
            action.setChecked(not dock.isHidden())

        def bring_forward():
            self.docks.raise_(name)
            follow_visibility()

        dock.visibilityChanged.connect(follow_visibility)
        action.triggered.connect(bring_forward)
        follow_visibility()
        return action

    def select(self, workspace):
        """Offer only panes that belong to the active workspace."""
        for name, action in self.actions.items():
            active = self.docks.workspace_of[name] == workspace
            action.setVisible(active)
            action.setEnabled(active)
        self.menu.setEnabled(bool(self.docks.names_of(workspace)))


class WorkspaceKeys:
    """Keep project shortcuts active only in the workspace that owns them."""

    def __init__(self, window):
        self.window = window
        self.shortcuts = {}
        self.active = None

    def add(self, workspace, bindings):
        """Bind Qt keys to the active project window."""
        self.shortcuts[workspace] = [QShortcut(QKeySequence(key), self.window, action)
                                     for key, action in bindings.items()]
        self.select(self.active)

    def add_view_keys(self, workspace, view, bindings):
        """Bind keys handled by the focused 3D view."""
        if view is None:
            return
        for key, action in bindings.items():
            view.add_key_event(key, lambda action=action: self.invoke(workspace, action))

    def invoke(self, workspace, action):
        """Ignore events whose workspace has been left."""
        if self.active == workspace:
            action()

    def select(self, workspace):
        """Enable only the shortcuts for the visible workspace."""
        self.active = workspace
        for owner, shortcuts in self.shortcuts.items():
            for shortcut in shortcuts:
                shortcut.setEnabled(owner == workspace)


class WorkspaceLayout:
    """Restore saved docks or settle the defaults after Qt lays out the window."""

    def __init__(self, window, docks, default_layouts):
        self.window = window
        self.docks = docks
        self.defaults = default_layouts
        self.ready = False
        self._default_before_show = False
        self._active = None
        self._placement = 0

    def initialize(self, workspace, *, captured=None):
        """Load the first workspace's layout before the first show."""
        self.activate(workspace)
        self._default_before_show = self.enter(workspace, captured=captured)
        self.ready = True

    def enter(self, workspace, *, captured=None):
        """Restore a workspace or arrange its default panes before its first draw."""
        self._placement += 1
        self.docks.show_workspace(workspace)
        use_default = not self.docks.restore(workspace, captured=captured)
        if use_default:
            self.arrange(workspace)
        self.docks.show_workspace(workspace)
        self.docks.show_required(workspace)
        if not self.window.isVisible():
            self._default_before_show = use_default
        return use_default

    def activate(self, workspace):
        """Limit queued placement to the workspace currently shown."""
        if workspace != self._active:
            self._active = workspace
            self._placement += 1

    def arrange(self, workspace):
        """Apply the default layout while preserving the outer window size."""
        self._placement += 1
        size = self.window.size()
        self.docks.arrange(self.defaults[workspace])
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
                self.docks.apply_sizes(self.defaults[workspace])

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
