"""Build the shared window frame and manage workspace layout transitions."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QToolBar, QWidget,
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
        action = self.docks.docks[name].toggleViewAction()
        action.setText(title)
        self.menu.insertAction(self.separator, action)
        self.actions[name] = action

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


@dataclass(frozen=True)
class WorkspaceEntry:
    """Mount the central widget, prepare docks, then start work in their final layout."""

    widget: QWidget
    shown: Callable | None = None
    prepare: Callable[[], Callable[[], None] | None] | None = None
    leaving: Callable[[], bool] | None = None
    command_scope: Callable = nullcontext


class WorkspaceNavigation:
    """Apply a workspace transition after the outgoing page accepts it."""

    def __init__(self, selected, activate, may_enter, leave):
        self.selected = selected
        self.activate = activate
        self.may_enter = may_enter
        self.leave = leave

    def select(self, current, requested):
        """Switch once, leaving the outgoing page active if the user cancels."""
        self.selected(current)
        if not self.may_enter(requested):
            return
        if current == requested:
            self.activate(requested, changed=False)
            return
        if self.leave(current):
            self.activate(requested, changed=True)
