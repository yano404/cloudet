"""Build the shared window frame and manage workspace layout transitions."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Callable

from PySide6.QtCore import QObject, Qt, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QToolBar, QWidget,
)

WORKSPACES = ("mark", "register", "measure")
PANE_TITLES = {
    "mark": {"mark_browser": "Browser", "mark_face": "Plane", "mark_markers": "Markers of this scan"},
    "register": {"browser": "Browser", "observations": "Observations", "review": "Review",
                 "precheck": "Pre-check", "compare": "Compare", "registration": "Registration"},
    "measure": {"measure_browser": "Browser", "measure_residuals": "Residuals",
                "measure_review": "Review", "measure_build": "Built"},
}

CARD_STYLE = (
    "QLabel#card, QFrame#card { background: #fafafa; border: 1px solid #ddd; border-radius: 4px; }"
    "QLabel#card { padding: 6px; }"
    "QPushButton#measureStage:checked { background: palette(highlight); color: palette(highlighted-text); }"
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


class _PaneActionTitle(QObject):
    """Keep the native dock action's label in sync over the action's lifetime."""

    def __init__(self, action, title):
        super().__init__(action)
        self._title = title
        action.toggled.connect(self.update_title)
        self.update_title(action.isChecked())

    @Slot(bool)
    def update_title(self, visible):
        verb = "Hide" if visible else "Show"
        self.parent().setText(f"{verb} {self._title} Pane")


class ViewMenu:
    """Offer dock visibility and a reset for the workspace on display."""

    def __init__(self, window, docks, reset_layout):
        self.menu = window.menuBar().addMenu("View")
        self.menu.setToolTipsVisible(True)
        self.docks = docks
        self.actions = {}
        for workspace, panes in PANE_TITLES.items():
            self.menu.addSection(workspace.title())
            for name, title in panes.items():
                action = self.menu.addAction(f"Show {title} Pane")
                action.setEnabled(False)
                action.setToolTip(f"Available in the {workspace.title()} workspace.")
                self.actions[name] = action
        self.separator = self.menu.addSeparator()
        self.reset_action = self.menu.addAction("Reset Workspace Layout")
        self.reset_action.setToolTip("Restore the panes to the default layout (this workspace's layout forgotten)")
        self.reset_action.triggered.connect(reset_layout)
        for name in self.docks.docks:
            self.add_dock(name)

    def add_dock(self, name):
        """Connect a pane's native visibility action when its workspace is built."""
        workspace = self.docks.workspace_of[name]
        title = PANE_TITLES[workspace][name]
        old_action = self.actions[name]
        dock = self.docks.docks[name]
        action = dock.toggleViewAction()
        _PaneActionTitle(action, title)
        self.menu.insertAction(old_action, action)
        self.menu.removeAction(old_action)
        old_action.deleteLater()
        self.actions[name] = action

    def select(self, workspace, *, available=None):
        """Enable the panes available in the current workspace and stage."""
        for name, action in self.actions.items():
            owner = next(owner for owner, panes in PANE_TITLES.items() if name in panes)
            active = owner == workspace and name in self.docks.docks and (available is None or name in available)
            action.setEnabled(active)
            action.setToolTip("" if active else f"Available in the {owner.title()} workspace.")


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


@dataclass
class WorkspaceEntry:
    """Build the workspace once and enter it around the dock layout restore."""

    widget: QWidget
    create: Callable[[], None]
    shown: Callable[[bool], None]
    refresh: Callable[[], None] | None = None
    leaving: Callable[[], bool] | None = None
    command_scope: Callable = nullcontext
    _built: bool = False

    def build(self) -> bool:
        """Create this page's panes and return whether they were new."""
        if self._built:
            return False
        self.create()
        self._built = True
        return True

    def prepare(self) -> Callable[[], None]:
        """Refresh the inputs and prepare the action to run after restoring docks."""
        if self.refresh is not None:
            self.refresh()
        first = self.build()
        return partial(self.shown, first)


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
