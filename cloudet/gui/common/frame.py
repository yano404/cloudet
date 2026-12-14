"""Build the shared window frame and manage workspace layout transitions."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Callable

from PySide6.QtCore import QObject, Qt, Slot
from PySide6.QtGui import QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QStackedWidget, QToolBar, QWidget,
)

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

    def __init__(self, window, workspaces, select_workspace):
        self.commands = {}
        self._stage_widgets = ()
        toolbar = QToolBar("Workspace")
        toolbar.setObjectName("n2_top")  # Retain keys in existing saved layouts.
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.toggleViewAction().setVisible(False)
        contents = QWidget()
        self.row = QHBoxLayout(contents)
        self.workspace_button = QPushButton(accessibleName="Workspace", autoDefault=False)
        menu = QMenu(self.workspace_button)
        group = QActionGroup(menu)
        for number, workspace in enumerate(workspaces, 1):
            action = menu.addAction(workspace.capitalize())
            action.setCheckable(True)
            action.setShortcut(QKeySequence(f"Ctrl+{number}"))
            action.triggered.connect(lambda _checked=False, workspace=workspace: select_workspace(workspace))
            group.addAction(action)
            window.addAction(action)
            self.commands[workspace] = action
        self.workspace_button.setMenu(menu)
        self.row.addWidget(self.workspace_button)
        self.row.addStretch()
        self.context = QLabel("")
        self.context.setObjectName("muted")
        self.context.hide()
        self.row.addWidget(self.context)
        self.solution = QLabel("")
        self.row.addWidget(self.solution)
        self.frame = QLabel("")
        self.frame.setObjectName("muted")
        self.frame.hide()
        self.row.addWidget(self.frame)
        toolbar.addWidget(contents)
        window.addToolBar(Qt.TopToolBarArea, toolbar)

    def show_workspace(self, workspace):
        """Reflect the accepted workspace in the menu and its button."""
        current = self.commands[workspace]
        current.setChecked(True)
        self.workspace_button.setText(current.text())

    def mount_stage_selector(self, selector):
        """Place the active workspace's stages on the same toolbar row."""
        separator = QFrame(frameShape=QFrame.VLine)
        self._stage_widgets = (separator, selector)
        for column, widget in enumerate(self._stage_widgets, 1):
            self.row.insertWidget(column, widget)

    def show_stage_selector(self, visible):
        """Fold away the separator and stage selector together."""
        for widget in self._stage_widgets:
            widget.setVisible(visible)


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
        for layout in docks.layouts.values():
            for pane in layout.panes:
                action = self.menu.addAction(f"Show {pane.title} Pane")
                action.setEnabled(False)
                action.setToolTip(f"Available in the {layout.workspace.title()} workspace.")
                self.actions[pane.name] = action
        self.separator = self.menu.addSeparator()
        self.reset_action = self.menu.addAction("Reset Workspace Layout")
        self.reset_action.setToolTip("Restore the panes to the default layout (this workspace's layout forgotten)")
        self.reset_action.triggered.connect(reset_layout)
        for name in self.docks.docks:
            self.add_dock(name)

    def add_dock(self, name):
        """Connect a pane's native visibility action when its workspace is built."""
        title = self.docks.panes[name].title
        old_action = self.actions[name]
        dock = self.docks.docks[name]
        action = dock.toggleViewAction()
        _PaneActionTitle(action, title)
        action.setVisible(old_action.isVisible())
        self.menu.insertAction(old_action, action)
        self.menu.removeAction(old_action)
        old_action.deleteLater()
        self.actions[name] = action

    def select(self, workspace, *, available=None):
        """Enable the panes available in the current workspace and stage."""
        for name, action in self.actions.items():
            owner = self.docks.workspace_of[name]
            active_workspace = owner == workspace
            action.setVisible(active_workspace)
            active = active_workspace and name in self.docks.docks and (available is None or name in available)
            action.setEnabled(active)
            action.setToolTip("" if active else f"Available in the {owner.title()} workspace.")


class WorkspaceKeys:
    """Keep project shortcuts active only in the workspace that owns them."""

    def __init__(self, window):
        self.window = window
        self.commands = {}
        self.active = None

    def add(self, workspace, actions):
        """Register native actions whose shortcuts belong to one workspace."""
        self.commands[workspace] = tuple(actions)
        if self.active == workspace:
            self.window.addActions(self.commands[workspace])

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
        """Associate only the active workspace's actions with the window."""
        if self.active == workspace:
            return
        for action in self.commands.get(self.active, ()):
            self.window.removeAction(action)
        self.active = workspace
        self.window.addActions(self.commands.get(workspace, ()))


@dataclass
class WorkspaceEntry:
    """Build the workspace once and enter it around the dock layout restore."""

    widget: QWidget
    create: Callable[[], None]
    shown: Callable[[bool], None]
    file_actions: tuple = ()
    leaving: Callable[[Callable[[], None]], None] | None = None
    command_scope: Callable = nullcontext
    reveal: Callable | None = None
    _built: bool = False

    def build(self) -> bool:
        """Create this page's panes and return whether they were new."""
        if self._built:
            return False
        self.create()
        self._built = True
        return True

    def prepare(self) -> Callable[[], None]:
        """Prepare the action to run after restoring the workspace's docks."""
        first = self.build()
        return partial(self.shown, first)


class WorkspaceNavigation:
    """Apply a workspace transition after the outgoing page accepts it."""

    def __init__(self, selected, activate, may_enter, leave):
        self.selected = selected
        self.activate = activate
        self.may_enter = may_enter
        self.leave = leave

    def select(self, current, requested, entered):
        """Switch once, leaving the outgoing page active if the user cancels."""
        self.selected(current)
        if not self.may_enter(requested):
            return
        changed = current != requested

        def activate():
            self.activate(requested, changed=changed)
            entered()

        if changed:
            self.leave(current, activate)
        else:
            activate()
