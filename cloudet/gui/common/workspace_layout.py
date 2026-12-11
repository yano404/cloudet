"""Own dock arrangements as the project window changes workspace."""

from PySide6.QtCore import QTimer

from cloudet.gui.common.docks import LAYOUT_VERSION


class WorkspaceLayout:
    """Restore one workspace's docks and save only the composed arrangement."""

    def __init__(self, window, docks, defaults, *, initial):
        self.window = window
        self.docks = docks
        self.defaults = defaults
        self.workspace = initial
        self._arranged = False
        self.saved = {}
        self._size_after_show = None

    def select(self, workspace):
        """Make the outgoing panes invisible before preparing the incoming widgets."""
        self.workspace = workspace
        self._arranged = False
        self.docks.hide_other_workspaces(workspace)

    def restore(self, *, captured=None):
        """Put the active workspace in its saved arrangement or its default arrangement."""
        if not self.docks.names_of(self.workspace):
            return
        saved = captured if captured is not None else self.saved.get(self.workspace)
        if saved is None:
            saved = self.docks.settings().value(self._key)
        if saved is None or not self.window.restoreState(saved, LAYOUT_VERSION):
            self._default()
        else:
            self._size_after_show = None
        self._arranged = True
        self._finish_arrangement()

    @property
    def _key(self):
        return f"layout/{self.workspace}"

    def _default(self):
        size = self.window.size()
        layout = self.defaults[self.workspace]
        self.docks.arrange(layout)
        self.window.resize(size)
        self._size_after_show = None if self.window.isVisible() else layout

    def _finish_arrangement(self):
        self.docks.hide_other_workspaces(self.workspace)
        self.docks.show_required(self.workspace)
        self.docks.bring_back_lost(self.workspace)

    def save(self):
        """Store the panes currently displayed, once they have been arranged."""
        if self._arranged:
            preferences = self.docks.settings()
            state = self.window.saveState(LAYOUT_VERSION)
            self.saved[self.workspace] = state
            preferences.setValue(self._key, state)
            preferences.sync()

    def capture(self, workspace):
        """Capture the requested arrangement only if it is on display."""
        if self._arranged and self.workspace == workspace:
            return self.window.saveState(LAYOUT_VERSION)
        return None

    def reset(self):
        """Forget the active workspace's saved arrangement."""
        if not self.docks.names_of(self.workspace):
            return
        preferences = self.docks.settings()
        self.saved.pop(self.workspace, None)
        preferences.remove(self._key)
        preferences.sync()
        self._default()
        self._finish_arrangement()

    def shown(self):
        """Size default panes on show and check floating bounds after native placement."""
        layout = self._size_after_show
        self._size_after_show = None
        if layout is not None:
            self.window.layout().activate()
            self.docks.apply_sizes(layout)
        # The native window system can move a floating dock after Show.
        QTimer.singleShot(0, self.window, self._check_floating_bounds)

    def _check_floating_bounds(self):
        if self.window.isVisible():
            self.docks.bring_back_lost(self.workspace)
