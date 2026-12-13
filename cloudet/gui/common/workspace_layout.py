"""Own dock arrangements as the project window changes workspace."""

from PySide6.QtCore import QByteArray, Qt

from cloudet.gui.common.docks import LAYOUT_VERSION


class WorkspaceLayout:
    """Restore one workspace's docks and save only the composed arrangement."""

    def __init__(self, window, docks, defaults, *, initial, captured=None):
        self.window = window
        self.docks = docks
        self.defaults = defaults
        self.workspace = initial
        self._arranged = False
        self.saved = {} if captured is None else dict((captured,))
        self._size_after_show = None

    def select(self, workspace):
        """Make the outgoing panes invisible before preparing the incoming widgets."""
        self.workspace = workspace
        self._arranged = False
        self.docks.hide_other_workspaces(workspace)

    def restore(self):
        """Put the active workspace in its saved arrangement or its default arrangement."""
        if not self.docks.names_of(self.workspace):
            return
        saved = self.saved.get(self.workspace)
        if saved is None:
            saved = self.docks.settings().value(self._key)
        if not self._restore_saved(saved):
            self._default()
        else:
            self._size_after_show = None
        self._arranged = True
        self._finish_arrangement()

    def _restore_saved(self, saved):
        if not isinstance(saved, dict) or saved.get("panes") != self._pane_names():
            return False
        state = saved.get("state")
        if not isinstance(state, QByteArray) or not self.window.restoreState(state, self._version):
            return False
        return all(self._is_placed(self.docks.docks[name]) for name in self._pane_names())

    def _is_placed(self, dock):
        return dock.isFloating() or self.window.dockWidgetArea(dock) != Qt.NoDockWidgetArea

    def _pane_names(self):
        return sorted(self.docks.names_of(self.workspace))

    def _capture_state(self):
        return {"panes": self._pane_names(), "state": self.window.saveState(self._version)}

    @property
    def _key(self):
        return f"layout/{self.workspace}"

    @property
    def _version(self):
        return self.defaults[self.workspace].get("version", LAYOUT_VERSION)

    def _default(self):
        size = self.window.size()
        layout = self.defaults[self.workspace]
        self.docks.arrange(layout)
        self.window.resize(size)
        self._size_after_show = None if self.window.isVisible() else layout

    def expand_visible_splits(self):
        """Size split panes only after the active stage reveals them."""
        groups = self.defaults[self.workspace].get("width_groups")
        if groups:
            self.docks.expand_visible_splits(groups)

    def _finish_arrangement(self):
        self.docks.hide_other_workspaces(self.workspace)
        self.docks.show_required(self.workspace)
        self.docks.bring_back_lost(self.workspace)

    def save(self):
        """Store the panes currently displayed, once they have been arranged."""
        if self._arranged:
            preferences = self.docks.settings()
            state = self._capture_state()
            self.saved[self.workspace] = state
            preferences.setValue(self._key, state)
            preferences.sync()

    def capture(self):
        """Capture the active workspace and its layout for the replacement window."""
        if self._arranged:
            return self.workspace, self._capture_state()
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
        self.window.lifetime.defer(self._check_floating_bounds)

    def _check_floating_bounds(self):
        if self.window.isVisible():
            self.docks.bring_back_lost(self.workspace)
