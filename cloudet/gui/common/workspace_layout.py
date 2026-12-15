"""Keep the dock arrangements and column widths of the workspace."""

from PySide6.QtCore import QByteArray, QObject, Qt
from PySide6.QtWidgets import QHeaderView


REFERENCE_WINDOW_SIZE = (1512, 945)  # The desktop workspace with the menu bar excluded.
COMPACT_WINDOW_SIZE = (1240, 700)  # The smaller workspace used to check reachability.


class WorkspaceLayout:
    """Restore one workspace's docks and save only the composed arrangement."""

    def __init__(self, window, docks, *, initial, captured=None):
        self.window = window
        self.docks = docks
        self.workspace = initial
        self._arranged = False
        self.saved = {} if captured is None else dict((captured,))
        self._size_after_show = None

    def select(self, workspace):
        """Hide the outgoing panes before arranging the prepared workspace."""
        self.workspace = workspace
        self._arranged = False
        self.docks.hide_other_workspaces(workspace)

    def restore(self, *, available=None):
        """Put the active workspace in its saved arrangement or its default arrangement."""
        if not self.docks.names_of(self.workspace):
            return
        saved = self.saved.get(self.workspace)
        if saved is None:
            saved = self.docks.settings().value(self._key)
        self._default(available)
        self._restore_saved(saved, available)
        self._arranged = True
        self._finish_arrangement()

    def _restore_saved(self, saved, available):
        if not isinstance(saved, dict):
            return
        names, state = saved.get("panes"), saved.get("state")
        if not isinstance(names, list) or not isinstance(state, QByteArray):
            return
        if not any(name in names for name in self._pane_names()):
            return
        if self.window.restoreState(state, self._version) and all(
                self._is_placed(self.docks.docks[name]) for name in self._pane_names()):
            self._size_after_show = None
            self.docks.keep_restored_sizes()
        else:
            self._default(available)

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
        return self.docks.layouts[self.workspace].version

    def _default(self, available):
        size = self.window.size()
        layout = self.docks.layouts[self.workspace]
        self.docks.arrange(layout, available=available)
        self.window.resize(size)
        self._size_after_show = None if self.window.isVisible() else layout

    def _finish_arrangement(self):
        self.docks.hide_other_workspaces(self.workspace)
        self.docks.bring_back_lost(self.workspace)
        self.docks.size_visible_default_splits()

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

    def reset(self, *, available=None):
        """Forget the active workspace's saved arrangement."""
        if not self.docks.names_of(self.workspace):
            return
        preferences = self.docks.settings()
        self.saved.pop(self.workspace, None)
        preferences.remove(self._key)
        preferences.sync()
        self._default(available)
        self._finish_arrangement()

    def shown(self):
        """Size default panes on show and check floating bounds after native placement."""
        layout = self._size_after_show
        self._size_after_show = None
        if layout is not None:
            self.window.layout().activate()
            self.docks.apply_sizes(layout)
            self.docks.size_visible_default_splits()
        # The native window system can move a floating dock after Show.
        self.window.lifetime.defer(self._check_floating_bounds)

    def _check_floating_bounds(self):
        if self.window.isVisible():
            self.docks.bring_back_lost(self.workspace)


class TreeColumnWidths(QObject):
    """Fit a tree by default and remember the widths the user chooses."""

    def __init__(self, tree, preferences, view):
        super().__init__(tree)
        self._header = tree.header()
        self._preferences = preferences
        self._view = view
        self._defaults = None
        self._manual = ()
        self._applying_widths = False
        self._header.sectionResized.connect(self._remember_widths)
        self._header.geometriesChanged.connect(self.fit_default_widths)
        tree.expanded.connect(self.fit_default_widths)

    def use_interactive_columns(self, defaults):
        """Enable interactive sizing using a function of the available width."""
        self._manual = self._preferences.column_widths(self._view)
        self._header.setSectionResizeMode(QHeaderView.Interactive)
        self._defaults = defaults
        if len(self._manual) == self._header.count():
            self._apply_column_widths(self._manual)
        else:
            self._manual = ()
            self.fit_default_widths()

    def pause_width_recording(self):
        """Leave another set of columns free to use its own sizing."""
        self._defaults = None

    def fit_default_widths(self):
        """Recompute default widths while the user has no saved widths."""
        if self._defaults is not None and not self._manual and not self._applying_widths:
            self._apply_column_widths(self._defaults(self._header.viewport().width()))

    def reset_column_widths(self):
        """Return to the live default sizing."""
        self._preferences.clear_column_widths(self._view)
        self._manual = ()
        self.fit_default_widths()

    def _apply_column_widths(self, widths):
        self._applying_widths = True
        try:
            for column, width in enumerate(widths):
                self._header.resizeSection(column, max(self._header.minimumSectionSize(), width))
        finally:
            self._applying_widths = False

    def _remember_widths(self, *_change):
        if self._defaults is not None and not self._applying_widths:
            self._manual = tuple(self._header.sectionSize(column) for column in range(self._header.count()))
            self._preferences.save_column_widths(self._view, self._manual)
