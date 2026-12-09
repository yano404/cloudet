"""Supply the window's layout store to both frame implementations."""

from cloudet.gui.common.docks import DockSet as WindowDocks
from cloudet.gui.common.docks import KEY, LAYOUT_VERSION, layout_settings

__all__ = ["DockSet", "KEY", "LAYOUT_VERSION", "layout_settings"]


class DockSet(WindowDocks):
    """Open the same layout settings used by the main window."""

    def __init__(self, window):
        super().__init__(window, settings=layout_settings)
