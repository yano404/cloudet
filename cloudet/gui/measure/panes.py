"""Declare the panes that make up the Measure workspace."""

from PySide6.QtCore import Qt

from cloudet.gui.common.docks import Pane, PaneLayout
from cloudet.gui.common.workspace_layout import COMPACT_WINDOW_SIZE, REFERENCE_WINDOW_SIZE


_COMPACT_BROWSER_WIDTH = 330  # Keep the scene usable when the project window is small.
_REFERENCE_BROWSER_WIDTH = 480  # Give nested object names room beside the numeric columns.


def _default_browser_width(window_width):
    compact, reference = COMPACT_WINDOW_SIZE[0], REFERENCE_WINDOW_SIZE[0]
    share = min(1.0, max(0.0, (window_width - compact) / (reference - compact)))
    return round((1.0 - share) * _COMPACT_BROWSER_WIDTH + share * _REFERENCE_BROWSER_WIDTH)


MEASURE_LAYOUT = PaneLayout("measure", (
    Pane("measure_browser", "Browser", Qt.LeftDockWidgetArea, width=_default_browser_width),
    Pane("measure_construct", "Construct", Qt.RightDockWidgetArea, width=300, scroll=False),
    Pane("measure_residuals", "Residuals", Qt.BottomDockWidgetArea, height=230, scroll=False),
    Pane("measure_review", "Review", Qt.BottomDockWidgetArea, scroll=False),
    Pane("measure_timeline", "Timeline", Qt.BottomDockWidgetArea, height=210, scroll=False),
), version=7, split=("measure_residuals", "measure_review"), tabify=False,
    width_groups=({"measure_residuals": 300, "measure_review": 640},))


class InspectBrowserWidth:
    """Restore the width displaced by Timeline if the operator kept that layout."""

    plots = ("measure_residuals", "measure_review")
    panes = frozenset(("measure_browser", *plots))
    timeline = "measure_timeline"

    def __init__(self, dockset):
        self.window = dockset.window
        self.browser = dockset.docks["measure_browser"]
        self.bottom = tuple(dockset.docks[name] for name in (*self.plots, self.timeline))
        self.clear()
        for dock in (self.browser, *self.bottom):
            dock.topLevelChanged.connect(self.clear)
            dock.dockLocationChanged.connect(self.clear)

    def clear(self, *_):
        self._displaced_width = None

    def before_visibility(self, shown, names, *, inspecting):
        if not inspecting:
            self.clear()
            return None, None
        layout = ((self.browser, Qt.LeftDockWidgetArea),
                  *((dock, Qt.BottomDockWidgetArea) for dock in self.bottom))
        if any(dock.isFloating() or self.window.dockWidgetArea(dock) != area
               or self.window.tabifiedDockWidgets(dock) for dock, area in layout):
            self.clear()
            return None, None
        if self._displaced_width is not None:
            original, narrowed, window_width = self._displaced_width
            if (narrowed, window_width) != (self.browser.width(), self.window.width()):
                self.clear()
            elif self.timeline not in names:
                self.clear()
                return None, original
            else:
                # A historical preview temporarily hides the plots while Timeline remains open.
                return original, None
        # Publishing a saved Fit can reveal Timeline while the plots are still being reread.
        together = self.panes | {self.timeline}
        if together.issubset(names) and not together.issubset(shown):
            return self.browser.width(), None
        return None, None

    def after_visibility(self, previous, restore):
        if previous is not None:
            self.window.layout().activate()
        if previous is not None and (self._displaced_width is not None or self.browser.width() < previous):
            self._displaced_width = previous, self.browser.width(), self.window.width()
        if restore is not None:
            self.window.layout().activate()
            self.window.resizeDocks([self.browser], [restore], Qt.Horizontal)
