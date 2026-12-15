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
