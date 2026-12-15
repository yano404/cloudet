"""Declare the panes that make up the Measure workspace."""

from PySide6.QtCore import Qt

from cloudet.gui.common.docks import Pane, PaneLayout


MEASURE_LAYOUT = PaneLayout("measure", (
    Pane("measure_browser", "Browser", Qt.LeftDockWidgetArea, width=330),
    Pane("measure_construct", "Construct", Qt.RightDockWidgetArea, width=300, scroll=False),
    Pane("measure_residuals", "Residuals", Qt.BottomDockWidgetArea, height=230, scroll=False),
    Pane("measure_review", "Review", Qt.BottomDockWidgetArea, scroll=False),
    Pane("measure_build", "Construction", Qt.BottomDockWidgetArea, height=190, scroll=False),
    Pane("measure_timeline", "Timeline", Qt.BottomDockWidgetArea, height=210, scroll=False),
), version=7, split=("measure_residuals", "measure_review"), tabify=False,
    width_groups=(
        {"measure_residuals": 300, "measure_review": 640},
        {"measure_build": 390, "measure_timeline": 270},
    ))
