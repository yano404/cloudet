"""Open projects with dock arrangements saved by an earlier composition."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QMainWindow

from cloudet.gui.common import docks
from cloudet.gui.window import NewWindow
from test_newgui import _photo_project


def save_version_one_layout(qtbot, workspace, entries):
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
    for name, area, visible in entries:
        pane = QDockWidget(window)
        pane.setObjectName(name)
        window.addDockWidget(area, pane)
        pane.setVisible(visible)
    settings = docks.layout_settings()
    settings.setValue(f"layout/{workspace}", window.saveState(1))
    settings.sync()


def test_mark_restores_the_default_panes_from_a_version_one_layout(qtbot, tmp_path):
    save_version_one_layout(qtbot, "mark", (
        ("dockBrowser", Qt.LeftDockWidgetArea, True),
        ("dockFace", Qt.LeftDockWidgetArea, False),
        ("dockMarkers", Qt.RightDockWidgetArea, False),
        ("dockReview", Qt.RightDockWidgetArea, True),
    ))
    window = NewWindow(_photo_project(tmp_path))
    window.show()
    window.set_workspace("mark")

    host = window.mark_host
    assert host.open_scan == "scan_1"
    assert all(dock.isVisible() for dock in host.workspace_panel.docks)
    assert host.dockWidgetArea(host.uv_dock) == Qt.RightDockWidgetArea
    assert host.dockWidgetArea(host.markers_dock) == Qt.BottomDockWidgetArea


def test_register_restores_the_default_browser_from_a_version_one_layout(qtbot, tmp_path):
    save_version_one_layout(qtbot, "register", (("n2_dock_browser", Qt.RightDockWidgetArea, False),))
    window = NewWindow(_photo_project(tmp_path))
    window.show()

    browser = window.dockset.docks["browser"]
    assert browser.isVisible()
    assert window.dockWidgetArea(browser) == Qt.LeftDockWidgetArea


def test_the_mark_table_sits_between_the_two_full_height_side_panes(qtbot, tmp_path):
    window = NewWindow(_photo_project(tmp_path))
    window.show()
    window.set_workspace("mark")

    host = window.mark_host
    assert host.corner(Qt.BottomLeftCorner) == Qt.LeftDockWidgetArea
    assert host.corner(Qt.BottomRightCorner) == Qt.RightDockWidgetArea
    assert host.dockWidgetArea(host.markers_dock) == Qt.BottomDockWidgetArea
