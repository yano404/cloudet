"""Open projects with dock arrangements saved by an earlier composition."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QMainWindow

from cloudet.gui.common import docks
from photo_testbed import make_photo_window  # noqa: F401 - fixture


pytestmark = pytest.mark.rendering


def save_layout(qtbot, workspace, version, entries):
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
    for name, area, visible in entries:
        pane = QDockWidget(window)
        pane.setObjectName(name)
        window.addDockWidget(area, pane)
        pane.setVisible(visible)
    settings = docks.layout_settings()
    settings.setValue(f"layout/{workspace}", window.saveState(version))
    settings.sync()


@pytest.mark.parametrize("version", [1, 2])
def test_mark_restores_the_default_panes_from_a_previous_layout(qtbot, make_photo_window, version):
    save_layout(qtbot, "mark", version, (
        ("dockBrowser", Qt.LeftDockWidgetArea, True),
        ("dockFace", Qt.LeftDockWidgetArea, False),
        ("dockMarkers", Qt.RightDockWidgetArea, False),
        ("dockReview", Qt.RightDockWidgetArea, True),
    ))
    window = make_photo_window()
    window.show()
    window.set_workspace("mark")

    host = window.mark_page
    assert host.state.open_scan == "scan_1"
    assert all(pane.isVisible() for pane in (host.groups_panel.dock, host.uv_panel.dock, host.stickers.dock))
    assert window.dockWidgetArea(host.uv_panel.dock) == Qt.RightDockWidgetArea
    assert window.dockWidgetArea(host.stickers.dock) == Qt.BottomDockWidgetArea


@pytest.mark.parametrize("version", [1, 2])
def test_register_restores_the_default_browser_from_a_previous_layout(qtbot, make_photo_window, version):
    save_layout(qtbot, "register", version, (("n2_dock_browser", Qt.RightDockWidgetArea, False),))
    window = make_photo_window()
    window.show()

    browser = window.dockset.docks["browser"]
    assert browser.isVisible()
    assert window.dockWidgetArea(browser) == Qt.LeftDockWidgetArea


def test_the_mark_table_sits_between_the_two_full_height_side_panes(qtbot, make_photo_window):
    window = make_photo_window()
    window.show()
    window.set_workspace("mark")

    assert window.corner(Qt.BottomLeftCorner) == Qt.LeftDockWidgetArea
    assert window.corner(Qt.BottomRightCorner) == Qt.RightDockWidgetArea
    assert window.dockWidgetArea(window.mark_page.stickers.dock) == Qt.BottomDockWidgetArea


def test_workspaces_only_show_their_own_project_docks(qtbot, make_photo_window):
    window = make_photo_window()
    window.show()

    for workspace, inactive in (("mark", "register"), ("register", "mark"), ("mark", "register")):
        window.set_workspace(workspace)
        for name in window.dockset.names_of(workspace):
            assert window.dockset.docks[name].parentWidget() is window
        assert all(window.dockset.docks[name].isHidden() for name in window.dockset.names_of(inactive))


def test_a_floating_compare_pane_does_not_follow_measure(make_photo_window):
    window = make_photo_window()
    window.show()
    compare = window.dockset.docks["compare"]
    compare.setFloating(True)
    compare.move(100, 100)

    window.set_workspace("measure")

    assert compare.isHidden()
