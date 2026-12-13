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
def test_mark_old_layout_restores_defaults(qtbot, make_photo_window, version):
    """Mark restores the default panes from a previous layout."""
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
    assert all(pane.isVisible() for pane in (host.browser.dock, host.face.dock, host.stickers.dock))
    assert window.dockWidgetArea(host.face.dock) == Qt.RightDockWidgetArea
    assert window.dockWidgetArea(host.stickers.dock) == Qt.BottomDockWidgetArea


@pytest.mark.parametrize("version", [1, 2])
def test_old_register_layout_restores_tree(qtbot, make_photo_window, version):
    """Register restores the default browser from a previous layout."""
    save_layout(qtbot, "register", version, (("n2_dock_browser", Qt.RightDockWidgetArea, False),))
    window = make_photo_window()
    window.show()

    browser = window.dockset.docks["browser"]
    assert browser.isVisible()
    assert window.dockWidgetArea(browser) == Qt.LeftDockWidgetArea


def test_mark_table_stays_between_side_panes(qtbot, make_photo_window):
    """The mark table sits between the two full height side panes."""
    window = make_photo_window()
    window.show()
    window.set_workspace("mark")

    assert window.corner(Qt.BottomLeftCorner) == Qt.LeftDockWidgetArea
    assert window.corner(Qt.BottomRightCorner) == Qt.RightDockWidgetArea
    assert window.dockWidgetArea(window.mark_page.stickers.dock) == Qt.BottomDockWidgetArea


def test_workspaces_show_only_own_docks(qtbot, make_photo_window):
    """Workspaces only show their own project docks."""
    window = make_photo_window()
    window.show()

    for workspace, inactive in (("mark", "register"), ("register", "mark"), ("mark", "register")):
        window.set_workspace(workspace)
        for name in window.dockset.names_of(workspace):
            assert window.dockset.docks[name].parentWidget() is window
        assert all(window.dockset.docks[name].isHidden() for name in window.dockset.names_of(inactive))


def test_floating_compare_stays_in_register(make_photo_window):
    """A floating compare pane does not follow measure."""
    window = make_photo_window()
    window.show()
    compare = window.dockset.docks["compare"]
    compare.setFloating(True)
    compare.move(100, 100)

    window.set_workspace("measure")

    assert compare.isHidden()
