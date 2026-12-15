"""Open projects with dock arrangements saved by an earlier composition."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QMainWindow

from cloudet.gui.common import docks
from cloudet.gui.measure.panes import MEASURE_LAYOUT
from cloudet.gui.measure.stages import MeasureStage
from tests.support.photo_testbed import make_photo_window  # noqa: F401 - fixture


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


def test_added_pane_keeps_saved_arrangement(qtbot, make_photo_window):
    """Build preserves pane locations while using the Browser for results."""
    names = {pane.name for pane in MEASURE_LAYOUT.panes}
    missing = "measure_build"
    old = QMainWindow()
    qtbot.addWidget(old)
    for name in names - {missing}:
        pane = QDockWidget(old)
        pane.setObjectName(f"n2_dock_{name}")
        old.addDockWidget(Qt.TopDockWidgetArea, pane)
    saved = {"panes": sorted(names - {missing}), "state": old.saveState(MEASURE_LAYOUT.version)}
    docks.layout_settings().setValue("layout/measure", saved)

    window = make_photo_window()
    window.show()
    window.set_workspace("measure")
    window.measure_page.choose_stage(MeasureStage.BUILD)

    for name in names - {missing}:
        assert window.dockWidgetArea(window.dockset.docks[name]) == Qt.TopDockWidgetArea
    browser = window.dockset.docks["measure_browser"]
    built = window.dockset.docks[missing]
    assert window.dockWidgetArea(built) == Qt.BottomDockWidgetArea
    assert window.measure_page.stages.selector.parentWidget() is window.toolbar.workspace_button.parentWidget()
    assert browser.isVisible()
    assert built.isHidden()


@pytest.mark.parametrize("version", [5, 6])
def test_build_defaults_from_old_state(qtbot, make_photo_window, version):
    """Open Build using its default layout after an older arrangement."""
    names = [pane.name for pane in MEASURE_LAYOUT.panes if version == 6 or pane.name != "measure_construct"]
    old = QMainWindow()
    qtbot.addWidget(old)
    for name in names:
        dock = QDockWidget(old, objectName=f"n2_dock_{name}")
        old.addDockWidget(Qt.TopDockWidgetArea, dock)
    docks.layout_settings().setValue("layout/measure", {"panes": names, "state": old.saveState(version)})

    window = make_photo_window()
    window.show()
    window.set_workspace("measure")
    panes = window.dockset.docks
    construct = panes["measure_construct"]
    assert construct.isHidden()
    window.measure_page.choose_stage(MeasureStage.BUILD)

    assert construct.isVisible()
    assert window.dockWidgetArea(construct) == Qt.RightDockWidgetArea
    assert window.dockWidgetArea(panes["measure_browser"]) == Qt.LeftDockWidgetArea
    assert window.dockWidgetArea(panes["measure_timeline"]) == Qt.BottomDockWidgetArea
    assert panes["measure_build"].isHidden()


def test_construct_uses_native_visibility(make_photo_window):
    window = make_photo_window()
    window.show()
    window.set_workspace("measure")
    window.measure_page.choose_stage(MeasureStage.BUILD)
    dock = window.dockset.docks["measure_construct"]
    dock.toggleViewAction().trigger()
    assert dock.isHidden()
    dock.toggleViewAction().trigger()
    assert dock.isVisible()
    window.measure_page.choose_stage(MeasureStage.INSPECT)
    assert dock.isHidden()


def test_keeps_moved_construct(make_photo_window):
    window = make_photo_window()
    window.show()
    window.set_workspace("measure")
    window.measure_page.choose_stage(MeasureStage.BUILD)
    dock = window.dockset.docks["measure_construct"]
    window.addDockWidget(Qt.LeftDockWidgetArea, dock)
    window.dock_layout.save()
    window.addDockWidget(Qt.RightDockWidgetArea, dock)

    window.dock_layout.restore(available=window.measure_page.stage_panes())

    assert window.dockWidgetArea(dock) == Qt.LeftDockWidgetArea


def test_same_pane_set_keeps_arrangement(qtbot, make_photo_window):
    """A window can reopen its layout when the available panes match."""
    window = make_photo_window()
    window.show()
    browser = window.dockset.docks["browser"]
    window.addDockWidget(Qt.RightDockWidgetArea, browser)
    window.dock_layout.save()
    window.addDockWidget(Qt.LeftDockWidgetArea, browser)

    window.dock_layout.restore()

    assert window.dockWidgetArea(browser) == Qt.RightDockWidgetArea
