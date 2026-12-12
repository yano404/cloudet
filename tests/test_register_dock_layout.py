from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from photo_testbed import qapp
from photo_testbed import make_photo_window
from register_view_testbed import window


@pytest.fixture
def visible_register(qtbot, window, qapp):
    window.show()
    qtbot.waitUntil(lambda: window.windowHandle().isExposed())
    return window


@pytest.mark.rendering
def test_register_panes_are_configured_as_docks(visible_register):
    from PySide6.QtWidgets import QDockWidget

    window = visible_register
    docks = window.dockset.docks
    assert set(docks) == {"browser", "observations", "review", "precheck", "compare", "registration"}
    for dock in docks.values():
        assert dock.windowTitle()
        assert dock.features() & QDockWidget.DockWidgetClosable
        assert dock.features() & QDockWidget.DockWidgetFloatable
    assert "QMainWindow::separator { width: 7px" in window.styleSheet() and "separator:hover" in window.styleSheet()
    assert all(window.view_controls.actions[name].isEnabled() for name in docks)
    assert window.view_controls.reset_action.text() == "Reset Workspace Layout"


@pytest.mark.rendering
@pytest.mark.parametrize("name", ["review", "compare"])
def test_view_menu_reopens_a_closed_dock(qtbot, visible_register, name):
    window = visible_register
    window.dockset.raise_(name)
    dock = window.dockset.docks[name]
    action = window.view_controls.actions[name]
    assert dock.close()
    assert not action.isChecked()
    action.trigger()
    qtbot.waitUntil(lambda: dock.isVisibleTo(window))
    assert dock.isVisibleTo(window)


@pytest.mark.rendering
def test_reset_layout_returns_register_panes_to_their_default_areas(qtbot, visible_register):
    from PySide6.QtCore import Qt

    window = visible_register
    docks = window.dockset.docks
    registration = docks["registration"]
    window.removeDockWidget(registration)
    window.addDockWidget(Qt.LeftDockWidgetArea, registration)
    registration.show()
    window.view_controls.reset_action.trigger()
    qtbot.waitUntil(lambda: window.dockWidgetArea(registration) == Qt.RightDockWidgetArea)
    assert window.dockWidgetArea(registration) == Qt.RightDockWidgetArea
    assert window.dockWidgetArea(docks["browser"]) == Qt.LeftDockWidgetArea and window.centralWidget() is window.pages
    assert abs(docks["browser"].width() - 320) <= 20 and abs(registration.width() - 280) <= 20
    tabbed = {dock.objectName() for dock in window.tabifiedDockWidgets(docks["observations"])}
    assert tabbed == {"n2_dock_review", "n2_dock_precheck", "n2_dock_compare"}


@pytest.mark.rendering
def test_window_size_is_preserved_across_workspaces(qtbot, visible_register):
    window = visible_register
    size = (window.width(), window.height())
    for workspace in ("measure", "register", "mark", "register"):
        window.set_workspace(workspace)
        qtbot.waitUntil(lambda: window.ws_buttons[workspace].isChecked())
        assert (window.width(), window.height()) == size, workspace


@pytest.mark.rendering
@pytest.mark.parametrize("workspace", ["measure", "mark"])
def test_register_status_does_not_show_in_another_workspace(qtbot, visible_register, workspace):
    window = visible_register
    window.status("Photogrammetry: Register status", workspace="register")
    window.set_workspace(workspace)
    qtbot.waitUntil(lambda: window.ws_buttons[workspace].isChecked())
    status = window.statusBar().currentMessage()
    assert "Photogrammetry" not in status
    window.status("Late Register result", workspace="register")
    assert window.statusBar().currentMessage() == status


@pytest.mark.rendering
def test_a_workspace_s_layout_is_kept_for_the_next_window(qtbot, window, qapp, tmp_path):
    from cloudet.gui.window import ProjectWindow

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    w.dockset.docks["compare"].close()  # the user's layout: Compare closed
    qtbot.waitUntil(w.dockset.docks["compare"].isHidden)
    w.set_workspace("mark")  # left: saved
    w.set_workspace("register")
    qtbot.waitUntil(lambda: w.pages.currentWidget() is w.view3d)
    assert not w.dockset.docks["compare"].isVisibleTo(w)
    w.close()
    w2 = ProjectWindow(w.project_state.view.root)
    w2.show()
    qtbot.waitUntil(lambda: w2.windowHandle().isExposed())
    assert not w2.dockset.docks["compare"].isVisibleTo(w2) and w2.dockset.docks["review"].isVisibleTo(w2)
    w2.close()


@pytest.mark.rendering
def test_a_floating_dock_follows_the_selection_comes_back_on_reset_and_from_off_screen(qtbot, window, qapp, tmp_path):
    from PySide6.QtCore import Qt

    from cloudet.gui.window import ProjectWindow

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    ds = w.dockset
    d = ds.docks["compare"]
    d.setFloating(True)
    d.move(300, 200)
    qtbot.waitUntil(d.isFloating)
    ds.mark("compare", "base and other", current=False)  # what it shows follows the selection, floating or not
    assert d.windowTitle() == "Compare" and "From the previous selection." in d.toolTip() and not ds.contents["compare"].isEnabled()
    w.view_controls.reset_action.trigger()  # Reset layout: back in the window
    qtbot.waitUntil(lambda: not d.isFloating())
    assert not d.isFloating() and w.dockWidgetArea(d) == Qt.BottomDockWidgetArea
    # a floating dock's place is kept for the next window
    d.setFloating(True)
    d.move(100, 100)
    qtbot.waitUntil(d.isFloating)
    w.close()
    assert not d.isVisible()  # floating docks close with the window
    from cloudet.gui.common.docks import DockSet

    calls = []
    real = DockSet.bring_back_lost
    DockSet.bring_back_lost = lambda self, workspace=None: (calls.append(1), real(self, workspace))[1]
    try:
        w2 = ProjectWindow(w.project_state.view.root)
        restored = len(calls)
        w2.show()
        qtbot.waitUntil(lambda: w2.windowHandle().isExposed())
    finally:
        DockSet.bring_back_lost = real
    assert restored >= 1 and len(calls) > restored  # on restoring the layout, and once the window is shown
    d2 = w2.dockset.docks["compare"]
    assert d2.isFloating()
    # its place on no screen now (a display taken away): docked into the window again
    d2.setGeometry(-20000, -20000, 300, 200)
    w2.dockset.bring_back_lost()
    assert not d2.isFloating()
    w2.close()


@pytest.mark.rendering
def test_the_review_s_figures_fit_the_review_dock_without_scrolling(qtbot, window, qapp):
    from PySide6.QtCore import Qt

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    w.dockset.raise_("review")
    dock = w.register_panes.review_dock
    qtbot.waitUntil(dock.isVisible)
    assert dock.widget() is w.register_panes.face_review
    split = w.register_panes.face_review.review.body_split
    assert split.orientation() == Qt.Horizontal
    w.addDockWidget(Qt.RightDockWidgetArea, dock)
    qtbot.waitUntil(lambda: split.orientation() == Qt.Vertical)
    assert split.orientation() == Qt.Vertical
    dock.setFloating(True)
    dock.resize(850, 450)
    qtbot.waitUntil(lambda: split.orientation() == Qt.Horizontal)
    assert split.orientation() == Qt.Horizontal
    dock.resize(370, 650)
    qtbot.waitUntil(lambda: split.orientation() == Qt.Vertical)
    assert split.orientation() == Qt.Vertical
    w.reset_layout()
    qtbot.waitUntil(lambda: split.orientation() == Qt.Horizontal)
    assert split.orientation() == Qt.Horizontal


@pytest.mark.rendering
def test_dock_help_resolves_the_hovered_tab_after_restore_and_reorder(qtbot, window, qapp, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QTabBar, QToolTip

    from cloudet.gui.window import ProjectWindow

    seen = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, text, *_: seen.append(text))

    def tab_for(window):
        for bar in window.findChildren(QTabBar):
            if not bar.isVisibleTo(window):
                continue
            for index in range(bar.count()):
                if bar.tabText(index) == "Compare" and bar.tabAt(bar.tabRect(index).center()) == index:
                    return bar, index
        return None

    def hover(window, move=False):
        qtbot.waitUntil(lambda: tab_for(window) is not None)
        bar, i = tab_for(window)
        if move and i:
            with qtbot.waitSignal(bar.tabMoved):
                bar.moveTab(i, 0)
            qtbot.waitUntil(lambda: tab_for(window) is not None)
            bar, i = tab_for(window)
        point = bar.tabRect(i).center()
        assert bar.tabAt(point) == i
        seen.clear()
        QApplication.sendEvent(bar, QHelpEvent(QEvent.ToolTip, point, bar.mapToGlobal(point)))
        assert seen and "Choose two solutions" in seen[-1]

    window.show()
    hover(window, move=True)
    window.reset_layout()
    hover(window)
    root = window.project_state.view.root
    window.close()
    again = ProjectWindow(root)
    try:
        again.show()
        hover(again)
        again.dockset.mark("compare", "first and second", current=False)
        hover(again)
        assert seen[-1] == "first and second\nFrom the previous selection. Choose two solutions to update it."
    finally:
        again.close()
