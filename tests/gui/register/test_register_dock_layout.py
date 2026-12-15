from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from tests.support.photo_testbed import qapp
from tests.support.photo_testbed import make_photo_window
from tests.support.register_view_testbed import window


@pytest.fixture
def visible_register(qtbot, window, qapp):
    window.show()
    qtbot.waitUntil(lambda: window.windowHandle().isExposed())
    return window


@pytest.mark.rendering
def test_panes_are_configured_as_docks(visible_register):
    """Register panes are configured as docks."""
    from PySide6.QtWidgets import QDockWidget

    window = visible_register
    docks = window.dockset.docks
    assert set(docks) == {"browser", "observations", "review", "precheck", "compare", "registration"}
    for dock in docks.values():
        assert dock.windowTitle()
        assert dock.features() & QDockWidget.DockWidgetClosable
        assert dock.features() & QDockWidget.DockWidgetFloatable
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
def test_reset_restores_default_dock_areas(qtbot, visible_register):
    """Reset layout returns register panes to their default areas."""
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
def test_switch_keeps_window_size(qtbot, visible_register):
    """Window size is preserved across workspaces."""
    window = visible_register
    size = (window.width(), window.height())
    assert window.minimumSizeHint().width() <= size[0], window.workspace
    for workspace in ("measure", "register", "mark", "register"):
        window.set_workspace(workspace)
        qtbot.waitUntil(lambda: window.toolbar.commands[workspace].isChecked())
        assert window.minimumSizeHint().width() <= size[0], workspace
        assert (window.width(), window.height()) == size, workspace


@pytest.mark.rendering
@pytest.mark.parametrize("workspace", ["measure", "mark"])
def test_status_stays_in_workspace(qtbot, visible_register, workspace):
    """Register status does not show in another workspace."""
    window = visible_register
    window.status("Photogrammetry: Register status", workspace="register")
    window.set_workspace(workspace)
    qtbot.waitUntil(lambda: window.toolbar.commands[workspace].isChecked())
    status = window.statusBar().currentMessage()
    assert "Photogrammetry" not in status
    window.status("Late Register result", workspace="register")
    assert window.statusBar().currentMessage() == status


@pytest.mark.rendering
def test_layout_survives_reopening(qtbot, window, qapp, tmp_path):
    """A workspace s layout is kept for the next window."""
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


@pytest.fixture
def floating_compare(qtbot, visible_register):
    window = visible_register
    dock = window.dockset.docks["compare"]
    dock.setFloating(True)
    dock.move(300, 200)
    qtbot.waitUntil(dock.isFloating)
    return window, dock


@pytest.mark.rendering
def test_floating_compare_keeps_old_result(floating_compare):
    """Floating compare can show a previous selection."""
    window, dock = floating_compare
    window.project_state.show_diagnostic(
        "compare", "base and other", stale_reason="From the previous selection. Choose two solutions to update it.",
    )
    assert dock.windowTitle() == "Compare"
    assert "From the previous selection." in dock.toolTip()
    assert not window.dockset.contents["compare"].isEnabled()


def _reset_compare(qtbot, window, dock):
    window.view_controls.reset_action.trigger()
    qtbot.waitUntil(lambda: not dock.isFloating())


@pytest.mark.rendering
def test_reset_redocks_compare(qtbot, floating_compare):
    """Reset layout docks a floating compare."""
    from PySide6.QtCore import Qt

    window, dock = floating_compare
    _reset_compare(qtbot, window, dock)
    assert not dock.isFloating() and window.dockWidgetArea(dock) == Qt.BottomDockWidgetArea


@pytest.fixture
def project_with_saved_floating_compare(qtbot, floating_compare):
    window, dock = floating_compare
    _reset_compare(qtbot, window, dock)
    dock.setFloating(True)
    dock.move(100, 100)
    qtbot.waitUntil(dock.isFloating)
    window.close()
    assert not dock.isVisible()
    return window.project_state.view.root


@pytest.fixture
def reopened_floating_compare(qtbot, monkeypatch, project_with_saved_floating_compare):
    from cloudet.gui.common.docks import DockSet
    from cloudet.gui.window import ProjectWindow

    calls = []
    bring_back = DockSet.bring_back_lost

    def count(docks, workspace=None):
        calls.append(workspace)
        return bring_back(docks, workspace)

    with monkeypatch.context() as patch:
        patch.setattr(DockSet, "bring_back_lost", count)
        window = ProjectWindow(project_with_saved_floating_compare)
        restored = len(calls)
        window.show()
        qtbot.waitUntil(lambda: window.windowHandle().isExposed())
    try:
        yield window, calls, restored
    finally:
        window.close()


@pytest.mark.rendering
def test_restore_checks_missing_screens(reopened_floating_compare):
    """Restoring a layout checks for missing screens."""
    window, calls, restored = reopened_floating_compare
    assert restored >= 1 and len(calls) > restored
    assert window.dockset.docks["compare"].isFloating()


@pytest.mark.rendering
def test_compare_redocks_if_screen_missing(reopened_floating_compare):
    """Compare docks again when its screen is missing."""
    window, _, _ = reopened_floating_compare
    dock = window.dockset.docks["compare"]
    assert dock.isFloating()
    dock.setGeometry(-20000, -20000, 300, 200)
    window.dockset.bring_back_lost()
    assert not dock.isFloating()


@pytest.mark.rendering
def test_review_plots_fit_without_scroll(qtbot, window, qapp):
    """The review s figures fit the review dock without scrolling."""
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


@pytest.fixture
def compare_tab_help(qtbot, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QTabBar, QToolTip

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
        bar, index = tab_for(window)
        if move and index:
            with qtbot.waitSignal(bar.tabMoved):
                bar.moveTab(index, 0)
            qtbot.waitUntil(lambda: tab_for(window) is not None)
            bar, index = tab_for(window)
        point = bar.tabRect(index).center()
        assert bar.tabAt(point) == index
        seen.clear()
        QApplication.sendEvent(bar, QHelpEvent(QEvent.ToolTip, point, bar.mapToGlobal(point)))
        assert seen and "Choose two solutions" in seen[-1]
        return seen[-1]

    return hover


@pytest.mark.rendering
def test_compare_help_follows_reordered_tab(visible_register, compare_tab_help):
    """Compare tab help follows the reordered tab."""
    compare_tab_help(visible_register, move=True)


@pytest.mark.rendering
def test_restore_keeps_compare_tab_help(visible_register, compare_tab_help):
    """Restoring the layout keeps compare tab help."""
    compare_tab_help(visible_register, move=True)
    visible_register.reset_layout()
    compare_tab_help(visible_register)


@pytest.mark.rendering
def test_reopened_compare_explains_result(visible_register, compare_tab_help):
    """The reopened compare tab explains a previous selection."""
    from cloudet.gui.window import ProjectWindow

    compare_tab_help(visible_register, move=True)
    visible_register.reset_layout()
    root = visible_register.project_state.view.root
    visible_register.close()
    window = ProjectWindow(root)
    try:
        window.show()
        compare_tab_help(window)
        window.project_state.show_diagnostic(
            "compare", "first and second", stale_reason="From the previous selection. Choose two solutions to update it.",
        )
        assert compare_tab_help(window) == (
            "first and second\nFrom the previous selection. Choose two solutions to update it."
        )
    finally:
        window.close()
