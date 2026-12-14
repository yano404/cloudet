"""Keep the shared workspace interactions stable."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QTabBar, QToolTip

from cloudet.gui.common import placed_scans
from cloudet.gui.common.jobs import JobName, Job
from cloudet.gui.common.scene_content import CloudMark, LabelledPoint, PickTarget, SceneContent
from cloudet.data.presence import ProjectPresence
from tests.support.register_testbed import open_window, register, root
from tests.support.window_actions import button, drag, screen_point, tab
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


def test_workspace_controls_switch_pages(register):
    """WN-001: The workspace controls open the requested page."""
    for name in ("mark", "measure", "register"):
        register.toolbar.commands[name].trigger()
        assert register.workspace == name
        assert register.toolbar.commands[name].isChecked()
        assert register.toolbar.workspace_button.text() == name.title()
    assert register.mark_page is not None


def test_workspace_menu_lists_one_choice(register):
    """The menu lists the three places and checks the one being shown."""
    menu = register.toolbar.workspace_button.menu()

    assert [action.text() for action in menu.actions()] == ["Mark", "Register", "Measure"]
    assert [action.text() for action in menu.actions() if action.isChecked()] == ["Register"]


def test_solution_label_explains_frame(register):
    """WN-002: The current solution identifies the frame and where to change it.

    Current solution label explains frame.
    """
    tooltip = register.solution_label.toolTip()
    assert register.solution_label.text().startswith("Measure uses:")
    assert "Frame:" in tooltip
    assert "Solutions tab" in tooltip


def browser_dock(window):
    """Find the Browser pane by its title."""
    return next(dock for dock in window.findChildren(QDockWidget) if dock.windowTitle() == "Browser")


def test_view_menu_reopens_floating_browser(register):
    """WN-003: A floating Browser can be closed and reopened from View."""
    browser = browser_dock(register)
    browser.setFloating(True)
    assert browser.isFloating()
    assert browser.close()
    assert browser.isHidden()
    register.view_controls.actions["browser"].trigger()
    assert browser.isVisible()


def test_reset_layout_places_browser_on_left(register):
    """WN-004: Reset layout restores the default Browser dock area."""
    browser = browser_dock(register)
    register.addDockWidget(Qt.RightDockWidgetArea, browser)
    assert register.dockWidgetArea(browser) == Qt.RightDockWidgetArea
    register.view_controls.reset_action.trigger()
    assert register.dockWidgetArea(browser) == Qt.LeftDockWidgetArea


def compare_tab(window):
    """Find the tab currently representing the Compare pane."""
    return next(((bar, index) for bar in window.findChildren(QTabBar) if bar.isVisibleTo(window)
                 for index in range(bar.count()) if bar.tabText(index) == "Compare"), None)


def hover_compare_tab(qtbot, window):
    """Request a tooltip at the current location of the Compare tab."""
    qtbot.waitUntil(lambda: compare_tab(window) is not None)
    bar, index = compare_tab(window)
    pos = bar.tabRect(index).center()
    QApplication.sendEvent(bar, QHelpEvent(QEvent.ToolTip, pos, bar.mapToGlobal(pos)))


def test_tab_help_survives_restored_layout(qtbot, root, monkeypatch):
    """WN-005: The moved Compare tab explains itself after reopening the window."""
    help_text = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, message, *_: help_text.append(message))
    with open_window(qtbot, root) as window:
        qtbot.waitUntil(lambda: compare_tab(window) is not None)
        bar, index = compare_tab(window)
        bar.moveTab(index, 0)
        hover_compare_tab(qtbot, window)
        assert "Choose two solutions" in help_text.pop()
    with open_window(qtbot, root) as window:
        hover_compare_tab(qtbot, window)
        assert "Choose two solutions" in help_text.pop()


@pytest.fixture
def marked_view(register):
    view = register.view3d
    assert view.plotter is not None
    picked = []
    register.placed_view.show_focus(SceneContent(
        clouds=(CloudMark("background", np.array([[-5., -5., -10.], [5., 5., -10.]]), "grey", 2),),
        points=(LabelledPoint("target", (0., 0., 0.), "navy", "Target", symbol="circle", front=True),),
        targets=(PickTarget("target", np.zeros((1, 3))),),
        on_pick=lambda key, _modifiers: picked.append(key),
    ))
    view.plotter.camera_position = [(0., 0., 100.), (0., 0., 0.), (0., 1., 0.)]
    view.plotter.camera.clipping_range = (1., 500.)
    view.plotter.render()
    return view.plotter, picked


def test_axes_orientation_is_enabled(marked_view):
    """WN-006: The Register viewport provides a live XYZ orientation widget."""
    plotter, _ = marked_view
    widget = plotter.renderer.axes_widget
    assert widget.GetEnabled()
    axes = widget.GetOrientationMarker()
    assert [axes.GetXAxisLabelText(), axes.GetYAxisLabelText(), axes.GetZAxisLabelText()] == ["X", "Y", "Z"]


def test_mark_is_selected_on_release(qtbot, marked_view):
    """WN-007: A left click selects the mark only when released."""
    plotter, picked = marked_view
    centre = screen_point(plotter, (0., 0., 0.))
    QTest.mousePress(plotter, Qt.LeftButton, pos=centre)
    assert not picked
    QTest.mouseRelease(plotter, Qt.LeftButton, pos=centre)
    wait_for_result(qtbot, lambda: picked)
    assert picked == ["target"]


def test_view_drag_keeps_selection(qtbot, marked_view):
    """WN-007: Dragging from a mark leaves it unselected."""
    plotter, picked = marked_view
    centre = screen_point(plotter, (0., 0., 0.))
    drag(plotter, centre, centre + QPoint(32, 0))
    assert not picked


def test_empty_click_keeps_selection(qtbot, marked_view):
    """WN-007: A click away from selectable marks changes no selection.

    Click in empty space keeps selection.
    """
    plotter, picked = marked_view
    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, (0., 0., 0.)) + QPoint(32, 0))
    assert not picked


def test_mark_uses_foreground_renderer(marked_view):
    """WN-008: The named point is in a layer in front of the cloud."""
    plotter, _ = marked_view
    renderers = plotter.ren_win.GetRenderers()
    cloud_layer = plotter.renderer.GetLayer()
    assert any(renderer.GetLayer() > cloud_layer and renderer.GetActors().GetNumberOfItems()
               for renderer in renderers)


def test_late_read_cannot_replace_target(qtbot, register, monkeypatch):
    """WN-009: A previous target's display job leaves the current selection in place.

    Late cloud read cannot replace the current target.
    """
    from cloudet.data import scan_projects

    waiting, release = Event(), Event()
    read_display = scan_projects.scan_display_xyz

    def read(root, scan, **kwargs):
        if scan.id == "a":
            waiting.set()
            assert release.wait(10)
        return read_display(root, scan, **kwargs)

    reads = register.placed_view.reads
    wait_for_result(qtbot, lambda: reads.wanted is None and reads.worker is None)
    monkeypatch.setattr(scan_projects, "scan_display_xyz", read)
    register.placed_view.clear_project()
    view = register.view3d
    register.placed_view.show_focus(SceneContent(scans=("a",), label="First target"))
    try:
        qtbot.waitUntil(waiting.is_set, timeout=10_000)
        register.placed_view.show_focus(SceneContent(scans=("b",), label="Current target"))
    finally:
        release.set()
    wait_for_result(qtbot, lambda: register.placed_view.reads.worker is None and "b" in register.placed_view.points)
    assert register.placed_view.scans_shown == ("b",)
    assert "Current target" in view.caption.text()


def test_point_read_error_reaches_monitor(register, qtbot, monkeypatch, ui_errors):
    """Unexpected point read failure reaches the monitor."""
    register.placed_view.clear_project()

    def fail(*args, **kwargs):
        raise ValueError("cannot construct display points")

    monkeypatch.setattr(placed_scans, "read_display_clouds", fail)
    register.placed_view.show_focus(SceneContent(scans=("b",)))
    qtbot.waitUntil(lambda: register.placed_view.reads.worker is None)
    ui_errors.expect("Register 3D point read", ValueError)
    assert "cannot construct display points" in register.statusBar().currentMessage()


def test_precheck_reports_its_progress(qtbot, register):
    """WN-010: Pre-check publishes a start message before its result."""
    messages = []
    register.statusBar().messageChanged.connect(messages.append)
    register.register_panes.summary.buttons["Pre-check"].click()
    assert any("pre-check" in message.lower() and "running" in message.lower() for message in messages)
    wait_for_result(qtbot, lambda: not register.job_queue.active)
    assert "determined" in register.statusBar().currentMessage()


def test_activity_survives_workspace_exit(register, qtbot, monkeypatch):
    """Adjustment activity stays visible when leaving register."""
    from cloudet.register import results

    started, release = Event(), Event()
    original = results.adjustment_with_inputs

    def held_adjustment(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(results, "adjustment_with_inputs", held_adjustment)
    register.register_panes.summary.buttons["Adjust"].click()
    try:
        qtbot.waitUntil(started.is_set)
        register.toolbar.commands["mark"].trigger()
        assert register.workspace == "mark"
        assert register.work_indicator.accessibleName() == "Computing Adjust…"
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not register.job_queue.active)
    assert register.work_indicator.accessibleName().startswith("Adjust done · ")


def test_unavailable_create_remains_visible(register):
    """WN-011: Create from names remains visible while no naming rule is configured.

    Unavailable create button stays visible.
    """
    page = tab(register.register_panes.tabs, "Objects")
    create = button(page, "Create from names…")
    assert create.isVisible()
    assert not create.isEnabled()
    assert create.toolTip()


def test_name_rules_reuses_modeless_dialog(register):
    """WN-012: A second request raises the existing modeless Name rules window.

    Name rules menu reuses the modeless window.
    """
    register.rules_action.trigger()
    dialog = register.name_rules.dialog
    assert dialog.isVisible()
    assert not dialog.isModal()
    register.rules_action.trigger()
    assert register.name_rules.dialog is dialog


def test_second_window_cannot_edit(qtbot, register):
    """WN-015: An already open project grants the second window read-only access.

    Second window cannot edit the project.
    """
    with open_window(qtbot, register.project_state.view.root) as second:
        assert second.files.read_only
        assert not second.rules_action.isEnabled()


def test_close_waits_for_a_cancelled_job(qtbot, register, monkeypatch):
    """WN-016: Closing the window waits for a running job to acknowledge cancellation."""
    entered, stop_requested, finished = Event(), Event(), Event()
    original_stop = Job.stop
    applied = []

    def stop(job):
        original_stop(job)
        stop_requested.set()

    def work(job):
        entered.set()
        assert stop_requested.wait(10)
        assert job.cancelled()
        finished.set()
        return None

    monkeypatch.setattr(Job, "stop", stop)
    register.job_queue.submit(JobName.CHECK, work, applied.append)
    assert entered.wait(10)
    assert register.close()
    assert finished.is_set()
    from PySide6.QtCore import QCoreApplication

    # Closing joins the job; deliver its queued completion to check it was dropped.
    QCoreApplication.sendPostedEvents(None, QEvent.MetaCall)
    assert not applied


def test_close_releases_project_lock(register):
    """WN-016: Closing the window releases the exclusive edit rights.

    Close releases the project for editing.
    """
    project = register.project_state.view.root
    assert register.close()
    presence = ProjectPresence()
    warnings = []
    try:
        presence.open(project, warnings.append)
        assert not presence.read_only
        assert not warnings
    finally:
        presence.close()


def _fail_action(register, ui_errors):
    def broken_action():
        raise RuntimeError("Unable to display this row")

    register.actions.raise_errors = False
    assert not register.guard(broken_action)
    ui_errors.expect("window action", RuntimeError)
    return register.actions.errors.pop()


def test_action_error_is_visible(register, ui_errors):
    """Action exception is visible in the window."""
    assert _fail_action(register, ui_errors) == "RuntimeError: Unable to display this row"
    assert "Unable to display this row" in register.statusBar().currentMessage()


def test_action_error_keeps_traceback(register, ui_errors, capsys):
    """Action exception leaves its traceback."""
    _fail_action(register, ui_errors)
    stderr = capsys.readouterr().err
    assert "Traceback" in stderr
    assert "RuntimeError: Unable to display this row" in stderr


@pytest.mark.rendering
def test_late_cloud_keeps_newer_status(qtbot, register, monkeypatch):
    """A completed cloud read keeps a newer status."""
    wait_for_result(qtbot, lambda: not register.job_queue.active and register.placed_view.reads.worker is None)
    register.placed_view.clear_project()
    started, release = Event(), Event()
    read = placed_scans.read_display_clouds

    def held_read(*args, **options):
        started.set()
        if not release.wait(10):
            raise TimeoutError("test did not release the cloud read")
        return read(*args, **options)

    monkeypatch.setattr(placed_scans, "read_display_clouds", held_read)
    register.placed_view.show_focus(SceneContent(scans=("b",)))
    try:
        qtbot.waitUntil(started.is_set)
        register.status("Pre-check: running …", workspace="register")
    finally:
        release.set()
    wait_for_result(qtbot, lambda: register.placed_view.reads.worker is None)

    assert register.status_message(workspace="register") == "Pre-check: running …"


def assert_dock_checks(window):
    """Every visible menu action reflects whether its dock is open."""
    for name, dock in window.dockset.docks.items():
        action = window.view_controls.actions[name]
        belongs_here = window.dockset.workspace_of[name] == window.workspace
        assert action.isVisible() == belongs_here, name
        assert action.isEnabled() == belongs_here, name
        if not belongs_here:
            assert 'workspace' in action.toolTip(), name
        if belongs_here:
            assert action.isCheckable(), name
            assert action.isChecked() == (not dock.isHidden()), name


def test_view_checks_follow_workspace(register):
    """View checks follow workspace switches."""
    for workspace in ("register", "mark", "register", "mark"):
        register.set_workspace(workspace)
        assert_dock_checks(register)


def test_view_checks_follow_restored_layout(qtbot, root):
    """View checks follow the restored layout."""
    with open_window(qtbot, root) as first:
        first.dockset.docks["compare"].hide()
        first.dockset.raise_("review")

    with open_window(qtbot, root) as reopened:
        assert reopened.dockset.docks["compare"].isHidden()
        assert not reopened.dockset.docks["review"].isHidden()
        assert_dock_checks(reopened)


@pytest.mark.parametrize("workspace", ("register", "mark"))
def test_view_checks_follow_dock_during_work(qtbot, register, workspace):
    """View checks follow dock actions during work."""
    from concurrent.futures import Future

    register.set_workspace(workspace)
    completion = Future()
    sequence = register.job_queue.sequence
    sequence.start("pending work", (result for result in (completion,)),
                   snapshot=lambda: (), apply=lambda resume: resume())
    try:
        assert sequence.busy
        assert_dock_checks(register)
        for name in register.dockset.names_of(workspace):
            action = register.view_controls.actions[name]
            action.trigger()
            assert_dock_checks(register)
            action.trigger()
            assert_dock_checks(register)
        assert sequence.busy
    finally:
        completion.set_result(None)
    qtbot.waitUntil(lambda: not sequence.busy)
