"""Show a historical Measure state without changing the open project's data."""

from threading import Event

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.survey.build_commands import result_command
from cloudet.data.survey.editable_recipe import available_geometry
from cloudet.gui.common.errors import UserError
from cloudet.gui.common import render_surface
from cloudet.gui.measure import timeline_view
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import ConstructionKey
from cloudet.measure.history import changes
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import save_survey_build
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_find_retarget import recorded_search, search_project
from tests.support.survey_testbed import fitted_survey
from tests.measure.test_measure_history import opposing_project
from tests.measure.test_timeline import dependent_build, switched_project
from tests.support.register_testbed import open_window
from tests.support.window_actions import wait_for_result


@pytest.mark.rendering
def test_previous_row_shows_its_own_face(qtbot, fitted_survey):
    root, _, _ = fitted_survey
    edit_objects(root, "rename face", "left", "Boundary", workspace="measure")
    edit_objects(root, "rename face", "left", "Working face", workspace="measure")

    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.timeline.table.selectRow(0)
        qtbot.waitUntil(lambda: page.timeline.preview is not None, timeout=30_000)
        assert page.objects.face("left").name == "Boundary"
        with pytest.raises(UserError, match="latest Timeline row"):
            window.files.require_editable()

        page.timeline.table.selectRow(1)

        assert page.objects.face("left").name == "Working face"


@pytest.mark.rendering
def test_last_row_uses_its_own_solution(qtbot, switched_project):
    root, _ = switched_project
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        timeline = window.measure_page.timeline
        timeline.table.clicked.emit(timeline.model.index(0, 0))
        qtbot.waitUntil(lambda: timeline.preview is not None, timeout=30_000)

        assert timeline.preview.record.solution.identity == "first"


@pytest.mark.rendering
def test_edits_a_historical_row(qtbot, dependent_build):
    root, _, _ = dependent_build
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        timeline = window.measure_page.timeline
        timeline.table.selectRow(0)
        qtbot.waitUntil(lambda: timeline.preview is not None, timeout=30_000)

        _trigger_edit(window, qtbot)

        qtbot.waitUntil(lambda: timeline.rows[0].operation.targets == ("right",), timeout=30_000)


@pytest.fixture
def live_result(qtbot, dependent_build):
    root, _, _ = dependent_build
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.BUILD)
        result = ConstructionKey("Clearance")
        qtbot.waitUntil(lambda: page.browser.catalogue_index(result).isValid())
        page.browser.tree.setCurrentIndex(page.browser.catalogue_index(result))
        assert page.timeline.table.currentIndex().row() == 0
        assert not page.timeline.historical
        yield page


@pytest.mark.rendering
def test_escape_clears_the_result_row(live_result):
    live_result.viewport.escape()

    assert not live_result.timeline.table.selectionModel().hasSelection()


@pytest.mark.rendering
def test_click_opens_a_highlighted_row(live_result, qtbot):
    table = live_result.timeline.table
    point = table.visualRect(table.currentIndex()).center()

    qtbot.mouseClick(table.viewport(), Qt.LeftButton, pos=point)

    qtbot.waitUntil(lambda: live_result.timeline.preview is not None)


def test_delete_confirmation_names_the_measurement(dependent_build, qtbot, monkeypatch):
    root, _, _ = dependent_build
    record = load_active_survey(root)
    choices = {choice.identity: choice for choice in available_geometry(record, {})}
    command = result_command("angle_planes", "Included angle",
                             {"plane_a": choices["Clearance"], "plane_b": choices["right"]}, {}, measurement=True)
    save_survey_build(root, record, command)
    history = operation_history_path(root)
    before = history.read_bytes()

    def unavailable(*_args, **_kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.BUILD)
        key = ConstructionKey("Clearance")
        wait_for_result(qtbot, lambda: page.browser.catalogue_index(key).isValid())
        tree = page.browser.tree
        index = page.browser.catalogue_index(key)
        tree.scrollTo(index)
        messages = []

        def cancel(dialog):
            messages.append(dialog.text())
            return QMessageBox.Cancel

        monkeypatch.setattr(window.dialogs, "run", cancel)
        tree.customContextMenuRequested.emit(tree.visualRect(index).center())
        menu = QApplication.activePopupWidget()
        next(action for action in menu.actions() if action.text() == "Delete").trigger()
        menu.close()

        assert messages == ["Delete Clearance?\nAlso delete the steps that use it: Allowance, Included angle"]
        assert history.read_bytes() == before


def _trigger_edit(window, qtbot):
    page = window.measure_page
    _open_history_editor(page.timeline)
    qtbot.waitUntil(lambda: page.assembly.editing_history and not window.job_queue.sequence.busy)
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "right"))
    page.assembly.actions.apply_button.click()


def _open_history_editor(timeline):
    point = timeline.table.visualRect(timeline.model.index(0, 1)).center()
    timeline.table.customContextMenuRequested.emit(point)
    menu = next(menu for menu in timeline.table.findChildren(QMenu) if menu.isVisible())
    next(action for action in menu.actions() if action.text() == "Edit…").trigger()


@pytest.fixture
def paused_revision(qtbot, dependent_build, monkeypatch):
    root, history, _ = dependent_build
    reached_measure, resume = Event(), Event()
    survey = changes.run_survey

    def hold_measure(project, *, cancelled):
        reached_measure.set()
        assert resume.wait(10)
        return survey(project, cancelled=cancelled)

    monkeypatch.setattr(changes, "run_survey", hold_measure)
    with open_window(qtbot, root) as window:
        try:
            window.set_workspace("measure")
            _trigger_edit(window, qtbot)
            qtbot.waitUntil(reached_measure.is_set, timeout=10_000)
            yield window, root, history, resume
        finally:
            resume.set()


@pytest.mark.rendering
def test_stop_keeps_the_previous_state(qtbot, paused_revision):
    window, root, history, resume = paused_revision
    stop = window.work_indicator.stop_button
    assert stop.isVisible() and "Updating the Measure timeline" in window.work_indicator.toolTip()
    qtbot.mouseClick(stop, Qt.LeftButton)
    assert not stop.isEnabled()
    resume.set()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert read_operation_history(root) == history


@pytest.mark.rendering
def test_close_waits_for_a_safe_boundary(qtbot, paused_revision):
    window, root, history, resume = paused_revision
    assert not window.close()
    resume.set()
    qtbot.waitUntil(lambda: window.closed)

    assert read_operation_history(root) == history


@pytest.fixture
def paused_find_revision(qtbot, recorded_search, monkeypatch):
    project, _ = recorded_search
    history = read_operation_history(project)
    started, resume = Event(), Event()
    retarget = timeline_view.retarget_measure_action

    def hold_search(*args, cancelled):
        started.set()
        assert resume.wait(15)
        return retarget(*args, cancelled=cancelled)

    monkeypatch.setattr(timeline_view, "choose_destinations", lambda *_args: ("top",))
    monkeypatch.setattr(timeline_view, "retarget_measure_action", hold_search)
    with open_window(qtbot, project) as window:
        try:
            window.set_workspace("measure")
            timeline = window.measure_page.timeline
            wait_for_result(qtbot, lambda: timeline.table.isVisible() and timeline.model.rowCount() == 1)
            _open_history_editor(timeline)
            wait_for_result(qtbot, started.is_set)
            yield window, project, history, resume
        finally:
            resume.set()


@pytest.mark.rendering
def test_closing_waits_for_find_revision(qtbot, paused_find_revision):
    window, project, history, resume = paused_find_revision

    assert not window.close()
    resume.set()
    wait_for_result(qtbot, lambda: window.closed)

    assert read_operation_history(project) == history


@pytest.mark.rendering
def test_stopping_find_preserves_scope(qtbot, paused_find_revision):
    window, project, history, resume = paused_find_revision
    stop = window.work_indicator.stop_button

    assert stop.isVisible()
    assert "Updating the Measure timeline" in window.work_indicator.toolTip()
    qtbot.mouseClick(stop, Qt.LeftButton)
    resume.set()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    assert read_operation_history(project) == history
