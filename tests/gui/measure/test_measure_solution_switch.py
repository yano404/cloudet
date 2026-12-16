"""Keep and restore measured results when the active adjustment changes."""

import json
from threading import Event

import pytest
from PySide6.QtCore import Qt

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.gui.measure import face_details, inspection_view
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import ConstructionKey
from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind
from cloudet.data.survey.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.data.survey.editable_recipe import available_geometry, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from cloudet.data.solution_catalogue import rename_solution
from cloudet.register.results import use_in_measure
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import fixed_adjustment, opposing_scans_project
from tests.support.window_actions import choose_measure_stage


pytestmark = pytest.mark.rendering


@pytest.fixture
def measured(tmp_path, qtbot):
    opposing_scans_project(tmp_path)
    use_in_measure(tmp_path, "s0001")
    rename_solution(tmp_path, "s0001", "Reference")
    rename_solution(tmp_path, "s0002", "Revised")
    fixed_adjustment(tmp_path, "third", name="s0003", translations={"scan": (0, 0, 0), "other": (2, 0, 0)})
    rename_solution(tmp_path, "s0003", "Third")
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    choices = {choice.identity: choice for choice in available_geometry(record, {})}
    pairs = (OppositeFaces("x", choices["left"], choices["right"]), OppositeFaces("y", None, None),
             OppositeFaces("z", None, None))
    recipe = add_centre_sizes(recipe_from_result(record), "housing", "Housing", pairs)
    save_survey_recipe(tmp_path, record, recipe)
    saved = run_survey(tmp_path).saved
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        qtbot.waitUntil(lambda: window.measure_page.faces.record is not None)
        yield window, tmp_path, saved


def _begin_switch(window, solution):
    window.set_workspace("register")
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    solutions.radios[solution].click()


def _choose(window, qtbot, solution):
    _begin_switch(window, solution)
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    window.set_workspace("measure")


def _select(window, qtbot, solution, identity):
    _choose(window, qtbot, solution)
    page = window.measure_page
    qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.solution.identity == identity,
                    timeout=15_000)


def _width(record):
    return record.body["assembly"]["measurements"][0]["value"]



def test_switch_back_recovers_same_value(measured, qtbot):
    """Returning to the same adjustment recovers the same value."""
    window, root, _ = measured
    original = _width(load_active_survey(root))
    data = measured[2].read_bytes()
    _select(window, qtbot, "s0002", "second")
    assert _width(load_active_survey(root)) == pytest.approx(original + 1, abs=1e-5)
    assert measured[2].read_bytes() == data

    _select(window, qtbot, "s0001", "first")

    assert _width(load_active_survey(root)) == original
    assert measured[2].read_bytes() == data
    assert "Read saved results" in window.measure_page.solution_notice.text()


def test_entry_uses_new_solution(tmp_path, qtbot):
    """Switching before opening measure uses the new adjustment."""
    opposing_scans_project(tmp_path)
    use_in_measure(tmp_path, "s0001")
    with open_window(qtbot, tmp_path) as window:
        _select(window, qtbot, "s0002", "second")

        assert load_active_survey(tmp_path).solution.identity == "second"


def test_try_again_recovers_failed_switch(measured, qtbot, monkeypatch):
    """Failed switch can recalculate from try again."""
    window, _, _ = measured
    original = face_details.refit_switched_survey
    attempts = []

    def calculate(*args, **kwargs):
        attempts.append(args)
        if len(attempts) == 1:
            raise CalculationRefused("The project is busy.")
        return original(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_switched_survey", calculate)
    _choose(window, qtbot, "s0002")
    page = window.measure_page
    qtbot.waitUntil(page.retry_solution.isVisible)

    page.retry_solution.click()

    qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.solution.identity == "second")


def test_failed_switch_releases_inspection(measured, qtbot, monkeypatch):
    """Failed switch releases the inspection list."""
    window, _, _ = measured

    def refuse(*_args, **_options):
        raise CalculationRefused("The project is busy.")

    monkeypatch.setattr(face_details, "refit_switched_survey", refuse)
    _choose(window, qtbot, "s0002")
    page = window.measure_page
    page.choose_stage(MeasureStage.INSPECT)
    qtbot.waitUntil(page.retry_solution.isVisible)

    assert page.inspection.panel.issues.isEnabled()
    assert not page.inspection.updating
    assert "The project is busy." in page.solution_notice.text()


@pytest.fixture
def measuring_another_solution(measured, qtbot, monkeypatch):
    window, _, _ = measured
    page = window.measure_page
    choose_measure_stage(page, MeasureStage.BUILD)
    begin, release = Event(), Event()
    original = face_details.refit_switched_survey

    def pause(project, identity, previous, **arguments):
        begin.set()
        assert release.wait(10)
        return original(project, identity, previous, **arguments)

    monkeypatch.setattr(face_details, "refit_switched_survey", pause)
    try:
        _choose(window, qtbot, "s0002")
        qtbot.waitUntil(begin.is_set)
        yield measured, release.set
    finally:
        release.set()
        qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.solution.identity == "second")


def test_old_width_stays_while_fitting(measuring_another_solution):
    """Previous width stays visible until the new fit is ready."""
    (window, _, _), _resume = measuring_another_solution
    page = window.measure_page

    assert page.assembly.results.rebuilding
    index = page.browser.catalogue_index(ConstructionKey("centre:housing:x:size"))
    assert index.siblingAtColumn(1).data().endswith("mm")
    assert not index.siblingAtColumn(3).flags() & Qt.ItemIsUserCheckable


def test_export_uses_new_measurements(measuring_another_solution, qtbot, monkeypatch):
    """Build uses only the new measurement for export."""
    (window, root, previous), resume = measuring_another_solution
    width = json.loads(previous.read_text())["body"]["assembly"]["measurements"][0]["value"]
    assembly = window.measure_page.assembly
    target = root / "current-geometry.json"
    monkeypatch.setattr(window.dialogs, "save_file", lambda *_: str(target))

    assert not assembly.file_operations.open_button.isEnabled()
    assert not assembly.file_operations.export_button.isEnabled()
    assembly.file_operations.open_button.click()
    assembly.file_operations.export_button.click()
    assert not target.exists()

    resume()
    qtbot.waitUntil(assembly.file_operations.open_button.isEnabled)
    browser = window.measure_page.browser
    index = browser.catalogue_index(ConstructionKey("centre:housing:x:size")).siblingAtColumn(3)
    assert browser.proxy.setData(index, Qt.Checked, Qt.CheckStateRole)
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    assert assembly.file_operations.export_button.isEnabled()
    assembly.file_operations.export_button.click()
    qtbot.waitUntil(lambda: target.is_file() and not window.job_queue.sequence.busy)

    exported, = json.loads(target.read_text())["body"]["measures"]
    assert exported["value"] == pytest.approx(width + 1, abs=1e-5)


def test_heading_names_previous_solution(measured, qtbot):
    """Current solution heading names the previous one."""
    window, _, _ = measured

    _select(window, qtbot, "s0002", "second")

    assert "(was Reference)" in window.solution_label.text()


def test_new_findings_open_inspect(measured, qtbot, monkeypatch):
    """New findings open inspect for the selected solution."""
    window, _, _ = measured
    page = window.measure_page
    page.choose_stage(MeasureStage.BUILD)
    issue = InspectionIssue(IssueKind.SCAN, ("left",), "scan", .2, .004)

    def inspect(_root, record, *_args, **_kwargs):
        return InspectionResult((issue,)) if record.solution.identity == "second" else InspectionResult()

    monkeypatch.setattr(inspection_view, "inspect_faces", inspect)
    _select(window, qtbot, "s0002", "second")

    qtbot.waitUntil(lambda: page.stage is MeasureStage.INSPECT)
    assert page.inspection.target.issue == issue


def test_second_switch_uses_last_result(measured, qtbot, monkeypatch):
    """A second switch uses the last displayed result."""
    window, root, _ = measured
    original = _width(load_active_survey(root))
    page = window.measure_page
    started, release = Event(), Event()
    refit = face_details.refit_switched_survey

    def hold_second(project, identity, previous, **arguments):
        if identity == "second":
            started.set()
            assert release.wait(10)
            return None
        return refit(project, identity, previous, **arguments)

    monkeypatch.setattr(face_details, "refit_switched_survey", hold_second)
    try:
        _choose(window, qtbot, "s0002")
        qtbot.waitUntil(started.is_set)
        _begin_switch(window, "s0003")
        assert window.job_queue.sequence.busy
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    window.set_workspace("measure")
    qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.solution.identity == "third")
    assert _width(load_active_survey(root)) == pytest.approx(original + 2, abs=1e-5)
