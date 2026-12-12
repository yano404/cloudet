"""Use a different active adjustment and compare with the kept measurement."""

from threading import Event

import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.gui.measure import face_details
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.measure.editable_recipe import available_geometry, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from cloudet.register.solution_store import rename_solution, use_in_measure
from register_testbed import open_window
from survey_testbed import fixed_adjustment, opposing_scans_project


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


def test_switching_adjustments_remeasures_the_width(measured, qtbot):
    window, root, _ = measured
    before = _width(load_active_survey(root))

    _select(window, qtbot, "s0002", "second")

    assert _width(load_active_survey(root)) == pytest.approx(before + 1, abs=1e-5)


def test_switching_keeps_the_previous_result(measured, qtbot):
    window, _, saved = measured
    original = saved.read_bytes()

    _select(window, qtbot, "s0002", "second")

    assert saved.read_bytes() == original


def test_returning_to_the_same_adjustment_recovers_the_same_value(measured, qtbot):
    window, root, _ = measured
    original = _width(load_active_survey(root))
    data = measured[2].read_bytes()
    _select(window, qtbot, "s0002", "second")
    _select(window, qtbot, "s0001", "first")

    assert _width(load_active_survey(root)) == original
    assert measured[2].read_bytes() == data
    assert "Read saved results" in window.measure_page.solution_notice.text()


def test_build_compares_with_the_kept_result(measured, qtbot):
    window, _, _ = measured
    _select(window, qtbot, "s0002", "second")
    window.measure_page.choose_stage(MeasureStage.BUILD)
    window.dockset.raise_("measure_build")
    comparison = window.measure_page.assembly.build.comparison
    qtbot.waitUntil(lambda: comparison.table.rowCount() > 1)

    assert comparison.table.item(1, 3).text() == "+1000.0 µm"
    assert "covariance" in comparison.notice.text()


def test_switching_before_opening_measure_uses_the_new_adjustment(tmp_path, qtbot):
    opposing_scans_project(tmp_path)
    use_in_measure(tmp_path, "s0001")
    with open_window(qtbot, tmp_path) as window:
        _select(window, qtbot, "s0002", "second")

        assert load_active_survey(tmp_path).solution.identity == "second"


def test_failed_switch_can_recalculate_from_try_again(measured, qtbot, monkeypatch):
    window, _, _ = measured
    original = face_details.refit_after_switch
    attempts = []

    def calculate(*args, **kwargs):
        attempts.append(args)
        if len(attempts) == 1:
            raise CalculationRefused("The project is busy.")
        return original(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_after_switch", calculate)
    _choose(window, qtbot, "s0002")
    page = window.measure_page
    qtbot.waitUntil(page.retry_solution.isVisible)

    page.retry_solution.click()

    qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.solution.identity == "second")


def test_previous_width_stays_visible_until_the_new_fit_is_ready(measured, qtbot, monkeypatch):
    window, _, _ = measured
    page = window.measure_page
    page.choose_stage(MeasureStage.BUILD)
    begin, release = Event(), Event()
    original = face_details.refit_after_switch

    def pause(project, identity, previous, **arguments):
        begin.set()
        assert release.wait(10)
        return original(project, identity, previous, **arguments)

    monkeypatch.setattr(face_details, "refit_after_switch", pause)
    try:
        window.set_workspace("register")
        panes = window.register_panes
        panes.tabs.setCurrentWidget(panes.solutions_tab.page)
        panes.solutions_tab.radios["s0002"].click()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
        window.set_workspace("measure")
        qtbot.waitUntil(begin.is_set)
        assert page.assembly.retained
        assert page.assembly.dimensions.table.rowCount() == 1
        assert not page.assembly.dimensions.table.isEnabled()
    finally:
        release.set()
    qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.solution.identity == "second")


def test_current_solution_heading_names_the_previous_one(measured, qtbot):
    window, _, _ = measured

    _select(window, qtbot, "s0002", "second")

    assert "(was Reference)" in window.solution_label.text()


def test_new_findings_open_inspect_for_the_selected_solution(measured, qtbot, monkeypatch):
    from cloudet.gui.measure import inspection_operations
    from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind

    window, _, _ = measured
    page = window.measure_page
    page.choose_stage(MeasureStage.BUILD)
    issue = InspectionIssue(IssueKind.SCAN, ("left",), "scan", .2, .004)

    def inspect(_root, record, *_args, **_kwargs):
        return InspectionResult((issue,)) if record.solution.identity == "second" else InspectionResult()

    monkeypatch.setattr(inspection_operations, "inspect_faces", inspect)
    _select(window, qtbot, "s0002", "second")

    qtbot.waitUntil(lambda: page.stage is MeasureStage.INSPECT)
    assert page.inspection.target.issue == issue


def test_a_second_switch_uses_the_last_displayed_result(measured, qtbot, monkeypatch):
    window, _, _ = measured
    page = window.measure_page
    started, release = Event(), Event()
    refit = face_details.refit_after_switch

    def hold_second(project, identity, previous, **arguments):
        if identity == "second":
            started.set()
            assert release.wait(10)
            return None
        return refit(project, identity, previous, **arguments)

    monkeypatch.setattr(face_details, "refit_after_switch", hold_second)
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
    page.choose_stage(MeasureStage.BUILD)
    comparison = page.assembly.build.comparison
    qtbot.waitUntil(lambda: comparison.table.rowCount() > 1)

    assert comparison.table.item(1, 3).text() == "+2000.0 µm"
