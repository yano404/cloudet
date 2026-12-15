"""Use a different active adjustment and compare with the kept measurement."""

from threading import Event

import pytest

from tests.support.window_actions import table_records
from tests.support.window_actions import choose_measure_stage
from PySide6.QtCore import Qt

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.gui.measure import face_details
from cloudet.gui.measure.assembly_comparison import AssemblyComparisonTable
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.assembly_history import AssemblyComparison, AssemblyDelta, SavedAssembly
from cloudet.data.survey.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.data.survey.editable_recipe import available_geometry, recipe_from_result
from cloudet.measure.measure_records import incompatible_assemblies, load_active_survey
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from cloudet.data.solution_catalogue import rename_solution
from cloudet.register.results import use_in_measure
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import fixed_adjustment, opposing_scans_project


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


def test_build_compares_with_the_kept_result(measured, qtbot):
    window, _, _ = measured
    _select(window, qtbot, "s0002", "second")
    window.measure_page.choose_stage(MeasureStage.BUILD)
    window.dockset.raise_("measure_build")
    comparison = window.measure_page.assembly.results.panel.comparison
    qtbot.waitUntil(lambda: comparison.table.model().rowCount() > 1)

    assert comparison.table.model().index(1, 3).data() == "+1000.0 µm"
    assert "covariance" in comparison.notice.text()


def test_current_value_without_delta(qtbot):
    table = AssemblyComparisonTable()
    qtbot.addWidget(table)
    earlier = {"assembly": {"recipe": {"faces": {"before": {}}}}}
    current = {"assembly": {"recipe": {"faces": {"after": {}}}}}
    reason = incompatible_assemblies(earlier, current)
    delta = AssemblyDelta("Width", (950.0,), (1271.25,), "mm", (), "µm", unavailable=reason)
    table.present(AssemblyComparison(
        SavedAssembly("earlier", "Reference"), SavedAssembly("current", "Revised"), (delta,), reason,
    ))
    model = table.table.model()

    assert model.headerData(1, Qt.Horizontal) == "Current value"
    assert model.index(0, 1).data() == "1,271.250 mm"
    assert model.index(0, 3).data() == "—"
    assert model.index(0, 3).data(Qt.ToolTipRole) == (
        "The saved recipes differ.\nEarlier value: 950.000 mm"
    )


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


def test_failed_switch_releases_inspection(measured, qtbot, monkeypatch):
    """Failed switch releases the inspection list."""
    window, _, _ = measured

    def refuse(*_args, **_options):
        raise CalculationRefused("The project is busy.")

    monkeypatch.setattr(face_details, "refit_after_switch", refuse)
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
    original = face_details.refit_after_switch

    def pause(project, identity, previous, **arguments):
        begin.set()
        assert release.wait(10)
        return original(project, identity, previous, **arguments)

    monkeypatch.setattr(face_details, "refit_after_switch", pause)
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
    table = page.assembly.results.panel.table
    assert sum(row.measurement for row in table_records(table)) == 1
    assert not table.isEnabled()


def test_export_uses_new_measurements(measuring_another_solution, qtbot, monkeypatch):
    """Build uses only the new measurement for export."""
    import json

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    (window, root, previous), resume = measuring_another_solution
    width = json.loads(previous.read_text())["body"]["assembly"]["measurements"][0]["value"]
    assembly = window.measure_page.assembly
    target = root / "current-geometry.json"
    monkeypatch.setattr(window.dialogs, "save_file", lambda *_: str(target))

    assert not assembly.actions.load_recipe.isEnabled()
    assert not assembly.actions.export.isEnabled()
    assembly.actions.load_recipe.click()
    assembly.actions.export.click()
    assert not target.exists()

    resume()
    qtbot.waitUntil(assembly.actions.load_recipe.isEnabled)
    window.dockset.raise_("measure_build")
    qtbot.waitUntil(assembly.results.panel.history.choices.isVisible)
    assembly.results.panel.history.choices.setCurrentIndex(0)
    table = assembly.results.panel.table
    index = next(index for index, row in enumerate(table_records(table)) if row.measurement)
    QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualRect(table.model().index(index, 0)).center())
    assert assembly.actions.export.isEnabled()
    assembly.actions.export.click()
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
    from cloudet.gui.measure import inspection_view
    from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind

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
    comparison = page.assembly.results.panel.comparison
    qtbot.waitUntil(lambda: comparison.table.model().rowCount() > 1)

    assert comparison.table.model().index(1, 3).data() == "+2000.0 µm"


def test_switch_shows_delta_in_faces(measured, qtbot):
    window, _, _ = measured
    _select(window, qtbot, "s0002", "second")
    page = window.measure_page
    comparison = page.assembly.results.panel.comparison
    qtbot.waitUntil(lambda: comparison.table.model().rowCount() > 1)

    assert page.stage is MeasureStage.FACES
    assert window.dockset.docks["measure_build"].isVisible()
    assert comparison.table.model().headerData(3, Qt.Horizontal) == "Δ from Reference"
    assert "Current value minus" in comparison.table.model().headerData(3, Qt.Horizontal, Qt.ToolTipRole)
