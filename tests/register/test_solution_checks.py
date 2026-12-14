from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("open3d")

from PySide6.QtCore import Qt

from cloudet.core.se3 import translate
from cloudet.data.checks import leave_one_out_path
from cloudet.data.formats import CHECK
from cloudet.data.markers import MarkerSet, Observation
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.records import read_record
from cloudet.data.scans import Scan, ScanSet
from cloudet.data.settings import RegistrationParams
from cloudet.register.adjust import PairEdge
from cloudet.register.adjustment_inputs import AdjustmentInputs
from cloudet.register.check_refits import CheckRefits, testable_observations as candidate_observations
from tests.support.project_records import read_project_json
from tests.support.window_actions import wait_for_result
from tests.support.adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls


@pytest.fixture
def fixed_overlap():
    scans = ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply", fixed=True)])
    edge = PairEdge("a", "b", translate([1.0, 0.0, 0.0]), np.eye(6) / 0.1**2)
    inputs = AdjustmentInputs(scans, None, [edge], None, None, {}, ())
    params = RegistrationParams(variance_components=False)
    return inputs, params, inputs.adjust(params)


def test_two_fixed_poses_have_overlap_p(fixed_overlap):
    """Fixed poses independently predict the measured overlap."""
    _, _, adjustment = fixed_overlap
    residual, = adjustment.edges

    assert residual.test.chi2 == pytest.approx(100.0)
    assert residual.test.dof == 6
    assert residual.test.p == pytest.approx(2.5093e-19, rel=1e-4, abs=0)


def test_exact_includes_fixed_overlap(fixed_overlap):
    """An overlap between fixed scans can be left out and tested."""
    inputs, params, adjustment = fixed_overlap
    omission, = candidate_observations(inputs, adjustment, ("edges",))
    refits = CheckRefits.from_adjustment(inputs, params, adjustment)

    outcome = refits.evaluate(omission, lambda: False)

    assert outcome.test == adjustment.edges[0].test


@pytest.fixture
def checked_saved_run(qtbot, adjusted, qapp):
    from cloudet.data.registration_files import transforms_path

    window = adjusted
    root = window.project_state.view.root
    original = transforms_path(root).read_bytes()
    run = adjust_and_save(window, qtbot, "base")
    kept = transforms_path(root, run).read_bytes()
    assert window.registration.check_target() == run
    assert window.register_panes.summary.buttons["Check"].isEnabled()
    window.register_panes.summary.buttons["Check"].click()
    assert window.statusBar().currentMessage() == "Checking the solution …"
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=120_000)
    return window, root, run, original, kept


@pytest.mark.rendering
def test_check_is_saved_for_selected_run(checked_saved_run):
    _, root, _, original, kept = checked_saved_run
    identity = json.loads(kept)["body"]["adjustment_id"]
    document = read_project_json(leave_one_out_path(root, identity))
    assert document["adjustment_id"] == identity and document["edges"]
    active_identity = json.loads(original)["body"]["adjustment_id"]
    assert not leave_one_out_path(root, active_identity).exists()


@pytest.mark.rendering
def test_saved_check_cites_its_operation(checked_saved_run):
    _, root, _, _, kept = checked_saved_run
    adjustment = json.loads(kept)["body"]["adjustment_id"]
    action = read_operation_history(root).operations[-1]
    assert action.kind == "register.check"
    assert any(entry.get("operation") == action.identity
               for entry in read_record(leave_one_out_path(root, adjustment), CHECK)["inputs"])


@pytest.mark.rendering
def test_check_keeps_saved_transforms(checked_saved_run):
    from cloudet.data.registration_files import transforms_path

    _, root, run, original, kept = checked_saved_run
    assert transforms_path(root).read_bytes() == original
    assert transforms_path(root, run).read_bytes() == kept


def _observation_tooltips(table, column):
    model = table.model()
    return [model.index(row, column).data(Qt.ToolTipRole) for row in range(model.rowCount())]


@pytest.mark.rendering
def test_check_discloses_approximation(checked_saved_run):
    """Check discloses approximate probabilities."""
    window, *_ = checked_saved_run
    observations = window.register_panes.table
    table = observations.table
    tooltips = _observation_tooltips(table, observations.P)
    assert any("Approximate Check" in tip for tip in tooltips)


@pytest.mark.rendering
def test_completion_summarizes_observations(checked_saved_run):
    """Check completion summarizes observations in the status."""
    window, *_ = checked_saved_run
    bar = window.statusBar()

    assert bar.currentMessage().startswith("Check: ") and " below p " in bar.currentMessage()
    assert "checked by refitting" in bar.toolTip()
    assert "leave_one_out" not in bar.currentMessage()


@pytest.mark.rendering
def test_check_follows_its_solution(qtbot, adjusted, project):
    """Check stays with the solution after switching."""
    from cloudet.cli import main
    from cloudet.data.checks import leave_one_out_path
    from cloudet.data.registration_files import load_registration
    from cloudet.gui.window import ProjectWindow

    previous = adjust_and_save(adjusted, qtbot, "Previous")
    checked = adjust_and_save(adjusted, qtbot, "Checked")
    adjusted.register_panes.solutions_tab.radios[checked].click()
    wait_for_result(qtbot, lambda: not adjusted.job_queue.sequence.busy)
    adjusted.close()
    assert main(["register", str(project), "--check"]) == 0

    window = ProjectWindow(project)
    window.actions.raise_errors = True
    try:
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
        assert window.registration.check_target() == ""
        identity = load_registration(project)["adjustment_id"]
        path = leave_one_out_path(project, identity)
        saved = path.read_bytes()

        observations = window.register_panes.table

        def exact_tooltips():
            return {tip for tip in _observation_tooltips(observations.table, observations.P) if "recalculated" in tip}

        assert exact_tooltips()
        solutions = window.register_panes.solutions_tab
        window.register_panes.tabs.setCurrentWidget(solutions.page)
        solutions.radios[previous].click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert path.read_bytes() == saved
        assert not exact_tooltips()
        solutions.radios[checked].click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert path.read_bytes() == saved
        assert exact_tooltips()
    finally:
        window.close()


@pytest.mark.rendering
def test_check_keeps_exact_cli_probabilities(qtbot, adjusted, project):
    """Exact probabilities from the command line survive check."""
    from cloudet.cli import main
    from cloudet.data.checks import check_for_adjustment
    from cloudet.data.registration_files import load_registration
    from cloudet.gui.window import ProjectWindow

    adjusted.close()
    assert main(["register", str(project), "--check"]) == 0
    identity = load_registration(project)["adjustment_id"]
    before = check_for_adjustment(project, identity)
    sections = ("edges", "observations", "photogrammetry")
    tested = [value for section in sections for value in before[section].values()]
    assert any(value["exact"] for value in tested)
    assert all(value["exact"] or "p" not in value for value in tested)

    window = ProjectWindow(project)
    window.actions.raise_errors = True
    try:
        wait_for_result(qtbot, lambda: window.register_panes.summary.buttons["Check"].isEnabled())
        window.register_panes.summary.buttons["Check"].click()
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
        after = check_for_adjustment(project, identity)
        assert {section: after[section] for section in sections} == {section: before[section] for section in sections}
    finally:
        window.close()


@pytest.mark.rendering
def test_registration_has_one_check_command(adjusted):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QToolButton

    panel = adjusted.register_panes.summary
    assert panel.buttons["Check"].isEnabled()
    assert not any("check" in action.text().lower() for action in panel.widget.findChildren(QAction))
    assert not any(button.menu() for button in panel.widget.findChildren(QToolButton))


def test_refits_each_repeated_reading():
    scans = ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply", fixed=True)])
    cones = MarkerSet([Observation("a", "T1", (0, 0, 0)), Observation("a", "T1", (0, 0, 3)),
                       Observation("b", "T1", (0, 0, 1))], sigma_mm=1.0)
    inputs = AdjustmentInputs(scans, cones, [], None, None, {}, ())
    params = RegistrationParams(variance_components=False)
    adjustment = inputs.adjust(params)
    refits = CheckRefits.from_adjustment(inputs, params, adjustment)
    first, second, _ = candidate_observations(inputs, adjustment, ("cones",))

    assert first.key != second.key
    assert refits.evaluate(first, lambda: False).test.chi2 == pytest.approx(8 / 3)
    assert refits.evaluate(second, lambda: False).test.chi2 == pytest.approx(25 / 6)
