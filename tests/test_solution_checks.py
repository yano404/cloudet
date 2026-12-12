from __future__ import annotations

import json
import pytest

pytest.importorskip("open3d")

from support import read_project_json
from window_actions import wait_for_result
from adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls


@pytest.mark.rendering
def test_check_of_a_run_is_saved_with_it_and_changes_no_solution(qtbot, adjusted, qapp):
    from cloudet.data.registration_files import transforms_path
    from cloudet.data.checks import leave_one_out_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    rid = adjust_and_save(w, qtbot, "base")
    kept = transforms_path(w.project_state.view.root, rid).read_bytes()
    assert w.registration.check_target() == rid and w.register_panes.summary.buttons["Check"].isEnabled()
    w.registration.check()
    assert w.statusBar().currentMessage() == "Checking the solution …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=120_000)
    identity = json.loads(kept)["body"]["adjustment_id"]
    doc = read_project_json(leave_one_out_path(w.project_state.view.root, identity))
    assert doc["adjustment_id"] == identity and doc["edges"]
    assert transforms_path(w.project_state.view.root).read_bytes() == before
    assert transforms_path(w.project_state.view.root, rid).read_bytes() == kept
    active_identity = json.loads(before)["body"]["adjustment_id"]
    assert not leave_one_out_path(w.project_state.view.root, active_identity).exists()


@pytest.mark.rendering
def test_check_stays_with_the_solution_after_switching(qtbot, adjusted, project):
    from cloudet.data.checks import leave_one_out_path
    from cloudet.data.registration_files import load_registration
    from cloudet.gui.window import ProjectWindow

    previous = adjust_and_save(adjusted, qtbot, "Previous")
    checked = adjust_and_save(adjusted, qtbot, "Checked")
    adjusted.register_panes.solutions_tab.radios[checked].click()
    adjusted.close()

    window = ProjectWindow(project)
    window.actions.raise_errors = True
    try:
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
        assert window.registration.check_target() == ""
        window.register_panes.summary.buttons["Check"].click()
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=120_000)
        identity = load_registration(project)["adjustment_id"]
        path = leave_one_out_path(project, identity)
        saved = path.read_bytes()

        observations = window.register_panes.table

        def exact_tooltips():
            table = observations.table
            return {table.item(row, observations.P).toolTip() for row in range(table.rowCount())
                    if "recalculated" in table.item(row, observations.P).toolTip()}

        assert exact_tooltips()
        solutions = window.register_panes.solutions_tab
        window.register_panes.tabs.setCurrentWidget(solutions.page)
        solutions.radios[previous].click()
        assert path.read_bytes() == saved
        assert not exact_tooltips()
        solutions.radios[checked].click()
        assert path.read_bytes() == saved
        assert exact_tooltips()
    finally:
        window.close()
