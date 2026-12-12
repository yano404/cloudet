from __future__ import annotations

from dataclasses import replace
from threading import Event
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.registration_files import transforms_path
from cloudet.data.settings import load_settings
from cloudet.gui.common.jobs import JobName
from cloudet.register.precheck import precheck
from cloudet.register.results import adjust_project
from overlap_testbed import OVERLAP_SETTINGS
from window_actions import wait_for_result
from adjustment_window_testbed import project, qapp, walls, window


@pytest.fixture
def precheck_with_overlaps(project):
    return precheck(project, load_settings(project).registration)


def test_precheck_reports_each_scans_connection(precheck_with_overlaps):
    result = precheck_with_overlaps
    assert result.ok and {row.scan for row in result.scans} == {"a", "b", "c"}
    rows = {row.scan: row for row in result.scans}
    assert rows["a"].world == "the reference (fixed)" and rows["a"].t_std_um is None
    assert rows["b"].world == "via a" and rows["b"].links == {"overlaps": ["a", "c"]}
    assert rows["b"].t_std_um > 0 and rows["b"].t_dir


def test_precheck_reports_three_sigmas_for_each_overlap(precheck_with_overlaps):
    overlaps = precheck_with_overlaps.overlaps
    assert len(overlaps) == 3 and all(len(overlap.sigmas_um) == 3 for overlap in overlaps)


def test_precheck_stops_when_scans_have_no_connection(project):
    params = load_settings(project).registration
    result = precheck(project, replace(params, use_edges=False))
    assert not result.ok and set(result.undetermined) == {"b", "c"} and "not linked" in result.reason


@pytest.mark.rendering
def test_positions_explains_stale_icp(window):
    params = window.project_state.view.settings.registration
    edited = replace(window.project_state.view.settings, registration=replace(params, voxel_mm=params.voxel_mm + 1))
    window.project_state.update(settings=edited)
    window.register_panes.scans_tab.refresh()
    assert "ICP settings have changed. Run Compute overlaps." in window.register_panes.scans_tab.summary.text()


@pytest.fixture
def window_with_overlaps_turned_off(qtbot, window):
    panes = window.register_panes
    assert panes.precheck.result.ok and panes.summary.buttons["Adjust"].isEnabled()
    panes.summary.boxes["use_edges"].setChecked(False)
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    return window


@pytest.mark.rendering
def test_switching_off_overlaps_saves_the_setting(window_with_overlaps_turned_off):
    root = window_with_overlaps_turned_off.project_state.view.root
    assert load_settings(root).registration.use_edges is False


@pytest.mark.rendering
def test_switching_off_overlaps_stops_adjust_for_disconnected_scans(window_with_overlaps_turned_off):
    panes = window_with_overlaps_turned_off.register_panes
    assert not panes.precheck.result.ok and set(panes.precheck.result.undetermined) == {"b", "c"}
    button = panes.summary.buttons["Adjust"]
    assert not button.isEnabled()
    assert "not linked" in button.toolTip()


@pytest.mark.rendering
def test_switching_overlaps_back_on_enables_adjust(qtbot, window_with_overlaps_turned_off):
    window = window_with_overlaps_turned_off
    panes = window.register_panes
    panes.summary.boxes["use_edges"].setChecked(True)
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert panes.precheck.result.ok and panes.summary.buttons["Adjust"].isEnabled()


@pytest.mark.rendering
def test_leaving_overlaps_out_runs_the_precheck_again(qtbot, window, qapp):
    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    w.register_panes.scans_tab.exclude(("a", "b"), "test: left out")
    w.register_panes.scans_tab.exclude(("a", "c"), "test: left out")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    assert not w.register_panes.precheck.result.ok and set(w.register_panes.precheck.result.undetermined) == {"b", "c"}
    assert not w.register_panes.summary.buttons["Adjust"].isEnabled()
    w.register_panes.scans_tab.include(("a", "c"))
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    assert w.register_panes.precheck.result.ok


@pytest.fixture
def window_with_pending_adjustment(qtbot, window):
    assert not transforms_path(window.project_state.view.root).exists()
    window.register_panes.summary.buttons["Adjust"].click()
    assert window.registration.busy()
    assert window.statusBar().currentMessage() == "Adjusting …"
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    return window


@pytest.mark.rendering
def test_window_adjust_matches_the_current_calculation(window_with_pending_adjustment):
    state = window_with_pending_adjustment.project_state.view
    pending = state.pending.result.adjustment
    reference = adjust_project(state.root, load_settings(state.root).registration, save=False).adjustment
    for scan, transform in reference.transforms.items():
        np.testing.assert_array_equal(pending.transforms[scan], transform)
    assert {kind: values.weight_scale for kind, values in pending.classes.items()} == {
        kind: values.weight_scale for kind, values in reference.classes.items()}


@pytest.mark.rendering
def test_returning_to_register_updates_the_adjustment_summary(window, qtbot):
    panes = window.register_panes
    previous = panes.summary.solution.text()
    panes.summary.buttons["Adjust"].click()
    window.set_workspace("mark")
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert panes.summary.solution.text() == previous

    window.set_workspace("register")
    assert "adjusted, not saved" in panes.summary.solution.text()


@pytest.mark.rendering
def test_returning_to_register_displays_a_waiting_precheck_failure(window, qtbot, monkeypatch, ui_errors):
    from cloudet.gui.register import precheck_control

    panes = window.register_panes
    may_retry = Event()
    attempts = []
    window.actions.raise_errors = False

    def fail_once(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("observations could not be read")
        assert may_retry.wait(10)
        return precheck(*args, **kwargs)

    monkeypatch.setattr(precheck_control, "precheck", fail_once)
    window.set_workspace("mark")
    panes.precheck.after_reload()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    ui_errors.expect(JobName.PRECHECK.value, ValueError)
    assert "observations could not be read" not in panes.summary.precheck_line.text()

    try:
        window.set_workspace("register")
        assert "observations could not be read" in panes.summary.precheck_line.text()
    finally:
        may_retry.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)


@pytest.mark.rendering
def test_adjust_does_not_publish_the_pending_result(window_with_pending_adjustment):
    state = window_with_pending_adjustment.project_state.view
    assert not transforms_path(state.root).exists()
    assert state.pending.versions["scans"]["sha256"]


@pytest.mark.rendering
def test_the_pending_fit_is_labelled_as_unsaved(window_with_pending_adjustment):
    panes = window_with_pending_adjustment.register_panes
    assert "adjusted, not saved" in panes.summary.solution.text()
    assert "adjusted, not saved · residuals of the fit" in panes.table.table.horizontalHeader().toolTip()


@pytest.mark.rendering
def test_pending_fit_has_the_uncertainty_summary(window_with_pending_adjustment):
    summary = window_with_pending_adjustment.register_panes.summary
    overall = summary.cards["overall_fit"].text()
    assert "OVERALL FIT" in overall and "χ²/dof" in overall
    assert "largest error (1σ)" in overall and "µm</td></tr>" in overall
    assert ("below p 0.01" in summary.cards["findings"].text()
            or "No solution yet" in summary.cards["findings"].text())


@pytest.mark.rendering
def test_unsaved_adjust_identifies_its_previous_use_settings(qtbot, window):
    panel = window.register_panes.summary
    panel.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert "Settings changed" not in panel.solution.text()

    panel.boxes["use_edges"].click()
    assert "Settings changed since this Adjust" in panel.solution.text()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    panel.boxes["use_edges"].click()
    assert "Settings changed" not in panel.solution.text()


@pytest.mark.rendering
def test_adjust_status_names_the_observations_actually_used(qtbot, window):
    window.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    assert window.statusBar().currentMessage() == "Adjusted (not saved) · 3 scans · ICP edges"


@pytest.mark.rendering
def test_overlap_card_explains_missing_icp_points(qtbot, project):
    from cloudet.data.cache_paths import registration_points_paths
    from cloudet.gui.window import ProjectWindow

    points, _ = registration_points_paths(project, "a", OVERLAP_SETTINGS.voxel_mm)
    points.unlink()
    window = ProjectWindow(project)
    window.actions.raise_errors = True
    try:
        panes = window.register_panes
        panes.tabs.setCurrentWidget(panes.scans_tab.page)
        panes.scans_tab.select_overlap(("a", "b"))
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

        assert "Compute overlaps" in panes.card.text()
        assert "0 of 0" not in panes.card.text()
    finally:
        window.close()


@pytest.mark.rendering
def test_the_precheck_table_is_shown_in_the_middle(qtbot, window, qapp):
    w = window
    w.register_panes.summary.buttons["Pre-check"].click()
    assert w.statusBar().currentMessage() == "Pre-check: running …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.precheck_dock.isVisibleTo(w) and not w.register_panes.precheck_dock.property("stale")
    t = w.register_panes.precheck_view.table
    cells = [t.item(i, 0).text() for i in range(t.rowCount())]
    assert set(cells[:3]) == {"a", "b", "c"} and cells[2] == "a" and "overlaps" in cells  # largest 1σ first
    assert t.horizontalHeaderItem(1).text() == "1σ µm (prior σ)" and t.item(2, 1).text() == ""  # fixed: none
    assert "1σ with the prior σ (before VCE)" in w.register_panes.precheck_view.head.toolTip()
    assert "Adjust can run" in w.register_panes.precheck_view.head.text()
    i = cells.index("a–b")
    assert t.item(i, 4).text().startswith(("holds: normal of face A", "1 face ("))


@pytest.mark.rendering
def test_closing_during_adjust_waits_for_it(qtbot, qapp, project, monkeypatch):
    from threading import Event

    from cloudet.gui.window import ProjectWindow
    from cloudet.register import results

    started, released = Event(), Event()
    calculate = results.adjustment_with_inputs

    def delayed(*args, **kwargs):
        started.set()
        assert released.wait(10)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(results, "adjustment_with_inputs", delayed)
    window = ProjectWindow(project)
    window.actions.raise_errors = True
    wait_for_result(qtbot, lambda: not window.job_queue.active and window.register_panes.precheck.result is not None)
    window.registration.adjust()
    job = window.job_queue.active[JobName.ADJUST]
    stop = job.stop

    def stop_and_release():
        stop()
        released.set()

    monkeypatch.setattr(job, "stop", stop_and_release)
    try:
        wait_for_result(qtbot, started.is_set, timeout=5_000)
        assert window.close()
    finally:
        released.set()

    assert job.isFinished() and window.project_state.view.pending is None


def test_findings_list_the_single_tests_by_p():
    from cloudet.gui.register.summary import _overall_fit, single_tests
    from cloudet.data.scans import DevicePosition, ScanSet

    doc = {"observations": [{"scan": "scan_8", "marker": "T27", "kind": "cone", "test": {"p": 0.006, "dof": 3}},
                            {"scan": "scan_8", "marker": "S1", "kind": "sticker", "test": {"p": 0.5, "dof": 3}}],
           "photogrammetry": {"points": [{"name": "P17", "test": {"p": 0.03, "dof": 3}}]},
           "edges": [{"source": "scan_8", "target": "scan_11", "used": True, "test": {"p": 3e-4, "dof": 6}}],
           "classes": {"markers": {"chi2": 10.0, "redundancy": 9.0}},
           "scans": {"scan_4": {"translation_std_max_mm": 0.214}, "scan_2": {"translation_std_max_mm": 0.04}},
           "params": {"variance_components": True}}
    assert [t[1] for t in single_tests(doc)] == ["8–11", "T27 in scan_8", "P17", "S1 in scan_8"]
    fit, errors = _overall_fit(doc)
    assert fit.startswith("χ²/dof 1.111, p ") and errors == [("scan_4", 214), ("scan_2", 40)]
    doc["device_positions"] = {"scan_4": "pos-4", "scan_2": "pos-2"}
    scans = ScanSet(positions=(DevicePosition("pos-4", "位置 4"), DevicePosition("pos-2", "2")))
    assert _overall_fit(doc, scans=scans)[1] == [("位置 4", 214), ("2", 40)]


@pytest.mark.rendering
def test_the_settings_row_keeps_what_the_other_window_changed(window, qapp):
    from dataclasses import replace as dc_replace

    from cloudet.data.settings import load_settings, save_settings

    w = window
    s = load_settings(w.project_state.view.root)  # another window changes a setting this window has not read
    save_settings(w.project_state.view.root, dc_replace(s, registration=dc_replace(s.registration, voxel_mm=5.0,
                                                                        use_cones=False)))
    w.register_panes.summary.boxes["hold_photogrammetry"].setChecked(True)
    got = load_settings(w.project_state.view.root).registration
    assert got.hold_photogrammetry is True and got.voxel_mm == 5.0 and got.use_cones is False
