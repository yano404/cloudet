from __future__ import annotations

from dataclasses import replace
from threading import Event
import numpy as np
import pytest

from cloudet.gui.register.summary import single_tests

pytest.importorskip("open3d")

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextDocument

from cloudet.data.cache_paths import registration_points_paths
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import DevicePosition, load_scans, resolve_cloud_path
from cloudet.data.settings import load_settings
from cloudet.gui.common.jobs import JobName
from cloudet.gui.register import precheck_control
from cloudet.register.precheck import precheck
from cloudet.register.results import adjust_project
from tests.support.overlap_testbed import OVERLAP_SETTINGS
from tests.support.register_testbed import open_window
from tests.support.window_actions import wait_for_result
from tests.support.adjustment_window_testbed import project, qapp, walls, window


@pytest.fixture
def precheck_with_overlaps(project):
    return precheck(project, load_settings(project).registration)


def test_precheck_explains_scan_connection(precheck_with_overlaps):
    """Precheck reports each scans connection."""
    result = precheck_with_overlaps
    assert result.ok and {row.scan for row in result.scans} == {"a", "b", "c"}
    rows = {row.scan: row for row in result.scans}
    assert rows["a"].world == "the reference (fixed)" and rows["a"].t_std_um is None
    assert rows["b"].world == "via a" and rows["b"].links == {"overlaps": ["a", "c"]}
    assert rows["b"].t_std_um > 0 and rows["b"].t_dir


def test_precheck_shows_three_overlap_sigmas(precheck_with_overlaps):
    """Precheck reports three sigmas for each overlap."""
    overlaps = precheck_with_overlaps.overlaps
    assert len(overlaps) == 3 and all(len(overlap.sigmas_um) == 3 for overlap in overlaps)


def test_precheck_stops_if_scans_disconnect(project):
    """Precheck stops when scans have no connection."""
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
def test_overlap_toggle_is_saved(window_with_overlaps_turned_off):
    """Switching off overlaps saves the setting."""
    root = window_with_overlaps_turned_off.project_state.view.root
    assert load_settings(root).registration.use_edges is False


@pytest.mark.rendering
def test_icp_off_blocks_disconnected_adjust(window_with_overlaps_turned_off):
    """Switching off overlaps stops adjust for disconnected scans."""
    panes = window_with_overlaps_turned_off.register_panes
    assert not panes.precheck.result.ok and set(panes.precheck.result.undetermined) == {"b", "c"}
    button = panes.summary.buttons["Adjust"]
    assert not button.isEnabled()
    assert "not linked" in button.toolTip()


@pytest.mark.rendering
def test_reenabling_icp_unlocks_adjust(qtbot, window_with_overlaps_turned_off):
    """Switching overlaps back on enables adjust."""
    window = window_with_overlaps_turned_off
    panes = window.register_panes
    panes.summary.boxes["use_edges"].setChecked(True)
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert panes.precheck.result.ok and panes.summary.buttons["Adjust"].isEnabled()


@pytest.mark.rendering
def test_exclusion_reruns_precheck(qtbot, window, qapp):
    """Leaving overlaps out runs the precheck again."""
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
def test_window_adjust_matches_calculation(window_with_pending_adjustment):
    """Window adjust matches the current calculation."""
    state = window_with_pending_adjustment.project_state.view
    pending = state.pending.result.adjustment
    reference = adjust_project(state.root, load_settings(state.root).registration, save=False).adjustment
    for scan, transform in reference.transforms.items():
        np.testing.assert_array_equal(pending.transforms[scan], transform)
    assert {kind: values.weight_scale for kind, values in pending.classes.items()} == {
        kind: values.weight_scale for kind, values in reference.classes.items()}


@pytest.mark.rendering
def test_undo_marks_the_pending_fit_stale(window, qtbot):
    panes = window.register_panes
    window.guard(lambda: panes.scans_tab.exclude(("a", "b"), "independent third overlap"), workspace="register")
    wait_for_result(qtbot, lambda: panes.summary.buttons["Adjust"].isEnabled() and not window.job_queue.active)
    panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: window.project_state.view.pending is not None and not window.job_queue.active)

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    assert "Inputs changed since this Adjust" in panes.summary.solution.text()


@pytest.mark.rendering
def test_return_updates_adjustment_summary(window, qtbot):
    """Returning to register updates the adjustment summary."""
    panes = window.register_panes
    previous = panes.summary.solution.text()
    panes.summary.buttons["Adjust"].click()
    window.set_workspace("mark")
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert panes.summary.solution.text() == previous

    window.set_workspace("register")
    assert "adjusted, not saved" in panes.summary.solution.text()


@pytest.mark.rendering
def test_return_shows_waiting_failure(window, qtbot, monkeypatch, ui_errors):
    """Returning to register displays a waiting precheck failure."""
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
def test_pending_result_is_not_published(window_with_pending_adjustment):
    """Adjust does not publish the pending result."""
    state = window_with_pending_adjustment.project_state.view
    assert not transforms_path(state.root).exists()
    assert state.pending.versions["scans"]["sha256"]


@pytest.mark.rendering
def test_pending_fit_is_labelled_unsaved(window_with_pending_adjustment):
    """The pending fit is labelled as unsaved."""
    panes = window_with_pending_adjustment.register_panes
    assert "adjusted, not saved" in panes.summary.solution.text()
    assert "adjusted, not saved · residuals of the fit" in panes.table.table.horizontalHeader().toolTip()


@pytest.mark.rendering
def test_pending_fit_shows_uncertainty(window_with_pending_adjustment):
    """Pending fit has the uncertainty summary."""
    summary = window_with_pending_adjustment.register_panes.summary
    overall = summary.cards["overall_fit"].text()
    assert "OVERALL FIT" in overall and "χ²/dof" in overall
    assert "largest uncertainty" in overall and "µm</td></tr>" in overall
    assert ("below p 0.01" in summary.cards["findings"].text()
            or "No solution yet" in summary.cards["findings"].text())


@pytest.mark.rendering
def test_unsaved_fit_names_previous_inputs(qtbot, window):
    """Unsaved adjust identifies its previous use settings."""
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
def test_adjust_status_lists_used_inputs(qtbot, window):
    """Adjust status names the observations actually used."""
    window.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    assert window.statusBar().currentMessage() == "Adjusted (not saved) · 3 scans · ICP edges"


@pytest.mark.rendering
def test_card_explains_missing_icp_points(qtbot, project):
    """Overlap card explains missing icp points."""
    from cloudet.gui.window import ProjectWindow

    points, _ = registration_points_paths(project, "a", OVERLAP_SETTINGS.voxel_mm)
    points.unlink()
    window = ProjectWindow(project)
    window.actions.raise_errors = True
    try:
        panes = window.register_panes
        panes.tabs.setCurrentWidget(panes.scans_tab.page)
        panes.select_overlap(("a", "b"))
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

        text = panes.scans_tab.overlap_card.details.summary.text()
        assert "Compute overlaps" in text
        assert "0 of 0" not in text
    finally:
        window.close()



@pytest.mark.rendering
def test_card_prefers_unreadable_scan(qtbot, project):
    scans = load_scans(project)
    with open_window(qtbot, project) as window:
        panes = window.register_panes
        panes.tabs.setCurrentWidget(panes.scans_tab.page)
        resolve_cloud_path(project, scans.get("b")).write_bytes(b"Invalid PLY\n")
        points, _ = registration_points_paths(project, "a", OVERLAP_SETTINGS.voxel_mm)
        points.unlink()

        panes.select_overlap(("a", "b"))
        wait_for_result(qtbot, lambda: not window.job_queue.active)

        message = "The point cloud for b could not be read."
        assert message in panes.scans_tab.overlap_card.details.summary.text()
        assert message in window.status_message(workspace="register")


@pytest.mark.rendering
def test_precheck_uses_main_pane(qtbot, window, qapp):
    """The precheck table is shown in the middle."""
    w = window
    w.register_panes.summary.buttons["Pre-check"].click()
    assert w.statusBar().currentMessage() == "Pre-check: running …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.precheck_dock.isVisibleTo(w) and not w.register_panes.precheck_dock.property("stale")
    t = w.register_panes.precheck_view.table
    cells = [t.model().index(i, 0).data() for i in range(t.model().rowCount())]
    assert set(cells[:3]) == {"a", "b", "c"} and cells[2] == "a" and "overlaps" in cells  # largest 1σ first
    assert t.model().headerData(1, Qt.Horizontal) == "uncertainty (µm)" and t.model().index(2, 1).data() == ""  # fixed: none
    assert "1σ with the prior σ (before VCE)" in w.register_panes.precheck_view.head.toolTip()
    assert "Adjust can run" in w.register_panes.precheck_view.head.text()
    i = cells.index("a–b")
    assert t.model().index(i, 4).data().startswith(("holds: normal of face A", "1 face ("))


@pytest.mark.rendering
def test_automatic_check_keeps_save_notice(window, qtbot):
    window.status("Cone use saved", workspace="register")
    window.register_panes.precheck.after_reload()
    wait_for_result(qtbot, lambda: not window.job_queue.active)

    assert window.status_message(workspace="register") == "Cone use saved"


@pytest.mark.rendering
def test_automatic_failure_keeps_notice(window, qtbot, monkeypatch, ui_errors):
    started, release = Event(), Event()
    panes = window.register_panes

    def fail_check(*_args, **_kwargs):
        started.set()
        assert release.wait(10)
        raise ValueError("invalid network input")

    monkeypatch.setattr(precheck_control, "precheck", fail_check)
    window.status_line.clear()
    panes.precheck.after_reload()
    try:
        wait_for_result(qtbot, started.is_set)
        window.status("Cone use restored", workspace="register")
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active)
    ui_errors.expect(JobName.PRECHECK.value, ValueError)

    assert window.status_message(workspace="register") == "Cone use restored"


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


@pytest.fixture
def tested_solution():
    return {"observations": [{"scan": "scan_8", "marker": "T27", "kind": "cone", "test": {"p": 0.006, "dof": 3}},
                             {"scan": "scan_8", "marker": "S1", "kind": "sticker", "test": {"p": 0.5, "dof": 3}}],
            "photogrammetry": {"points": [{"name": "P17", "test": {"p": 0.03, "dof": 3}}]},
            "edges": [{"source": "scan_8", "target": "scan_11", "used": True, "test": {"p": 3e-4, "dof": 6}}],
            "classes": {"markers": {"chi2": 10.0, "redundancy": 9.0, "weight_scale": 1.0}},
            "scans": {"scan_4": {"translation_std_max_mm": 0.214}, "scan_2": {"translation_std_max_mm": 0.04}},
            "params": {"variance_components": True}}


def test_findings_list_the_single_tests_by_p(tested_solution):
    assert [test.what for test in single_tests(tested_solution)] == ["8–11", "T27 in scan_8", "P17", "S1 in scan_8"]


@pytest.mark.rendering
def test_biggest_errors_use_position_names(window, monkeypatch, tested_solution):
    tested_solution["device_positions"] = {"scan_4": "pos-4", "scan_2": "pos-2"}
    positions = DevicePosition("pos-4", "位置 4"), DevicePosition("pos-2", "2")
    window.project_state.update(scans=replace(window.project_state.view.scans, positions=positions))
    monkeypatch.setattr(window.files, "shown_doc", lambda: (tested_solution, "solution fitted"))

    panel = window.register_panes.summary
    panel.fill()
    rendered = QTextDocument()
    rendered.setHtml(panel.cards["overall_fit"].text())
    lines = rendered.toPlainText().splitlines()

    assert "χ²/dof 1.111, p " in "\n".join(lines)
    detail = [line.replace("\N{NO-BREAK SPACE}", " ") for line in lines if line]
    assert detail[-4:] == ["位置 4", "214 µm", "2", "40 µm"]


@pytest.mark.rendering
def test_settings_keep_other_windows_edits(window, qapp):
    """The settings row keeps what the other window changed."""
    from dataclasses import replace as dc_replace

    from cloudet.data.settings import load_settings, save_settings

    w = window
    s = load_settings(w.project_state.view.root)  # another window changes a setting this window has not read
    save_settings(w.project_state.view.root, dc_replace(s, registration=dc_replace(s.registration, voxel_mm=5.0,
                                                                        use_cones=False)))
    w.register_panes.summary.boxes["hold_photogrammetry"].setChecked(True)
    got = load_settings(w.project_state.view.root).registration
    assert got.hold_photogrammetry is True and got.voxel_mm == 5.0 and got.use_cones is False


def test_p_summary_omits_failed_refits():
    failed = {"refit_state": "unsolvable", "exact": False}
    document = {"observations": [{"scan": "a", "marker": "cone", "test": failed}],
                "photogrammetry": {"points": [{"name": "photo", "test": failed}]},
                "edges": [{"source": "a", "target": "b", "used": True, "test": failed}]}
    assert single_tests(document) == []
