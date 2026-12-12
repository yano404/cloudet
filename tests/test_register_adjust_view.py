from __future__ import annotations

from cloudet.gui.common.jobs import JobName
from dataclasses import replace
import numpy as np
import pytest

pytest.importorskip("open3d")

from overlap_testbed import OVERLAP_SETTINGS
from window_actions import wait_for_result
from adjustment_window_testbed import project, qapp, walls, window


def test_precheck_says_how_each_scan_is_tied_and_stops_on_an_undetermined_one(project):
    from cloudet.data.settings import load_settings
    from cloudet.register.precheck import precheck

    params = load_settings(project).registration
    pc = precheck(project, params)
    assert pc.ok and {r.scan for r in pc.scans} == {"a", "b", "c"}
    rows = {r.scan: r for r in pc.scans}
    assert rows["a"].world == "the reference (fixed)" and rows["a"].t_std_um is None
    assert rows["b"].world == "via a" and rows["b"].links == {"overlaps": ["a", "c"]}
    assert rows["b"].t_std_um > 0 and rows["b"].t_dir
    assert len(pc.overlaps) == 3 and all(len(o.sigmas_um) == 3 for o in pc.overlaps)
    off = precheck(project, replace(params, use_edges=False))
    assert not off.ok and set(off.undetermined) == {"b", "c"} and "not linked" in off.reason


@pytest.mark.rendering
def test_positions_explains_stale_icp(window):
    params = window.project_state.view.settings.registration
    edited = replace(window.project_state.view.settings, registration=replace(params, voxel_mm=params.voxel_mm + 1))
    window.project_state.update(settings=edited)
    window.register_panes.scans_tab.refresh()
    assert "ICP settings have changed. Run Compute overlaps." in window.register_panes.scans_tab.summary.text()


@pytest.mark.rendering
def test_turning_the_overlaps_off_runs_the_precheck_again_and_stops_adjust(qtbot, window, qapp):
    from cloudet.data.settings import load_settings

    w = window
    assert w.register_panes.precheck.result.ok and w.register_panes.summary.buttons["Adjust"].isEnabled()
    w.register_panes.summary.boxes["use_edges"].setChecked(False)  # the settings row
    assert load_settings(w.project_state.view.root).registration.use_edges is False  # saved in the project's settings
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert not w.register_panes.precheck.result.ok and set(w.register_panes.precheck.result.undetermined) == {"b", "c"}
    assert not w.register_panes.summary.buttons["Adjust"].isEnabled()
    assert "not linked" in w.register_panes.summary.buttons["Adjust"].toolTip()
    w.register_panes.summary.boxes["use_edges"].setChecked(True)
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.precheck.result.ok and w.register_panes.summary.buttons["Adjust"].isEnabled()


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


@pytest.mark.rendering
def test_adjust_in_the_window_is_the_current_computation_and_saves_nothing(qtbot, window, qapp):
    from cloudet.data.settings import load_settings
    from cloudet.data.registration_files import transforms_path
    from cloudet.register.results import adjust_project

    w = window
    assert not transforms_path(w.project_state.view.root).exists()
    w.register_panes.summary.buttons["Adjust"].click()
    assert w.registration.busy()  # off the UI thread
    assert w.statusBar().currentMessage() == "Adjusting …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    pending = w.project_state.view.pending
    ref = adjust_project(w.project_state.view.root, load_settings(w.project_state.view.root).registration, save=False)
    for s, T in ref.adjustment.transforms.items():
        np.testing.assert_array_equal(pending.result.adjustment.transforms[s], T)
    assert {k: c.weight_scale for k, c in pending.result.adjustment.classes.items()} == \
        {k: c.weight_scale for k, c in ref.adjustment.classes.items()}
    assert not transforms_path(w.project_state.view.root).exists()  # nothing saved by Adjust
    assert "adjusted, not saved" in w.register_panes.summary.solution.text()
    overall = w.register_panes.summary.cards["overall_fit"].text()
    assert "OVERALL FIT" in overall and "χ²/dof" in overall
    assert "largest error (1σ)" in overall and "µm</td></tr>" in overall
    assert ("below p 0.01" in w.register_panes.summary.cards["findings"].text()
            or "No solution yet" in w.register_panes.summary.cards["findings"].text())
    assert "adjusted, not saved · residuals of the fit" in w.register_panes.table.table.horizontalHeader().toolTip()
    assert pending.versions["scans"]["sha256"]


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
def test_closing_during_adjust_waits_for_it(qtbot, qapp, project):
    from cloudet.gui.window import ProjectWindow

    w = ProjectWindow(project)
    w.actions.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.register_panes.precheck.result is not None, timeout=60_000)
    w.registration.adjust()
    job = w.job_queue.active[JobName.ADJUST]
    w.close()  # asks it to stop and waits: no thread destroyed while running
    assert job.isFinished() and w.project_state.view.pending is None  # its result is not wanted any more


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
    s = load_settings(w.project_state.view.root)  # the old window saves another setting; this window has not read it
    save_settings(w.project_state.view.root, dc_replace(s, registration=dc_replace(s.registration, voxel_mm=5.0,
                                                                        use_cones=False)))
    w.register_panes.summary.boxes["hold_photogrammetry"].setChecked(True)
    got = load_settings(w.project_state.view.root).registration
    assert got.hold_photogrammetry is True and got.voxel_mm == 5.0 and got.use_cones is False
