"""The new window, stage 2 (newgui_2) part 2: the settings of the next Adjust, Pre-check, Adjust, the summary — on a
project whose ICP overlaps and adjustment really run (three walls, three scans; test_registration_run)."""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_registration_run import PARAMS, _project  # noqa: E402


@pytest.fixture(scope="module")
def walls(tmp_path_factory):
    from cloudet.project.store import CloudetSettings, save_settings
    from cloudet.registration.edges import compute_edges

    root = _project(tmp_path_factory.mktemp("walls"))
    params = replace(PARAMS, use_photogrammetry=False)
    save_settings(root, CloudetSettings(registration=params))
    compute_edges(root, params)
    return root


@pytest.fixture
def project(walls, tmp_path):
    root = tmp_path / "p"
    shutil.copytree(walls, root)
    return root


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(qapp, cond, timeout=60.0):
    t0 = time.time()
    while not cond():
        qapp.processEvents()
        assert time.time() - t0 < timeout, "timed out"
        time.sleep(0.01)


@pytest.fixture
def window(qapp, project):
    from cloudet.app2.window import NewWindow

    w = NewWindow(project)
    w.raise_errors = True
    _wait(qapp, lambda: not w.jobs and w.precheck_result is not None)
    yield w
    w.close()


def test_precheck_says_how_each_scan_is_tied_and_stops_on_an_undetermined_one(project):
    from cloudet.project.store import load_settings
    from cloudet.registration.precheck import precheck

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


def test_turning_the_overlaps_off_runs_the_precheck_again_and_stops_adjust(window, qapp):
    from cloudet.project.store import load_settings

    w = window
    assert w.precheck_result.ok and w.summary.buttons["Adjust"].isEnabled()
    w.summary.boxes["use_edges"].setChecked(False)  # the settings row
    assert load_settings(w.project_root).registration.use_edges is False  # saved in the project's settings
    _wait(qapp, lambda: not w.jobs)
    assert not w.precheck_result.ok and set(w.precheck_result.undetermined) == {"b", "c"}
    assert not w.summary.buttons["Adjust"].isEnabled()
    assert "not linked" in w.summary.buttons["Adjust"].toolTip()
    w.summary.boxes["use_edges"].setChecked(True)
    _wait(qapp, lambda: not w.jobs)
    assert w.precheck_result.ok and w.summary.buttons["Adjust"].isEnabled()


def test_leaving_overlaps_out_runs_the_precheck_again(window, qapp):
    w = window
    w.tabs.setCurrentWidget(w.scans_tab.page)
    w.scans_tab.exclude(("a", "b"), "test: left out")
    w.scans_tab.exclude(("a", "c"), "test: left out")
    _wait(qapp, lambda: not w.jobs and not w.precheck_stale())
    assert not w.precheck_result.ok and set(w.precheck_result.undetermined) == {"b", "c"}
    assert not w.summary.buttons["Adjust"].isEnabled()
    w.scans_tab.include(("a", "c"))
    _wait(qapp, lambda: not w.jobs and not w.precheck_stale())
    assert w.precheck_result.ok


def test_adjust_in_the_window_is_the_current_computation_and_saves_nothing(window, qapp):
    from cloudet.project.store import load_settings
    from cloudet.registration.files import transforms_path
    from cloudet.registration.results import adjust_project

    w = window
    assert not transforms_path(w.project_root).exists()
    w.summary.buttons["Adjust"].click()
    assert w.busy()  # off the UI thread
    _wait(qapp, lambda: not w.jobs)
    res, doc, versions = w.pending
    ref = adjust_project(w.project_root, load_settings(w.project_root).registration, save=False)
    for s, T in ref.adjustment.transforms.items():
        np.testing.assert_array_equal(res.adjustment.transforms[s], T)  # the same computation, the same numbers
    assert {k: c.weight_scale for k, c in res.adjustment.classes.items()} == \
        {k: c.weight_scale for k, c in ref.adjustment.classes.items()}
    assert not transforms_path(w.project_root).exists()  # nothing saved by Adjust
    assert "adjusted, not saved" in w.summary.cards["solution"].text()
    assert "Global test" in w.summary.cards["network"].text()
    assert "Single observations" in w.summary.cards["findings"].text()
    assert "the next stage" in w.summary.cards["findings"].text()
    assert "adjusted, not saved · residuals of the fit" in w.table.caption.text()
    assert versions["scans"]["sha256"]  # the inputs' versions taken when it read them


def test_the_precheck_table_is_shown_in_the_middle(window, qapp):
    w = window
    w.summary.buttons["Pre-check"].click()
    _wait(qapp, lambda: not w.jobs)
    assert w.centre.currentWidget() is w.precheck_view
    t = w.precheck_view.table
    cells = [t.item(i, 0).text() for i in range(t.rowCount())]
    assert cells[:3] == ["a", "b", "c"] and "overlaps" in cells
    assert "Adjust may run" in w.precheck_view.foot.text()


def test_closing_during_adjust_waits_for_it(qapp, project):
    from cloudet.app2.window import NewWindow

    w = NewWindow(project)
    w.raise_errors = True
    _wait(qapp, lambda: not w.jobs and w.precheck_result is not None)
    w.adjust()
    job = w.jobs["adjust"]
    w.close()  # asks it to stop and waits: no thread destroyed while running
    assert job.isFinished() and w.pending is None  # its result is not wanted any more


def test_findings_list_the_single_tests_by_p():
    from cloudet.app2.summary import findings_lines, network_lines, single_tests

    doc = {"observations": [{"scan": "scan_8", "marker": "T27", "kind": "cone", "test": {"p": 0.006, "dof": 3}},
                            {"scan": "scan_8", "marker": "S1", "kind": "sticker", "test": {"p": 0.5, "dof": 3}}],
           "photogrammetry": {"points": [{"name": "ZPN1L17", "test": {"p": 0.03, "dof": 3}}]},
           "edges": [{"source": "scan_8", "target": "scan_11", "used": True, "test": {"p": 3e-4, "dof": 6}}],
           "classes": {"markers": {"chi2": 10.0, "redundancy": 9.0}},
           "scans": {"scan_4": {"translation_std_max_mm": 0.214}, "scan_2": {"translation_std_max_mm": 0.04}},
           "params": {"variance_components": True}}
    assert [t[1] for t in single_tests(doc)] == ["8–11", "T27 in scan_8", "ZPN1L17", "S1 in scan_8"]
    f = findings_lines(doc)
    assert "p &lt; 0.01: 2 (p &lt; 0.05: 3) of 4 tested" in f[0]
    n = network_lines(doc)
    assert n[0].startswith("Global test: χ² / dof 1.111") and "4: 214 µm" in n[1]
