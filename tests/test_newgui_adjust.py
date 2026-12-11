"""The new window, stage 2 (newgui_2) part 2: the settings of the next Adjust, Pre-check, Adjust, the summary — on a
project whose ICP overlaps and adjustment really run (three walls, three scans; test_registration_run)."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_registration_run import PARAMS, _project  # noqa: E402
from support import read_project_json
from window_actions import wait_for_result
from cloudet.gui.common.scene_content import CameraFit


@pytest.fixture(scope="module")
def walls(tmp_path_factory):
    from cloudet.data.store import CloudetSettings, save_settings
    from cloudet.register.overlaps import compute_edges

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


@pytest.fixture
def window(qtbot, qapp, project):
    from cloudet.gui.window import NewWindow

    w = NewWindow(project)
    w.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.registration.precheck_result is not None, timeout=60_000)
    yield w
    w.close()


def test_precheck_says_how_each_scan_is_tied_and_stops_on_an_undetermined_one(project):
    from cloudet.data.store import load_settings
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
    from cloudet.data.store import load_settings

    w = window
    assert w.registration.precheck_result.ok and w.register_panes.summary.buttons["Adjust"].isEnabled()
    w.register_panes.summary.boxes["use_edges"].setChecked(False)  # the settings row
    assert load_settings(w.project_state.view.root).registration.use_edges is False  # saved in the project's settings
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert not w.registration.precheck_result.ok and set(w.registration.precheck_result.undetermined) == {"b", "c"}
    assert not w.register_panes.summary.buttons["Adjust"].isEnabled()
    assert "not linked" in w.register_panes.summary.buttons["Adjust"].toolTip()
    w.register_panes.summary.boxes["use_edges"].setChecked(True)
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.registration.precheck_result.ok and w.register_panes.summary.buttons["Adjust"].isEnabled()


@pytest.mark.rendering
def test_leaving_overlaps_out_runs_the_precheck_again(qtbot, window, qapp):
    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    w.register_panes.scans_tab.exclude(("a", "b"), "test: left out")
    w.register_panes.scans_tab.exclude(("a", "c"), "test: left out")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    assert not w.registration.precheck_result.ok and set(w.registration.precheck_result.undetermined) == {"b", "c"}
    assert not w.register_panes.summary.buttons["Adjust"].isEnabled()
    w.register_panes.scans_tab.include(("a", "c"))
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    assert w.registration.precheck_result.ok


@pytest.mark.rendering
def test_adjust_in_the_window_is_the_current_computation_and_saves_nothing(qtbot, window, qapp):
    from cloudet.data.store import load_settings
    from cloudet.data.registration_files import transforms_path
    from cloudet.register.results import adjust_project

    w = window
    assert not transforms_path(w.project_state.view.root).exists()
    w.register_panes.summary.buttons["Adjust"].click()
    assert w.registration.busy()  # off the UI thread
    assert w.statusBar().currentMessage() == "Adjusting …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    res, doc, versions = w.project_state.view.pending
    ref = adjust_project(w.project_state.view.root, load_settings(w.project_state.view.root).registration, save=False)
    for s, T in ref.adjustment.transforms.items():
        np.testing.assert_array_equal(res.adjustment.transforms[s], T)  # the same computation, the same numbers
    assert {k: c.weight_scale for k, c in res.adjustment.classes.items()} == \
        {k: c.weight_scale for k, c in ref.adjustment.classes.items()}
    assert not transforms_path(w.project_state.view.root).exists()  # nothing saved by Adjust
    assert "adjusted, not saved" in w.register_panes.summary.solution.text()
    overall = w.register_panes.summary.cards["overall_fit"].text()
    assert "OVERALL FIT" in overall and "χ²/dof" in overall
    assert "largest error (1σ)" in overall and "µm</td></tr>" in overall
    assert ("below p 0.01" in w.register_panes.summary.cards["findings"].text()
            or "No solution yet" in w.register_panes.summary.cards["findings"].text())
    assert "adjusted, not saved · residuals of the fit" in w.register_panes.table.table.horizontalHeader().toolTip()
    assert versions["scans"]["sha256"]  # the inputs' versions taken when it read them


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
    from cloudet.gui.window import NewWindow

    points, _ = registration_points_paths(project, "a", PARAMS.voxel_mm)
    points.unlink()
    window = NewWindow(project)
    window.raise_errors = True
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
    from cloudet.gui.window import NewWindow

    w = NewWindow(project)
    w.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.registration.precheck_result is not None, timeout=60_000)
    w.registration.adjust()
    job = w.job_queue.active["adjust"]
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


# ---------------------------------------------------------------------- runs (R8, R9)


@pytest.fixture
def adjusted(qtbot, qapp, project):
    """The walls with a solution in use made before runs were recorded (transforms.json, no run record)."""
    from cloudet.gui.window import NewWindow
    from cloudet.data.store import load_settings, save_settings
    from cloudet.register.results import adjust_project

    adjust_project(project, load_settings(project).registration)
    s = load_settings(project)  # the walls are sparse (0.24 points/mm²): R3's pick of a face takes a wider round
    save_settings(project, replace(s, detection=replace(s.detection, local_radius_mm=30.0)))
    w = NewWindow(project)
    w.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.registration.precheck_result is not None, timeout=60_000)
    yield w
    w.close()


def _adjust_and_save(w, qtbot, name):
    from PySide6.QtWidgets import QDialog, QInputDialog

    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.summary.buttons["Save solution…"].isVisibleTo(w)

    def answer(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue(name)
        return QDialog.Accepted
    w.run_dialog = answer
    w.register_panes.summary.buttons["Save solution…"].click()
    return w.project_state.view.solution


@pytest.mark.rendering
def test_solutions_sit_side_by_side_and_measure_is_unchanged_until_used(qtbot, adjusted, qapp):
    from cloudet.register.solution_store import measure_solution, solution_names
    from cloudet.data.solutions import load_solutions
    from cloudet.data.registration_files import load_registration, load_transforms, transforms_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    base = _adjust_and_save(w, qtbot, "base")
    assert transforms_path(w.project_state.view.root).read_bytes() == before  # a solution saved: Measure's file unchanged
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert "" in w.register_panes.solutions_tab.items and base in w.register_panes.solutions_tab.items  # the one in use without a record: a row
    w.register_panes.scans_tab.exclude(("a", "c"), "a solution without it")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    other = _adjust_and_save(w, qtbot, "no a–c")
    assert transforms_path(w.project_state.view.root).read_bytes() == before
    sols = {r.id: r for r in load_solutions(w.project_state.view.root)}
    assert not hasattr(sols[other], "parent") and "parent" not in sols[other].to_json()  # side by side
    assert solution_names(w.project_state.view.root) == {base: "base", other: "no a–c"}
    assert sols[other].extra["excluded_edges"][0]["scans"] == ["a", "c"]
    w.register_panes.solutions_tab.refresh()
    it = w.register_panes.solutions_tab.items[other]
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME

    assert it.parent() is None and it.data(NAME, INPUTS_MARK) == ""
    header = w.register_panes.solutions_tab.tree.headerItem()
    assert [header.text(i) for i in range(w.register_panes.solutions_tab.tree.columnCount())] == [
        "", "solution", "cones", "stickers", "ICP", "photo", "cone\nshift", "frame"]
    assert it.text(4) == "✓" and it.text(5) == "" and it.text(7) == "a"
    assert "Left out: overlap a–c" in it.toolTip(4) and "Held σ: " in it.toolTip(7)
    assert "Measure uses" in header.toolTip(0) and w.register_panes.solutions_tab.radios[""].isChecked()
    # two chosen: compared
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    w.register_panes.solutions_tab.tree.clearSelection()
    w.register_panes.solutions_tab.items[base].setSelected(True)
    w.register_panes.solutions_tab.items[other].setSelected(True)
    assert w.registration.compare_pair() == (base, other)
    w.registration.compare()
    assert w.statusBar().currentMessage() == "Comparing base and no a–c …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    cv = w.register_panes.compare_view
    from PySide6.QtCore import QSize, Qt

    # above the tabs: what differs, align by, the common shift; three tabs, Scans moved first
    assert "no a–c: " in cv.head.text() and "left out overlap a–c" in cv.head.text()
    assert cv.common.text().startswith("common shift:") and "(removed)" not in cv.common.text()
    assert "removed before" in cv.common.toolTip()
    assert "common shift" not in cv.align.toolTip() and "aligned by" not in cv.common.text()
    assert not cv.moved.horizontalHeader().stretchLastSection()
    assert [cv.tabs.tabText(i) for i in range(cv.tabs.count())] == ["Scans moved", "Left out", "Weights"]
    assert cv.tabs.currentIndex() == 0
    t = cv.moved
    heads = [t.horizontalHeaderItem(j).text() for j in range(t.columnCount())]
    assert heads == ["scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"]
    assert cv.moved_head.text() == "no a–c − base · axes of base · translation µm, rotation µrad (right-handed)"
    sizes = {t.item(i, 0).data(Qt.UserRole): float(t.item(i, 1).text()) for i in range(t.rowCount())}
    for sid, d, r in cv.res["moves"].moves:
        assert sizes[sid] == pytest.approx(round(float(np.linalg.norm(d))), abs=0.5)
        row = next(i for i in range(t.rowCount()) if t.item(i, 0).data(Qt.UserRole) == sid)
        for col, value in zip((2, 3, 4, 6, 7, 8), (*d, *r)):
            assert t.item(row, col).text() == f"{value:+.0f}".replace("-", "−")
            assert t.item(row, col).textAlignment() & Qt.AlignRight
            assert not t.item(row, col).toolTip()
    vals = [float(t.item(i, 1).text()) for i in range(t.rowCount())]
    assert vals == sorted(vals, reverse=True)  # largest translation first
    t.sortItems(5, Qt.DescendingOrder)
    rot = [float(t.item(i, 5).text()) for i in range(t.rowCount())]
    assert rot == sorted(rot, reverse=True)
    lo = [[cv.left.item(i, j).text() for j in range(3)] for i in range(cv.left.rowCount())]
    i = next(k for k, c in enumerate(lo) if c[0] == "overlap a ↔ c")
    assert "/" in lo[i][1] and float(lo[i][2]) >= 0  # observation · χ²/dof · p only
    assert [cv.weights.horizontalHeaderItem(j).text() for j in range(3)] == ["type", "σ · base", "σ · no a–c"]
    # the 3D view: grey scans behind, an arrow per scan and its rotation's axis and arc, the scales written
    scene = w.placed_view.content
    assert scene.scan_opacity == 1.0 and scene.scan_stride == 4
    assert scene.uniform_scan_colour and scene.transforms and scene.arrows and scene.strokes
    assert "arrow: translation ×" in scene.label and "µrad = 90°" in scene.label and "axes of base" in scene.label
    assert {arrow.colour for arrow in scene.arrows} == {stroke.colour for stroke in scene.strokes} == {"#193b78"}
    assert {tip.colour for tip in scene.tips} == {"#193b78"}
    from cloudet.gui.register.comparison_marks import comparison_marks

    marks, _, _, _ = comparison_marks(cv.res)
    for _, center, _, axis, arc, _, _ in marks:
        if len(arc):
            assert len(axis) == 4
            assert any(np.array_equal(stroke.points, [center, arc[0]]) for stroke in scene.strokes)
    # a row chosen: its scan coloured, its marks thicker; a click on a scan in 3D chooses its row
    t.selectRow(0)
    sid0 = t.item(0, 0).data(Qt.UserRole)
    assert w.placed_view.content.selected_scan == sid0 and any(arrow.width > 1.5 for arrow in w.placed_view.content.arrows)
    focused = w.placed_view.content
    assert {stroke.colour for stroke in focused.strokes} == {"#193b78", "#c45a12"}
    assert [point.colour for point in focused.points].count("#c45a12") == 1
    other_sid = t.item(1, 0).data(Qt.UserRole)
    plotter = w.view3d.plotter
    if plotter is not None:
        from unittest.mock import patch

        scene_view = w.view3d.scene
        wait_for_result(qtbot, lambda: w.placed_view.reads.worker is None and scene_view.actors_for("scan", other_sid), timeout=60_000)
        actor, = scene_view.actors_for("scan", other_sid)
        with (patch.object(plotter, "add_points", side_effect=AssertionError("selection uploaded points")),
              patch.object(plotter, "render", wraps=plotter.render) as render):
            cv.picked(other_sid)
            render.assert_called_once()
        assert scene_view.actors_for("scan", other_sid) == (actor,)
        assert actor.GetProperty().GetOpacity() == 1.0
        assert actor.GetMapper().GetInput().GetNumberOfPoints() == (len(w.placed_view.points[other_sid]) + 3) // 4
        from pyvista import Color

        _, actor_label = scene_view.actors_for("point", other_sid)
        label = actor_label.GetTextProperty()
        assert label.GetBackgroundOpacity() == 0.0 and not label.GetFrame()
        assert label.GetColor() == pytest.approx(Color("#c45a12").float_rgb)
        assert w.view3d.scene.foreground.renderer.GetLayer() > plotter.renderer.GetLayer()
        assert w.view3d.scene.foreground.renderer.GetActiveCamera() == plotter.renderer.GetActiveCamera()
        assert not w.view3d.scene.foreground.renderer.GetPreserveDepthBuffer()
        assert plotter.renderer.axes_widget.GetEnabled()
        assert w.view3d.axes.GetXAxisLabelText() == "X"
        extents = []
        for size in (QSize(640, 250), QSize(260, 500)):
            w.view3d._size_axes(size)
            _, _, x, y = plotter.renderer.axes_widget.GetViewport()
            extents.append((x * size.width(), y * size.height()))
        assert extents[0] == pytest.approx(extents[1])
        assert extents[0][0] == pytest.approx(extents[0][1])
        w.view3d._size_axes(plotter.size())
    else:
        cv.picked(other_sid)
    assert t.item(t.currentRow(), 0).data(Qt.UserRole) == other_sid
    # another alignment: the same scan stays chosen (its row moves), the 3D view colours that one; the tab kept
    cv.tabs.setCurrentIndex(2)
    cv.align.setCurrentText("the fixed scan")
    assert cv.align.currentText() == "the fixed scan" and "axes of base" in cv.moved_head.text()
    assert cv.tabs.currentIndex() == 2
    assert cv.chosen() == other_sid and w.placed_view.content.selected_scan == other_sid
    assert t.item(t.currentRow(), 0).data(Qt.UserRole) == other_sid
    cv.align.setCurrentText("all scans")
    assert "base and no a–c" in w.register_panes.compare_dock.toolTip() and "From the previous selection." not in w.register_panes.compare_dock.toolTip()
    w.register_panes.solutions_tab.tree.clearSelection()
    w.register_panes.solutions_tab.items[other].setSelected(True)  # another pair chosen (other against the one in use)
    assert "From the previous selection." in w.register_panes.compare_dock.toolTip() and not w.register_panes.compare_view.isEnabled()
    w.register_panes.solutions_tab.items[base].setSelected(True)
    assert "From the previous selection." not in w.register_panes.compare_dock.toolTip() and w.register_panes.compare_view.isEnabled()
    chosen = w.register_panes.solutions_tab.chosen()
    # the Compare dock is seen from every tab: a row chosen there leaves another tab's 3D view and clicks alone
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    assert getattr(w.placed_view.content, "on_pick", None) is None and "Compare" not in getattr(w.placed_view.content, "label", "")
    t.selectRow(t.rowCount() - 1)
    assert getattr(w.placed_view.content, "on_pick", None) is None and "Compare" not in getattr(w.placed_view.content, "label", "")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert w.register_panes.solutions_tab.chosen() == chosen
    assert set(w.registration.compare_pair()) == {base, other} and w.register_panes.compare_view.isEnabled()
    assert "From the previous selection." not in w.register_panes.compare_dock.toolTip()
    t.selectRow(0)
    assert w.placed_view.content.transforms is cv.res["align"]["Ta"] and w.placed_view.content.on_pick == cv.picked
    # its Measure radio chosen: transforms.json becomes the solution's; the one before kept as previous. Measure has
    # no results here: switched without asking
    asked = []
    w.run_dialog = lambda dlg: asked.append(dlg) or QDialogAccepted()
    w.register_panes.solutions_tab.radios[other].click()
    assert not asked
    assert load_registration(w.project_state.view.root)["adjustment_id"] == sols[other].extra["adjustment_id"]
    T = load_transforms(w.project_state.view.root)  # what the old window's Measure reads
    kept = load_registration(w.project_state.view.root, other)["transforms"]
    assert all(np.allclose(T[s], np.asarray(v)) for s, v in kept.items())
    assert measure_solution(w.project_state.view.root) == other
    assert (w.project_state.view.root / "registration" / "previous" / "transforms.json").read_bytes() == before
    assert "Solution: <b>no a–c" in w.run_label.text()
    st = w.register_panes.solutions_tab
    assert st.radios[other].isChecked() and not st.radios[base].isChecked()
    # The new window changes solutions independently of the old Measure files.
    faces = w.project_state.view.root / "measure" / "faces.json"
    faces.parent.mkdir(exist_ok=True)
    faces.write_text("{not a document")
    st.radios[base].click()
    assert not asked and measure_solution(w.project_state.view.root) == base
    assert faces.read_text() == "{not a document"
    # one chosen: compared with the one Measure uses
    w.register_panes.solutions_tab.tree.clearSelection()
    w.register_panes.solutions_tab.items[other].setSelected(True)
    w.register_panes.solutions_tab.tree.setCurrentItem(w.register_panes.solutions_tab.items[other])
    assert w.registration.compare_pair() == (base, other)


@pytest.mark.rendering
@pytest.mark.parametrize("used_first", [True, False])
def test_compare_the_two_is_available_in_either_selection_order(qtbot, adjusted, used_first):
    from PySide6.QtCore import QPoint, Qt

    from cloudet.gui.register.solutions import NAME
    from cloudet.register.solution_store import IN_USE

    window = adjusted
    window.show()
    saved = _adjust_and_save(window, qtbot, "Alternative")
    panes = window.register_panes
    solutions = panes.solutions_tab
    panes.tabs.setCurrentWidget(solutions.page)
    tree = solutions.tree
    first, second = (IN_USE, saved) if used_first else (saved, IN_USE)

    def click_row(solution, modifiers=Qt.NoModifier):
        rect = tree.visualItemRect(solutions.items[solution])
        x = tree.columnViewportPosition(NAME) + tree.columnWidth(NAME) // 2
        qtbot.mouseClick(tree.viewport(), Qt.LeftButton, modifiers, pos=QPoint(x, rect.center().y()))

    click_row(first)
    click_row(second, Qt.ControlModifier)

    assert set(solutions.chosen()) == {saved, IN_USE}
    assert [panes.card_buttons.itemAt(i).widget().text() for i in range(panes.card_buttons.count())] == ["Compare the two"]


@pytest.mark.rendering
def test_a_solution_s_name_is_edited_in_its_cell_and_a_name_taken_is_refused(qtbot, adjusted, qapp):
    from cloudet.register.solution_store import IN_USE, measure_solution, solution_names

    w = adjusted
    base = _adjust_and_save(w, qtbot, "base")
    other = _adjust_and_save(w, qtbot, "other")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    st.items[other].setText(1, "second")  # as an edit in the cell commits it
    assert solution_names(w.project_state.view.root)[other] == "second"
    w.raise_errors = False  # the edit's refusal is said (as the window says it), not raised
    st.items[other].setText(1, "base")  # a name taken: refused, the cell back
    w.raise_errors = True
    assert any("another solution is called 'base'" in e for e in w.errors)
    assert solution_names(w.project_state.view.root)[other] == "second" and st.items[other].text(1) == "second"
    # the one in use without a record, named: kept as a solution with that name; Measure still uses it
    assert IN_USE in st.items
    st.items[IN_USE].setText(1, "first")
    names = solution_names(w.project_state.view.root)
    sid = next(k for k, v in names.items() if v == "first")
    assert measure_solution(w.project_state.view.root) == sid and IN_USE not in st.items and st.radios[sid].isChecked()


def QDialogAccepted():
    from PySide6.QtWidgets import QDialog

    return QDialog.Accepted


@pytest.mark.rendering
def test_check_of_a_run_is_saved_with_it_and_changes_no_solution(qtbot, adjusted, qapp):
    from cloudet.data.registration_files import transforms_path
    from cloudet.data.checks import leave_one_out_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    rid = _adjust_and_save(w, qtbot, "base")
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
    from cloudet.gui.window import NewWindow

    previous = _adjust_and_save(adjusted, qtbot, "Previous")
    checked = _adjust_and_save(adjusted, qtbot, "Checked")
    adjusted.register_panes.solutions_tab.radios[checked].click()
    adjusted.close()

    window = NewWindow(project)
    window.raise_errors = True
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



@pytest.mark.rendering
def test_a_run_whose_inputs_changed_is_marked(qtbot, adjusted, qapp):
    w = adjusted
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME
    from cloudet.data.markers import MarkerSet, Observation, save_markers

    rid = _adjust_and_save(w, qtbot, "base")
    w.register_panes.scans_tab.exclude(("b", "c"), "for the next trial")  # the run records its own overlaps left out: not stale
    w.register_panes.summary.boxes["hold_sticker_normal"].setChecked(True)  # nor the next Adjust's settings
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert w.register_panes.solutions_tab.items[rid].data(NAME, INPUTS_MARK) == ""
    save_markers(w.project_state.view.root, MarkerSet([Observation("a", "T1", (1.0, 2.0, 3.0))], sigma_mm=0.03))
    w.register_panes.solutions_tab.refresh()
    assert w.register_panes.solutions_tab.items[rid].data(NAME, INPUTS_MARK) == "⚠"
    assert "Inputs changed" in w.register_panes.solutions_tab.items[rid].toolTip(NAME)


@pytest.mark.rendering
def test_use_in_measure_is_refused_for_a_solution_that_is_not_whole(qtbot, adjusted, qapp):
    from cloudet.register.solution_store import use_in_measure
    from cloudet.data.registration_files import covariance_path, transforms_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    rid = _adjust_and_save(w, qtbot, "base")
    covariance_path(w.project_state.view.root, rid).unlink()
    with pytest.raises((OSError, ValueError)):
        use_in_measure(w.project_state.view.root, rid)
    assert transforms_path(w.project_state.view.root).read_bytes() == before


@pytest.mark.rendering
def test_use_in_measure_cut_short_leaves_one_whole_solution_in_use(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.register.solution_store import use_in_measure
    from cloudet.register import results
    from cloudet.data.registration_files import covariance_path, load_registration, transforms_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    old_id = load_registration(w.project_state.view.root)["adjustment_id"]
    rid = _adjust_and_save(w, qtbot, "base")
    real = results._copy_synced
    copies = []

    def failing(src, dst):  # the second file put in use fails (the disk is full, …)
        if dst.parent == transforms_path(w.project_state.view.root).parent and dst.name.endswith(".tmp"):
            copies.append(dst.name)
            if len(copies) == 2:
                raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(results, "_copy_synced", failing)
    with pytest.raises(OSError):
        use_in_measure(w.project_state.view.root, rid)
    doc = load_registration(w.project_state.view.root)
    with np.load(covariance_path(w.project_state.view.root)) as z:
        assert str(z["adjustment_id"]) == doc["adjustment_id"] == old_id  # the one before, whole
    assert transforms_path(w.project_state.view.root).read_bytes() == before



# ---------------------------------------------------------------------- the review's findings (newgui_2)


@pytest.mark.rendering
def test_the_settings_row_keeps_what_the_other_window_changed(window, qapp):
    from dataclasses import replace as dc_replace

    from cloudet.data.store import load_settings, save_settings

    w = window
    s = load_settings(w.project_state.view.root)  # the old window saves another setting; this window has not read it
    save_settings(w.project_state.view.root, dc_replace(s, registration=dc_replace(s.registration, voxel_mm=5.0,
                                                                        use_cones=False)))
    w.register_panes.summary.boxes["hold_photogrammetry"].setChecked(True)
    got = load_settings(w.project_state.view.root).registration
    assert got.hold_photogrammetry is True and got.voxel_mm == 5.0 and got.use_cones is False


@pytest.mark.rendering
def test_a_name_taken_is_refused_before_the_solution_is_written(qtbot, adjusted, qapp):
    from cloudet.data.solutions import load_solutions
    from cloudet.gui.common.errors import UserError

    w = adjusted
    _adjust_and_save(w, qtbot, "base")
    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    from PySide6.QtWidgets import QInputDialog

    def answer(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue("base")
        return 1
    w.run_dialog = answer
    with pytest.raises(UserError, match="another solution is called"):
        w.files.save_solution()
    assert len(load_solutions(w.project_state.view.root)) == 1 and w.project_state.view.pending is not None  # nothing written: save again


@pytest.mark.rendering
def test_compare_still_predicts_after_the_next_adjusts_settings_changed(qtbot, adjusted, qapp):
    w = adjusted
    base = _adjust_and_save(w, qtbot, "base")
    w.register_panes.scans_tab.exclude(("a", "c"), "trial")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    trial = _adjust_and_save(w, qtbot, "no a–c")
    w.register_panes.summary.boxes["hold_sticker_normal"].setChecked(True)  # the next Adjust's settings: not the trial's
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    from cloudet.register.solution_store import compare_solutions

    res = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, base, trial)
    assert res["left_out"] and res["left_out"][0]["rows"][0][1] is not None, res["left_out"]


@pytest.mark.rendering
def test_a_recovery_from_the_other_window_does_not_break_use_in_measure(qtbot, adjusted, qapp, monkeypatch):
    import subprocess
    import sys

    from cloudet.register.solution_store import use_in_measure
    from cloudet.register import results
    from cloudet.data.registration_files import covariance_path, load_registration, transforms_path

    w = adjusted
    rid = _adjust_and_save(w, qtbot, "base")
    new_id = load_registration(w.project_state.view.root, rid)["adjustment_id"]
    real = results._copy_synced
    seen = []

    def interleaved(src, dst):  # the old window reloads (recover_previous) between two steps of this one
        if dst.parent == transforms_path(w.project_state.view.root).parent and dst.name.endswith(".tmp") and not seen:
            seen.append(1)
            code = ("import sys; from cloudet.register.results import recover_previous; "
                    f"recover_previous({str(w.project_state.view.root)!r})")
            subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ})
        return real(src, dst)

    monkeypatch.setattr(results, "_copy_synced", interleaved)
    use_in_measure(w.project_state.view.root, rid)
    doc = load_registration(w.project_state.view.root)
    with np.load(covariance_path(w.project_state.view.root)) as z:
        assert str(z["adjustment_id"]) == doc["adjustment_id"] == new_id  # one whole solution: the run's
    assert (w.project_state.view.root / "registration" / "previous" / "transforms.json").is_file()



# ---------------------------------------------------------------------- newgui_3: no marks, by the faces


def test_precheck_lists_the_scans_largest_first_with_their_ties_and_no_mark(project):
    from cloudet.data.store import load_settings
    from cloudet.register.precheck import precheck

    pc = precheck(project, load_settings(project).registration, face_cache={})
    free = [r.t_std_um for r in pc.scans if r.t_std_um is not None]
    assert free == sorted(free, reverse=True) and pc.scans[-1].scan == "a"  # the fixed scan last
    assert "weak" not in pc.summary() and "largest 1σ" in pc.summary()
    rows = {r.scan: r for r in pc.scans}
    assert rows["b"].links_text().startswith("no cone · overlaps a–b, b–c")
    assert not hasattr(rows["b"], "weak")


def test_an_overlap_is_written_by_the_faces_it_rests_on(project):
    from cloudet.data.store import load_settings
    from cloudet.register.precheck import precheck

    cache = {}
    pc = precheck(project, load_settings(project).registration, face_cache=cache)
    assert len(cache) == 3  # the faces kept for the next run
    for o in pc.overlaps:
        t = o.text()
        assert o.faces and (t.startswith("holds: normal of face A (1σ ") and "weakest: " in t
                            or t.startswith("1 face (n ≈ ") and "holds its normal (1σ " in t), t
        assert "not held" not in t and "×" not in t
    walls = {o.faces[0][1][:12] for o in pc.overlaps}  # each wall a plane, its normal named as an axis of the frame
    assert walls <= {f"plane n ≈ {s}{a}" for s in "+-" for a in "xyz"}


def test_cones_are_written_as_runs_of_ids_with_the_scans_they_tie():
    from cloudet.register.precheck import cone_text

    cones = [("T16", ["scan_3"]), ("T18", ["scan_3"]), ("T17", ["scan_3"]), ("T19", ["scan_5", "scan_6"]),
             ("T25", ["scan_8"])]
    assert cone_text(cones) == "T16–T18 (3), T19 (5, 6), T25 (8)"


def test_the_weakest_direction_is_named_by_the_faces():
    from cloudet.register.overlap_faces import OverlapFace, directions

    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6  # rotation well held
    H[3:, 3:] = np.diag([1e4, 1e2, 1e3])  # translation: x held best, y weakest
    wall = OverlapFace((1.0, 0.0, 0.0), 900, (0, 0, 0))
    floor = OverlapFace((0.0, 0.0, 1.0), 100, (0, 0, 0))
    d = directions(H, 1.0, [wall, floor])
    assert d["holds"][0][0] == "face A" and d["holds"][0][1] == pytest.approx(10.0, rel=1e-6)  # 1/√1e4 mm
    assert d["weakest"][0] == "along the line where face A and face B meet" and d["weakest"][1] == pytest.approx(100.0)
    one = directions(H, 1.0, [wall])
    assert one["weakest"][0] == "along face A"
    none = directions(H, 1.0, [])
    assert none["faces"] == [] and "registered frame" in none["weakest"][0]


def test_a_direction_no_face_holds_is_the_weakest_and_not_held():
    from cloudet.register.adjust import point_to_plane_information
    from cloudet.register.overlap_faces import OverlapFace, directions

    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(0, 500, 400), rng.uniform(0, 500, 400), np.zeros(400)]  # one plane z = 0
    H = point_to_plane_information(p, np.tile([0.0, 0.0, 1.0], (400, 1)), 0.02)
    d = directions(H, 1.0, [OverlapFace((0.0, 0.0, 1.0), 400, (250, 250, 0))])
    assert d["weakest"] == ("along face A", float("inf"))
    assert d["holds"][0][1] < 10.0  # the normal is held


def test_parallel_faces_hold_one_direction_and_shares_are_of_the_whole_overlap():
    from cloudet.register.overlap_faces import FacesFound, OverlapFace, directions

    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6
    H[3:, 3:] = np.diag([1e4, 1e2, 1e3])
    a = OverlapFace((1.0, 0.0, 0.0), 300, (0, 0, 0))
    b = OverlapFace((-1.0, 0.0, 0.0), 100, (50, 0, 0))  # parallel, 50 mm away
    tiny = OverlapFace((0.0, 0.0, 1.0), 10, (0, 0, 0))  # 1 % of the overlap: not named
    d = directions(H, 1.0, FacesFound([a, b, tiny], 1000))
    assert [round(f[2], 2) for f in d["faces"]] == [0.3, 0.1]
    assert [h[0] for h in d["holds"]] == ["faces A·B"]


def test_a_broken_cloud_cache_never_stops_the_precheck(project):
    from cloudet.data.store import load_settings
    from cloudet.register.precheck import precheck

    for npy in (project / "scans").glob("*/cache/register_v*.npy"):
        npy.write_bytes(b"")  # a cache cut short
    pc = precheck(project, load_settings(project).registration, face_cache={})
    assert pc.ok and all(o.why_no_faces for o in pc.overlaps)



def test_one_face_is_written_short_and_the_change_since_the_last_precheck_is_given():
    from cloudet.register.precheck import OverlapHold, PreCheck, ScanTies, changes

    one = OverlapHold("scan_5", "scan_8", (74.0, 120.0, 222.0), [("face A", "plane n ≈ +x", 0.25),
                                                                  ("face B", "plane n ≈ +x", 0.06)],
                      [("faces A·B", 74.0, "plane")], ("along faces A·B", 222.0))
    assert one.text() == "1 face (n ≈ +x, 2 parallel planes, 31% of the ICP's points): holds its normal (1σ 74 µm)"
    two = OverlapHold("scan_6", "scan_7", (72.0, 118.0, 414.0), [("face A", "plane n ≈ +z", 0.5),
                                                                  ("face B", "plane n ≈ +x", 0.1)],
                      [("face A", 72.0, "plane"), ("face B", 118.0, "plane")], ("along the line …", 414.0))
    assert two.text().startswith("holds: normal of face A (1σ 72 µm), normal of face B")
    before = PreCheck(True, "", [ScanTies("scan_11", "", t_std_um=176.0), ScanTies("scan_4", "", t_std_um=214.0)])
    now = PreCheck(True, "", [ScanTies("scan_11", "", t_std_um=240.2), ScanTies("scan_4", "", t_std_um=214.3)])
    assert changes(before, now) == {"scan_11": "176 → 240"}  # scan_4 did not move (under 1 µm)


def test_the_icp_points_found_again_are_the_icp_s_own(project):
    from cloudet.data.store import load_settings
    from cloudet.register.overlaps import load_edges
    from cloudet.register.overlap_faces import cached_thinned_cloud, icp_points, overlap_faces
    from cloudet.data.scans import load_scans

    params = load_settings(project).registration
    scans = load_scans(project)
    by = {s.id: s for s in scans.scans}
    for (a, b), rec in load_edges(project, scans).records.items():
        A, _ = cached_thinned_cloud(project, by[b], params.voxel_mm)
        B, _ = cached_thinned_cloud(project, by[a], params.voxel_mm)
        pts, _n, r, n_corr = icp_points(B, A, rec.result.transform, overlap_mm=params.overlap_mm)
        assert (n_corr, len(pts)) == (rec.result.n_correspondences, rec.result.n_inliers)  # as the ICP counted
        assert float(np.sqrt(np.mean(r ** 2))) == pytest.approx(rec.result.rmse_mm, rel=1e-6)
        found = overlap_faces(B, A, rec.result.transform, overlap_mm=params.overlap_mm)
        assert len(found.labels) == len(found.points) == found.n_overlap and found.faces
        assert (found.labels >= 0).sum() == sum(f.n_points for f in found.faces)


@pytest.mark.rendering
def test_r3_shows_where_the_icp_looks_and_reviews_a_face_two_ways(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.data.store import load_settings
    from cloudet.register import face_gap
    from cloudet.register.overlap_faces import named_faces

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentItem(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    assert lk is not None and lk.found.n_overlap > 0 and lk.found.faces
    scene = w.placed_view.content
    assert scene.clouds and scene.scan_opacity < 0.5  # the ICP's points over the faint scans
    assert sum(len(cloud.points) for cloud in scene.clouds) == lk.found.n_overlap  # every ICP point drawn
    shown = named_faces(lk.found)
    assert len({cloud.colour for cloud in scene.clouds}) == len(shown) + (1 if (st.look_labels < 0).any() else 0)  # distinct
    text = w.register_panes.card.text()
    assert "ICP: " in text and " pairs (" in text and "d over the ICP's points (2 mm)" in text
    t = w.register_panes.card_table
    assert t.isVisibleTo(w) and t.rowCount() == len(shown) and t.horizontalHeaderItem(3).text() == "d · Solution"
    assert "d over the ICP's points (2 mm)" in w.register_panes.card.text()
    # every row's d filled before any Review (from the ICP's 2 mm points), both placements
    assert all(t.item(i, j).text().endswith("µm") or t.item(i, j).text() == "—" for i in range(t.rowCount())
               for j in (3, 4))
    n_cached = len(w.registration.face_d_cache)
    st.show_look(lk)  # the same overlap again: nothing computed again
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert len(w.registration.face_d_cache) == n_cached and t.item(0, 3).text().endswith("µm")
    assert not any(k.startswith("Review face") for k in w.register_panes.card_button)  # a table, not a button per face
    t.selectRow(0)  # a face chosen: its Review
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    fr = w.register_panes.face_review
    assert fr.current and fr.placement == "joint" and fr.rows  # the legend: each scan's d and 1σ
    assert "face A of" in w.register_panes.review_dock.toolTip() and "From the previous selection." not in w.register_panes.review_dock.toolTip()
    assert "Solution" in fr.head.toolTip() and "d over the whole face" in fr.head.toolTip()
    assert fr.review.face is not None and fr.review.zoom is not None  # the old window's display: zoom, map, …
    assert len(w.placed_view.overlay_lines) == 2  # the two section lines on the new window's 3D view
    assert w.register_panes.card_table.item(0, 3).text().endswith("µm")  # its d in the table (from the start)
    assert w.placed_view.content.fit is CameraFit.KEEP and "face A chosen" in w.placed_view.content.label  # the face strong
    big = [cloud for cloud in w.placed_view.content.clouds if cloud.size == 7]
    assert len(big) == 1 and len(big[0].points) == int((st.look_labels == 0).sum())
    fr.place["alone"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert fr.placement == "alone" and "ICP only = this overlap's ICP (all its points" in fr.head.toolTip() and fr.rows
    assert w.register_panes.card_table.item(0, 4).text().endswith("µm")
    st.picked_in_3d(0)  # a coloured face clicked in 3D: its Review
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert fr.face_index == 0 and fr.placement == "joint"

    before, reviewed_look = fr.review.face, fr.look
    reviewed_bands = []
    real = face_gap.face_gap_project

    def record_band(*args, **kwargs):
        reviewed_bands.append(kwargs["band_mm"])
        return real(*args, **kwargs)

    monkeypatch.setattr(face_gap, "face_gap_project", record_band)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.register_settings.page)
    settings = w.register_panes.register_settings
    editor = settings.editors["v", "review_band_mm"]
    assert editor.value() == 3.0
    editor.setValue(2.0)
    assert load_settings(w.project_state.view.root).rules.review_band_mm == 3.0
    messages = []
    w.statusBar().messageChanged.connect(messages.append)
    settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert load_settings(w.project_state.view.root).rules.review_band_mm == 2.0
    assert reviewed_bands == [2.0]
    assert fr.review.face is not before and fr.look is reviewed_look and fr.face_index == 0
    assert w.register_panes.tabs.currentWidget() is settings.page
    assert any("Review updated with points within 2 mm" in message for message in messages)


@pytest.mark.rendering
def test_the_solution_in_use_without_a_record_is_kept_before_it_leaves_measure(qtbot, adjusted, qapp):
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME
    from cloudet.register.solution_store import measure_solution, solution_doc, use_in_measure
    from cloudet.data.solutions import load_solutions
    from cloudet.data.registration_files import load_registration

    w = adjusted
    first = load_registration(w.project_state.view.root)["adjustment_id"]  # in use, no record
    s1 = _adjust_and_save(w, qtbot, "one")
    w.register_panes.scans_tab.exclude(("a", "c"), "")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    s2 = _adjust_and_save(w, qtbot, "two")
    use_in_measure(w.project_state.view.root, s1)
    use_in_measure(w.project_state.view.root, s2)
    kept = [r for r in load_solutions(w.project_state.view.root) if r.extra.get("adjustment_id") == first]
    assert len(kept) == 1 and kept[0].extra["inputs_unknown"]  # the first one is still a solution
    w.register_panes.solutions_tab.refresh()
    assert w.register_panes.solutions_tab.items[kept[0].id].data(NAME, INPUTS_MARK) == "?"
    assert solution_doc(w.project_state.view.root, kept[0].id)["adjustment_id"] == first
    assert measure_solution(w.project_state.view.root) == s2
    use_in_measure(w.project_state.view.root, kept[0].id)  # and it can be used again
    assert load_registration(w.project_state.view.root)["adjustment_id"] == first


@pytest.mark.rendering
def test_a_name_that_fails_after_the_record_still_leaves_one_saved_solution(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.register import solution_store
    from cloudet.data.solutions import load_solutions
    from cloudet.gui.common.errors import UserError

    w = adjusted
    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)

    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(solution_store, "rename_solution", broken)
    from PySide6.QtWidgets import QDialog, QInputDialog

    w.run_dialog = lambda dlg: (dlg.setTextValue("base") if isinstance(dlg, QInputDialog) else None) or QDialog.Accepted
    with pytest.raises(UserError, match="without a name"):
        w.files.save_solution()
    assert len(load_solutions(w.project_state.view.root)) == 1 and w.project_state.view.pending is None  # saved once: not to be saved again


@pytest.mark.rendering
def test_compare_shows_a_cone_left_out_and_tests_what_each_leaves_out_both_ways(qtbot, adjusted, qapp):
    from cloudet.register.solution_store import compare_solutions
    from cloudet.register.use_switch import set_use
    from cloudet.data.markers import MarkerSet, Observation, save_markers

    w = adjusted
    save_markers(w.project_state.view.root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0)),
                                            Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                            Observation("c", "T1", (2100.0, -400.0, 1100.0))], sigma_mm=0.03))
    w.files.refresh_from_disk()
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    s1 = _adjust_and_save(w, qtbot, "all")
    w.register_panes.scans_tab.exclude(("a", "b"), "")
    set_use(w.project_state.view.root, ("cone", "c", "T1"), False)
    w.files.refresh_from_disk()
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    s2 = _adjust_and_save(w, qtbot, "no a–b, no T1@c")
    w.register_panes.scans_tab.include(("a", "b"))
    w.register_panes.scans_tab.exclude(("a", "c"), "")
    set_use(w.project_state.view.root, ("cone", "c", "T1"), True)
    w.files.refresh_from_disk()
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.registration.precheck_stale(), timeout=60_000)
    s3 = _adjust_and_save(w, qtbot, "no a–c")
    res = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, s1, s2)
    assert any(d[0] == "cones used" and "T1@c" in d[1] for d in res["differs"])  # the cone unticked
    rows = [r[0] for b in res["left_out"] for r in b["rows"]]
    assert "cone T1 in c" in rows and "overlap a ↔ b" in rows
    both = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, s2, s3)
    assert {b["leaver"] for b in both["left_out"]} == {s2, s3}  # each leaves out what the other uses


@pytest.mark.rendering
def test_this_overlap_alone_places_the_source_by_the_icp(qtbot, adjusted, qapp, monkeypatch):
    import numpy as np

    from cloudet.register import overlap_review
    from cloudet.register import face_gap

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentItem(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    seen = {}

    from cloudet.data.pose_files import read_pose_snapshot

    def spy(*a, transforms=None, snapshot=None, **k):
        seen[k.get("progress") or len(seen)] = transforms if transforms is not None else snapshot.pose.transforms
        raise ValueError("stop here")
    monkeypatch.setattr(face_gap, "face_gap_project", spy)
    T = w.project_state.view.transforms
    for place in ("joint", "alone"):
        seen.clear()
        with pytest.raises(ValueError):
            overlap_review.face_review(w.project_state.view.root, lk, 0, place, read_pose_snapshot(w.project_state.view.root))
        tr = next(iter(seen.values()))
        assert tr is not None
        want = T[lk.target] @ lk.icp if place == "alone" else T[lk.source]
        np.testing.assert_allclose(tr[lk.source], want)
        np.testing.assert_allclose(tr[lk.target], T[lk.target])


@pytest.mark.rendering
def test_a_review_finishing_after_another_overlap_is_chosen_is_not_shown(qtbot, adjusted, qapp):
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    keys = [k for k in st.items if k[1]]
    st.tree.setCurrentItem(st.items[keys[0]])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    st.review_face(0, "joint")
    st.tree.setCurrentItem(st.items[next(k for k in keys if set(k[1]) != set(keys[0][1]))])  # another, meanwhile
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.face_review.look is None or not w.register_panes.face_review.current  # not shown as the current one


@pytest.mark.rendering
def test_a_second_compare_while_one_runs_is_refused(qtbot, adjusted, qapp, monkeypatch):
    from threading import Event

    from cloudet.register import solution_store
    from cloudet.gui.common.errors import UserError

    real = solution_store.compare_solutions
    release = Event()

    def compare_after_release(*args, **kwargs):
        assert release.wait(15), "the test did not release Compare"
        return real(*args, **kwargs)

    monkeypatch.setattr(solution_store, "compare_solutions", compare_after_release)
    w = adjusted
    _adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    w.register_panes.solutions_tab.refresh()
    w.register_panes.solutions_tab.tree.setCurrentItem(w.register_panes.solutions_tab.items[w.project_state.view.solution])
    w.registration.compare()
    try:
        with pytest.raises(UserError, match="running already"):
            w.registration.compare()
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)



# ---------------------------------------------------------------------- newgui_5


@pytest.mark.rendering
def test_with_icp_overlaps_off_the_tree_and_card_say_so_without_marks(qtbot, adjusted, qapp):
    w = adjusted
    w.register_panes.summary.boxes["use_edges"].setChecked(False)
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    flags = [it.text(1) for k, it in st.items.items() if k[1]]
    assert flags and all(f == "not used (setting)" for f in flags)  # no "*", no "Next Adjust: uses it"
    assert all(it.foreground(1).color().name() != "#b00020" for k, it in st.items.items() if k[1])  # no red
    st.tree.setCurrentItem(next(it for k, it in st.items.items() if k[1]))
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert "not used (setting)" in w.register_panes.card.text() and "Adjust now: not used (setting: ICP overlaps off)" in w.register_panes.card.toolTip()
    assert "*" not in w.register_panes.card.text() and "press Adjust" not in w.register_panes.card.text()



def test_leaving_an_overlap_out_never_makes_a_precheck_sigma_smaller(project):
    from cloudet.data.store import load_settings
    from cloudet.data.overlap_exclusions import add_edge_exclusion
    from cloudet.register.precheck import precheck

    params = load_settings(project).registration
    pc = precheck(project, params, face_cache={})
    assert pc.weights and all(v == 1.0 for v in pc.weights.values()), pc.weights  # the prior σ: no VCE
    before = {r.scan: r.t_std_um for r in pc.scans}
    add_edge_exclusion(project, "a", "c", "", reason_required=False)
    after = {r.scan: r.t_std_um for r in precheck(project, params, face_cache={}).scans}
    moved = {s: (before[s], after[s]) for s in before if before[s] is not None}
    assert all(b2 >= b1 - 1e-9 for b1, b2 in moved.values()), moved  # the prior σ: never smaller
    assert any(b2 > b1 + 1e-6 for b1, b2 in moved.values())  # and some larger



def test_a_cylinder_grows_as_one_face_and_is_told_from_a_plane():
    from cloudet.register.overlap_faces import directions, overlap_faces
    from cloudet.register.precheck import OverlapHold

    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi, 40000)
    y = rng.uniform(0, 400, 40000)
    cyl = np.c_[1000 + 150 * np.cos(t), y, 150 * np.sin(t)]  # a half cylinder, axis +y, r 150 mm
    g = rng.uniform(0, 400, (30000, 2))
    wall = np.c_[np.full(30000, 1300.0), g[:, 0], g[:, 1] - 200]  # a plane x = 1300
    A = np.vstack([cyl, wall])
    B = A + rng.normal(scale=0.01, size=A.shape)
    found = overlap_faces(B, A, np.eye(4), overlap_mm=3.0)
    kinds = {f.kind: f for f in found.faces[:2]}
    assert set(kinds) == {"cylinder", "plane"}
    c = kinds["cylinder"]
    assert c.radius_mm == pytest.approx(150, abs=1) and abs(c.normal[1]) > 0.999  # its axis +y, its radius
    assert c.n_points > 0.9 * sum(f.n_points for f in found.faces if f.kind != "plane")  # one face, not bands
    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6
    H[3:, 3:] = np.diag([1e4, 1e2, 1e4])  # y (along the axis) weakest
    d = directions(H, 1.0, [kinds["cylinder"]])
    assert d["holds"][0][2] == "cylinder" and d["weakest"][0] == "along the axis of face A"
    h = OverlapHold("a", "b", d["sigmas_um"], d["faces"], d["holds"], d["weakest"])
    assert h.text().startswith("1 cylinder (axis ≈ +y, r 150 mm, 100% of the ICP's points): holds across it")


@pytest.mark.rendering
def test_a_cylinder_is_reviewed_unrolled_and_shown_by_the_old_window_s_display(adjusted, qapp, tmp_path):
    from cloudet.register.cylinder_surface import cylinder_review
    from cloudet.register.overlap_review import OverlapLook
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.scans import Scan, ScanSet, save_scans
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(5)
    t = rng.uniform(0, np.pi, 60000)
    y = rng.uniform(0, 300, 60000)

    def cyl(r):
        return np.c_[150 * 0 + r * np.cos(t), y, r * np.sin(t)] + np.array([1000.0, 0.0, 0.0])

    root = tmp_path / "cyl"
    (root / "ply").mkdir(parents=True)
    write_ply_xyz(root / "ply" / "t.ply", cyl(120.0))
    write_ply_xyz(root / "ply" / "s.ply", cyl(120.2))  # the source's surface 0.2 mm outside
    save_scans(root, ScanSet([Scan("t", "ply/t.ply", fixed=True), Scan("s", "ply/s.ply")]))
    found = overlap_faces(cyl(120.2), cyl(120.0), np.eye(4), overlap_mm=3.0)
    f = found.faces[0]
    assert f.kind == "cylinder" and f.radius_mm == pytest.approx(120.1, abs=0.2)
    look = OverlapLook("s", "t", np.eye(4), found)
    face, gaps, to_world = cylinder_review(root, look, f, {"s": np.eye(4), "t": np.eye(4)})
    assert gaps["s"].summary["median_um"] == pytest.approx(200, abs=20)  # its radial difference
    assert gaps["t"].summary["median_um"] == pytest.approx(-200, abs=20)
    assert np.ptp(face.uvh[:, 0]) > 300  # u: along the circumference (unrolled), not a plane's
    p = to_world(0.0, 0.0)
    assert abs(np.hypot(p[0] - 1000.0, p[2]) - f.radius_mm) < 0.5  # (u, v) put back on the cylinder
    from cloudet.register.face_gap import datum_words, legend_entries

    assert face.surface == "cylinder" and "the cylinder" in datum_words(face, short=True)
    rows, _u = legend_entries(face, list(gaps.values()))
    assert all("outside" in r.short or "inside" in r.short for r in rows)  # radial words, not "in front"
    assert not any(k.startswith("tilt_") for g in gaps.values() for k in g.summary)  # no plane's tilt
    w = adjusted
    w.register_panes.face_review.review.show(face, gaps, scans=["t", "s"], transforms={"s": np.eye(4), "t": np.eye(4)},
                              to_world=to_world)
    assert "cylinder" in w.register_panes.face_review.review.legend_list.item(0).text()
    assert w.register_panes.face_review.review.current_section("u") is not None and len(w.register_panes.face_review.review.section_lines()) == 2



@pytest.mark.rendering
def test_apply_refreshes_the_displayed_cylinder_with_the_saved_band(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.register import overlap_review
    from cloudet.data.store import load_settings
    from cloudet.register.overlap_faces import FacesFound, OverlapFace

    w = adjusted
    view = w.register_panes.face_review
    cylinder = OverlapFace((0, 1, 0), 100, (0, 0, 0), kind="cylinder", radius_mm=120)
    look = overlap_review.OverlapLook("a", "b", np.eye(4), FacesFound([cylinder], 100))
    view.look = look
    view.placement = "alone"
    seen_bands, completed = [], []
    result = object()

    def review_cylinder(_root, _look, face, _transforms, *, band_mm, **_kwargs):
        assert face is cylinder
        seen_bands.append(band_mm)
        return result, {}, None

    def show_review(look_now, index, placement, face, *_args, **_kwargs):
        completed.append((look_now is look, index, placement, face))

    monkeypatch.setattr(overlap_review, "cylinder_review", review_cylinder)
    monkeypatch.setattr(view, "show_review", show_review)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.register_settings.page)
    w.register_panes.register_settings.editors["v", "review_band_mm"].setValue(1.0)
    w.register_panes.register_settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert load_settings(w.project_state.view.root).rules.review_band_mm == 1.0
    assert seen_bands == [1.0]
    assert completed == [(True, 0, "alone", result)]


def _noisy(A, seed=1):
    return A + np.random.default_rng(seed).normal(scale=0.01, size=A.shape)


@pytest.mark.parametrize("shape", ["fillet", "tangent", "crease"])
def test_planes_joined_by_a_smooth_turn_are_split_again_not_one_curved_face(shape):
    """One face, one shape: a part grown over smooth turns is split into its planes (and cylinder)."""
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(1)
    N = 60000
    if shape == "fillet":  # two perpendicular walls joined by an r 80 mm fillet
        t = rng.uniform(0, np.pi / 2, N // 2)
        y = rng.uniform(0, 300, N // 2)
        A = np.vstack([np.c_[80 * np.cos(t), y, 80 * np.sin(t)],
                       np.c_[np.full(N, 80.0), rng.uniform(0, 300, N), -rng.uniform(0, 300, N)],
                       np.c_[-rng.uniform(0, 300, N), rng.uniform(0, 300, N), np.full(N, 80.0)]])
        want = {"plane": 2, "cylinder": 1}
    elif shape == "tangent":  # a plane tangent to a half cylinder (r 150 mm)
        t = rng.uniform(-np.pi / 2, np.pi / 2, N)
        g = rng.uniform(0, 300, (N, 2))
        A = np.vstack([np.c_[150 * np.cos(t), rng.uniform(0, 300, N), 150 * np.sin(t)],
                       np.c_[-g[:, 0], g[:, 1], np.full(N, 150.0)]])
        want = {"plane": 1, "cylinder": 1}
    else:  # two planes 7° apart meeting at a crease
        a = np.radians(7)
        g = rng.uniform(0, 300, (N, 2))
        A = np.vstack([np.c_[g[:, 0], g[:, 1], np.zeros(N)],
                       np.c_[-g[:, 0] * np.cos(a), g[:, 1], g[:, 0] * np.sin(a)]])
        want = {"plane": 2}
    found = overlap_faces(_noisy(A), A, np.eye(4), overlap_mm=3.0)
    big = [f for f in found.faces if f.n_points >= 0.1 * found.n_overlap]
    got = {k: sum(f.kind == k for f in big) for k in ("plane", "cylinder", "curved")}
    assert all(got[k] == v for k, v in want.items()) and got["curved"] == 0, got


def test_each_icp_point_s_label_is_its_own_face():
    """The labels and the faces agree: a cylinder's label is on the cylinder's points, a plane's on the plane's."""
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi, 40000)
    cyl = np.c_[1000 + 150 * np.cos(t), rng.uniform(0, 400, 40000), 150 * np.sin(t)]
    g = rng.uniform(0, 400, (30000, 2))
    wall = np.c_[np.full(30000, 1300.0), g[:, 0], g[:, 1] - 200]
    A = np.vstack([cyl, wall])
    found = overlap_faces(_noisy(A, 3), A, np.eye(4), overlap_mm=3.0)
    for k, f in enumerate(found.faces[:2]):
        P = found.points[found.labels == k]
        if f.kind == "cylinder":
            q = P - np.asarray(f.axis_point)
            q -= np.outer(q @ f.axis, f.axis)
            assert np.abs(np.linalg.norm(q, axis=1) - f.radius_mm).max() < 3.0
        else:
            assert np.abs((P - np.asarray(f.centroid)) @ np.asarray(f.normal)).max() < 3.0


def test_a_cylinder_review_is_the_same_moved_and_turned(tmp_path):
    """The cylinder's Review in the registered frame: the same d and (u, v) → points moved with the scans."""
    from scipy.spatial.transform import Rotation

    from cloudet.register.cylinder_surface import cylinder_review
    from cloudet.register.overlap_review import OverlapLook
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.scans import Scan, ScanSet, save_scans
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(5)
    t = rng.uniform(0, np.pi, 60000)
    y = rng.uniform(0, 300, 60000)

    def cyl(r):
        return np.c_[1000.0 + r * np.cos(t), y, r * np.sin(t)]

    root = tmp_path / "cyl"
    (root / "ply").mkdir(parents=True)
    write_ply_xyz(root / "ply" / "t.ply", cyl(120.0))
    write_ply_xyz(root / "ply" / "s.ply", cyl(120.2))
    save_scans(root, ScanSet([Scan("t", "ply/t.ply", fixed=True), Scan("s", "ply/s.ply")]))
    found = overlap_faces(cyl(120.2), cyl(120.0), np.eye(4), overlap_mm=3.0)
    f = found.faces[0]
    look = OverlapLook("s", "t", np.eye(4), found)
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix()
    M[:3, 3] = [300.0, -120.0, 75.0]
    face0, g0, w0 = cylinder_review(root, look, f, {"s": np.eye(4), "t": np.eye(4)})
    face1, g1, w1 = cylinder_review(root, look, f, {"s": M, "t": M})
    assert g1["s"].summary["median_um"] == pytest.approx(g0["s"].summary["median_um"], abs=5)
    assert g1["s"].summary["median_um"] == pytest.approx(200, abs=20)
    for u, v in ((0.0, 0.0), (50.0, 30.0), (-80.0, 120.0)):
        assert np.allclose(w1(u, v), M[:3, :3] @ w0(u, v) + M[:3, 3], atol=1e-6)


@pytest.mark.rendering
def test_a_review_left_by_another_overlap_goes_and_draws_nothing_on_its_view(qtbot, adjusted, qapp):
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    from PySide6.QtCore import Qt

    keys = [k for k in st.items if (d := st.items[k].data(0, Qt.UserRole)) and d[0] == "overlap"]
    st.tree.setCurrentItem(st.items[keys[0]])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    w.register_panes.card_table.selectRow(0)
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    fr = w.register_panes.face_review
    assert fr.current and len(w.placed_view.overlay_lines) == 2
    w.placed_view.redraw()  # a redraw keeps the lines drawn
    if w.view3d.plotter is not None:
        assert len(w.view3d.scene.section_actors) == 2
    st.tree.setCurrentItem(st.items[keys[1]])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.placed_view.overlay_lines == [] and not fr.isEnabled()  # greyed, its dock says what it shows
    assert "From the previous selection." in w.register_panes.review_dock.toolTip() and "face A of" in w.register_panes.review_dock.toolTip()
    fr.review.step("v", 1)  # a step on the Review left behind: nothing drawn on the other overlap's view
    assert w.placed_view.overlay_lines == []


@pytest.mark.rendering
def test_a_review_asked_for_just_before_a_use_switch_still_comes(qtbot, adjusted, qapp):
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentItem(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    w.register_panes.card_table.selectRow(0)  # the Review asked for …
    w.register_panes.card_check.setChecked(not w.register_panes.card_check.isChecked())  # … and the use switched before it comes
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.face_review.current and w.register_panes.face_review.rows


def test_compare_aligns_the_two_solutions_so_a_common_motion_is_no_difference():
    from scipy.spatial.transform import Rotation

    from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, aligned_moves

    rng = np.random.default_rng(2)
    Ta, pts, centres = {}, {}, {}
    for i, s in enumerate(["s1", "s2", "s3", "s4"]):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec(rng.normal(scale=0.3, size=3)).as_matrix()
        T[:3, 3] = rng.normal(scale=2000, size=3)
        Ta[s] = T
        lo = rng.normal(scale=500, size=3)
        hi = lo + rng.uniform(300, 1500, 3)
        pts[s] = np.vstack([[[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                            [(lo + hi) / 2]])
        centres[s] = (lo + hi) / 2
    M = np.eye(4)  # another frame: 3 m and 68° away
    M[:3, :3] = Rotation.from_euler("z", 68, degrees=True).as_matrix()
    M[:3, 3] = [3000.0, -1500.0, 800.0]
    Tb = {s: M @ T for s, T in Ta.items()}
    al = aligned_moves(Ta, Tb, pts, centres)
    assert al.mode == ALIGN_ALL
    assert all(np.linalg.norm(d) < 1e-6 and np.linalg.norm(r) < 1e-6 for _s, d, r in al.moves)  # no difference
    assert al.turn_urad == pytest.approx(np.radians(68) * 1e6, rel=1e-6)  # the motion is the common shift
    assert np.allclose(al.G, np.linalg.inv(M), atol=1e-9)
    fx = aligned_moves(Ta, Tb, pts, centres, mode=ALIGN_FIXED, fixed="s1")
    assert all(np.linalg.norm(d) < 1e-6 for _s, d, _r in fx.moves) and fx.mode == ALIGN_FIXED
    # one scan moved 300 µm along +x of a's frame: it alone differs (by all scans, a little spread over the rest)
    Tc = dict(Tb)
    Tc["s3"] = M @ (np.r_[np.c_[np.eye(3), [0.3, 0.0, 0.0]], [[0, 0, 0, 1]]] @ Ta["s3"])
    one = aligned_moves(Ta, Tc, pts, centres, mode=ALIGN_FIXED, fixed="s1")
    assert one.moves[0][0] == "s3" and np.allclose(one.moves[0][1], [300.0, 0.0, 0.0], atol=1e-6)
    assert all(np.linalg.norm(d) < 1e-6 for s, d, _r in one.moves if s != "s3")


@pytest.mark.rendering
def test_a_key_on_the_measure_radios_changes_nothing(qtbot, adjusted, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from cloudet.register.solution_store import measure_solution

    w = adjusted
    _adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    before = measure_solution(w.project_state.view.root)
    rb = st.radios[before]
    rb.setFocus()
    QTest.keyClick(rb, Qt.Key_Down)
    QTest.keyClick(rb, Qt.Key_Up)
    assert measure_solution(w.project_state.view.root) == before and rb.focusPolicy() == Qt.NoFocus


@pytest.mark.rendering
def test_naming_the_solution_in_use_that_fails_halfway_shows_what_is_on_the_disk(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.register import solution_store
    from cloudet.register.solution_store import IN_USE, measure_solution

    w = adjusted
    _adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    assert IN_USE in st.items

    def broken(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(solution_store, "rename_solution", broken)
    w.raise_errors = False
    st.items[IN_USE].setText(1, "first")
    w.raise_errors = True
    kept = measure_solution(w.project_state.view.root)
    assert kept != IN_USE and IN_USE not in st.items and kept in st.items and st.radios[kept].isChecked()


@pytest.mark.rendering
def test_results_finishing_after_another_row_is_chosen_never_take_the_card_or_the_review(qtbot, adjusted, qapp, monkeypatch):
    from threading import Event

    from PySide6.QtCore import Qt

    from cloudet.register import overlap_review

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    from cloudet.register import overlap_residuals

    real_d, real_look = overlap_residuals.faces_d, overlap_review.look_at_overlap
    release_faces = Event()

    def faces_after_release(*args, **kwargs):
        assert release_faces.wait(15), "the test did not release face residuals"
        return real_d(*args, **kwargs)

    monkeypatch.setattr(overlap_residuals, "faces_d", faces_after_release)
    keys = [k for k in st.items if (d := st.items[k].data(0, Qt.UserRole)) and d[0] == "overlap"]
    st.tree.setCurrentItem(st.items[keys[0]])
    try:
        wait_for_result(qtbot, lambda: st.look_result is not None and "faced" in w.job_queue.active, timeout=60_000)
        scan_item = st.nodes["scan", keys[0][0]]
        st.tree.setCurrentItem(scan_item)
        assert scan_item.data(0, Qt.UserRole)[0] == "scan"
    finally:
        release_faces.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert "SCAN " in w.register_panes.card.text() and not w.register_panes.card_table.isVisible()
    # a Review finishing after another overlap is chosen (its look slower than the Review)
    st.tree.setCurrentItem(st.items[keys[0]])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    release_look = Event()

    def look_after_release(*args, **kwargs):
        assert release_look.wait(60), "the test did not release the new overlap"
        return real_look(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "look_at_overlap", look_after_release)
    w.registration.face_cache.clear()
    try:
        st.review_face(0, "joint")
        st.tree.setCurrentItem(st.items[keys[1]])
        wait_for_result(qtbot, lambda: "review" not in w.job_queue.active, timeout=60_000)
    finally:
        release_look.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert not w.register_panes.face_review.current and "From the previous selection." in w.register_panes.review_dock.toolTip() \
        or w.register_panes.face_review.look is None


@pytest.mark.rendering
def test_a_dock_is_never_brought_forward_outside_register_and_compare_judges_its_pair(qtbot, adjusted, qapp):
    w = adjusted
    base = _adjust_and_save(w, qtbot, "base")
    other = _adjust_and_save(w, qtbot, "other")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    st.tree.clearSelection()
    st.items[base].setSelected(True)
    st.items[other].setSelected(True)
    w.registration.compare()
    st.tree.clearSelection()
    st.items[base].setSelected(True)  # another pair (base against the one in use) chosen meanwhile
    w.set_workspace("mark")
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert not w.register_panes.compare_dock.isVisibleTo(w)  # Register's dock: not shown in Mark
    assert "From the previous selection." in w.register_panes.compare_dock.toolTip()
    w.set_workspace("register")


def test_the_common_shift_is_the_same_whichever_way_the_same_motion_is_found_and_never_a_mirror():
    from scipy.spatial.transform import Rotation

    from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, aligned_moves, kabsch

    rng = np.random.default_rng(4)
    Ta, pts, centres = {}, {}, {}
    for s in ("s1", "s2", "s3"):
        T = np.eye(4)
        T[:3, 3] = rng.normal(scale=1000, size=3)
        Ta[s] = T
        pts[s] = rng.normal(scale=300, size=(9, 3))
        centres[s] = pts[s][-1]
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("z", 5, degrees=True).as_matrix()
    M[:3, 3] = [100.0, 0.0, 0.0]
    Tb = {s: M @ T for s, T in Ta.items()}
    a = aligned_moves(Ta, Tb, pts, centres, mode=ALIGN_ALL)
    f = aligned_moves(Ta, Tb, pts, centres, mode=ALIGN_FIXED, fixed="s1")
    assert np.allclose(a.G, f.G) and a.shift_um == pytest.approx(f.shift_um, rel=1e-9)
    P = rng.normal(size=(20, 3))
    G = kabsch(P, P * np.array([1.0, 1.0, -1.0]))  # a mirror image: the best rotation, never a reflection
    assert np.linalg.det(G[:3, :3]) == pytest.approx(1.0)


@pytest.mark.rendering
def test_the_table_s_d_are_each_placement_s_own(qtbot, adjusted, qapp):
    from cloudet.register.overlap_residuals import FaceD
    from cloudet.register.overlap_faces import cached_thinned_cloud, named_faces

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentItem(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    by = {s.id: s for s in w.project_state.view.scans.scans}
    src = cached_thinned_cloud(w.project_state.view.root, by[lk.source], w.project_state.view.settings.registration.voxel_mm)[0]
    tgt = cached_thinned_cloud(w.project_state.view.root, by[lk.target], w.project_state.view.settings.registration.voxel_mm)[0]
    f = named_faces(lk.found)[0]
    fd = FaceD(src, tgt, lk.icp, lk.found, lk.found.faces.index(f))
    T = w.project_state.view.transforms
    joint = np.linalg.inv(T[lk.target]) @ T[lk.source]
    assert st.d2[0][0] == pytest.approx(fd.d_um(joint)) and st.d2[0][1] == pytest.approx(fd.d_um(lk.icp))



def test_compare_scales_are_1_2_5_times_a_power_of_ten():
    from cloudet.gui.register.comparison_marks import _scale, _scale_up

    for raw in (0.3, 3, 30, 48, 300, 1234):
        for k in (_scale(raw), _scale_up(raw)):
            m = k / 10 ** np.floor(np.log10(k) + 1e-9)
            assert round(m, 6) in (1, 2, 5), (raw, k)
        assert _scale(raw) <= raw <= _scale_up(raw) * (1 + 1e-9)
    assert _scale_up(48) == 50 and _scale_up(30) == 50 and _scale_up(3) == 5


def test_the_compare_scan_column_sorts_by_number():
    from cloudet.gui.register.comparison import _natural

    assert sorted(["scan_10", "scan_2", "scan_1a", "scan_1"], key=_natural) == ["scan_1", "scan_1a", "scan_2", "scan_10"]


@pytest.mark.rendering
def test_an_overlap_card_s_test_line_is_the_test_s_own_chi2(adjusted, qapp):
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    r = next(r for r in st.rows if r.test_p is not None)
    r.chi2_dof, r.test_chi2, r.test_dof = 0.9, 30.0, 6  # the fit's χ²/dof and the test's differ
    item = next(it for k, it in st.items.items() if k[1] == r.pair)
    st.tree.clearSelection()
    st.tree.setCurrentItem(item)
    st.selected(item)
    assert "test:" in w.register_panes.card.text() and "χ²/dof 5.00, p" in w.register_panes.card.text()
    assert "residuals in the solution's fit: χ²/dof 0.90" in w.register_panes.card.toolTip()
