from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("open3d")

from PySide6.QtCore import QItemSelectionModel, QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QDialog

from cloudet.data.overlap_exclusions import add_edge_exclusion
from cloudet.data.registration_files import ACTIVE_SOLUTION, load_registration, load_transforms, transforms_path
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.solutions import load_solutions
from cloudet.gui.register.comparison_marks import comparison_marks
from cloudet.gui.register.solutions import INPUTS_MARK, NAME
from cloudet.register.results import adjust_project, adjustment_with_inputs
from cloudet.register.solution_align import aligned_moves
from cloudet.register.solution_commands import keep_solution
from cloudet.register.solution_comparison import compare_solutions
from cloudet.data.solution_catalogue import measure_solution, solution_doc, solution_names

from tests.support.window_actions import wait_for_result
from tests.support.adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls
from tests.support.register_testbed import open_window


@dataclass(frozen=True)
class SavedAlternatives:
    base: str
    without_overlap: str
    active_before: bytes


@pytest.fixture(scope="module")
def solution_catalog(walls, tmp_path_factory):
    """Build the two saved inputs once; each window opens its own copy."""
    root = tmp_path_factory.mktemp("comparison") / "project"
    shutil.copytree(walls, root)
    settings = load_settings(root)
    adjust_project(root, settings.registration)
    save_settings(root, replace(settings, detection=replace(settings.detection, local_radius_mm=30.0)))
    active = transforms_path(root).read_bytes()

    def save(name):
        result, versions = adjustment_with_inputs(root, settings.registration)
        solution, warning = keep_solution(root, result, versions, name=name)
        assert not warning
        return solution.id

    base = save("base")
    add_edge_exclusion(root, "a", "c", "a solution without it")
    alternative = save("no a–c")
    return root, SavedAlternatives(base, alternative, active)


@pytest.fixture
def saved_alternatives(solution_catalog):
    return solution_catalog[1]


@pytest.fixture
def comparison_project(solution_catalog, tmp_path):
    original, saved = solution_catalog
    root = tmp_path / "comparison"
    shutil.copytree(original, root)
    return root, saved


@pytest.fixture
def comparison_window(qtbot, comparison_project):
    root, _ = comparison_project
    with open_window(qtbot, root) as window:
        yield window


def _choose_solutions(window, *ids):
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    solutions.tree.clearSelection()
    for solution_id in ids:
        solutions.tree.selectionModel().select(
            solutions.solution_index(solution_id), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    return solutions


@pytest.fixture
def compared_alternatives(comparison_window, qtbot, saved_alternatives):
    window = comparison_window
    saved = saved_alternatives
    _choose_solutions(window, saved.base, saved.without_overlap)
    assert window.registration.compare_pair() == (saved.base, saved.without_overlap)
    window.registration.compare()
    assert window.statusBar().currentMessage() == "Comparing base and no a–c …"
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    return window.register_panes.compare_view


def test_reports_overlap_uncertainty(comparison_project):
    root, saved = comparison_project
    settings = load_settings(root)
    prior = solution_doc(root, saved.without_overlap)["params"]["icp_shared_sigma_mm"]
    params = replace(settings.registration, icp_shared_sigma_mm=1.5)
    save_settings(root, replace(settings, registration=params))
    solved, versions = adjustment_with_inputs(root, params)
    later, warning = keep_solution(root, solved, versions, name="Wider overlap uncertainty")
    assert not warning

    comparison = compare_solutions(root, params, saved.without_overlap, later.id)

    assert ("shared ICP σ", f"{prior} mm", "1.5 mm") in comparison["differs"]


@pytest.mark.rendering
def test_saving_alternative_keeps_active(adjusted, qtbot):
    """Saving alternatives keeps the active solution."""
    window = adjusted
    active = transforms_path(window.project_state.view.root)
    before = active.read_bytes()
    base = adjust_and_save(window, qtbot, "base")
    assert active.read_bytes() == before
    panes = window.register_panes
    panes.tabs.setCurrentWidget(panes.solutions_tab.page)
    assert {ACTIVE_SOLUTION, base} <= set(panes.solutions_tab.solution_ids)
    panes.scans_tab.exclude(("a", "c"), "a solution without it")
    wait_for_result(qtbot, lambda: not window.job_queue.active and not panes.precheck.stale(), timeout=60_000)
    adjust_and_save(window, qtbot, "no a–c")
    assert active.read_bytes() == before


@pytest.mark.rendering
def test_list_describes_alternatives(comparison_window, saved_alternatives):
    """List describes alternative solutions."""
    saved = saved_alternatives
    root = comparison_window.project_state.view.root
    records = {record.id: record for record in load_solutions(root)}
    record = records[saved.without_overlap]
    assert not hasattr(record, "parent") and "parent" not in record.solution_payload()
    assert solution_names(root) == {saved.base: "base", saved.without_overlap: "no a–c"}
    assert record.extra["excluded_edges"][0]["scans"] == ["a", "c"]

    solutions = comparison_window.register_panes.solutions_tab
    solutions.refresh()
    radio = solutions.radios[ACTIVE_SOLUTION]
    solutions.refresh()
    item = solutions.solution_index(saved.without_overlap, NAME)
    assert not item.parent().isValid() and item.data(INPUTS_MARK) == ""
    model = solutions.tree.model()
    assert [model.headerData(column, Qt.Horizontal) for column in range(model.columnCount())] == [
        "Measure", "solution", "cones", "stickers", "ICP", "photo", "cone\nshift", "frame"]
    assert [item.siblingAtColumn(column).data() for column in (4, 5, 7)] == ["✓", "", "a"]
    assert "Left out: overlap a–c" in item.siblingAtColumn(4).data(Qt.ToolTipRole)
    assert "Held σ: " in item.siblingAtColumn(7).data(Qt.ToolTipRole)
    assert "Measure uses" in model.headerData(0, Qt.Horizontal, Qt.ToolTipRole) and radio.isChecked()
    assert solutions.radios[ACTIVE_SOLUTION] is radio


@pytest.mark.rendering
def test_components_use_reference_frame(compared_alternatives):
    """Moved scans show the components in the reference frame."""
    _assert_comparison_table(compared_alternatives)


@pytest.mark.rendering
def test_left_out_reports_the_overlap_test(compared_alternatives):
    table = compared_alternatives.left
    rows = [[table.model().index(row, column).data() for column in range(3)] for row in range(table.model().rowCount())]
    excluded = next(row for row in rows if row[0] == "overlap a ↔ c")
    assert "/" in excluded[1] and float(excluded[2]) >= 0


@pytest.mark.rendering
def test_left_out_has_no_aggregate(compared_alternatives):
    table = compared_alternatives.left
    labels = (table.model().index(row, 0).data() for row in range(table.model().rowCount()))
    assert not any("together" in label for label in labels)


@pytest.mark.rendering
def test_alignment_fallback_is_visible(compared_alternatives):
    view = compared_alternatives
    alignment = view.res["align"]
    result = dict(view.res, align=dict(alignment, points={}, centres={}))
    result["moves"] = aligned_moves(**result["align"])
    view.show_result(result, *view.labels, pair=view.pair)
    assert view.align.currentText() == "the fixed scan"
    assert "fewer than three" in view.alignment_notice.text()
    assert "relative to a (the fixed scan)" in view.moved_head.text()



@pytest.mark.rendering
def test_names_inputs_without_record_keys(compared_alternatives):
    view = compared_alternatives
    results = dict(view.res, differs=[], inputs=["photogrammetry_matches"])

    view.show_result(results, *view.labels, pair=view.pair)

    assert "Same registration choices · different inputs: photo-to-sticker pairs" in view.head.text()


@pytest.mark.rendering
def test_marks_reference_scan_in_table(compared_alternatives):
    view = compared_alternatives
    alignment = dict(view.res["align"], fixed=None, points={}, centres={})
    results = dict(view.res, align=alignment, moves=aligned_moves(**alignment))

    view.show_result(results, *view.labels, pair=view.pair)

    assert view.align.currentText() == "a (reference)"
    assert "first shared scan by name" in view.align.toolTip()
    reference = view.moved.index_for_row("a")
    assert reference.data() == "a (reference)"
    assert [reference.siblingAtColumn(column).data() for column in (2, 3, 4, 6, 7, 8)] == ["0"] * 6


@pytest.mark.rendering
def test_weights_identify_their_solutions(compared_alternatives):
    table = compared_alternatives.weights
    assert [table.model().headerData(column, Qt.Horizontal) for column in range(3)] == [
        "type", "uncertainty · base", "uncertainty · no a–c",
    ]


@pytest.mark.rendering
def test_mark_pick_reuses_point_cloud(comparison_window, qtbot, compared_alternatives):
    """Comparison marks select a scan without uploading points."""
    compare = compared_alternatives
    _inspect_comparison_marks(comparison_window, qtbot, compare, compare.moved)


@pytest.mark.rendering
def test_fixed_alignment_keeps_selected_scan(comparison_window, compared_alternatives):
    """Aligning by the fixed scan keeps the selected scan."""
    compare = compared_alternatives
    other_scan = compare.moved.model().index(1, 0).data(Qt.UserRole)
    compare.picked(other_scan)
    compare.tabs.setCurrentIndex(2)
    compare.align.setCurrentText("the fixed scan")
    assert compare.align.currentText() == "the fixed scan" and "axes of base" in compare.moved_head.text()
    assert compare.tabs.currentIndex() == 2
    assert compare.chosen() == other_scan and comparison_window.placed_view.content.selected_scan == other_scan
    assert compare.moved.currentIndex().data(Qt.UserRole) == other_scan


@pytest.mark.rendering
def test_old_pair_results_are_stale(comparison_window, saved_alternatives, compared_alternatives):
    """Comparison marks results from another pair as stale."""
    panes = comparison_window.register_panes
    saved = saved_alternatives
    compared_alternatives.align.setCurrentText("the fixed scan")
    compared_alternatives.align.setCurrentText("all scans")
    assert "base and no a–c" in panes.compare_dock.toolTip()
    assert "From the previous selection." not in panes.compare_dock.toolTip()
    _choose_solutions(comparison_window, saved.without_overlap)
    assert "From the previous selection." in panes.compare_dock.toolTip()
    assert not compared_alternatives.isEnabled()
    solutions = panes.solutions_tab
    solutions.tree.selectionModel().select(
        solutions.solution_index(saved.base), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    assert "From the previous selection." not in panes.compare_dock.toolTip()
    assert compared_alternatives.isEnabled()


@pytest.mark.rendering
def test_scan_selection_keeps_other_scene(comparison_window, saved_alternatives, compared_alternatives):
    """Comparison scan changes leave the positions scene alone."""
    window = comparison_window
    panes = window.register_panes
    saved = saved_alternatives
    compare = compared_alternatives
    chosen = panes.solutions_tab.chosen()
    panes.tabs.setCurrentWidget(panes.scans_tab.page)
    assert getattr(window.placed_view.content, "on_pick", None) is None
    assert "Compare" not in getattr(window.placed_view.content, "label", "")
    compare.moved.selectRow(compare.moved.model().rowCount() - 1)
    assert getattr(window.placed_view.content, "on_pick", None) is None
    assert "Compare" not in getattr(window.placed_view.content, "label", "")
    panes.tabs.setCurrentWidget(panes.solutions_tab.page)
    assert panes.solutions_tab.chosen() == chosen
    assert set(window.registration.compare_pair()) == {saved.base, saved.without_overlap}
    assert compare.isEnabled()
    assert "From the previous selection." not in panes.compare_dock.toolTip()
    compare.moved.selectRow(0)
    assert window.placed_view.content.transforms is compare.res["align"]["Ta"]
    assert window.placed_view.content.on_pick == compare.picked


@pytest.mark.rendering
def test_switch_preserves_previous_solution(comparison_window, saved_alternatives, qtbot):
    """Choosing a solution for measure saves the previous one."""
    window = comparison_window
    root = window.project_state.view.root
    saved = saved_alternatives
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    asked = []
    window.dialogs.run = lambda dialog: asked.append(dialog) or QDialog.Accepted
    solutions.radios[saved.without_overlap].click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert not asked
    kept = load_registration(root, saved.without_overlap)
    assert load_registration(root)["adjustment_id"] == kept["adjustment_id"]
    active = load_transforms(root)
    assert all(np.allclose(active[scan], np.asarray(pose)) for scan, pose in kept["transforms"].items())
    assert measure_solution(root) == saved.without_overlap
    assert (root / "registration" / "previous" / "transforms.json").read_bytes() == saved.active_before
    assert "Measure uses: <b>no a–c" in window.solution_label.text()
    assert solutions.radios[saved.without_overlap].isChecked() and not solutions.radios[saved.base].isChecked()
    solutions.radios[saved.base].click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert not asked and measure_solution(root) == saved.base


@pytest.mark.rendering
def test_single_selection_compares_active(comparison_window, saved_alternatives, qtbot):
    """One selected solution is compared with the active one."""
    saved = saved_alternatives
    solutions = comparison_window.register_panes.solutions_tab
    comparison_window.register_panes.tabs.setCurrentWidget(solutions.page)
    solutions.radios[saved.base].click()
    wait_for_result(qtbot, lambda: not comparison_window.job_queue.sequence.busy)
    _choose_solutions(comparison_window, saved.without_overlap)
    solutions.tree.setCurrentIndex(solutions.solution_index(saved.without_overlap))
    assert comparison_window.registration.compare_pair() == (saved.base, saved.without_overlap)


def _assert_comparison_table(cv):
    # above the tabs: what differs, align by, the common shift; three tabs, Scans moved first
    assert "no a–c: " in cv.head.text() and "left out overlap a–c" in cv.head.text()
    assert cv.common.text().startswith("common shift:") and "(removed)" not in cv.common.text()
    assert "removed before" in cv.common.toolTip()
    assert "common shift" not in cv.align.toolTip() and "aligned by" not in cv.common.text()
    assert not cv.moved.horizontalHeader().stretchLastSection()
    assert [cv.tabs.tabText(i) for i in range(cv.tabs.count())] == ["Scans moved", "Left out", "Weights"]
    assert cv.tabs.currentIndex() == 0
    table = cv.moved
    heads = [table.model().headerData(j, Qt.Horizontal) for j in range(table.model().columnCount())]
    assert heads == ["scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"]
    assert cv.moved_head.text() == "no a–c − base · axes of base · translation µm, rotation µrad (right-handed)"
    sizes = {table.model().index(i, 0).data(Qt.UserRole): float(table.model().index(i, 1).data()) for i in range(table.model().rowCount())}
    for sid, d, r in cv.res["moves"].moves:
        assert sizes[sid] == pytest.approx(round(float(np.linalg.norm(d))), abs=0.5)
        row = next(i for i in range(table.model().rowCount()) if table.model().index(i, 0).data(Qt.UserRole) == sid)
        for col, value in zip((2, 3, 4, 6, 7, 8), (*d, *r)):
            expected = "0" if round(value) == 0 else f"{value:+.0f}".replace("-", "−")
            assert table.model().index(row, col).data() == expected
            assert table.model().index(row, col).data(Qt.TextAlignmentRole) & Qt.AlignRight
            assert not table.model().index(row, col).data(Qt.ToolTipRole)
    vals = [float(table.model().index(i, 1).data()) for i in range(table.model().rowCount())]
    assert vals == sorted(vals, reverse=True)  # largest translation first
    table.sortByColumn(5, Qt.DescendingOrder)
    rot = [float(table.model().index(i, 5).data()) for i in range(table.model().rowCount())]
    assert rot == sorted(rot, reverse=True)



def _inspect_comparison_marks(window, qtbot, compare, table):
    # the 3D view: grey scans behind, an arrow per scan and its rotation's axis and arc, the scales written
    viewport = window.view3d
    scene = viewport.displayed_content
    assert scene.scan_opacity == 1.0 and scene.scan_stride == 4
    assert scene.uniform_scan_colour and scene.transforms and scene.arrows and scene.strokes
    assert "arrow: translation ×" in scene.label and "µrad = 90°" in scene.label and "axes of base" in scene.label
    assert {arrow.colour for arrow in scene.arrows} == {stroke.colour for stroke in scene.strokes} == {"#193b78"}
    assert {tip.colour for tip in scene.tips} == {"#193b78"}
    bounds = np.array([viewport.scene.actors_for("scan", scan)[0].GetBounds() for scan in scene.scans])
    cloud_extent = float(np.max(bounds[:, 1::2].max(axis=0) - bounds[:, ::2].min(axis=0)))
    marks, _, _, _ = comparison_marks(compare.res, cloud_extent_mm=cloud_extent)
    for _, center, _, axis, arc, _, _ in marks:
        if len(arc):
            assert len(axis) == 4
            assert any(np.array_equal(stroke.points, [center, arc[0]]) for stroke in scene.strokes)
    # a row chosen: its scan coloured, its marks thicker; a click on a scan in 3D chooses its row
    table.selectRow(0)
    sid0 = table.model().index(0, 0).data(Qt.UserRole)
    focused = viewport.displayed_content
    assert focused.selected_scan == sid0 and any(arrow.width > 1.5 for arrow in focused.arrows)
    assert {stroke.colour for stroke in focused.strokes} == {"#193b78", "#c45a12"}
    assert [point.colour for point in focused.points].count("#c45a12") == 1
    other_sid = table.model().index(1, 0).data(Qt.UserRole)
    plotter = window.view3d.plotter
    if plotter is not None:
        scene_view = window.view3d.scene
        wait_for_result(qtbot, lambda: window.placed_view.reads.worker is None and scene_view.actors_for("scan", other_sid), timeout=60_000)
        actor, = scene_view.actors_for("scan", other_sid)
        with (patch.object(plotter, "add_points", side_effect=AssertionError("selection uploaded points")),
              patch.object(plotter, "render", wraps=plotter.render) as render):
            compare.picked(other_sid)
            render.assert_called_once()
        assert scene_view.actors_for("scan", other_sid) == (actor,)
        assert actor.GetProperty().GetOpacity() == 1.0
        assert actor.GetMapper().GetInput().GetNumberOfPoints() == (len(window.placed_view.points[other_sid]) + 3) // 4
        from pyvista import Color

        _, actor_label = scene_view.actors_for("point", other_sid)
        label = actor_label.GetTextProperty()
        assert label.GetBackgroundOpacity() == 0.0 and not label.GetFrame()
        assert label.GetColor() == pytest.approx(Color("#c45a12").float_rgb)
        assert window.view3d.scene.foreground.renderer.GetLayer() > plotter.renderer.GetLayer()
        assert window.view3d.scene.foreground.renderer.GetActiveCamera() == plotter.renderer.GetActiveCamera()
        assert not window.view3d.scene.foreground.renderer.GetPreserveDepthBuffer()
        assert plotter.renderer.axes_widget.GetEnabled()
        assert window.view3d.axes.GetXAxisLabelText() == "X"
        extents = []
        for size in (QSize(640, 250), QSize(260, 500)):
            window.view3d.eventFilter(plotter, QResizeEvent(size, plotter.size()))
            _, _, x, y = plotter.renderer.axes_widget.GetViewport()
            extents.append((x * size.width(), y * size.height()))
        assert extents[0] == pytest.approx(extents[1])
        assert extents[0][0] == pytest.approx(extents[0][1])
        window.view3d.eventFilter(plotter, QResizeEvent(plotter.size(), plotter.size()))
    else:
        compare.picked(other_sid)
    assert table.currentIndex().data(Qt.UserRole) == other_sid
    return other_sid
