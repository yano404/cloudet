"""Preserve the Register solution and Review operations."""

from dataclasses import replace
import re
from threading import Event

import pytest
from PySide6.QtCore import QItemSelectionModel, QPoint, Qt
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog

from cloudet.gui.project_selection import ObjectKey
from cloudet.gui.common.jobs import JobName
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.input_versions import input_versions
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.rules import RuleValues
from cloudet.data.settings import load_settings
from cloudet.data.solutions import load_solutions
from cloudet.register import overlap_review
from cloudet.register.results import adjust_project
from cloudet.register.solution_commands import keep_solution
from cloudet.data.solution_catalogue import measure_solution, solution_names
from tests.support.register_testbed import adjusted_template, objects_root, objects_window, open_window, overlap_root, overlap_window, register, root
from tests.support.window_actions import button, drag, headers, tab, table_rows
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


def select_overlap(window):
    """Select the pair in the Positions tree."""
    tab(window.register_panes.tabs, "Positions")
    window.register_panes.select_overlap(("a", "b"))
    assert "OVERLAP" in window.register_panes.scans_tab.overlap_card.details.summary.text()


def show_review(qtbot, window):
    """Select the first available face and open its Review."""
    select_overlap(window)
    wait_for_result(qtbot, lambda: not window.job_queue.active)
    assert window.register_panes.scans_tab.overlap_card.details.table.model().rowCount() > 0, window.register_panes.scans_tab.overlap_card.details.summary.toolTip()
    window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
    wait_for_result(qtbot, lambda: not window.job_queue.active and window.register_panes.face_review.review.face is not None)
    return window.register_panes.face_review.review


def test_overlap_card_reports_its_own_test(overlap_window):
    """RG-028: The overlap card presents the ICP fit and its observation test."""
    select_overlap(overlap_window)
    text = overlap_window.register_panes.scans_tab.overlap_card.details.summary.text()
    assert "ICP:" in text
    assert "test:" in text and "χ²/dof" in text and ", p " in text
    assert "weakest direction" in overlap_window.register_panes.scans_tab.overlap_card.details.summary.toolTip()


def test_move_button_stays_for_overlap(overlap_window):
    """WN-011: An overlap cannot be moved and its disabled action remains visible.

    Move button stays visible for an overlap.
    """
    select_overlap(overlap_window)
    move = overlap_window.register_panes.scans_tab.move_button
    assert move.isVisible()
    assert not move.isEnabled()


def test_band_change_recomputes_review(qtbot, overlap_window):
    """RG-032: Applying a new face band recalculates the Review already on screen.

    Applying band recomputes the displayed review.
    """
    window = overlap_window
    review = show_review(qtbot, window)
    before = review.face
    shown = window.register_panes.face_review.what()
    tab(window.register_panes.tabs, "Settings")
    settings = window.register_panes.register_settings
    settings.editors["v", "review_band_mm"].setValue(1.5)
    messages = []
    window.statusBar().messageChanged.connect(messages.append)
    settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.active and review.face is not before)
    assert window.register_panes.face_review.what() == shown
    assert load_settings(window.project_state.view.root).rules.review_band_mm == 1.5
    assert any("Review updated with points within 1.5 mm" in message for message in messages)


def test_review_draws_two_sections(qtbot, overlap_window):
    """RG-033: The chosen face has perpendicular local sections shown in 3D."""
    review = show_review(qtbot, overlap_window)
    assert review.current_section("u").along == "u"
    assert review.current_section("v").along == "v"
    assert len(review.section_lines()) == 2
    assert len(overlap_window.placed_view.overlay_lines) == 2


def test_reopen_reuses_face_result(qtbot, overlap_window, monkeypatch):
    """Reopening the same face reuses its result."""
    window = overlap_window
    review = show_review(qtbot, window)
    original = review.face

    def unexpected_calculation(*args, **kwargs):
        pytest.fail("the same Review was calculated again")

    monkeypatch.setattr(overlap_review, "face_review", unexpected_calculation)
    window.register_panes.review_dock.close()
    window.register_panes.scans_tab.overlap_card.details.table.clearSelection()
    window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
    wait_for_result(qtbot, lambda: not window.job_queue.active)

    assert review.face is original


def test_reanalysis_recalculates_faces(qtbot, overlap_window):
    """Reanalysed faces are calculated again."""
    window = overlap_window
    review = show_review(qtbot, window)
    original = review.face
    panes = window.register_panes
    positions = panes.scans_tab
    look = positions.look_result
    shifted = [replace(face, centroid=(face.centroid[0] + 0.25, *face.centroid[1:])) for face in look.found.faces]
    updated = replace(look, found=replace(look.found, faces=shifted))

    positions.overlap_card.show_look(updated)
    panes.scans_tab.overlap_card.details.table.clearSelection()
    panes.scans_tab.overlap_card.details.table.selectRow(0)
    wait_for_result(qtbot, lambda: review.face is not original)


def test_review_uses_joint_pose_uncertainty(qtbot, overlap_window):
    """RG-034: A shared face has a finite gap and pose uncertainty for both scan directions.

    Review reports gap uncertainty from the joint poses.
    """
    review = show_review(qtbot, overlap_window)
    rows = {item.data(Qt.UserRole): item for item in
            (review.legend_list.item(index) for index in range(review.legend_list.count()))}
    differences, uncertainties = [], []
    for scan in ("a", "b"):
        row = rows[scan]
        differences.append(int(re.match(rf"{scan}\s+([+-]\d+) µm", row.text())[1]))
        uncertainties.append(int(re.search(r"Predicted 1σ from the poses .*?: (\d+) µm", row.toolTip())[1]))

    assert differences[0] == -differences[1]
    assert uncertainties[0] == uncertainties[1] > 0


def test_save_preserves_measure_solution(qtbot, register, monkeypatch):
    """RG-049: Saving a named adjustment records its inputs and retains the in-use solution.

    Saving an adjustment leaves the measure solution in use.
    """
    window = register
    used = measure_solution(window.project_state.view.root)
    window.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not window.job_queue.active and window.project_state.view.pending is not None)

    def name_solution(dialog):
        assert isinstance(dialog, QInputDialog)
        assert dialog.windowTitle() == "Save solution"
        dialog.setTextValue("Trial layout")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", name_solution)
    window.register_panes.summary.buttons["Save solution…"].click()
    saved, = load_solutions(window.project_state.view.root)
    assert solution_names(window.project_state.view.root)[saved.id] == "Trial layout"
    assert load_registration(window.project_state.view.root, saved.id)["adjustment_id"]
    assert measure_solution(window.project_state.view.root) == used


def test_saved_fit_shows_global_test(overlap_window):
    """RG-050

    Saved fit shows the global statistical test.
    """
    summary = overlap_window.register_panes.summary
    assert "Solution shown:" in summary.solution.text()
    overall = summary.cards["overall_fit"].text()
    assert "OVERALL FIT" in overall
    assert "χ²/dof" in overall and "p " in overall


def test_saved_fit_names_largest_error(overlap_window):
    """Saved fit identifies the largest error."""
    overall = overlap_window.register_panes.summary.cards["overall_fit"].text()
    assert "largest uncertainty" in overall and "Side" in overall


@pytest.fixture
def cone_shift_table(qtbot, root):
    document = load_registration(root)
    document["scans"] = {"a": {}, "b": {}}
    document["device_positions"] = {"a": "datum", "b": "side"}
    document["cone_shifts"] = {
        "a": {"position": "Datum", "b_mm": [-.04, .03, 0.0], "magnitude_mm": .05,
              "direction_sigma_mm": .021, "p": .3},
        "b": {"position": "Side", "b_mm": [.07, 0., 0.], "magnitude_mm": .07,
              "direction_sigma_mm": .011, "p": .004},
    }
    store_payload(transforms_path(root), TRANSFORMS, document, root=root)
    with open_window(qtbot, root) as window:
        card = window.register_panes.summary.cone_shifts
        assert "Cones shifted at 2 of 2 positions" in card.summary.text()
        assert card.details.isHidden()
        card.toggle.click()
        assert not card.details.isHidden()
        yield card.table


def test_cone_shift_labels_signed_components(cone_shift_table):
    """RG-052

    Cone shift details label the signed components.
    """
    assert headers(cone_shift_table) == ["position", "shift µm", "x", "y", "z", "uncertainty", "p"]


def test_cone_shift_sorts_by_probability(cone_shift_table):
    """Cone shift rows sort by numeric probability."""
    cone_shift_table.sortByColumn(6, Qt.DescendingOrder)
    assert table_rows(cone_shift_table) == [["Datum", "50", "−40", "+30", "+0", "21", "● 0.3"],
                                            ["Side", "70", "+70", "+0", "+0", "11", "● 0.004"]]


def test_defaults_stage_changes(register):
    """RG-053: Restore defaults resets the editors without writing pending values.

    Restore defaults only stages setting changes.
    """
    tab(register.register_panes.tabs, "Settings")
    settings = register.register_panes.register_settings
    old = load_settings(register.project_state.view.root)
    band = settings.editors["v", "review_band_mm"]
    band.setValue(5.5)
    assert "1 changed, not applied" in settings.dirty.text()
    assert "default" in band.toolTip().lower()
    settings.restore_btn.click()
    assert band.value() == RuleValues().review_band_mm
    assert not settings.apply_btn.isEnabled()
    assert load_settings(register.project_state.view.root) == old


@pytest.fixture
def saved_solutions(qtbot, overlap_root):
    settings = load_settings(overlap_root)
    previous = input_versions(overlap_root)
    with_cones = replace(settings.registration, use_edges=False)
    solution = adjust_project(overlap_root, with_cones, save=False)
    cones, message = keep_solution(overlap_root, solution, previous, name="Cones alone")
    assert message == ""
    solution = adjust_project(overlap_root, settings.registration, save=False)
    combined, message = keep_solution(overlap_root, solution, previous, name="Combined")
    assert message == ""
    with open_window(qtbot, overlap_root) as window:
        tab(window.register_panes.tabs, "Solutions")
        yield window, cones.id, combined.id


def test_old_solution_review_is_discarded(qtbot, saved_solutions, monkeypatch):
    """Review result from a replaced solution is discarded."""
    window, cones, _ = saved_solutions
    select_overlap(window)
    wait_for_result(qtbot, lambda: not window.job_queue.active)
    started, release = Event(), Event()
    calculate = overlap_review.face_review

    def delayed_review(*args, **kwargs):
        started.set()
        assert release.wait(20)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "face_review", delayed_review)
    try:
        window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
        qtbot.waitUntil(started.is_set)
        tab(window.register_panes.tabs, "Solutions")
        window.register_panes.solutions_tab.radios[cones].click()
        assert window.job_queue.sequence.busy
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    select_overlap(window)
    wait_for_result(qtbot, lambda: not window.job_queue.active)

    assert window.register_panes.face_review.review.face is None


def test_selected_solution_updates_panel(saved_solutions):
    """RG-055: A saved solution's row displays its observation choices and frame.

    Selecting saved solution changes registration panel.
    """
    window, cones, _ = saved_solutions
    solutions = window.register_panes.solutions_tab
    row = solutions.solution_index(cones)
    solutions.tree.setCurrentIndex(row)
    columns = {label: column for column, label in enumerate(headers(solutions.tree))}
    assert row.siblingAtColumn(columns["cones"]).data() == "✓"
    assert row.siblingAtColumn(columns["ICP"]).data() == ""
    assert row.siblingAtColumn(columns["frame"]).data() == "a"
    assert "Cones alone" in window.register_panes.summary.solution.text()


def test_centre_sigma_uses_covariance(saved_solutions):
    """Saved solution displays centre uncertainty from covariance."""
    window, cones, _ = saved_solutions
    root = window.project_state.view.root
    doc = load_registration(root, cones)
    doc["scans"]["b"]["translation_std_max_mm"] = 123.0
    path = transforms_path(root, cones)
    store_payload(path, TRANSFORMS, doc, root=root)
    saved = path.read_bytes()
    solutions = window.register_panes.solutions_tab
    solutions.tree.setCurrentIndex(solutions.solution_index(cones))

    displayed = window.files.read_displayed_solution().document
    assert 0 < displayed["scans"]["b"]["translation_std_max_mm"] < 1
    assert path.read_bytes() == saved


def start_comparison(saved_solutions):
    """Choose two saved solutions and press the Compare action on their card."""
    window, first, second = saved_solutions
    solutions = window.register_panes.solutions_tab
    tree = solutions.tree
    tree.setCurrentIndex(solutions.solution_index(first))
    second_row = solutions.solution_index(second)
    tree.selectionModel().select(second_row, QItemSelectionModel.Select | QItemSelectionModel.Rows)
    tree.selectionModel().setCurrentIndex(second_row, QItemSelectionModel.NoUpdate)
    assert set(window.register_panes.solutions_tab.chosen()) == {first, second}
    button(window, "Compare the two").click()
    return window


@pytest.fixture
def comparison_messages(qtbot, saved_solutions):
    window = saved_solutions[0]
    messages = []
    window.statusBar().messageChanged.connect(messages.append)
    start_comparison(saved_solutions)
    wait_for_result(qtbot, lambda: not window.job_queue.active and window.placed_view.reads.worker is None)
    return window, messages


def test_compare_reports_started(comparison_messages):
    """RG-059

    Comparing two solutions reports the work in progress.
    """
    _, messages = comparison_messages
    assert any(message.startswith("Comparing") and "Cones alone" in message and "Combined" in message
               for message in messages)


def test_compare_reports_result(comparison_messages):
    """Comparing two solutions reports the result."""
    window, messages = comparison_messages
    assert window.register_panes.compare_view.res is not None
    assert any(message.startswith("Compared") for message in messages)


@pytest.fixture
def comparison(qtbot, saved_solutions):
    window = start_comparison(saved_solutions)
    wait_for_result(qtbot, lambda: not window.job_queue.active and window.placed_view.reads.worker is None)
    assert window.register_panes.compare_view.res is not None
    return window


def test_movement_components_are_signed(comparison):
    """RG-061: The scan movement table presents numerically sortable signed components.

    Move table shows signed sortable components.
    """
    table = comparison.register_panes.compare_view.moved
    assert headers(table) == ["scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"]
    table.sortByColumn(2, Qt.DescendingOrder)
    rows = table_rows(table)
    assert len(rows) == 2
    components = [component for row in rows for component in (*row[2:5], *row[6:9])]
    assert all(component == "0" or component.startswith(("+", "−")) for component in components)
    assert not {"+0", "−0"}.intersection(components)
    values = [int(row[2].replace("−", "-")) for row in rows]
    assert values == sorted(values, reverse=True)
    assert "right-handed" in comparison.register_panes.compare_view.moved_head.text()


def test_camera_drag_keeps_selected_scan(qtbot, comparison):
    """RG-065: A camera drag preserves selection with the comparison marks and light background clouds.

    Compare camera drag keeps the selected scan.
    """
    window = comparison
    table = window.register_panes.compare_view.moved
    table.selectRow(0)
    chosen = window.register_panes.compare_view.chosen()
    assert chosen
    scene = window.placed_view.content
    assert all(point.front for point in scene.points) and scene.scan_opacity == 1.0 and scene.scan_stride > 1
    assert scene.arrows and scene.points
    plotter = window.view3d.plotter
    before = tuple(plotter.camera.position)
    centre = plotter.rect().center()
    drag(plotter, centre, centre + QPoint(22, 18))
    qtbot.waitUntil(lambda: tuple(plotter.camera.position) != before)
    assert window.register_panes.compare_view.chosen() == chosen
    assert tuple(plotter.camera.position) != before


def test_card_follows_selected_input(objects_window):
    """WN-019: Selecting a different Browser item replaces the previous card and actions.

    Browser switches the card with the selected input.
    """
    window = objects_window
    objects = window.register_panes.objects_tab
    objects.tree.setCurrentIndex(objects.register_index(ObjectKey("frame")))
    assert "OBJECT Frame" in window.register_panes.card.text()
    tab(window.register_panes.tabs, "Positions")
    scans = window.register_panes.scans_tab
    scans.tree.setCurrentIndex(scans.nodes["scan", "b"])
    assert "SCAN b" in window.register_panes.card.text()
    assert "OBJECT Frame" not in window.register_panes.card.text()
