"""Fit and review circular features in the production Face dock."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from cloudet.core.circle import Circle
from cloudet.gui.mark.marker_quality import sigma_text
from cloudet.mark.stickers import marker_point
from mark_face_testbed import make_face
from window_actions import button

RADIUS_MM = 10.16
STICKERS = ((-25., -20., 0.31), (25., 18., 0.30))


def sticker_face(features=STICKERS):
    """Return a slightly tilted surface with raised or recessed marks and sampled rims."""
    random = np.random.default_rng(0)
    xy = random.uniform(-60., 60., (216_000, 2))
    heights = 0.0003 * xy[:, 0] + random.normal(0., 0.015, len(xy))
    keep = np.ones(len(xy), dtype=bool)
    for x, y, height in features:
        inside = np.hypot(xy[:, 0] - x, xy[:, 1] - y) < RADIUS_MM
        heights[inside] += height
        keep &= ~inside | (random.random(len(xy)) < 0.3)
    points = [np.column_stack((xy[keep], heights[keep]))]
    for x, y, _ in features:
        angle = random.uniform(0., 2 * np.pi, 1_500)
        rim_x = x + RADIUS_MM * np.cos(angle)
        rim_y = y + RADIUS_MM * np.sin(angle)
        rim_z = 0.0003 * rim_x + random.normal(0., 0.015, len(angle))
        points.append(np.column_stack((rim_x, rim_y, rim_z)))
    return np.vstack(points)


def rim_face(centers=((0., 0.),), *, raise_face=0., missing=None):
    """Add well sampled rims, optionally raised local faces or missing points."""
    random = np.random.default_rng(3)
    clouds = [sticker_face([(x, y, 0.3) for x, y in centers])]
    for x, y in centers:
        angle = random.uniform(0, 2 * np.pi, 3_000)
        clouds.append(np.column_stack((x + RADIUS_MM * np.cos(angle), y + RADIUS_MM * np.sin(angle),
                                       random.normal(0., 0.015, len(angle)))))
    points = np.vstack(clouds)
    for x, y in centers:
        radius = np.hypot(points[:, 0] - x, points[:, 1] - y)
        points[radius < 2.5 * RADIUS_MM, 2] += raise_face
        if missing == "face":
            points = points[(radius < 1.05 * RADIUS_MM) | (radius > 2.3 * RADIUS_MM)]
        elif missing == "dot":
            points = points[radius >= 0.72 * RADIUS_MM]
    return points


def test_accept_assigns_names_to_fitted_circles(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    assert table.rowCount() == 2
    trial.accept(dialog, table, checked={0, 1})
    assert sorted(circle["name"] for circle in trial.circles) == ["S001", "S002"]
    assert all(circle["name_auto"] for circle in trial.circles)


def test_accept_measures_the_marker_from_its_rim(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0, 1})

    for circle in trial.circles:
        assert circle["reasons"][-2:] == ["circular_feature", "rim_detect"]
        assert circle["diameter_mm"] == pytest.approx(2 * RADIUS_MM)
        assert circle["normal_offset_mm"] == pytest.approx(0.3, abs=0.03)
        assert circle["dot"]["height_mm"] == pytest.approx(0.305, abs=0.01)
        assert min(np.linalg.norm(np.asarray(circle["center"][:2]) - np.asarray(center[:2]))
                   for center in STICKERS) < 0.03


def test_detect_skips_previously_accepted_markers(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0})
    dialog, table = trial.detect()
    assert table.rowCount() == 1
    trial.accept(dialog, table, checked={0})
    assert trial.detect() == (None, None)


def test_new_detection_keeps_its_review_open(make_face):
    trial = make_face(sticker_face())
    previous, _ = trial.detect()
    current, table = trial.detect()
    assert current is not previous and table.rowCount() == 2


@pytest.mark.parametrize("saved_side", [None, 1])
def test_detect_reads_a_sticker_below_the_plane(make_face, saved_side):
    trial = make_face(sticker_face([(10., -5., -0.31), (-20., 15., -0.31)]))
    if saved_side is not None:
        trial.mark.edit_entity(trial.group_id, "plane", 0, feature_side=saved_side)
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0, 1})

    assert trial.planes[0].get("feature_side") == saved_side
    assert sorted(round(circle["center"][0]) for circle in trial.circles) == [-20, 10]
    assert all(np.dot(circle["feature_normal"], [0, 0, -1]) > 0.99 for circle in trial.circles)


def test_changing_the_selection_preserves_the_candidate_support(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    second = trial.mark.append_entity(trial.group_id, "plane", dict(trial.planes[0]))
    trial.choose_plane(second)
    trial.accept(dialog, table, checked={0, 1})
    assert len(trial.circles) == 2
    assert {circle["support_plane_index"] for circle in trial.circles} == {0}


def test_accept_rejects_a_removed_support(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.mark.remove_entities(trial.group_id, "plane", [0])
    trial.accept(dialog, table, checked={0})
    assert not trial.circles
    assert any("detect again" in message for message in trial.messages)


def test_accept_closes_its_review(make_face, qtbot):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0})
    qtbot.waitUntil(lambda: not any(popup.isVisible() and popup.windowTitle() == "Circular feature candidates"
                                   for popup in trial.mark.findChildren(QDialog)))


def test_accept_without_checked_rows_adds_no_circle(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked=set())
    assert not trial.circles


def test_step_height_editor_changes_detection_settings(make_face):
    trial = make_face(sticker_face([]))
    trial.mark.feature_panel.feat_height_spin.setValue(-0.2)
    assert trial.mark.settings.features.height_mm == pytest.approx(-0.2)


def test_sigma_below_the_lattice_step_is_an_upper_bound():
    assert sigma_text(0.0023) == "<10"
    assert sigma_text(0.0214) == "21"
    assert sigma_text(None) == ""


@pytest.mark.parametrize("offset", [(0., 0.), (2., 0.), (5., 5.)])
def test_click_fits_the_rim_near_its_seed(make_face, offset):
    trial = make_face(rim_face())
    trial.fit_clicked_marker((*offset, 0.))
    circle, = trial.circles
    assert np.linalg.norm(circle["center"][:2]) < 0.05
    assert circle["reasons"][-2:] == ["circular_feature", "rim_click"]
    assert circle["normal_offset_mm"] == pytest.approx(0.3, abs=0.05)


def test_a_far_click_adds_a_warning(make_face):
    trial = make_face(rim_face())
    trial.fit_clicked_marker((5., 5., 0.))
    circle, = trial.circles
    assert circle["feature_quality"]["warnings"]
    assert any("from the click" in message for message in trial.messages)


def test_rim_fit_measures_the_dot_above_its_local_face(make_face):
    trial = make_face(rim_face(raise_face=0.25))
    trial.fit_clicked_marker((1., 0., 0.))
    circle, = trial.circles
    assert circle["center"][2] == pytest.approx(0., abs=1e-6)
    assert circle["dot"]["face_xyz"][2] == pytest.approx(0.25, abs=0.02)
    assert circle["dot"]["height_mm"] == pytest.approx(0.3, abs=0.02)
    assert marker_point(circle)[2] == pytest.approx(0.55, abs=0.03)
    rim_check = circle["rim_check"]
    assert rim_check["detect_offset_mm"] < 0.3 and rim_check["detect"] is not None
    assert circle["feature_quality"]["mismatch"] == rim_check["detect"]["mismatch"]


@pytest.mark.parametrize("missing", ["face", "dot"])
def test_rim_fit_requires_face_and_dot_to_give_a_marker_point(make_face, missing):
    trial = make_face(rim_face(missing=missing))
    trial.fit_clicked_marker((1., 0., 0.))
    circle, = trial.circles
    assert marker_point(circle) is None


def test_click_chooses_the_nearer_of_two_markers(make_face):
    trial = make_face(rim_face(((0., 0.), (30., 0.))))
    trial.fit_clicked_marker((28., 1., 0.))
    circle, = trial.circles
    assert np.linalg.norm(np.asarray(circle["center"][:2]) - [30., 0.]) < 0.05


def test_click_near_an_existing_precise_rim_adds_no_circle(make_face):
    trial = make_face(rim_face())
    trial.fit_clicked_marker((1., 0., 0.))
    trial.fit_clicked_marker((-2., 1., 0.))
    assert len(trial.circles) == 1
    assert any("is already fitted there" in message for message in trial.messages)


def test_plain_click_does_not_fit_a_circle(make_face):
    trial = make_face(rim_face())
    trial.view.click_map(*trial.coordinates((0., 0., 0.)))
    assert not trial.circles


def test_successful_region_fit_clears_its_selection(make_face):
    trial = make_face(sticker_face())
    trial.select_region(STICKERS[0])
    trial.fit_region_marker()
    assert trial.view.region_bounds is None


@pytest.mark.parametrize("replace", [False, True])
def test_duplicate_region_fit_obeys_the_replacement_choice(make_face, monkeypatch, replace):
    trial = make_face(sticker_face())
    center = STICKERS[0]
    trial.select_region(center)
    trial.fit_region_marker()
    original, = trial.circles
    trial.mark.edit_entity(trial.group_id, "circle", original["circle_index"], name="M7", name_auto=False)
    answers = []

    def answer(box):
        answers.append(box.text())
        if replace:
            button(box, "Replace").click()
        else:
            box.button(QMessageBox.Cancel).click()
        return box.result()

    monkeypatch.setattr(QMessageBox, "exec", answer)
    trial.select_region(center, half_width=12.)
    trial.fit_region_marker()

    assert len(answers) == 1 and "M7" in answers[0]
    circle, = trial.circles
    assert circle["name"] == "M7" and not circle["name_auto"]
    assert (trial.view.region_bounds is None) == replace


def test_fit_discards_a_click_arriving_during_a_worker(make_face, qtbot, monkeypatch):
    from cloudet.gui.mark import face_edits

    trial = make_face(sticker_face())
    trial.select_region(STICKERS[0])
    entered, release = Event(), Event()
    fit = face_edits.fit_region_marker

    def blocked_fit(*args, **kwargs):
        entered.set()
        assert release.wait(10), "test did not release the marker fit"
        return fit(*args, **kwargs)

    monkeypatch.setattr(face_edits, "fit_region_marker", blocked_fit)
    trial.view.fit_region_btn.click()
    try:
        qtbot.waitUntil(entered.is_set)
        qtbot.mouseClick(trial.view.uv_fit_circle_btn, Qt.LeftButton)
    finally:
        release.set()
    trial.ready()
    assert len(trial.circles) == 1
    assert not trial.view.uv_fit_circle_btn.isChecked()


def test_accept_leaves_a_candidate_that_wanders_during_refit_unstored(make_face, monkeypatch):
    from cloudet.mark import sticker_measurements

    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    refit = sticker_measurements.rim_fit_finish

    def wander(points, plane, diameter, seed, **options):
        result, selection, rounds = refit(points, plane, diameter, seed, **options)
        if seed[0] > 0:
            center = np.asarray(result.circle.center) + [3., 0., 0.]
            result.circle = Circle(center, result.circle.normal, diameter, True)
        return result, selection, rounds

    monkeypatch.setattr(sticker_measurements, "rim_fit_finish", wander)
    trial.accept(dialog, table, checked={0, 1})

    circle, = trial.circles
    assert circle["center"][0] < 0.
    assert any("not stored, fit it by hand" in message for message in trial.messages)


def test_click_adds_no_circle_if_refinement_lands_on_an_existing_one(make_face, monkeypatch):
    from cloudet.mark import face_fitting

    trial = make_face(rim_face(((0., 0.), (30., 0.))))
    trial.fit_clicked_marker((0., 0., 0.))
    fit = face_fitting.rim_fit_from_seed

    def moved(points, plane, diameter, seed, **options):
        result, selected = fit(points, plane, diameter, seed, **options)
        result.circle = Circle(np.array([0.5, 0., 0.]), result.circle.normal, diameter, True)
        return result, selected

    monkeypatch.setattr(face_fitting, "rim_fit_from_seed", moved)
    trial.fit_clicked_marker((28., 1., 0.))

    assert len(trial.circles) == 1
    assert any("the fit ended on S001" in message for message in trial.messages)
