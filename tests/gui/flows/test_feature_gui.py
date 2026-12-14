"""Fit and review circular features in the production Face dock."""

from threading import Event

import numpy as np
import pytest
from pyqtgraph import PlotCurveItem, TextItem
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from cloudet.core.circle import Circle
from cloudet.gui.mark.marker_quality import sigma_text
from cloudet.data.marker_types import marker_point
from tests.support.mark_face_testbed import RADIUS_MM, STICKERS, make_face, sticker_face
from tests.support.window_actions import button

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


@pytest.mark.rendering
def test_accept_names_circles(make_face):
    """Accept assigns names to fitted circles."""
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    assert table.model().rowCount() == 2
    trial.accept(dialog, table, checked={0, 1})
    assert sorted(circle["name"] for circle in trial.circles) == ["S001", "S002"]
    assert all(circle["name_auto"] for circle in trial.circles)


@pytest.mark.rendering
def test_accept_measures_dot_from_rim(make_face):
    """Accept measures the marker from its rim."""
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


@pytest.mark.rendering
def test_detect_skips_accepted_markers(make_face):
    """Detect skips previously accepted markers."""
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0})
    dialog, table = trial.detect()
    assert table.model().rowCount() == 1
    trial.accept(dialog, table, checked={0})
    assert trial.detect() == (None, None)
    assert "found 2 circles, all already registered" in trial.mark.window().status_message(workspace="mark")


@pytest.mark.rendering
def test_new_detection_keeps_its_review_open(make_face):
    trial = make_face(sticker_face())
    previous, _ = trial.detect()
    current, table = trial.detect()
    assert current is not previous and table.model().rowCount() == 2


@pytest.mark.rendering
def test_warning_has_contrasting_rim(make_face, monkeypatch):
    """Selected warning has a contrasting rim."""
    from cloudet.gui.mark import marker_tools

    detect = marker_tools.detect_markers

    def warn(*args, **kwargs):
        result = detect(*args, **kwargs)
        for fit in result.candidates:
            fit.warnings.append("Check this candidate")
        return result

    monkeypatch.setattr(marker_tools, "detect_markers", warn)
    trial = make_face(sticker_face())
    _, table = trial.detect()
    assert table.model().index(0, 0).data(Qt.CheckStateRole) == Qt.Unchecked
    table.selectRow(0)

    selected, = [item for item in trial.view.plots.map.items
                 if isinstance(item, PlotCurveItem) and item.opts.get("shadowPen") is not None]
    assert selected.isVisible() and selected.opts["pen"].color().name() == "#c0187a"


@pytest.mark.rendering
def test_diameter_edit_clears_candidates(make_face):
    """Diameter edit removes outdated candidate marks."""
    trial = make_face(sticker_face())
    review, _ = trial.detect()

    def candidate_labels():
        return [item for item in trial.view.plots.map.items
                if isinstance(item, TextItem) and item.textItem.toPlainText().startswith("#")]

    assert candidate_labels()
    editor = trial.mark.face.controls.diameter
    editor.setValue(editor.value() + editor.singleStep())
    assert not candidate_labels()
    assert "Run Detect on face again" in review.notice.text()


@pytest.mark.parametrize("saved_side", [None, 1])
@pytest.mark.rendering
def test_detect_finds_recessed_sticker(make_face, saved_side):
    """Detect reads a sticker below the plane."""
    trial = make_face(sticker_face([(10., -5., -0.31), (-20., 15., -0.31)]))
    if saved_side is not None:
        trial.window.project_state.mark.update_plane(trial.plane_id, fit={"plane": {**trial.geometry, "feature_side": saved_side}})
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0, 1})

    assert trial.geometry.get("feature_side") == saved_side
    assert sorted(round(circle["center"][0]) for circle in trial.circles) == [-20, 10]
    assert all(np.dot(circle["feature_normal"], [0, 0, -1]) > 0.99 for circle in trial.circles)


@pytest.mark.rendering
def test_selection_keeps_candidate_support(make_face):
    """Changing the selection preserves the candidate support."""
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    second = trial.add_plane({**trial.geometry, "d": 0.02})
    trial.choose_plane(second)
    trial.accept(dialog, table, checked={0, 1})
    assert len(trial.circles) == 2
    assert not trial.mark.edits.get_plane(second)["fit"].get("circles")


@pytest.mark.rendering
def test_accept_rejects_a_removed_support(make_face):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.window.project_state.mark.update_plane(trial.plane_id, fit=None)
    trial.accept(dialog, table, checked={0})
    assert not trial.circles
    assert any("detect again" in message for message in trial.messages)


@pytest.mark.rendering
def test_accept_closes_its_review(make_face, qtbot):
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked={0})
    qtbot.waitUntil(lambda: not any(popup.isVisible() and popup.windowTitle() == "Circular feature candidates"
                                   for popup in trial.mark.findChildren(QDialog)))


@pytest.mark.rendering
def test_unchecked_rows_are_not_accepted(make_face):
    """Accept without checked rows adds no circle."""
    trial = make_face(sticker_face())
    dialog, table = trial.detect()
    trial.accept(dialog, table, checked=set())
    assert not trial.circles


@pytest.mark.rendering
def test_height_applies_to_one_detection(make_face, monkeypatch):
    """Step height is used for one detection."""
    from cloudet.gui.mark import marker_tools

    trial = make_face(sticker_face())
    editor = trial.mark.face.features.feat_height_spin
    default = trial.mark.state.settings.features.height_mm
    editor.setValue(0.2)
    received = []
    detect = marker_tools.detect_markers

    def capture(points, plane, basis, centers, diameter, params):
        received.append(params.height_mm)
        return detect(points, plane, basis, centers, diameter, params)

    monkeypatch.setattr(marker_tools, "detect_markers", capture)
    trial.detect()

    assert received == [0.2]
    assert editor.value() == default
    assert trial.mark.state.settings.features.height_mm == default


@pytest.mark.rendering
@pytest.mark.parametrize("field", ["sticker_centre_warning", "feature_height"])
def test_apply_keeps_detection_height(make_face, field):
    """Project apply retains the next detection height."""
    trial = make_face(sticker_face())
    editor = trial.mark.face.features.feat_height_spin
    editor.setValue(0.8)
    form = trial.mark.settings_panel
    setting = getattr(form, field)
    setting.setValue(setting.value() + setting.singleStep())

    form.apply_btn.click()

    assert editor.value() == 0.8


def test_sigma_floor_is_an_upper_bound():
    """Sigma below the lattice step is an upper bound."""
    assert sigma_text(0.0023) == "<10"
    assert sigma_text(0.0214) == "21"
    assert sigma_text(None) == ""


@pytest.mark.parametrize("offset", [(0., 0.), (2., 0.), (5., 5.)])
@pytest.mark.rendering
def test_click_fits_the_rim_near_its_seed(make_face, offset):
    trial = make_face(rim_face())
    trial.fit_clicked_marker((*offset, 0.))
    circle, = trial.circles
    assert np.linalg.norm(circle["center"][:2]) < 0.05
    assert circle["reasons"][-2:] == ["circular_feature", "rim_click"]
    assert circle["normal_offset_mm"] == pytest.approx(0.3, abs=0.05)


@pytest.mark.rendering
def test_a_far_click_adds_a_warning(make_face):
    trial = make_face(rim_face())
    trial.fit_clicked_marker((5., 5., 0.))
    circle, = trial.circles
    assert circle["feature_quality"]["warnings"]
    assert any("from the click" in message for message in trial.messages)


@pytest.mark.rendering
def test_rim_fit_measures_local_dot_height(make_face):
    """Rim fit measures the dot above its local face."""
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
@pytest.mark.rendering
def test_missing_support_refuses_rim_fit(make_face, missing):
    """Rim fit cannot place a marker without its support."""
    trial = make_face(rim_face(missing=missing))
    trial.fit_clicked_marker((1., 0., 0.))
    circle, = trial.circles
    assert marker_point(circle) is None


@pytest.mark.rendering
def test_click_picks_nearer_marker(make_face):
    """Click chooses the nearer of two markers."""
    trial = make_face(rim_face(((0., 0.), (30., 0.))))
    trial.fit_clicked_marker((28., 1., 0.))
    circle, = trial.circles
    assert np.linalg.norm(np.asarray(circle["center"][:2]) - [30., 0.]) < 0.05


@pytest.mark.rendering
def test_precise_rim_is_not_duplicated(make_face):
    """Click near an existing precise rim adds no circle."""
    trial = make_face(rim_face())
    trial.fit_clicked_marker((1., 0., 0.))
    trial.fit_clicked_marker((-2., 1., 0.))
    assert len(trial.circles) == 1
    assert any("is already fitted there" in message for message in trial.messages)


@pytest.mark.rendering
def test_plain_click_does_not_fit_a_circle(make_face):
    trial = make_face(rim_face())
    trial.view.click_map(*trial.coordinates((0., 0., 0.)))
    assert not trial.circles


@pytest.mark.rendering
def test_region_fit_clears_selection(make_face):
    """Successful region fit clears its selection."""
    trial = make_face(sticker_face())
    trial.select_region(STICKERS[0])
    trial.fit_region_marker()
    assert trial.view.region_bounds is None


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.rendering
def test_duplicate_respects_replace_choice(make_face, monkeypatch, replace):
    """Duplicate region fit obeys the replacement choice."""
    trial = make_face(sticker_face())
    center = STICKERS[0]
    trial.select_region(center)
    trial.fit_region_marker()
    original, = trial.circles
    trial.mark.edits.edit_entity(trial.plane_id, "circle", original["circle_index"], name="M7", name_auto=False)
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


@pytest.mark.rendering
def test_worker_ignores_late_click(make_face, qtbot, monkeypatch):
    """Fit discards a click arriving during a worker."""
    from cloudet.gui.mark import plane_edits

    trial = make_face(sticker_face())
    trial.select_region(STICKERS[0])
    entered, release = Event(), Event()
    fit = plane_edits.fit_region_marker

    def blocked_fit(*args, **kwargs):
        entered.set()
        assert release.wait(10), "test did not release the marker fit"
        return fit(*args, **kwargs)

    monkeypatch.setattr(plane_edits, "fit_region_marker", blocked_fit)
    trial.view.fit_region_btn.click()
    try:
        qtbot.waitUntil(entered.is_set)
        qtbot.mouseClick(trial.view.uv_fit_circle_btn, Qt.LeftButton)
    finally:
        release.set()
    trial.ready()
    assert len(trial.circles) == 1
    assert not trial.view.uv_fit_circle_btn.isChecked()


@pytest.mark.rendering
def test_wandering_candidate_is_not_saved(make_face, monkeypatch):
    """Accept leaves a candidate that wanders during refit unstored."""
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
    assert any("not stored (" in message for message in trial.messages)
    assert trial.mark.window().job_queue.activity.result.failure == "Detect: 1 not stored"


@pytest.mark.rendering
def test_refit_does_not_duplicate_rim(make_face, monkeypatch):
    """Click adds no circle if refinement lands on an existing one."""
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
