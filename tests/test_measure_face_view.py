"""The Measure workspace presents the CLI fit and its original point residuals."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog
from PySide6.QtCore import QPoint, Qt

from cloudet.cli import main
from cloudet.data.object_storage import load_objects
from cloudet.gui.measure import face_details
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.register.object_edits import edit_objects
from survey_testbed import fixed_adjustment, picked_project
from cloudet.gui.measure.stages import MeasureStage
from register_testbed import open_window


pytestmark = pytest.mark.rendering


@pytest.fixture
def fitted(tmp_path, qtbot, capsys, request):
    root = tmp_path / "survey"
    root.mkdir()
    picked_project(root, with_photo=getattr(request, "param", False))
    assert main(["measure", "faces", str(root)]) == 0
    report = capsys.readouterr().out
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: ("face", "front") in page.browser.items)
        page.browser.tree.setCurrentItem(page.browser.items["face", "front"])
        qtbot.waitUntil(lambda: page.faces.record is not None)
        yield window, root, report


def test_card_shows_the_cli_uncertainty(fitted):
    window, _, report = fitted
    line = next(line for line in report.splitlines() if " | face | combined | " in line)
    expected = tuple(part.strip() for part in line.split("|")[-2:])
    labels = window.measure_page.faces.card.values["combined"]

    assert tuple(label.text() for label in labels) == expected


def test_card_shows_saved_tilts_in_microradians(fitted):
    window, root, _ = fitted
    face = load_active_survey(root).face("front")
    tilt = np.sqrt(np.diag(face.covariance["combined"])[1:])
    label = window.measure_page.faces.card.values["combined"][1]

    assert label.text() == f"{tilt[0] * 1e6:.3f} / {tilt[1] * 1e6:.3f}"


def test_residual_map_shows_the_saved_fit(fitted, qtbot):
    window, _, _ = fitted
    page = window.measure_page
    page.stages.buttons[MeasureStage.INSPECT].click()
    view = page.faces.residuals
    qtbot.waitUntil(view.plot.isVisible)

    assert "distance from the fitted plane" in view.headline.text()


def test_short_click_on_a_measured_face_selects_its_row(fitted, qtbot):
    window, _, _ = fitted
    page = window.measure_page
    page.browser.tree.clearSelection()
    page.browser.tree.setCurrentItem(None)
    target = next(target for target in page.placed.content.targets if target.key == "front")
    canvas = window.view3d.plotter
    centre = np.asarray(target.points).mean(axis=0)
    canvas.camera_position = [tuple(centre + (0., 0., 400.)), tuple(centre), (0., 1., 0.)]
    canvas.renderer.SetWorldPoint(*centre, 1.)
    canvas.renderer.WorldToDisplay()
    x, y, _ = canvas.renderer.GetDisplayPoint()
    width, height = canvas.ren_win.GetSize()

    qtbot.mouseClick(canvas, Qt.LeftButton,
                     pos=QPoint(round(x * canvas.width() / width), round((1 - y / height) * canvas.height())))

    qtbot.waitUntil(lambda: page.browser.tree.currentItem() is page.browser.items["face", "front"])


def test_review_source_stays_selected_when_returning_from_register(fitted, qtbot):
    window, _, _ = fitted
    details = window.measure_page.faces
    details.card.review.click()
    details.review.table.selectRow(0)
    source, _ = details.review.highlighted()

    details.review.scan_button.click()
    assert window.workspace == "register"
    window.set_workspace("measure")
    qtbot.waitUntil(lambda: details.record is not None)

    assert details.review.highlighted()[0].comparison.label == source.comparison.label


def test_assumed_error_is_saved_in_the_result(fitted, qtbot, monkeypatch):
    window, root, _ = fitted

    def enter(dialog):
        dialog.setTextValue("0.125")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", enter)
    window.measure_page.faces.card.assume.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_active_survey(root).face("front").standard_errors("assumed_error") == (125., 0., 0.)


def test_assumption_is_saved_on_the_face(fitted, qtbot, monkeypatch):
    window, root, _ = fitted

    def enter(dialog):
        dialog.setTextValue("0.05")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", enter)
    window.measure_page.faces.card.assume.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("front").assumed_error_mm == 0.05


def test_zero_removes_a_position_assumption(fitted, qtbot, monkeypatch):
    window, root, _ = fitted
    entered = iter(("0.05", "0"))

    def reply(dialog):
        dialog.setTextValue(next(entered))
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", reply)
    button = window.measure_page.faces.card.assume
    for _ in range(2):
        qtbot.waitUntil(lambda: window.measure_page.object_reads.worker is None)
        button.click()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("front").assumed_error_mm is None


def test_a_position_assumption_above_the_limit_is_refused(fitted, monkeypatch):
    window, root, _ = fitted

    def reply(dialog):
        dialog.setTextValue("1000")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", reply)
    window.measure_page.faces.card.assume.click()

    assert load_objects(root).face("front").assumed_error_mm is None
    assert "0 to 100 mm" in window.status_message(workspace="measure")


def test_stale_fit_is_labelled_while_recalculating(fitted, qtbot, monkeypatch):
    window, root, _ = fitted
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.05)
    refit = face_details.refit_stale
    allow_refit = Event()

    def controlled_refit(*args, **kwargs):
        assert allow_refit.wait(timeout=10)
        return refit(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_stale", controlled_refit)
    try:
        window.set_workspace("measure")
        details = window.measure_page.faces
        qtbot.waitUntil(lambda: details.record is not None)

        assert details.card.warning.text() == "Inputs changed since this face was measured: objects.json"
    finally:
        allow_refit.set()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)


def test_reopening_refits_changed_inputs_of_the_same_solution(fitted, qtbot):
    window, root, _ = fitted
    identity = load_active_survey(root).solution.identity
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.125)

    window.set_workspace("measure")
    details = window.measure_page.faces
    qtbot.waitUntil(lambda: details.record is not None and details.record.is_current)

    assert details.record.solution.identity == identity
    assert details.record.face("front").standard_errors("assumed_error") == (125., 0., 0.)
    assert load_active_survey(root).is_current


def test_leaving_measure_before_read_finishes_does_not_refit(fitted, qtbot, monkeypatch):
    window, root, _ = fitted
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.125)
    started, release = Event(), Event()

    def read_on_release(project):
        started.set()
        assert release.wait(timeout=10)
        return load_active_survey(project)

    monkeypatch.setattr(face_details, "load_active_survey", read_on_release)
    try:
        window.set_workspace("measure")
        qtbot.waitUntil(started.is_set)
        window.set_workspace("register")
    finally:
        release.set()
    qtbot.waitUntil(lambda: window.measure_page.faces.record_reads.worker is None)

    assert not window.job_queue.sequence.busy
    assert not load_active_survey(root).is_current


def test_a_delayed_fit_does_not_replace_the_new_solution(tmp_path, qtbot, monkeypatch):
    picked_project(tmp_path)
    fixed_adjustment(tmp_path, "first")
    fixed_adjustment(tmp_path, "second", name="s0001", height=2.)
    run_survey(tmp_path)
    run_survey(tmp_path, solution="s0001")
    started, release = Event(), Event()

    def paused_read(project):
        record = load_active_survey(project)
        if record.solution.identity == "first":
            started.set()
            assert release.wait(timeout=10)
        return record

    monkeypatch.setattr(face_details, "load_active_survey", paused_read)
    with open_window(qtbot, tmp_path) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(started.is_set)
            window.set_workspace("register")
            solutions = window.register_panes.solutions_tab
            window.register_panes.tabs.setCurrentWidget(solutions.page)
            solutions.radios["s0001"].click()
            window.set_workspace("measure")
        finally:
            release.set()
        details = window.measure_page.faces
        qtbot.waitUntil(lambda: details.record is not None and not window.job_queue.sequence.busy)

        assert details.record.solution.identity == "second"


def test_review_marks_the_scan_support(fitted, qtbot):
    window, _, _ = fitted
    page = window.measure_page
    page.faces.card.review.click()
    page.faces.review.table.selectRow(0)
    qtbot.waitUntil(lambda: bool(page.placed.content.clouds))

    assert len(page.faces.residuals.highlight.points()) == len(page.placed.content.clouds[0].points)


def test_review_opens_the_source_in_positions(fitted):
    window, _, _ = fitted
    faces = window.measure_page.faces
    faces.card.review.click()
    faces.review.table.selectRow(0)
    faces.review.scan_button.click()

    assert window.register_panes.scans_tab.tree.currentItem().data(0, Qt.UserRole) == ("scan", "scan")


@pytest.mark.parametrize("fitted", [True], indirect=True)
def test_excluding_a_photo_point_preserves_its_assignment(fitted, qtbot):
    window, root, _ = fitted
    review = window.measure_page.faces.review
    window.measure_page.faces.card.review.click()
    point = review.table.item(2, 0).text().strip()
    assigned = load_objects(root).face("front").photo
    review.table.selectRow(2)
    review.photo_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    face = load_objects(root).face("front")
    assert (face.photo, face.excluded_photo) == (assigned, (point,))


@pytest.mark.parametrize("fitted", [True], indirect=True)
def test_review_shows_the_saved_photo_point_test(fitted):
    window, root, _ = fitted
    review = window.measure_page.faces.review
    window.measure_page.faces.card.review.click()
    record = load_active_survey(root)
    first_point = record.body["comparisons"]["front"][1]["points"][0]

    assert review.table.item(2, 6).text() == f"● {first_point['p']:.2g}"
