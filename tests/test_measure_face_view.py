"""The Measure workspace presents the CLI fit and its original point residuals."""

from threading import Event

import pytest
from PySide6.QtWidgets import QDialog

from cloudet.cli import main
from cloudet.data.objects import load_objects
from cloudet.gui.measure import face_details
from cloudet.measure.measure_records import load_active_survey
from cloudet.register.object_edits import edit_objects
from survey_testbed import picked_project
from register_testbed import open_window


pytestmark = pytest.mark.rendering


@pytest.fixture
def fitted(tmp_path, qtbot, capsys):
    root = tmp_path / "survey"
    root.mkdir()
    picked_project(root)
    assert main(["measure", "faces", str(root)]) == 0
    report = capsys.readouterr().out
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.browser.tree.setCurrentItem(page.browser.items["face", "front"])
        qtbot.waitUntil(lambda: page.faces.record is not None)
        yield window, root, report


def test_card_shows_the_cli_uncertainty(fitted):
    window, _, report = fitted
    line = next(line for line in report.splitlines() if " | face | combined | " in line)
    expected = tuple(part.strip() for part in line.split("|")[-2:])
    labels = window.measure_page.faces.card.values["combined"]

    assert tuple(label.text() for label in labels) == expected


def test_residual_map_shows_the_saved_fit(fitted, qtbot):
    window, _, _ = fitted
    view = window.measure_page.faces.residuals
    qtbot.waitUntil(view.plot.isVisible)

    assert "distance from the fitted plane" in view.headline.text()


def test_assumed_error_is_saved_in_the_result(fitted, qtbot, monkeypatch):
    window, root, _ = fitted

    def enter(dialog):
        dialog.setTextValue("0.125")
        return QDialog.Accepted

    monkeypatch.setattr(window, "run_dialog", enter)
    window.measure_page.faces.card.assume.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_active_survey(root).face("front").standard_errors("assumed_error") == (125., 0., 0.)


def test_assumption_is_saved_on_the_face(fitted, qtbot, monkeypatch):
    window, root, _ = fitted

    def enter(dialog):
        dialog.setTextValue("0.05")
        return QDialog.Accepted

    monkeypatch.setattr(window, "run_dialog", enter)
    window.measure_page.faces.card.assume.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("front").assumed_error_mm == 0.05


def test_stale_fit_is_labelled_while_recalculating(fitted, qtbot, monkeypatch):
    window, root, _ = fitted
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.05)
    refit = face_details.refit_active_survey
    allow_refit = Event()

    def controlled_refit(*args, **kwargs):
        assert allow_refit.wait(timeout=10)
        return refit(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_active_survey", controlled_refit)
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
