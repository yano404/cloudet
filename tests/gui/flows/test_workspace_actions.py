"""Exercise the project workflow with the window offscreen."""

from __future__ import annotations

import shutil
from dataclasses import replace

import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog

from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.settings import CloudetSettings, save_settings
from cloudet.gui.window import ProjectWindow
from cloudet.measure.survey_workflow import run_survey
from cloudet.register.overlaps import compute_edges
from cloudet.register.position_edits import edit_position, move_scans
from cloudet.register.results import adjust_project
from cloudet.gui.project_selection import FaceKey, ScanKey
from tests.support.overlap_testbed import OVERLAP_SETTINGS, write_overlap_project
from tests.support.photo_testbed import qapp
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import picked_project
from tests.support.workspace_smoke_actions import (
    apply_workspace_settings,
    check_open_name_rules,
    check_position_card,
    check_register_tabs,
    create_objects_from_rules,
    settle_window,
    switch_solution_and_docks,
    visit_measure,
    visit_observations,
    visit_register_rows,
)


pytestmark = pytest.mark.rendering


@pytest.fixture(scope="module")
def walls_with_inputs(tmp_path_factory):
    root = write_overlap_project(tmp_path_factory.mktemp("overlaps"))
    params = replace(OVERLAP_SETTINGS, use_photogrammetry=False)
    defaults = CloudetSettings()
    # Sparse walls need a wider pick radius.
    save_settings(root, CloudetSettings(registration=params, detection=replace(defaults.detection, local_radius_mm=30.0)))
    position = edit_position(root, None, "位置 1")
    move_scans(root, position, ["a"])
    compute_edges(root, params)
    _add_measurements(root, position)
    adjust_project(root, params)
    return root


def _add_measurements(root, position):
    save_markers(root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0), position_id=position),
                                  Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("a", "S001", (2100.0, -400.0, 1100.0), kind="sticker",
                                              use=False)], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint("ZBOXL11", (1.0, 2.0, 3.0)),
                                        PhotoPoint("ZBOXL12", (5.0, 2.0, 3.0)),
                                        PhotoPoint("ZBL1D11", (9.0, 2.0, 3.0))]))


def test_review_opens_scan_after_photo_edit(qtbot, tmp_path):
    """Measure review can visit a scan after editing photo use."""
    picked_project(tmp_path, with_photo=True)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.browser.catalogue_index(FaceKey("front")).isValid())
        page.browser.choose_face("front")
        review = page.faces.review
        page.faces.open_review()
        qtbot.waitUntil(lambda: review.legend is not None)
        choices = [review.legend.item(index).data(Qt.UserRole) for index in range(1, review.legend.count())]
        for key in choices:
            review.view.choose(key)
        photo = next(key for key in choices if key.startswith("photogrammetry "))
        dict(review.commands(photo))["Exclude from this face"]()
        settle_window(qtbot, window)
        qtbot.waitUntil(lambda: review.legend is not None)
        dict(review.commands("source 0"))["Open in Register"]()
        settle_window(qtbot, window)
        assert window.workspace == "register"
        assert window.register_panes.tabs.currentWidget() is window.register_panes.scans_tab.page
        assert window.project_state.selection.first(ScanKey) == ScanKey("scan")



@pytest.fixture
def workspace_window(qapp, walls_with_inputs, tmp_path, monkeypatch, qtbot):
    def unexpected_cursor(*_):
        pytest.fail("Cloudet requested a native override cursor")

    monkeypatch.setattr(QApplication, "setOverrideCursor", unexpected_cursor)
    monkeypatch.setattr(QApplication, "restoreOverrideCursor", unexpected_cursor)
    root = tmp_path / "p"
    shutil.copytree(walls_with_inputs, root)
    window = ProjectWindow(root)
    statuses = []
    window.statusBar().messageChanged.connect(statuses.append)
    window.show()  # The offscreen platform still creates the dock tabs.
    window.actions.raise_errors = False
    opened = []

    def answer(dialog):
        """Save solutions so the test can visit their rows. Close other dialogs."""
        opened.append(type(dialog).__name__)
        if dialog.windowTitle().startswith("Save"):
            if isinstance(dialog, QInputDialog):
                dialog.setTextValue(f"s{len(opened)}")
            return QDialog.Accepted
        return QDialog.Rejected

    window.dialogs.run = answer
    window.dialogs.open_file = lambda *args: ""
    window.dialogs.open_files = lambda *args: []
    settle_window(qtbot, window)
    return window, root, statuses, answer


def _press_summary(qtbot, window, pressed, *, skip=()):
    for label, button in list(window.register_panes.summary.buttons.items()):
        if label not in skip and button.isEnabled() and button.isVisibleTo(window):
            pressed.append(label)
            button.click()
            settle_window(qtbot, window)


def test_workspace_controls_raise_no_errors(qtbot, monkeypatch, workspace_window):
    window, root, statuses, answer = workspace_window
    pressed = []
    check_register_tabs(window, root, monkeypatch)
    create_objects_from_rules(qtbot, window)
    _press_summary(qtbot, window, pressed)  # Adjust, then Save … (accepted): a saved solution shown
    _press_summary(qtbot, window, pressed, skip=("Adjust",))  # Check, Compare on it

    visit_register_rows(qtbot, window, pressed)

    check_position_card(qtbot, window)
    apply_workspace_settings(qtbot, window, root)
    check_open_name_rules(qtbot, window, answer)

    visit_observations(qtbot, window, pressed)

    switch_solution_and_docks(qtbot, window, pressed)
    _press_summary(qtbot, window, pressed, skip=("Adjust", "Check"))
    visit_measure(qtbot, window)
    # Some patches on the sparse walls are recognized as cylinders before either scan has enough points.
    expected_refusals = {
        "review: No cylinder bins contain enough points for Review. Check the face band.",
        "review: No cylinder bins have enough points from both scans. Check the face band.",
    }
    assert set(window.actions.errors) <= expected_refusals, window.actions.errors
    window.actions.errors.clear()
    # Recomputing the same overlaps leaves the saved calculation inputs current.
    window.register_panes.summary.buttons["Check"].click()
    settle_window(qtbot, window)
    assert window.statusBar().currentMessage().startswith("Check: ")
    window.close()
    assert not window.actions.errors, window.actions.errors
    for start in ("Pre-check: running", "Adjusting", "Checking the solution", "Computing the overlaps",
                  "Finding the points the ICP", "Reviewing face", "Applying Register settings",
                  "Applying Mark settings", "Opening "):
        assert any(message.startswith(start) for message in statuses), start
    assert any(message.startswith("Preparing scan points") or "spatial index" in message.lower()
               for message in statuses)
    for must in ("Pre-check", "Adjust", "Check", "Edit in table…", "face row", "use check", "card use", "measure radio",
                 "name edit", "view menu", "reset layout"):
        assert must in pressed, must
