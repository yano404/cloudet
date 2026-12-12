"""Exercise the project workflow with the window offscreen."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import pytest

from overlap_testbed import OVERLAP_SETTINGS, write_overlap_project
from photo_testbed import qapp
from workspace_smoke_actions import (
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
    from cloudet.register.position_edits import edit_position, move_scans
    from cloudet.data.settings import CloudetSettings, save_settings
    from cloudet.register.overlaps import compute_edges
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
    from cloudet.register.results import adjust_project

    root = write_overlap_project(tmp_path_factory.mktemp("touch"))
    params = replace(OVERLAP_SETTINGS, use_photogrammetry=False)
    s0 = CloudetSettings()  # Sparse walls need a wider pick radius.
    save_settings(root, CloudetSettings(registration=params, detection=replace(s0.detection, local_radius_mm=30.0)))
    pid = edit_position(root, None, "位置 1")
    move_scans(root, pid, ["a"])
    compute_edges(root, params)
    save_markers(root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0), position_id=pid),
                                  Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("a", "S001", (2100.0, -400.0, 1100.0), kind="sticker",
                                              use=False)], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint("ZBOXL11", (1.0, 2.0, 3.0)),
                                        PhotoPoint("ZBOXL12", (5.0, 2.0, 3.0)),
                                        PhotoPoint("ZBL1D11", (9.0, 2.0, 3.0))]))
    adjust_project(root, params)
    return root


def test_measure_review_can_visit_a_scan_after_editing_photo_use(qtbot, tmp_path):
    from cloudet.measure.survey_workflow import run_survey
    from register_testbed import open_window
    from survey_testbed import picked_project

    picked_project(tmp_path, with_photo=True)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: ("face", "front") in page.browser.items)
        page.browser.choose_face("front")
        review = page.faces.review
        qtbot.waitUntil(lambda: review.table.rowCount() > 2)
        page.faces.card.review.click()
        for index in range(review.table.rowCount()):
            review.table.selectRow(index)
        review.photo_button.click()
        settle_window(qtbot, window)
        review.table.selectRow(review.table.rowCount() - 1)
        review.photo_button.click()
        settle_window(qtbot, window)
        review.table.selectRow(0)
        review.scan_button.click()
        settle_window(qtbot, window)


def test_workspace_controls_raise_no_errors(qapp, walls_with_inputs, tmp_path,
                                                                     monkeypatch, qtbot):
    from PySide6.QtWidgets import QApplication, QDialog

    from cloudet.gui.window import ProjectWindow

    def unexpected_cursor(*_):
        pytest.fail("the new window requested a native override cursor")

    monkeypatch.setattr(QApplication, "setOverrideCursor", unexpected_cursor)
    monkeypatch.setattr(QApplication, "restoreOverrideCursor", unexpected_cursor)
    root = tmp_path / "p"
    shutil.copytree(walls_with_inputs, root)
    w = ProjectWindow(root)
    statuses = []
    w.statusBar().messageChanged.connect(statuses.append)
    w.show()  # use the dock tabs created by Qt on the offscreen platform
    w.actions.raise_errors = False  # errors are collected (the box the user would see), not raised
    opened = []
    pressed = []

    def answer(dlg):
        """Every dialog opened; the ones that make something to touch next accepted, the others closed."""
        opened.append(type(dlg).__name__)
        title = dlg.windowTitle()
        if title.startswith("Save"):
            if hasattr(dlg, "setTextValue"):
                dlg.setTextValue(f"s{len(opened)}")
            return QDialog.Accepted
        return QDialog.Rejected

    w.dialogs.run = answer
    w.dialogs.open_file = lambda *a: ""
    w.dialogs.open_files = lambda *a: []
    settle_window(qtbot, w)
    check_register_tabs(w, root, monkeypatch)

    def press_summary(skip=()):
        for label, b in list(w.register_panes.summary.buttons.items()):
            if label not in skip and b.isEnabled() and b.isVisibleTo(w):
                pressed.append(label)
                b.click()
                settle_window(qtbot, w)

    create_objects_from_rules(qtbot, w)
    press_summary()  # Adjust, then Save … (accepted): a saved solution shown
    press_summary(skip=("Adjust",))  # Check, Compare on it

    visit_register_rows(qtbot, w, pressed)

    check_position_card(qtbot, w)
    apply_workspace_settings(qtbot, w, root)
    check_open_name_rules(qtbot, w, answer)

    visit_observations(qtbot, w, pressed)

    switch_solution_and_docks(qtbot, w, pressed)
    press_summary(skip=("Adjust", "Check"))
    visit_measure(qtbot, w)
    # Some patches on the sparse walls are recognized as cylinders before either scan has enough points.
    expected_refusals = {
        "review: No cylinder bins contain enough points for Review. Check the face band.",
        "review: No cylinder bins have enough points from both scans. Check the face band.",
    }
    assert set(w.actions.errors) <= expected_refusals, w.actions.errors
    w.actions.errors.clear()
    # Recomputing the same overlaps leaves the saved calculation inputs current.
    w.register_panes.summary.buttons["Check"].click()
    settle_window(qtbot, w)
    assert w.statusBar().currentMessage().startswith("checked (")
    w.close()
    assert not w.actions.errors, w.actions.errors
    for start in ("Pre-check: running", "Adjusting", "Checking the solution", "Computing the overlaps",
                  "Finding the points the ICP", "Reviewing face", "Applying Register settings",
                  "Applying Mark settings", "Opening "):
        assert any(message.startswith(start) for message in statuses), start
    assert any("spatial index" in message.lower() for message in statuses)
    for must in ("Pre-check", "Adjust", "Check", "Edit in table…", "face row", "use check", "card use", "measure radio",
                 "name edit", "view menu", "reset layout"):
        assert must in pressed, must
