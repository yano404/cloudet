"""Editing two nearby surfaces in Mark."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QLabel

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.schema import plane_from_json, plane_to_json
from cloudet.gui.mark import merge_preview
from tests.support.project_records import save_plane
from tests.support.register_testbed import open_window
from tests.support.window_actions import select_tree_row
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


def write_parallel_surfaces(root):
    """Save two fitted planes in the same scan, 1.2 mm apart."""
    save_scans(root, ScanSet([Scan("a", "a.ply", fixed=True)]))
    folder = scan_dir(root, "a")
    random = np.random.default_rng(21)
    surfaces = []
    start = 0
    for number, (height, count) in enumerate(((0.0, 2200), (1.2, 1200))):
        positions = np.column_stack((random.uniform(-25, 25, (count, 2)), random.normal(height, .003, count)))
        surfaces.append(positions)
        indices = np.arange(start, start + count)
        picked = positions[np.argmin(np.linalg.norm(positions, axis=1))]
        fit = {"normal": [0, 0, 1], "d": -height, "n_points": count,
               "mad_sigma_mm": 0.003, "threshold_mm": 0.05, "status": "ok",
               "inlier_source": indices}
        save_plane(folder, number, f"p{number}", positions, indices,
                   coarse_plane=[0, 0, 1, -height], clicked=picked, fit_summary={"plane": fit})
        start += count
    write_ply_xyz(root / "a.ply", np.vstack(surfaces))


def test_fit_all_keeps_separate_surfaces(tmp_path, qtbot):
    """Fit all preserves the separated surfaces."""
    write_parallel_surfaces(tmp_path)
    folder = scan_dir(tmp_path, "a")
    before, unreadable = scan_plane_files(folder, editable=True)
    assert not unreadable
    assert [plane.plane_id for plane in before] == [0, 1]
    original_indices = [np.load(plane.indices) for plane in before]
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        mark = window.mark_page
        wait_for_result(qtbot, lambda: mark.state.open_scan == "a" and mark.state.base_display_xyz is not None)
        mark.browser.fit_all_btn.click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        fitted = [plane["fit"]["plane"] for plane in mark.edits.planes]
        assert len(fitted) == 2
        for prior, result in zip(before, fitted):
            assert result["d"] != prior.doc["fit"]["plane"]["d"]
        assert mark.browser.save_all_btn.isEnabled()
        mark.browser.save_all_btn.click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    saved, unreadable = scan_plane_files(folder, editable=True)
    assert not unreadable
    assert [plane.plane_id for plane in saved] == [0, 1]
    for prior, indices, result, plane in zip(before, original_indices, fitted, saved):
        assert plane.gen > prior.gen
        np.testing.assert_array_equal(np.load(plane.indices), indices)
        expected = plane_to_json(plane_from_json(result))
        stored = plane.doc["fit"]["plane"]
        assert {key: stored[key] for key in expected} == expected
    heights = [-plane.doc["fit"]["plane"]["d"] / plane.doc["fit"]["plane"]["normal"][2] for plane in saved]
    assert abs(abs(heights[1] - heights[0]) - 1.2) < 0.01


def test_cancelling_a_merge_keeps_the_planes(tmp_path, qtbot, monkeypatch):
    write_parallel_surfaces(tmp_path)
    prompts = []
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        mark = window.mark_page
        wait_for_result(qtbot, lambda: mark.state.open_scan == "a" and mark.state.base_display_xyz is not None)

        def cancel(dialog):
            prompts.append((dialog.windowTitle(), dialog.findChild(QLabel).text()))
            return QDialog.Rejected

        monkeypatch.setattr(window.dialogs, "run", cancel)
        for plane_id in (0, 1):
            select_tree_row(mark.browser.tree, ("plane", plane_id))
        wait_for_result(qtbot, mark.browser.merge_btn.isEnabled)
        mark.browser.merge_btn.click()

        (title, heading), = prompts
        assert title == "Merge planes"
        assert "apart where they have points (offset" in heading
        assert "tilt " in heading and "mrad). Merge them into one plane?" in heading
        assert len(mark.edits.planes) == 2


def test_merge_waits_for_opening_check(tmp_path, qtbot, monkeypatch):
    """Merge cannot be pressed during the opening check."""
    write_parallel_surfaces(tmp_path)
    began, release = Event(), Event()
    original = merge_preview.measure_openings

    def compare(*args):
        began.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(merge_preview, "measure_openings", compare)
    with open_window(qtbot, tmp_path) as window:
        try:
            window.set_workspace("mark")
            mark = window.mark_page
            wait_for_result(qtbot, lambda: mark.state.open_scan == "a" and mark.state.base_display_xyz is not None)
            monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Rejected)
            for plane_id in (0, 1):
                select_tree_row(mark.browser.tree, ("plane", plane_id))
            button = mark.browser.merge_btn
            button.click()
            qtbot.waitUntil(began.is_set)
            assert not button.isEnabled()
        finally:
            release.set()
        qtbot.waitUntil(button.isEnabled)
