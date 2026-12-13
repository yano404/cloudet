"""Refitting a converted group must preserve its separately picked surfaces."""

import json
from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QLabel

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.layout import scan_dir
from cloudet.migrate.mark_plane_conversion import convert_mark_planes
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.gui.mark import merge_preview
from tests.support.register_testbed import open_window
from tests.gui.mark.test_mark_behavior import tree_row
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


def write_parallel_surfaces(root):
    """Save one old region with two independent planes 1.2 mm apart."""
    save_scans(root, ScanSet([Scan("a", "a.ply", fixed=True)]))
    folder = scan_dir(root, "a") / "groups"
    folder.mkdir(parents=True)
    name = "group_000"
    random = np.random.default_rng(21)
    surfaces, fits = [], []
    start = 0
    for number, (height, count) in enumerate(((0.0, 2200), (1.2, 1200))):
        positions = np.column_stack((random.uniform(-25, 25, (count, 2)), random.normal(height, .003, count)))
        surfaces.append(positions)
        attachment = f"{name}_p{number}_indices.npy"
        np.save(folder / attachment, np.arange(start, start + count))
        fits.append({"plane_index": number, "normal": [0, 0, 1], "d": -height, "n_points": count,
                     "mad_sigma_mm": 0.003, "threshold_mm": 0.05, "status": "ok",
                     "inlier_indices_file": attachment})
        start += count
    points = np.vstack(surfaces)
    write_ply_xyz(root / "a.ply", points)
    write_ply_xyz(folder / f"{name}.ply", points)
    np.save(folder / f"{name}_indices.npy", np.arange(len(points)))
    (folder / f"{name}.json").write_text(json.dumps({
        "version": 2, "group_id": 0, "name": "G0", "num_points": len(points), "clicked": [0, 0, 0],
        "coarse_plane": [0, 0, 1, 0], "fit": {"planes": fits, "circles": []},
    }))


def test_fit_all_keeps_separate_surfaces(tmp_path, qtbot):
    """Fit all preserves the separated surfaces."""
    write_parallel_surfaces(tmp_path)
    convert_mark_planes(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        mark = window.mark_page
        wait_for_result(qtbot, lambda: mark.state.open_scan == "a" and mark.state.base_display_xyz is not None)
        mark.browser.fit_all_btn.click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        mark.browser.save_all_btn.click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    saved, unreadable = scan_plane_files(scan_dir(tmp_path, "a"), editable=True)
    assert not unreadable
    assert [len(np.load(plane.indices)) for plane in saved] == [2200, 1200]
    heights = [-plane.doc["fit"]["plane"]["d"] / plane.doc["fit"]["plane"]["normal"][2] for plane in saved]
    assert abs(abs(heights[1] - heights[0]) - 1.2) < 0.01


def test_cancelling_a_merge_keeps_the_planes(tmp_path, qtbot, monkeypatch):
    write_parallel_surfaces(tmp_path)
    convert_mark_planes(tmp_path)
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
            tree_row(mark.browser.tree, ("plane", plane_id)).setSelected(True)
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
    convert_mark_planes(tmp_path)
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
                tree_row(mark.browser.tree, ("plane", plane_id)).setSelected(True)
            button = mark.browser.merge_btn
            button.click()
            qtbot.waitUntil(began.is_set)
            assert not button.isEnabled()
        finally:
            release.set()
        qtbot.waitUntil(button.isEnabled)
