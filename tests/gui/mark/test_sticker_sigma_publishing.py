"""Apply the Markers sigma setting only to the measurements being sent explicitly."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.data.sticker_export_status import pending_scans
from cloudet.gui.common import render_surface
from cloudet.mark import sticker_export
from cloudet.mark.sticker_export import StickerExportOptions, StickerRecording
from tests.support.mark_export_testbed import close_without_retry
from tests.support.project_records import load_plane_doc, save_plane
from tests.support.register_testbed import open_window
from tests.support.sticker_testbed import dot_record, sticker_circle
from tests.support.window_actions import wait_for_result


@pytest.fixture
def exported_project(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    points = np.array([(x, y, 0.) for x in range(-44, 45, 2) for y in range(-20, 21, 2)])
    count = len(points)
    points = np.vstack([points, points + (0., 0., 50.)])
    write_ply_xyz(tmp_path / "sample.ply", points)
    save_scans(tmp_path, ScanSet([Scan("sample", "sample.ply")]))

    def circle(index, xyz):
        return sticker_circle(index, xyz, f"C{index}", center_sigma_mm=0.008, dot=dot_record(xyz, 0.285),
                              reasons=["circular_feature"])

    for number, name, rows, circles, depth in (
        (1, "Board", np.arange(count), [circle(17, (-22., 0., 0.)), circle(83, (22., 0., 0.))], 0.),
        (2, "Other", np.arange(count, len(points)), [circle(91, (0., 0., 50.))], 50.),
    ):
        fit = {"plane": {"normal": [0., 0., 1.], "d": -depth}, "circles": circles}
        save_plane(scan_dir(tmp_path, "sample"), number, name, points[rows], rows, None, None, fit_summary=fit)

    save_markers(tmp_path, MarkerSet([Observation("sample", "T1", (2., 3., 4.), sigma_mm=0.02)]))
    recording = StickerRecording(tmp_path)
    recording.publish(recording.preview(["sample"], StickerExportOptions(20.32, False, 0.063)))
    saved = load_markers(tmp_path)
    values = {"C17": 0.037, "C83": 0.081, "C91": 0.063}
    rows = [replace(row, sigma_mm=values[row.marker], use=row.marker == "C83", note=f"Reviewed {row.marker}")
            if row.marker in values else row for row in saved.observations]
    save_markers(tmp_path, replace(saved, observations=rows))
    original = {row.marker: row for row in load_markers(tmp_path).observations}
    assert set(original) == {"T1", *values}
    assert {name: original[name].sigma_mm for name in values} == values
    return tmp_path, original


def mark_panel(window, qtbot):
    window.set_workspace("mark")
    page = window.mark_page
    wait_for_result(qtbot, lambda: page.edits.get_plane(1) is not None and not window.job_queue.sequence.busy)
    assert page.stickers.sigma.value() == 0.1
    return page


def delete_one(window, page):
    window.guard(lambda: page.browser.plane_tree.edits.delete_circles([(1, 17)]), workspace="mark")
    assert page.scans.has_dirty_planes()


def assert_saved_rows(root, expected):
    assert {row.marker: row for row in load_markers(root).observations} == expected


def save_all(page, qtbot):
    page.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not page.window().job_queue.sequence.busy and not page.sticker_recording.export_pending
                    and not page.scans.has_dirty_planes())


def test_save_all_and_undo_keep_individual_sigmas(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    survivors = {name: row for name, row in original.items() if name != "C17"}
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        save_all(page, qtbot)
        assert_saved_rows(root, survivors)

        window.edit_history.action.trigger()
        assert page.scans.has_dirty_planes()
        assert_saved_rows(root, survivors)
        save_all(page, qtbot)
        assert_saved_rows(root, original)

        window.edit_history.redo_action.trigger()
        assert page.scans.has_dirty_planes()
        save_all(page, qtbot)
        assert_saved_rows(root, survivors)

        window.edit_history.action.trigger()
        assert page.scans.has_dirty_planes()
        page.stickers.sigma.setValue(0.22)
        answers = iter((QMessageBox.Save, QDialog.Accepted))
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: next(answers))
        page.stickers.export_button.click()
        expected = {key: row if key == "T1" else replace(row, sigma_mm=0.22) for key, row in original.items()}
        assert_saved_rows(root, expected)


def test_cancelled_send_then_save_all_keeps_existing_sigmas(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    before = markers_path(root).read_bytes()
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        page.stickers.sigma.setValue(0.22)
        answers = iter((QMessageBox.Save, QDialog.Rejected))
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: next(answers))

        page.stickers.export_button.click()
        assert page.sticker_recording.export_pending and not page.scans.has_dirty_planes()
        assert markers_path(root).read_bytes() == before
        save_all(page, qtbot)
        assert_saved_rows(root, {name: row for name, row in original.items() if name != "C17"})


@pytest.mark.parametrize("close", [False, True], ids=["switch-workspace", "close-window"])
def test_saving_on_exit_keeps_existing_sigmas(exported_project, qtbot, monkeypatch, close):
    root, original = exported_project
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        page.stickers.sigma.setValue(0.22)
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QMessageBox.Save)
        if close:
            window.close()
            wait_for_result(qtbot, lambda: window.closed)
        else:
            window.set_workspace("register")
            wait_for_result(qtbot, lambda: window.workspace == "register")
        assert_saved_rows(root, {name: row for name, row in original.items() if name != "C17"})


def test_confirmed_send_publishes_the_sigma_it_previewed(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    before = markers_path(root).read_bytes()
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        panel = page.stickers
        panel.sigma.setValue(0.22)

        def confirm(dialog):
            assert markers_path(root).read_bytes() == before
            summary = dialog.findChild(QLabel).text()
            assert "Use σ = 0.220 mm for the 3 sticker observations being sent." in summary
            panel.sigma.setValue(0.33)
            return QDialog.Accepted

        monkeypatch.setattr(window.dialogs, "run", confirm)
        panel.export_button.click()
        expected = {key: row if key == "T1" else replace(row, sigma_mm=0.22) for key, row in original.items()}
        assert_saved_rows(root, expected)


def test_send_without_stickers_omits_sigma(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        page.stickers.diameter.setValue(10.)
        summaries = []

        def confirm(dialog):
            summaries.append(dialog.findChild(QLabel).text())
            return QDialog.Rejected

        monkeypatch.setattr(window.dialogs, "run", confirm)
        page.stickers.export_button.click()
        summary, = summaries
        assert "Send 0 stickers" in summary and "σ" not in summary
        assert_saved_rows(root, original)


def test_failed_send_reopens_as_an_automatic_save(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    before = markers_path(root).read_bytes()
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        page.stickers.sigma.setValue(0.22)
        answers = iter((QMessageBox.Save, QDialog.Accepted))
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: next(answers))

        def refuse(*args, **kwargs):
            raise PermissionError("Cannot write observations")

        with monkeypatch.context() as failure:
            failure.setattr(sticker_export, "export_markers", refuse)
            with pytest.raises(PermissionError, match="Cannot write observations"):
                page.stickers._export()
        assert page.sticker_recording.export_pending and not page.scans.has_dirty_planes()
        assert markers_path(root).read_bytes() == before
        close_without_retry(window)

    with open_window(qtbot, root) as reopened:
        page = mark_panel(reopened, qtbot)
        assert page.sticker_recording.export_pending
        save_all(page, qtbot)
        assert_saved_rows(root, {name: row for name, row in original.items() if name != "C17"})


def test_unreadable_scan_keeps_published_stickers_until_undo_can_be_exported(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    cloud = read_ply_xyz(root / "sample.ply")
    points = cloud[:len(cloud) // 2] + (1000., 0., 0.)
    write_ply_xyz(root / "readable.ply", points)
    scans = load_scans(root)
    save_scans(root, replace(scans, scans=[*scans.scans, Scan("readable", "readable.ply")]))
    circle = sticker_circle(0, (1000., 0., 0.), "Readable", dot=dot_record((1000., 0., 0.), 0.285),
                            reasons=["circular_feature"])
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0.}, "circles": [circle]}
    save_plane(scan_dir(root, "readable"), 0, "Readable", points, np.arange(len(points)), None, None, fit_summary=fit)
    recording = StickerRecording(root)
    recording.publish(recording.preview(["readable"], StickerExportOptions(20.32, False, 0.071)))
    readable = next(row for row in load_markers(root).observations if row.scan == "readable")
    expected_readable = replace(readable, sigma_mm=0.22)
    expected = {**{name: row for name, row in original.items() if name != "C17"}, "Readable": expected_readable}

    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        save_all(page, qtbot)
        window.edit_history.action.trigger()
        assert page.scans.has_dirty_planes()
        answers = iter((QMessageBox.Save, QDialog.Rejected))
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: next(answers))
        page.stickers.export_button.click()
        pending = pending_scans(root)
        assert set(pending) == {"sample"} and not page.scans.has_dirty_planes()
        assert "C17" not in {row.marker for row in load_markers(root).observations}

        scan = scan_dir(root, "sample")
        attachment = scan / "planes" / load_plane_doc(scan, 2)["indices_file"]
        intact = attachment.read_bytes()
        try:
            attachment.write_bytes(b"not a plane attachment")
            page.stickers.sigma.setValue(0.22)
            summaries = []

            def confirm(dialog):
                summaries.append(dialog.findChild(QLabel).text())
                return QDialog.Accepted

            monkeypatch.setattr(window.dialogs, "run", confirm)
            page.stickers.export_button.click()
            sent = {row.marker: row for row in load_markers(root).observations}
            still_pending = pending_scans(root)
        finally:
            attachment.write_bytes(intact)
        if sent != expected or still_pending != pending:
            close_without_retry(window)
        assert sent == expected
        assert still_pending == pending
        summary, = summaries
        assert "Use σ = 0.220 mm for the 1 sticker observation being sent." in summary
        save_all(page, qtbot)
        assert_saved_rows(root, {**original, "Readable": expected_readable})
