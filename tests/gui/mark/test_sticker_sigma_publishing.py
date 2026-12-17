"""Apply the Markers sigma setting only to the measurements being sent explicitly."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.files import FileVersion
from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes import files as plane_files
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.data.sticker_export_status import pending_scans
from cloudet.gui.common import render_surface
from cloudet.gui.mark.marker_observations import MARKER_COLUMNS
from cloudet.mark import sticker_export
from cloudet.mark.sticker_export import ExportPreviewChanged, StickerExportOptions, StickerRecording
from tests.support.mark_export_testbed import close_without_retry
from tests.support.project_records import load_plane_doc, save_plane
from tests.support.register_testbed import open_window
from tests.support.sticker_testbed import dot_record, sticker_circle
from tests.support.window_actions import wait_for_result


@pytest.fixture
def exported_project(tmp_path, monkeypatch, request):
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

    on_board = [circle(17, (-22., 0., 0.)), circle(83, (22., 0., 0.))]
    three_on_board = getattr(request, "param", None) == "three on board"
    if three_on_board:
        on_board.append(circle(47, (0., 0., 0.)))
    for number, name, rows, circles, depth in (
        (1, "Board", np.arange(count), on_board, 0.),
        (2, "Other", np.arange(count, len(points)), [circle(91, (0., 0., 50.))], 50.),
    ):
        plane = {"normal": [0., 0., 1.], "d": -depth, "status": "ok", "n_points": len(rows),
                 "mad_sigma_mm": 0.0}
        fit = {"plane": plane, "circles": circles}
        save_plane(scan_dir(tmp_path, "sample"), number, name, points[rows], rows, None, None, fit_summary=fit)

    save_markers(tmp_path, MarkerSet([Observation("sample", "T1", (2., 3., 4.), sigma_mm=0.02)]))
    recording = StickerRecording(tmp_path)
    recording.publish(recording.preview(["sample"], StickerExportOptions(20.32, False, 0.063)))
    saved = load_markers(tmp_path)
    values = {"C17": 0.037, "C83": 0.081, "C91": 0.063}
    if three_on_board:
        values["C47"] = 0.053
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


def sticker_decisions(page):
    table = page.stickers.table
    model = table.model()
    columns = [MARKER_COLUMNS.index(name) for name in ("Use", "Note")]
    rows = {}
    for number in range(model.rowCount()):
        marker = table.record_at(model.index(number, 0))
        if marker.sticker is not None:
            key = marker.sticker.circle_key
            assert key not in rows
            use, note = (model.index(number, column).data(Qt.ItemDataRole.DisplayRole) for column in columns)
            rows[key] = marker.name, use, note
    return rows


def test_save_all_and_undo_keep_individual_sigmas(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    survivors = {name: row for name, row in original.items() if name != "C17"}
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        key = ("sample", 1, 17)
        initial = sticker_decisions(page)
        assert len(initial) == 3 and initial[key] == ("C17", "no", "Reviewed C17")
        surviving_rows = {identity: row for identity, row in initial.items() if identity != key}
        delete_one(window, page)
        save_all(page, qtbot)
        assert_saved_rows(root, survivors)
        assert sticker_decisions(page) == surviving_rows
        files = (markers_path(root), scan_dir(root, "sample") / "planes" / "plane_001.json")
        deleted = [path.read_bytes() for path in files]

        refresh = page.scan_markers.observations_changed
        drawn_use = []

        def observe_stickers():
            usage = page.stickers.sticker_usage().get(key)
            drawn_use.append(None if usage is None else usage[1])
            refresh()

        def unexpected_io(*args, **kwargs):
            raise AssertionError("Changing the preview must not read or save the scan again")

        with monkeypatch.context() as preview:
            preview.setattr(page.scan_markers, "observations_changed", observe_stickers)
            preview.setattr(page.sticker_recording, "preview", unexpected_io)
            preview.setattr(page.sticker_recording, "save_planes", unexpected_io)
            preview.setattr(page.scans, "open_scan", unexpected_io)
            window.edit_history.action.trigger()
            assert page.scans.has_dirty_planes() and window.edit_history.redo_action.isEnabled()
            assert sticker_decisions(page) == initial
            assert drawn_use and all(use is False for use in drawn_use)
            staged, use = page.stickers.sticker_usage()[key]
            assert staged.circle_key == key and not use
            assert [path.read_bytes() for path in files] == deleted
            restoration, = page.sticker_recording.undo.restores

            window.edit_history.redo_action.trigger()
            assert sticker_decisions(page) == surviving_rows and key not in page.stickers.sticker_usage()
            assert drawn_use[-1] is None and [path.read_bytes() for path in files] == deleted
            assert not page.sticker_recording.undo.restores

            window.edit_history.action.trigger()
            assert sticker_decisions(page) == initial and drawn_use[-1] is False
            assert [path.read_bytes() for path in files] == deleted
            assert tuple(page.sticker_recording.undo.restores) == (restoration,)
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


def test_register_undo_publishes_the_restored_sticker(exported_project, qtbot):
    root, original = exported_project
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        save_all(page, qtbot)
        assert_saved_rows(root, {name: row for name, row in original.items() if name != "C17"})
        window.set_workspace("register")
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and window.edit_history.redo_action.isEnabled())
        assert window.workspace == "register"
        assert_saved_rows(root, original)
        assert not page.scans.has_dirty_planes() and not page.sticker_recording.undo.restores


@pytest.mark.parametrize("undo_again", [False, True], ids=["delete", "redo-undo"])
def test_cancelled_send_then_save_all_keeps_existing_sigmas(exported_project, qtbot, monkeypatch, undo_again):
    root, original = exported_project
    survivors = {name: row for name, row in original.items() if name != "C17"}
    markers = markers_path(root)
    plane = scan_dir(root, "sample") / "planes" / "plane_001.json"
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        key = ("sample", 1, 17)
        delete_one(window, page)
        if undo_again:
            save_all(page, qtbot)
            assert_saved_rows(root, survivors)
            assert key not in sticker_decisions(page)
            window.edit_history.action.trigger()
            assert page.scans.has_dirty_planes() and sticker_decisions(page)[key] == ("C17", "no", "Reviewed C17")
        before = markers.read_bytes()
        page.stickers.sigma.setValue(0.22)
        answers = iter((QMessageBox.Save, QDialog.Rejected))
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: next(answers))

        page.stickers.export_button.click()
        recording = page.sticker_recording
        assert recording.export_pending and not page.scans.has_dirty_planes()
        generation = pending_scans(root)["sample"]
        assert markers.read_bytes() == before
        plane_version = (plane.read_bytes(), FileVersion.at_path(plane))

        if undo_again:
            restoration, = recording.undo.restores
            assert restoration.inverse_generation == generation
            window.edit_history.redo_action.trigger()
            assert page.scans.has_dirty_planes() and not recording.undo.restores
            assert key not in sticker_decisions(page)
            window.edit_history.action.trigger()
            assert not page.scans.has_dirty_planes()
            assert recording.undo.restores == [restoration] and restoration.inverse_generation == generation
            assert pending_scans(root) == {"sample": generation} and markers.read_bytes() == before
            assert sticker_decisions(page)[key] == ("C17", "no", "Reviewed C17")
            assert page.stickers.sticker_usage()[key][1] is False

        save_all(page, qtbot)
        assert_saved_rows(root, original if undo_again else survivors)
        assert (plane.read_bytes(), FileVersion.at_path(plane)) == plane_version
        assert not pending_scans(root) and not recording.undo.restores
        assert (key in sticker_decisions(page)) == undo_again


def test_undo_keeps_both_stickers_after_overlapping_plane_edits(exported_project, qtbot):
    root, original = exported_project
    x, y = ("sample", 1, 17), ("sample", 1, 83)
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        initial = sticker_decisions(page)
        assert initial[x] == ("C17", "no", "Reviewed C17") and initial[y] == ("C83", "yes", "Reviewed C83")
        delete_one(window, page)
        save_all(page, qtbot)
        assert_saved_rows(root, {name: row for name, row in original.items() if name != "C17"})

        window.edit_history.action.trigger()
        assert page.scans.has_dirty_planes() and sticker_decisions(page) == initial
        window.guard(lambda: page.browser.plane_tree.edits.delete_circles([(1, 83)]), workspace="mark")
        assert sticker_decisions(page) == {key: row for key, row in initial.items() if key != y}
        save_all(page, qtbot)
        published = {name: row for name, row in original.items() if name != "C83"}
        assert_saved_rows(root, published)

        window.edit_history.action.trigger()
        assert sticker_decisions(page) == initial and page.stickers.sticker_usage()[x][1] is False
        assert_saved_rows(root, published)
        save_all(page, qtbot)
        assert_saved_rows(root, original)
        assert sticker_decisions(page) == initial and not page.sticker_recording.undo.restores


def assert_sticker_preview(page, expected):
    stickers = {row.circle_key: row for row in expected.values() if row.kind == "sticker"}
    assert sticker_decisions(page) == {
        identity: (row.marker, "yes" if row.use else "no", row.note)
        for identity, row in stickers.items()
    }
    assert {identity: row.sigma_mm for identity, row in page.stickers._rows[1].by_circle.items()} == {
        identity: row.sigma_mm for identity, row in stickers.items()
    }


@pytest.fixture
def repeated_manual_delete(exported_project, qtbot):
    root, original = exported_project
    survivors = {name: row for name, row in original.items() if name != "C17"}
    files = (markers_path(root), scan_dir(root, "sample") / "planes" / "plane_001.json")
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        assert_sticker_preview(page, original)
        delete_one(window, page)
        save_all(page, qtbot)
        assert_saved_rows(root, survivors)
        saved = [(path.read_bytes(), FileVersion.at_path(path)) for path in files]

        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        assert window.edit_history.redo_action.isEnabled()
        window.guard(lambda: page.browser.plane_tree.edits.delete_circles([(1, 17)]), workspace="mark")
        assert not window.edit_history.redo_action.isEnabled()
        assert not page.scans.has_dirty_planes() and not pending_scans(root)
        assert [(path.read_bytes(), FileVersion.at_path(path)) for path in files] == saved
        assert_sticker_preview(page, survivors)
        yield window, root, original, survivors


def test_undo_the_repeated_manual_delete(repeated_manual_delete, qtbot):
    window, root, original, survivors = repeated_manual_delete
    page = window.mark_page
    window.edit_history.action.trigger()
    assert_sticker_preview(page, original)
    assert_saved_rows(root, survivors)
    window.edit_history.redo_action.trigger()
    assert_sticker_preview(page, survivors)
    assert not page.scans.has_dirty_planes()
    window.edit_history.action.trigger()
    assert_sticker_preview(page, original)
    save_all(page, qtbot)
    assert_saved_rows(root, original)

    window.edit_history.redo_action.trigger()
    save_all(page, qtbot)
    assert_saved_rows(root, survivors)
    window.edit_history.action.trigger()
    assert_sticker_preview(page, original)
    save_all(page, qtbot)
    assert_saved_rows(root, original)


def test_review_in_register_after_repeated_manual_delete(repeated_manual_delete, qtbot):
    window, root, _, survivors = repeated_manual_delete
    window.set_workspace("register")
    wait_for_result(qtbot, lambda: window.workspace == "register" and not window.job_queue.sequence.busy)
    observations = window.register_panes.table
    observations.set_kind("sticker")
    table = observations.table
    model = table.model()
    index = next(model.index(row, 0) for row in range(model.rowCount())
                 if table.record_at(model.index(row, 0)).key == ("sticker", "sample", "C83"))
    assert model.setData(index, Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    expected = {**survivors, "C83": replace(survivors["C83"], use=False)}
    assert_saved_rows(root, expected)
    assert_sticker_preview(mark_panel(window, qtbot), expected)


def test_send_after_repeated_manual_delete(repeated_manual_delete, qtbot, monkeypatch):
    window, root, _, survivors = repeated_manual_delete
    page = window.mark_page
    page.stickers.sigma.setValue(0.22)
    confirmations = []

    def confirm(dialog):
        confirmations.append(dialog.windowTitle())
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", confirm)
    page.stickers.export_button.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert confirmations == ["Send markers to Register"]
    expected = {name: row if name == "T1" else replace(row, sigma_mm=0.22) for name, row in survivors.items()}
    assert_saved_rows(root, expected)
    assert_sticker_preview(page, expected)
    assert not pending_scans(root)


def test_repeated_delete_keeps_another_planes_pending_inverse(exported_project, qtbot):
    root, original = exported_project
    plane = scan_dir(root, "sample") / "planes" / "plane_001.json"

    def delete(window, page, targets):
        window.guard(lambda: page.browser.plane_tree.edits.delete_circles(targets), workspace="mark")

    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete(window, page, [(1, 17), (2, 91)])
        save_all(page, qtbot)
        assert_saved_rows(root, {name: row for name, row in original.items() if name not in {"C17", "C91"}})
        first_plane = plane.read_bytes(), FileVersion.at_path(plane)

        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        delete(window, page, [(1, 17)])
        survivors = {name: row for name, row in original.items() if name != "C17"}
        assert_sticker_preview(page, survivors)
        assert page.scans.has_dirty_planes()
        save_all(page, qtbot)
        assert_saved_rows(root, survivors)
        assert (plane.read_bytes(), FileVersion.at_path(plane)) == first_plane

        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        save_all(page, qtbot)
        assert_saved_rows(root, original)


def save_planes_then_cancel_send(page, monkeypatch):
    answers = iter((QMessageBox.Save, QDialog.Rejected))
    with monkeypatch.context() as dialogs:
        dialogs.setattr(page.window().dialogs, "run", lambda _dialog: next(answers))
        page.stickers.export_button.click()


def test_failed_plane_save_keeps_pending_sticker_inverse(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        save_all(page, qtbot)
        window.edit_history.action.trigger()
        save_planes_then_cancel_send(page, monkeypatch)

        marker_rows = {name: row for name, row in original.items() if name != "C17"}
        assert_saved_rows(root, marker_rows)
        recording = page.sticker_recording
        previous_generation = pending_scans(root)["sample"]
        inverse, = recording.undo.restores
        assert inverse.inverse_generation == previous_generation and not page.scans.has_dirty_planes()
        previous_preview = recording.preview(["sample"], StickerExportOptions(20.32, False, 0.1))
        target = scan_dir(root, "sample") / "planes" / "plane_002.json"
        files = (target.with_name("plane_001.json"), target, markers_path(root))
        saved = [(path.read_bytes(), FileVersion.at_path(path)) for path in files]
        model = window.project_state.mark
        window.guard(lambda: model.update_plane(2, name="Other renamed"), workspace="mark")
        assert model.doc("sample").changed_plane_ids() == {2}
        real_replace = plane_files.os.replace

        def refuse_record(source, destination):
            if Path(destination) == target:
                raise PermissionError("first plane record cannot replace")
            return real_replace(source, destination)

        with monkeypatch.context() as interruption:
            interruption.setattr(plane_files.os, "replace", refuse_record)
            with pytest.raises(PermissionError, match="first plane record"):
                page.stickers.save_all_scans()
        assert [(path.read_bytes(), FileVersion.at_path(path)) for path in files] == saved
        generation = pending_scans(root)["sample"]
        assert generation != previous_generation and inverse.inverse_generation == generation
        with pytest.raises(ExportPreviewChanged, match="changed while preparing"):
            recording.publish(previous_preview)

        window.edit_history.action.trigger()
        assert not page.scans.has_dirty_planes() and page.browser.save_all_btn.isEnabled()
        assert_sticker_preview(page, original)
        save_all(page, qtbot)
        assert_saved_rows(root, original)
        assert_sticker_preview(page, original)
        assert [(path.read_bytes(), FileVersion.at_path(path)) for path in files[:2]] == saved[:2]
        assert not pending_scans(root) and not recording.undo.restores


@pytest.mark.parametrize("exported_project", ["three on board"], indirect=True)
def test_undo_repeat_after_saving_later_edit(exported_project, qtbot):
    root, original = exported_project
    without_x = {name: row for name, row in original.items() if name != "C17"}
    without_xy = {name: row for name, row in without_x.items() if name != "C83"}
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        save_all(page, qtbot)
        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        remove = page.browser.plane_tree.edits.delete_circles
        window.guard(lambda: remove([(1, 17)]), workspace="mark")
        assert_sticker_preview(page, without_x)
        window.guard(lambda: remove([(1, 83)]), workspace="mark")
        save_all(page, qtbot)
        assert_saved_rows(root, without_xy)

        window.edit_history.action.trigger()
        assert_sticker_preview(page, without_x)
        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        assert_saved_rows(root, without_xy)
        save_all(page, qtbot)
        assert_saved_rows(root, original)
        assert_sticker_preview(page, original)
        assert not pending_scans(root) and not page.sticker_recording.undo.restores


@pytest.mark.parametrize("exported_project", ["three on board"], indirect=True)
def test_undo_repeat_after_exporting_pending_inverse(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    without_x = {name: row for name, row in original.items() if name != "C17"}
    without_xy = {name: row for name, row in without_x.items() if name != "C83"}
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        remove = page.browser.plane_tree.edits.delete_circles
        delete_one(window, page)
        save_all(page, qtbot)
        window.guard(lambda: remove([(1, 83)]), workspace="mark")
        save_all(page, qtbot)
        assert_saved_rows(root, without_xy)
        window.edit_history.action.trigger()
        assert_sticker_preview(page, without_x)
        save_planes_then_cancel_send(page, monkeypatch)
        pending = pending_scans(root)

        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        window.guard(lambda: remove([(1, 17)]), workspace="mark")
        assert pending_scans(root) == pending and not page.scans.has_dirty_planes()
        assert_saved_rows(root, without_xy)
        assert_sticker_preview(page, without_x)
        save_all(page, qtbot)
        assert_saved_rows(root, without_x)
        assert_sticker_preview(page, without_x)

        window.edit_history.action.trigger()
        assert_sticker_preview(page, original)
        assert_saved_rows(root, without_x)
        save_all(page, qtbot)
        assert_saved_rows(root, original)
        assert_sticker_preview(page, original)
        assert not pending_scans(root) and not page.sticker_recording.undo.restores


@pytest.mark.parametrize("exported_project", ["three on board"], indirect=True)
def test_later_exports_keep_earlier_same_plane_edits_undoable(exported_project, qtbot):
    root, original = exported_project
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        initial = sticker_decisions(page)
        assert {index for scan, plane, index in initial if (scan, plane) == ("sample", 1)} == {17, 83, 47}

        def delete_and_save(index, missing):
            window.guard(lambda: page.browser.plane_tree.edits.delete_circles([(1, index)]), workspace="mark")
            save_all(page, qtbot)
            assert_saved_rows(root, {name: row for name, row in original.items() if name not in missing})

        delete_and_save(17, {"C17"})
        delete_and_save(83, {"C17", "C83"})
        window.edit_history.action.trigger()
        assert sticker_decisions(page) == {key: row for key, row in initial.items() if key != ("sample", 1, 17)}
        delete_and_save(47, {"C17", "C47"})
        window.edit_history.action.trigger()
        window.edit_history.action.trigger()

        assert sticker_decisions(page) == initial
        assert_saved_rows(root, {name: row for name, row in original.items() if name not in {"C17", "C47"}})
        assert window.edit_history.redo_action.isEnabled()
        save_all(page, qtbot)
        assert_saved_rows(root, original)
        assert not pending_scans(root) and not page.sticker_recording.undo.restores


def test_discard_drops_the_inverse_before_register_edit(exported_project, qtbot, monkeypatch):
    root, original = exported_project
    x, y = ("sample", 1, 17), ("sample", 1, 83)
    with open_window(qtbot, root) as window:
        page = mark_panel(window, qtbot)
        delete_one(window, page)
        save_all(page, qtbot)
        window.edit_history.action.trigger()
        model = window.project_state.mark
        undo = page.sticker_recording.undo
        inverse, = undo.restores
        notified = []

        def record_discard(change):
            if "discarded" in change.kinds:
                notified.append((change.sids, tuple(undo.restores)))

        unsubscribe = model.subscribe(record_discard)
        try:
            with monkeypatch.context() as failing:
                def unreadable(_scan):
                    raise OSError("saved planes could not be reloaded")

                failing.setattr(model._repository, "load", unreadable)
                with pytest.raises(OSError, match="saved planes could not be reloaded"):
                    window.edit_history.discard_mark_edits()
                assert model.is_dirty("sample") and undo.restores == [inverse] and not notified
                assert sticker_decisions(page)[x] == ("C17", "no", "Reviewed C17")

            monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QMessageBox.Discard)
            window.set_workspace("register")
            assert window.workspace == "register"
            assert notified == [(frozenset({"sample"}), ())]
        finally:
            unsubscribe()

        observations = window.register_panes.table
        observations.set_kind("sticker")
        table = observations.table
        rows = table.model()
        use_cell = next(rows.index(row, 0) for row in range(rows.rowCount())
                        if table.record_at(rows.index(row, 0)).key == ("sticker", "sample", "C83"))
        assert use_cell.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
        rows.setData(use_cell, Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
        revised_y = replace(original["C83"], use=False)
        expected = {**original, "C83": revised_y}
        del expected["C17"]
        assert_saved_rows(root, expected)

        page = mark_panel(window, qtbot)
        assert x not in sticker_decisions(page)
        assert sticker_decisions(page)[y] == ("C83", "no", "Reviewed C83")
        window.guard(lambda: page.browser.plane_tree.edits.delete_circles([(2, 91)]), workspace="mark")
        save_all(page, qtbot)
        del expected["C91"]
        assert_saved_rows(root, expected)
        assert not pending_scans(root) and not undo.restores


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
