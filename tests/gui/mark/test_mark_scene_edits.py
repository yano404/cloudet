"""Select planes and resolve duplicate sticker names in the scan view."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QMessageBox

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.files import project_writer
from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.paths import plane_record_name, planes_dir
from cloudet.data.marker_types import marker_point
from cloudet.data.markers import load_markers
from cloudet.data.sticker_export_status import pending_scans
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.objects import Objects
from cloudet.data.settings import load_settings
from cloudet.gui.common.mark_assignment import mark_assignment_commands
from cloudet.gui.mark import merge_preview
from cloudet.gui.project_selection import PlaneKey
from cloudet.mark import merge_fit
from cloudet.mark.plane_repository import DiskPlaneRepository
from cloudet.mark.sticker_measurements import measure_marker_point
from cloudet.mark.sticker_table import sticker_table
from cloudet.register.use_switch import set_use
from cloudet.surfaces.mark_guides import read_mark_guides
from tests.support.register_testbed import open_window
from tests.support.mark_face_testbed import sticker_face
from tests.support.mark_project import CENTRES, add_mark_regions, write_mark_scene
from tests.support.sticker_testbed import sticker_circle
from tests.support.window_actions import select_tree_row, tree_row
from tests.support.window_actions import screen_point, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def mark_scene(tmp_path, qtbot, request):
    centres = getattr(request, "param", CENTRES)
    count = write_mark_scene(tmp_path, centres)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.open_scan == "sample" and page.state.base_display_xyz is not None)
        add_mark_regions(page, count, centres=centres)
        wait_for_result(qtbot, lambda: page.face.has_current_map, timeout=5_000)
        plotter = window.view3d.plotter
        plotter.camera_position = [(0., 0., 310.), (0., 0., 12.), (0., 1., 0.)]
        plotter.reset_camera_clipping_range()
        yield page


def click_plane(mark, plane, modifiers=Qt.NoModifier):
    plotter = mark.window().view3d.plotter
    QTest.mouseClick(plotter, Qt.LeftButton, modifiers, pos=screen_point(plotter, CENTRES[plane]))


def test_shift_click_updates_browser_rows(qtbot, mark_scene):
    """Shift click selects the same rows in the browser."""
    tree = mark_scene.browser.tree
    click_plane(mark_scene, 0)
    wait_for_result(qtbot, lambda: mark_scene.browser.plane_tree.selected_plane_ids() == [0], timeout=5_000)
    wait_for_result(qtbot, lambda: mark_scene.face.has_current_map, timeout=5_000)

    click_plane(mark_scene, 1, Qt.ShiftModifier)
    wait_for_result(qtbot, lambda: mark_scene.browser.plane_tree.selected_plane_ids() == [0, 1], timeout=5_000)

    assert all(tree.selectionModel().isSelected(tree_row(tree, ("plane", index))) for index in (0, 1))
    selected = mark_scene.window().project_state.selection
    assert set(selected.of_type(PlaneKey)) == {PlaneKey("sample", 0), PlaneKey("sample", 1)}


def test_first_mark_visit_reveals_target(tmp_path, qtbot):
    """Show in mark selects the requested plane on first entry."""
    count = write_mark_scene(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.base_display_xyz is not None)
        add_mark_regions(page, count)
        window.project_state.mark.save()
    guide = next(guide for guide in read_mark_guides(tmp_path, {"sample": np.eye(4)}) if guide.plane_id == 1)

    with open_window(qtbot, tmp_path) as window:
        assert window.mark_page is None
        commands = dict(mark_assignment_commands(window, guide, None, None, Objects(), save=None))
        commands["Show in Mark"]()
        wait_for_result(qtbot, lambda: window.mark_page.browser.plane_tree.selected_plane_ids() == [guide.plane_id])


def test_selection_previews_merge_opening(qtbot, mark_scene):
    """A tree selection previews the opening before merge."""
    tree = mark_scene.browser.tree
    for index in (0, 1):
        select_tree_row(tree, ("plane", index))
    wait_for_result(qtbot, mark_scene.browser.merge_btn.isEnabled)

    assert mark_scene.merge_preview.result.maximum.distance_mm == pytest.approx(0.08, abs=0.005)
    assert "2 planes · up to 0.08" in mark_scene.merge_preview.label.text()
    assert mark_scene.merge_preview.label.text().endswith("mm apart")


def test_merge_confirms_unfitted_planes(qtbot, mark_scene, monkeypatch):
    """Unfitted planes require merge confirmation."""
    window = mark_scene.window()
    model = window.project_state.mark
    model.update_plane(0, fit=None)
    model.select_planes({0, 1}, 0)
    shown = []

    def cancel(dialog):
        shown.extend(label.text() for label in dialog.findChildren(QLabel))
        return QDialog.Rejected

    monkeypatch.setattr(window.dialogs, "run", cancel)
    wait_for_result(qtbot, mark_scene.browser.merge_btn.isEnabled)
    mark_scene.browser.merge_btn.click()

    assert shown == ["The opening could not be checked: some planes have no fit with enough points. Merge anyway?"]
    assert len(mark_scene.edits.planes) == 2


@pytest.fixture
def merge_with_stickers(tmp_path, qtbot, monkeypatch, request):
    centres = ((-35., 0., 0.), (35., 0., 0.))
    cloud = sticker_face(tuple((x, y, 0.3) for x, y, _ in centres))
    write_ply_xyz(tmp_path / "sample.ply", cloud)
    save_scans(tmp_path, ScanSet([Scan("sample", "sample.ply", fixed=True)]))
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        mark = window.mark_page
        wait_for_result(qtbot, lambda: mark.state.base_display_xyz is not None)
        model = window.project_state.mark
        points = mark.state.full_points
        for index, centre in enumerate(centres):
            indices = np.flatnonzero((points[:, 0] < 0) if index == 0 else (points[:, 0] >= 0))
            circle = sticker_circle(0, centre, name=f"Sticker {index}", reasons=["circular_feature"])
            circle["dot"] = measure_marker_point(circle, points[indices])
            geometry = {"normal": [0., 0., 1.], "d": 0., "status": "ok", "n_points": len(indices),
                        "inlier_local": np.arange(len(indices)), "threshold_mm": 0.1, "mad_sigma_mm": 0.015}
            model.add_plane(indices, name=f"Patch {index}", fit={"plane": geometry, "circles": [circle]})

        sigma = mark.stickers.sigma.value()
        mark.stickers.sigma.setValue(0.12)
        mark.stickers.include_warned.setChecked(True)
        _save_mark_planes(mark, qtbot)
        assert not pending_scans(tmp_path)
        saved = DiskPlaneRepository(tmp_path).load("sample").planes
        assert len(saved) == 2
        assert {plane.id: plane.digest for plane in saved} == {plane.id: plane.digest for plane in model.planes()}
        set_use(tmp_path, ("sticker", "sample", "Sticker 1"), False, "Hand reviewed")
        rows = {row.marker: row for row in load_markers(tmp_path)}
        assert rows.keys() == {"Sticker 0", "Sticker 1"}
        for plane in saved:
            circle, = plane.entities("circle")
            row = rows[circle["name"]]
            assert row.circle_key == ("sample", plane.id, circle["circle_index"])
            np.testing.assert_allclose(row.xyz, marker_point(circle), rtol=0, atol=1e-12)
            assert row.sigma_mm == 0.12
        assert rows["Sticker 0"].use and not rows["Sticker 1"].use
        assert rows["Sticker 1"].note == "Hand reviewed"
        mark.stickers.sigma.setValue(sigma)
        if getattr(request, "param", False):
            remeasure = merge_fit.measure_scan_markers

            def shifted(planes, *args, **kwargs):
                edits, unavailable = remeasure(planes, *args, **kwargs)
                second = planes[0].entities("circle")[1]
                dot = {**second["dot"], "height_mm": second["dot"]["height_mm"] + 0.02}
                edits.append((planes[0].id, second["circle_index"], {"dot": dot}))
                return edits, unavailable

            monkeypatch.setattr(merge_fit, "measure_scan_markers", shifted)
        previous = model.planes()
        model.select_planes({plane.id for plane in previous})
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Accepted)
        wait_for_result(qtbot, mark.browser.merge_btn.isEnabled)
        mark.browser.merge_btn.click()
        wait_for_result(qtbot, lambda: len(model.planes()) == 1 and not window.job_queue.sequence.busy, timeout=30_000)
        yield window, model, previous


def test_merge_refits(merge_with_stickers):
    _, model, previous = merge_with_stickers
    merged, = model.planes()

    assert merged.fit["plane"]["n_points"] > max(len(plane.indices) for plane in previous)
    np.testing.assert_array_equal(merged.indices, np.union1d(*[plane.indices for plane in previous]))


def test_merge_carries_reviewed_stickers(tmp_path, merge_with_stickers):
    """A retained sticker keeps the review of its measurement."""
    _, model, _ = merge_with_stickers
    merged, = model.planes()
    model.save()
    _, proposed = sticker_table(tmp_path, ["sample"], include_warned=True)
    first, second = proposed.markers.observations

    assert (first.marker, second.marker) == ("Sticker 0", "Sticker 1")
    assert not second.use and second.note == "Hand reviewed" and second.sigma_mm == 0.12
    assert merged.fit["circles"][1]["merge_source"] == "Patch 1/Sticker 1"


def test_undo_restores_original_fits(merge_with_stickers):
    window, model, previous = merge_with_stickers

    window.edit_history.action.trigger()

    assert tuple(plane.digest for plane in model.planes()) == tuple(plane.digest for plane in previous)


@pytest.mark.parametrize("merge_with_stickers", [True], indirect=True)
@pytest.mark.parametrize("rename", ["no rename", "before Save All", "after Save All"])
def test_undo_restores_sticker_review(tmp_path, qtbot, merge_with_stickers, rename):
    """Restore the reviewed measurement after saving, including when a rename was saved."""
    window, model, _ = merge_with_stickers
    mark = window.mark_page
    mark.stickers.include_warned.setChecked(True)

    def rename_plane():
        merged, = model.planes()
        item = mark.browser.tree.currentIndex()
        assert item.data() == merged.name
        item.model().setData(item, "Renamed plane")

    if rename == "before Save All":
        rename_plane()
    mark.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    remeasured, = (row for row in load_markers(tmp_path) if row.marker == "Sticker 1")
    assert remeasured.use and remeasured.sigma_mm == mark.stickers.sigma.value()
    if rename == "after Save All":
        rename_plane()
        mark.browser.save_all_btn.click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    if rename != "no rename":
        window.edit_history.action.trigger()
    window.edit_history.action.trigger()
    mark.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    restored, = (row for row in load_markers(tmp_path) if row.marker == "Sticker 1")
    assert not restored.use
    assert restored.note == "Hand reviewed"
    assert restored.sigma_mm == 0.12


@pytest.mark.parametrize("merge_with_stickers", [True], indirect=True)
@pytest.mark.parametrize("save_refused", [False, True], ids=["without-save", "failed-save"])
def test_undo_restores_sticker_review_after_cancelled_send_and_redo(
        tmp_path, qtbot, monkeypatch, merge_with_stickers, save_refused):
    window, model, previous = merge_with_stickers
    mark = window.mark_page
    repository = DiskPlaneRepository(tmp_path)

    def saved_planes():
        return {plane.id: plane.digest for plane in repository.load("sample").planes}

    def marker_rows():
        return {row.marker: row for row in load_markers(tmp_path)}

    original_planes = {plane.id: plane.digest for plane in previous}
    original_rows = marker_rows()
    merged, = model.planes()
    merged_planes = {merged.id: merged.digest}
    assert saved_planes() == original_planes
    assert mark.scans.has_dirty_planes()

    confirmations = []

    def save_then_cancel(dialog):
        if not confirmations:
            assert isinstance(dialog, QMessageBox)
            assert "Save all planes before sending markers to Register?" in dialog.text()
            assert dialog.standardButtons() == QMessageBox.Save | QMessageBox.Cancel
            confirmations.append("save planes")
            return QMessageBox.Save
        assert confirmations == ["save planes"]
        assert dialog.windowTitle() == "Send markers to Register"
        assert any(label.text().startswith("Send ") and " to Register " in label.text()
                   for label in dialog.findChildren(QLabel))
        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None and buttons.button(QDialogButtonBox.Cancel) is not None
        assert {button.text() for button in buttons.buttons()
                if buttons.buttonRole(button) == QDialogButtonBox.AcceptRole} == {"Save"}
        confirmations.append("cancel sending")
        return QDialog.Rejected

    with monkeypatch.context() as dialogs:
        dialogs.setattr(window.dialogs, "run", save_then_cancel)
        mark.stickers.export_button.click()
    assert confirmations == ["save planes", "cancel sending"]
    assert saved_planes() == merged_planes
    assert not mark.scans.has_dirty_planes()
    assert "sample" in pending_scans(tmp_path)
    assert marker_rows() == original_rows

    window.edit_history.action.trigger()
    assert {plane.id: plane.digest for plane in model.planes()} == original_planes
    assert window.edit_history.redo_action.isEnabled()
    if save_refused:
        pending = pending_scans(tmp_path)

        def refuse_plane_write(repository, scan, planes, *, delete=()):
            assert repository.root == tmp_path and scan == "sample"
            assert {plane.id for plane in planes} == original_planes.keys() and not delete
            raise PermissionError("could not write the restored planes")

        with monkeypatch.context() as write_failure:
            write_failure.setattr(DiskPlaneRepository, "save", refuse_plane_write)
            with pytest.raises(PermissionError, match="could not write the restored planes"):
                mark.stickers.save_all_scans()
        after_failure = pending_scans(tmp_path)
        assert after_failure["sample"] != pending["sample"]
        assert after_failure == {**pending, "sample": after_failure["sample"]}
        assert saved_planes() == merged_planes
        assert marker_rows() == original_rows
        assert mark.scans.has_dirty_planes()
        assert window.edit_history.redo_action.isEnabled()

    window.edit_history.redo_action.trigger()
    assert {plane.id: plane.digest for plane in model.planes()} == saved_planes() == merged_planes
    assert not mark.scans.has_dirty_planes()
    assert "sample" in pending_scans(tmp_path)
    assert marker_rows() == original_rows

    assert mark.browser.save_all_btn.isEnabled()
    _save_mark_planes(mark, qtbot)
    assert not pending_scans(tmp_path)
    remeasured = marker_rows()["Sticker 1"]
    original = original_rows["Sticker 1"]
    assert remeasured.xyz != original.xyz
    assert remeasured.use and remeasured.note != original.note
    assert remeasured.sigma_mm == mark.stickers.sigma.value() != original.sigma_mm

    window.edit_history.action.trigger()
    assert {plane.id: plane.digest for plane in model.planes()} == original_planes
    _save_mark_planes(mark, qtbot)
    assert saved_planes() == original_planes
    assert not pending_scans(tmp_path)
    assert marker_rows() == original_rows


def _save_mark_planes(page, qtbot):
    page.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not page.scans.has_dirty_planes() and not page.window().job_queue.sequence.busy)


@pytest.fixture
def saved_mark_scene(mark_scene, qtbot):
    _save_mark_planes(mark_scene, qtbot)
    return mark_scene


def _rename_plane(page, identity, name):
    row = tree_row(page.browser.tree, ("plane", identity))
    assert row.model().setData(row, name, Qt.EditRole)


def _leave_after_discard(page, monkeypatch):
    window = page.window()
    monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QMessageBox.Discard)
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "register"


def test_discard_preserves_registration_undo(saved_mark_scene, qtbot, monkeypatch):
    page = saved_mark_scene
    window = page.window()
    root = window.project_state.view.root
    window.set_workspace("register")
    cones = load_settings(root).registration.use_cones
    window.register_panes.summary.boxes["use_cones"].click()
    wait_for_result(qtbot, lambda: not window.job_queue.active)
    assert load_settings(root).registration.use_cones is not cones

    window.set_workspace("mark")
    plane_path = planes_dir(scan_dir(root, "sample")) / plane_record_name(0)
    saved_bytes = plane_path.read_bytes()
    _rename_plane(page, 0, "Discard this name")
    _leave_after_discard(page, monkeypatch)
    assert window.edit_history.action.text() == "Undo Register settings"

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert load_settings(root).registration.use_cones is cones
    assert plane_path.read_bytes() == saved_bytes


@pytest.fixture
def discarded_redo(saved_mark_scene, qtbot, monkeypatch):
    page = saved_mark_scene
    window = page.window()
    model = window.project_state.mark
    name = model.plane(0).name
    _rename_plane(page, 0, "Keep this saved name")
    _save_mark_planes(page, qtbot)
    _rename_plane(page, 0, "Discard this name")
    _rename_plane(page, 1, "Discard this redo")
    window.edit_history.action.trigger()
    assert window.edit_history.redo_action.isEnabled()

    _leave_after_discard(page, monkeypatch)
    return window, model, name


def test_discard_removes_the_affected_redo(discarded_redo):
    window, _, _ = discarded_redo
    assert not window.edit_history.redo_action.isEnabled()


def test_discard_keeps_saved_plane_undo(discarded_redo, qtbot):
    window, model, name = discarded_redo
    assert model.plane(0).name == "Keep this saved name"
    assert window.edit_history.action.text() == "Undo Rename plane"
    notices = []
    window.edit_history.refused.connect(notices.append)
    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: model.plane(0).name == name or notices, timeout=5_000)
    assert model.plane(0).name == name, notices


def test_undo_refuses_an_external_save(saved_mark_scene, qtbot):
    page = saved_mark_scene
    window = page.window()
    root = window.project_state.view.root
    _rename_plane(page, 0, "Saved by this window")
    _save_mark_planes(page, qtbot)
    window.set_workspace("register")
    assert window.edit_history.action.isEnabled()

    repository = DiskPlaneRepository(root, points_for=lambda _scan: page.state.full_points)
    with project_writer(root):
        plane = next(plane for plane in repository.load("sample").planes if plane.id == 0)
        repository.save("sample", (replace(plane, name="Saved by another writer"),))
    path = planes_dir(scan_dir(root, "sample")) / plane_record_name(0)
    saved_bytes = path.read_bytes()

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: not window.edit_history.redo_action.isEnabled())
    assert not window.edit_history.action.isEnabled()
    assert path.read_bytes() == saved_bytes
    assert f"{path.name} changed outside this window." in window.status_message(workspace="register")


@pytest.fixture
def failed_opening(qtbot, mark_scene, monkeypatch):
    measure = merge_preview.measure_openings

    def fail(*_args):
        raise OSError("Could not measure the opening")

    monkeypatch.setattr(merge_preview, "measure_openings", fail)
    for index in (0, 1):
        select_tree_row(mark_scene.browser.tree, ("plane", index))
    wait_for_result(qtbot, lambda: "Opening check failed" in mark_scene.merge_preview.label.text(), timeout=5_000)
    monkeypatch.setattr(merge_preview, "measure_openings", measure)
    return mark_scene


def test_a_failed_opening_cannot_merge(failed_opening):
    assert not failed_opening.browser.merge_btn.isEnabled()

    failed_opening.browser.plane_tree.edits.merge_selected()

    assert len(failed_opening.edits.planes) == 2


def test_a_failed_opening_can_be_retried(qtbot, failed_opening):
    label = failed_opening.merge_preview.label
    assert "Could not measure the opening" in label.toolTip()
    label.linkActivated.emit("retry")
    wait_for_result(qtbot, failed_opening.browser.merge_btn.isEnabled, timeout=5_000)

    assert "mm apart" in label.text()


@pytest.mark.parametrize("mark_scene", [(*CENTRES, (0., 72., 13.5))], indirect=True)
def test_late_preview_keeps_latest_selection(qtbot, mark_scene, monkeypatch):
    """Merge uses the replacement selection after a late opening."""
    calculate = merge_preview.measure_openings
    ready, release = Event(), Event()

    def pause_larger_opening(cloud, supports, cancelled):
        if len(supports) != 3:
            return calculate(cloud, supports, cancelled)
        result = calculate(cloud, supports)
        ready.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(merge_preview, "measure_openings", pause_larger_opening)
    model = mark_scene.window().project_state.mark
    try:
        model.select_planes({0, 1, 2}, 0)
        wait_for_result(qtbot, ready.is_set)
        model.select_planes({0, 1}, 0)
        assert not mark_scene.browser.merge_btn.isEnabled()
    finally:
        release.set()
    wait_for_result(qtbot, mark_scene.browser.merge_btn.isEnabled)
    assert mark_scene.merge_preview.result.maximum.distance_mm == pytest.approx(.08, abs=.005)

    def unexpected_confirmation(_dialog):
        pytest.fail("the opening of the removed plane was used for confirmation")

    monkeypatch.setattr(mark_scene.window().dialogs, "run", unexpected_confirmation)
    mark_scene.browser.merge_btn.click()
    wait_for_result(qtbot, lambda: not mark_scene.window().job_queue.sequence.busy)
    assert tuple(plane["id"] for plane in mark_scene.edits.planes) == (0, 2)
