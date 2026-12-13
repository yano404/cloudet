"""Mark editing, status and saved records driven through the window."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, load_settings
from cloudet.data.sticker_export_status import pending_export_message
from tests.gui.mark.test_mark_behavior import (
    BACK_Z, FRONT_Z, add_surface_group, front_indices, mark, pick_back, project,
    put_sticker, tree_row, wait_for_mark, wait_for_result, window,
)
from tests.support.window_actions import button, headers, table_rows
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


def test_append_extends_active_group(mark, qtbot):
    """MK-008

    Append adds a second surface to the active group.
    """
    mark.browser.autofit_cb.click()
    group = pick_back(mark, qtbot)
    mark.browser.mode_append_rb.click()
    mark.browser.snap_front_cb.setChecked(False)
    mark.browser.plane_actions.pick_point((0.0, 0.0, BACK_Z))
    wait_for_mark(qtbot, mark)
    assert [item["id"] for item in mark.edits.planes] == [group["id"]]
    assert len(mark.edits.active_plane()["indices"]) > len(group["indices"])


def test_solo_hides_the_other_groups(qtbot, mark, project):
    """MK-009"""
    near = front_indices(project[1])
    first = add_surface_group(mark, near[::2])
    second = add_surface_group(mark, near[1::2])
    other = f"plane_{first:03d}"
    active = f"plane_{second:03d}"
    wait_for_result(qtbot, lambda: {other, active} <= set(mark.window().view3d.plotter.actors))
    mark.browser.solo_cb.click()
    wait_for_result(qtbot, lambda: other not in mark.window().view3d.plotter.actors
                    or not mark.window().view3d.plotter.actors[other].GetVisibility())
    assert mark.window().view3d.plotter.actors[active].GetVisibility()


def test_fit_sets_active_plane(mark, project, qtbot):
    """MK-014

    Fit sets a plane on the active group.
    """
    group = add_surface_group(mark, front_indices(project[1]))
    mark.window().project_state.mark.select(group)
    mark.browser.fit_btn.click()
    wait_for_mark(qtbot, mark)
    plane = mark.edits.active_plane()["fit"]["plane"]
    assert -plane["d"] / plane["normal"][2] == pytest.approx(FRONT_Z, abs=0.001)


def test_delete_removes_the_selected_group(mark, project, monkeypatch):
    """MK-017"""
    first = add_surface_group(mark, front_indices(project[1])[::2])
    chosen = add_surface_group(mark, front_indices(project[1])[1::2])
    monkeypatch.setattr(QMessageBox, "exec", lambda _dialog: QMessageBox.Yes)
    mark.browser.tree.setCurrentItem(tree_row(mark.browser.tree, ("plane", chosen)))
    mark.browser.delete_btn.click()
    assert [group["id"] for group in mark.edits.planes] == [first]


def test_save_retries_sticker_export(mark, project, monkeypatch):
    """MK-019

    Save retries an unwritten sticker export.
    """
    from cloudet.mark import sticker_export

    root, points = project
    group = put_sticker(mark, points, name="RETRY_ME")
    mark.browser.save_all_btn.click()
    assert [entry.marker for entry in load_markers(root).observations] == ["RETRY_ME"]
    mark.browser.plane_tree.edits.delete_circles([(group, 0)])

    def reject_export(*args, **kwargs):
        raise PermissionError("destination is not writable")

    with monkeypatch.context() as failure:
        failure.setattr(sticker_export, "export_markers", reject_export)
        mark.browser.save_all_btn.click()
    assert pending_export_message(root)
    assert [entry.marker for entry in load_markers(root).observations] == ["RETRY_ME"]
    mark.browser.save_all_btn.click()
    assert not pending_export_message(root)
    assert not load_markers(root).observations


@pytest.fixture
def project_with_two_scans(project):
    """Write both scan records before the shared catalogue is opened."""
    root, points = project
    write_ply_xyz(root / "second.ply", points)
    save_scans(root, ScanSet([Scan("sample", "sample.ply", fixed=True, n_points=len(points)),
                             Scan("second", "second.ply", n_points=len(points))]))
    return project


@pytest.fixture
def multi_scan_mark(qtbot, project_with_two_scans, window):
    window.toolbar.commands["mark"].trigger()
    wait_for_result(qtbot, lambda: window.mark_page.state.open_scan == "sample"
                    and window.mark_page.state.base_display_xyz is not None)
    return window.mark_page


def open_scan(qtbot, mark, scan_id):
    """Activate a scan with the Browser's double-click action."""
    row = tree_row(mark.browser.tree, ("scan", scan_id))
    mark.browser.tree.itemDoubleClicked.emit(row, 0)
    wait_for_result(qtbot, lambda: mark.state.open_scan == scan_id and mark.state.base_display_xyz is not None)


def test_double_click_opens_scan(qtbot, multi_scan_mark, project):
    """MK-001

    Double click opens the selected scan.
    """
    host = multi_scan_mark
    open_scan(qtbot, host, "second")
    assert host.state.open_scan == "second"
    assert len(host.state.full_points) == len(project[1])


def test_reopening_a_scan_restores_its_view(qtbot, multi_scan_mark):
    """MK-001: The camera returns to the previous view of a scan."""
    host = multi_scan_mark
    camera = [(70., 60., 55.), (0., 0., 5.), (0., 0., 1.)]
    host.window().view3d.plotter.camera_position = camera
    host.window().view3d.plotter.camera.SetViewAngle(22.)
    open_scan(qtbot, host, "second")
    host.window().view3d.plotter.camera.SetViewAngle(41.)
    open_scan(qtbot, host, "sample")
    assert host.window().view3d.plotter.camera.GetViewAngle() == pytest.approx(22.)
    np.testing.assert_allclose(host.window().view3d.plotter.camera_position.to_list(), camera)


def test_scan_switch_renders_once(multi_scan_mark, monkeypatch):
    host = multi_scan_mark
    window = host.window()
    plotter = window.view3d.plotter
    original = plotter.render
    rendered = []

    def render():
        rendered.append(window.view3d.camera_state())
        original()

    monkeypatch.setattr(plotter, "render", render)
    host.scans.switch_scan("second")

    assert rendered == [window.view3d.camera_state()]


def test_failed_cloud_does_not_block_next(multi_scan_mark):
    """Opening a scan after an unreadable cloud."""
    host = multi_scan_mark
    with pytest.raises(ValueError, match="unreadable point cloud"):
        host.scans.open_prepared_scan("second", ValueError("unreadable point cloud"))

    host.scans.switch_scan("sample")

    assert host.window().view3d.plotter.actors["base"].GetMapper().GetInput().GetNumberOfPoints() > 0


def test_marker_filter_can_open_another_scan(qtbot, multi_scan_mark, project):
    """MK-036

    Marker filter opens a circle from another scan.
    """
    host = multi_scan_mark
    put_sticker(host, project[1], name="First")
    open_scan(qtbot, host, "second")
    group = put_sticker(host, project[1], name="Second")
    open_scan(qtbot, host, "sample")
    panel = host.stickers
    table = panel.table
    name_column = headers(table).index("Name")
    scan_column = headers(table).index("Scan")
    assert {row[name_column] for i, row in enumerate(table_rows(table)) if not table.isRowHidden(i)} >= {"First"}
    assert "Second" not in {row[name_column] for i, row in enumerate(table_rows(table)) if not table.isRowHidden(i)}
    panel.all_scans.setChecked(True)
    table.sortItems(scan_column, Qt.DescendingOrder)
    row, = (i for i, values in enumerate(table_rows(table)) if values[name_column] == "Second")
    assert not table.isRowHidden(row)
    table.cellDoubleClicked.emit(row, name_column)
    wait_for_result(qtbot, lambda: host.state.open_scan == "second" and host.edits.active_plane_id == group)
    assert host.edits.selected_circle == 0


def test_nearby_stickers_share_preview_name(qtbot, multi_scan_mark, project):
    """MK-037

    Nearby stickers share a preview name.
    """
    host = multi_scan_mark
    put_sticker(host, project[1], name="Preferred", x=0.0)
    open_scan(qtbot, host, "second")
    put_sticker(host, project[1], name="", x=0.3)
    panel = host.stickers
    panel.all_scans.setChecked(True)
    table = panel.table
    rows = [dict(zip(headers(table), row)) for row in table_rows(table)]
    assert {row["Scan"]: row["Export as"] for row in rows} == {"sample": "Preferred", "second": "Preferred"}


def test_refresh_loads_cones_from_disk(mark, project):
    """MK-042"""
    put_sticker(mark, project[1], name="Visible sticker")
    root, _ = project
    save_markers(root, MarkerSet([Observation("sample", "A1", (1.0, 2.0, 3.0), kind="cone")]))
    button(mark.stickers.dock, "Refresh").click()
    filters = mark.stickers.classes
    assert filters.findText("cone") >= 0
    filters.setCurrentText("cone")
    table = mark.stickers.table
    name_column = headers(table).index("Name")
    assert [row[name_column] for index, row in enumerate(table_rows(table)) if not table.isRowHidden(index)] == ["A1"]


def test_export_previews_before_write(mark, project, monkeypatch):
    """MK-045

    Export previews changes before writing stickers.
    """
    root, points = project
    save_markers(root, MarkerSet([Observation("sample", "A1", (1.0, 2.0, 3.0), kind="cone")]))
    group = put_sticker(mark, points, name="Before")
    mark.browser.save_all_btn.click()
    mark.browser.plane_tree.edits.rename_circle("After", group, 0)
    previews = []

    def confirm(dialog):
        previews.append(dialog.windowTitle())
        assert {point.marker for point in load_markers(root).observations} == {"A1", "Before"}
        return QDialog.Accepted

    monkeypatch.setattr(QMessageBox, "exec", lambda dialog: QMessageBox.Save)
    monkeypatch.setattr(QDialog, "exec", confirm)
    mark.stickers.export_button.click()
    assert previews
    assert {point.marker for point in load_markers(root).observations} == {"A1", "After"}


def test_defaults_wait_for_apply(mark, project):
    """MK-039

    Restore defaults changes the form until apply.
    """
    panel = mark.settings_panel
    original = load_settings(project[0])
    panel.sticker_centre_warning.setValue(original.markers.centre_warning_mm + 0.5)
    mark.settings_panel.apply_btn.click()
    edited = load_settings(project[0])
    assert edited.markers != original.markers
    panel.restore_btn.click()
    assert panel.sticker_centre_warning.value() == CloudetSettings().markers.centre_warning_mm
    assert load_settings(project[0]).markers == edited.markers


def test_apply_keeps_other_settings(mark, project):
    """MK-040

    Apply saves the marker setting with other sections intact.
    """
    root, _ = project
    original = load_settings(root)
    mark.settings_panel.sticker_centre_warning.setValue(original.markers.centre_warning_mm + 0.25)
    mark.settings_panel.apply_btn.click()
    expected = replace(original.markers, centre_warning_mm=original.markers.centre_warning_mm + 0.25)
    saved = load_settings(root)
    assert saved.markers == expected
    assert saved.registration == original.registration


def test_merge_opening_is_saved(mark, project):
    """Merge opening is saved with the mark settings."""
    root, _ = project
    original = load_settings(root)
    mark.settings_panel.merge_opening.setValue(0.75)

    mark.settings_panel.apply_btn.click()

    assert load_settings(root).rules == replace(original.rules, mark_merge_opening_mm=0.75)
