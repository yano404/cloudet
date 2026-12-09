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
from cloudet.mark.sticker_export import pending_export_message
from test_mark_behavior import (
    BACK_Z, CYLINDER_DIAMETER_MM, FRONT_Z, add_surface_group, front_indices, mark, pick_back, project,
    put_sticker, tree_row, wait_for_result, window,
)
from window_actions import button, headers, table_rows


def test_append_adds_a_second_surface_to_the_active_group(mark):
    """MK-008"""
    mark.groups_panel.autofit_cb.click()
    group = pick_back(mark)
    mark.groups_panel.mode_append_rb.click()
    mark.groups_panel.snap_front_cb.setChecked(False)
    mark.groups_panel.pick_point((0.0, 0.0, BACK_Z))
    assert [item["id"] for item in mark.groups] == [group["id"]]
    assert len(mark.active_group()["indices"]) > len(group["indices"])


def test_solo_hides_the_other_groups(mark, project):
    """MK-009"""
    near = front_indices(project[1])
    first = add_surface_group(mark, near[::2])
    second = add_surface_group(mark, near[1::2])
    other = f"group_{first:03d}"
    active = f"group_{second:03d}"
    wait_for_result(lambda: {other, active} <= set(mark.plotter.actors))
    mark.solo_cb.click()
    wait_for_result(lambda: other not in mark.plotter.actors
                    or not mark.plotter.actors[other].GetVisibility())
    assert mark.plotter.actors[active].GetVisibility()


@pytest.mark.parametrize("project", ["cylinder"], indirect=True)
def test_escape_clears_the_cylinder_seed(mark):
    """MK-012"""
    controls = mark.groups_panel
    controls.fit_kind_cb.setCurrentIndex(controls.fit_kind_cb.findData("cylinder"))
    controls.snap_front_cb.setChecked(False)
    wait_for_result(lambda: mark.grid is not None)
    controls.pick_point((CYLINDER_DIAMETER_MM / 2, 0.0, 0.0))
    assert "1/3" in mark.statusBar().currentMessage()
    interactor = mark.plotter.iren.interactor
    interactor.SetKeyEventInformation(0, 0, "\x1b", 0, "Escape")
    interactor.InvokeEvent("KeyPressEvent")
    assert "seed cleared" in mark.statusBar().currentMessage()
    assert not mark.groups


def test_fit_sets_a_plane_on_the_active_group(mark, project):
    """MK-014"""
    group = add_surface_group(mark, front_indices(project[1]))
    mark.model.select(group)
    mark.fit_btn.click()
    plane, = mark.active_group()["fit"]["planes"]
    assert -plane["d"] / plane["normal"][2] == pytest.approx(FRONT_Z, abs=0.001)


def test_delete_removes_the_selected_group(mark, project, monkeypatch):
    """MK-017"""
    first = add_surface_group(mark, front_indices(project[1])[::2])
    chosen = add_surface_group(mark, front_indices(project[1])[1::2])
    monkeypatch.setattr(QMessageBox, "exec", lambda _dialog: QMessageBox.Yes)
    mark.tree.setCurrentItem(tree_row(mark.tree, ("group", chosen)))
    mark.delete_btn.click()
    assert [group["id"] for group in mark.groups] == [first]


def test_save_retries_an_unwritten_sticker_export(mark, project, monkeypatch):
    """MK-019"""
    from cloudet.ui import scans_panel

    root, points = project
    group = put_sticker(mark, points, name="RETRY_ME")
    mark.save_all_btn.click()
    assert [entry.marker for entry in load_markers(root).observations] == ["RETRY_ME"]
    mark.groups_panel.delete_circles([(group, 0)])

    def reject_export(*args, **kwargs):
        raise PermissionError("destination is not writable")

    with monkeypatch.context() as failure:
        failure.setattr(scans_panel, "export_markers", reject_export)
        mark.save_all_btn.click()
    assert pending_export_message(root)
    assert [entry.marker for entry in load_markers(root).observations] == ["RETRY_ME"]
    mark.save_all_btn.click()
    assert not pending_export_message(root)
    assert not load_markers(root).observations


def add_second_scan(window, project):
    """Add a second scan in the project before Mark opens its catalog."""
    root, points = project
    write_ply_xyz(root / "second.ply", points)
    save_scans(root, ScanSet([Scan("sample", "sample.ply", fixed=True, n_points=len(points)),
                             Scan("second", "second.ply", n_points=len(points))]))
    window.ws_buttons["mark"].click()
    wait_for_result(lambda: window.mark_host.open_scan == "sample")
    return window.mark_host


def open_scan(mark, scan_id):
    """Activate a scan with the Browser's double-click action."""
    row = tree_row(mark.tree, ("scan", scan_id))
    mark.tree.itemDoubleClicked.emit(row, 0)
    wait_for_result(lambda: mark.open_scan == scan_id and mark.base_display_xyz is not None)


def test_double_click_opens_the_selected_scan(window, project):
    """MK-001"""
    host = add_second_scan(window, project)
    open_scan(host, "second")
    assert host.open_scan == "second"
    assert len(host.full_points) == len(project[1])


def test_reopening_a_scan_restores_its_view(window, project):
    """MK-001: The camera returns to the previous view of a scan."""
    host = add_second_scan(window, project)
    camera = [(70., 60., 55.), (0., 0., 5.), (0., 0., 1.)]
    host.plotter.camera_position = camera
    host.plotter.camera.SetViewAngle(22.)
    open_scan(host, "second")
    host.plotter.camera.SetViewAngle(41.)
    open_scan(host, "sample")
    assert host.plotter.camera.GetViewAngle() == pytest.approx(22.)
    np.testing.assert_allclose(host.plotter.camera_position.to_list(), camera)


def test_marker_filter_opens_a_circle_from_another_scan(window, project):
    """MK-036"""
    host = add_second_scan(window, project)
    put_sticker(host, project[1], name="First")
    open_scan(host, "second")
    group = put_sticker(host, project[1], name="Second")
    open_scan(host, "sample")
    panel = host.scans_panel
    table = panel.mk_table
    name_column = headers(table).index("Name")
    scan_column = headers(table).index("Scan")
    assert {row[name_column] for i, row in enumerate(table_rows(table)) if not table.isRowHidden(i)} >= {"First"}
    assert "Second" not in {row[name_column] for i, row in enumerate(table_rows(table)) if not table.isRowHidden(i)}
    panel.all_scans.setChecked(True)
    table.sortItems(scan_column, Qt.DescendingOrder)
    row, = (i for i, values in enumerate(table_rows(table)) if values[name_column] == "Second")
    assert not table.isRowHidden(row)
    table.cellDoubleClicked.emit(row, name_column)
    wait_for_result(lambda: host.open_scan == "second" and host.active_group_id == group)
    assert host.active_circle_for_face == 0


def test_nearby_stickers_share_a_preview_name(window, project):
    """MK-037"""
    host = add_second_scan(window, project)
    put_sticker(host, project[1], name="Preferred", x=0.0)
    open_scan(host, "second")
    put_sticker(host, project[1], name="", x=0.3)
    panel = host.scans_panel
    panel.all_scans.setChecked(True)
    table = panel.mk_table
    rows = [dict(zip(headers(table), row)) for row in table_rows(table)]
    assert {row["Scan"]: row["Export as"] for row in rows} == {"sample": "Preferred", "second": "Preferred"}


def test_refresh_loads_cones_from_disk(mark, project):
    """MK-042"""
    put_sticker(mark, project[1], name="Visible sticker")
    root, _ = project
    save_markers(root, MarkerSet([Observation("sample", "A1", (1.0, 2.0, 3.0), kind="cone")]))
    button(mark.markers_dock, "Refresh").click()
    filters = mark.scans_panel.mk_class_combo
    assert filters.findText("cone") >= 0
    filters.setCurrentText("cone")
    table = mark.scans_panel.mk_table
    name_column = headers(table).index("Name")
    assert [row[name_column] for index, row in enumerate(table_rows(table)) if not table.isRowHidden(index)] == ["A1"]


def test_export_previews_changes_before_writing_stickers(mark, project, monkeypatch):
    """MK-045"""
    root, points = project
    save_markers(root, MarkerSet([Observation("sample", "A1", (1.0, 2.0, 3.0), kind="cone")]))
    group = put_sticker(mark, points, name="Before")
    mark.save_all_btn.click()
    mark.groups_panel.rename_circle("After", group, 0)
    previews = []

    def confirm(dialog):
        previews.append(dialog.windowTitle())
        assert {point.marker for point in load_markers(root).observations} == {"A1", "Before"}
        return QDialog.Accepted

    monkeypatch.setattr(QMessageBox, "exec", lambda dialog: QMessageBox.Save)
    monkeypatch.setattr(QDialog, "exec", confirm)
    mark.scans_panel.mk_export_btn.click()
    assert previews
    assert {point.marker for point in load_markers(root).observations} == {"A1", "After"}


def test_restore_defaults_changes_the_form_until_apply(mark, project):
    """MK-039"""
    panel = mark.settings_panel
    original = load_settings(project[0])
    panel.sticker_centre_warning.setValue(original.markers.centre_warning_mm + 0.5)
    mark.apply_btn.click()
    edited = load_settings(project[0])
    assert edited.markers != original.markers
    panel.restore_btn.click()
    assert panel.sticker_centre_warning.value() == CloudetSettings().markers.centre_warning_mm
    assert load_settings(project[0]).markers == edited.markers


def test_apply_saves_the_marker_setting_with_other_sections_intact(mark, project):
    """MK-040"""
    root, _ = project
    original = load_settings(root)
    mark.settings_panel.sticker_centre_warning.setValue(original.markers.centre_warning_mm + 0.25)
    mark.apply_btn.click()
    expected = replace(original.markers, centre_warning_mm=original.markers.centre_warning_mm + 0.25)
    saved = load_settings(root)
    assert saved.markers == expected
    assert saved.registration == original.registration
