from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.layout import scan_dir
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.sticker_export_status import pending_scans
from tests.support.project_records import load_scan_docs
from tests.support.scan_project_testbed import (
    open_scan,
    sticker_feature,
    plane_fit_record,
    write_scan_project,
    scan_rows,
    write_saved_features,
    replace_groups,
    open_mark,
)


@pytest.fixture
def project_with_saved_sticker(open_mark, tmp_path):
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_6"), [sticker_feature(0, (100.9, 0.2, 0.0))])
    window = open_mark(root)
    return window, root


@pytest.mark.rendering
def test_opening_loads_first_cloud(project_with_saved_sticker):
    """Opening a project loads the first cloud."""
    window, _ = project_with_saved_sticker
    assert list(scan_rows(window)) == ["scan_5", "scan_6"]
    assert window.state.open_scan == "scan_5" and len(window.state.full_points) == 100


@pytest.mark.rendering
def test_reopening_first_scan_is_clean(project_with_saved_sticker):
    """Reopening the first scan has no unsaved edits."""
    window, root = project_with_saved_sticker
    open_scan(window, "scan_5")
    assert window.state.project_dir == scan_dir(root, "scan_5") and len(window.state.full_points) == 100
    assert window.edits.planes == () and not window.scans.has_dirty_planes()


@pytest.mark.rendering
def test_missing_cloud_does_not_create_scan_directory(open_mark, tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUDET_VTK_LOG", raising=False)
    save_scans(tmp_path, ScanSet([Scan("missing", "missing.ply", fixed=True)]))

    mark = open_mark(tmp_path)

    assert mark.state.open_scan == "missing"
    assert not (tmp_path / "scans").exists()


@pytest.fixture
def project_with_a_live_sticker(project_with_saved_sticker):
    window, root = project_with_saved_sticker
    open_scan(window, "scan_5")
    replace_groups(window, [{
        "id": 0, "name": "p0", "indices": np.arange(10),
        "fit": {"plane": plane_fit_record(), "circles": [sticker_feature(0, (100.0, 0.0, 0.0))]},
    }])
    return window, root


@pytest.mark.rendering
def test_table_includes_unsaved_circle(project_with_a_live_sticker):
    """Marker table includes an unsaved sticker."""
    window, _ = project_with_a_live_sticker
    assert window.stickers.table.records.rowCount() == 2
    assert window.scans.has_dirty_planes()


@pytest.fixture
def project_after_scan_switch(project_with_a_live_sticker):
    window, root = project_with_a_live_sticker
    open_scan(window, "scan_6")
    return window, root


@pytest.mark.rendering
def test_switch_keeps_unsaved_groups(project_after_scan_switch):
    """Switching scans keeps unsaved groups in memory."""
    window, root = project_after_scan_switch
    assert window.state.open_scan == "scan_6" and len(window.edits.planes) == 1
    assert load_scan_docs(root, "scan_5") == []
    assert window.scans.has_dirty_planes()
    assert scan_rows(window)["scan_5"].siblingAtColumn(1).data() == "1 markers · unsaved"

    open_scan(window, "scan_5")
    assert window.state.open_scan == "scan_5" and len(window.edits.planes) == 1
    assert window.edits.planes[0]["name"] == "p0"


@pytest.mark.rendering
def test_save_all_keeps_previous_scan_edits(project_after_scan_switch):
    """Save all persists the scan edited before a switch."""
    window, root = project_after_scan_switch
    open_scan(window, "scan_5")
    window.stickers.save_all_scans()
    assert not window.scans.has_dirty_planes()
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert scan_rows(window)["scan_5"].siblingAtColumn(1).data() == "1 markers"


@pytest.mark.rendering
def test_save_all_keeps_cleared_scan(project_after_scan_switch):
    """Save all persists a scan cleared after a switch."""
    window, root = project_after_scan_switch
    open_scan(window, "scan_5")
    window.stickers.save_all_scans()
    open_scan(window, "scan_6")
    replace_groups(window, [])
    assert window.scans.has_dirty_planes()
    window.stickers.save_all_scans()
    assert not window.scans.has_dirty_planes()
    assert load_scan_docs(root, "scan_6") == []


@pytest.mark.rendering
def test_clear_all_stays_empty_across_switch(open_mark, tmp_path):
    """Unsaved clear-all must remain empty (and dirty) after A→B→A."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    window = open_mark(root)
    window.scans.switch_scan("scan_5", load_cloud=True)
    assert len(window.edits.planes) == 1
    replace_groups(window, [])
    window.scans.switch_scan("scan_6", load_cloud=True)
    window.scans.switch_scan("scan_5", load_cloud=True)
    assert window.edits.planes == ()
    assert window.window().project_state.mark.is_dirty("scan_5")


@pytest.mark.rendering
def test_switch_restores_active_group_id(open_mark, tmp_path):
    """Returning to a scan must reselect a group (Fit / UV need active_plane_id)."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    window = open_mark(root)
    window.scans.switch_scan("scan_5", load_cloud=True)
    window.window().project_state.mark.add_plane(np.arange(5), name="extra")
    window.window().project_state.mark.select(0, "circle", 0)
    window.scans.switch_scan("scan_6", load_cloud=True)
    assert window.edits.active_plane_id is None
    window.scans.switch_scan("scan_5", load_cloud=True)
    assert len(window.edits.planes) == 2
    assert window.edits.active_plane_id == 0 and window.edits.focus_kind == "circle"
    assert window.window().project_state.mark.doc().next_plane_id == 2


@pytest.mark.rendering
def test_dirty_query_does_not_mutate_session(open_mark, tmp_path):
    """Dirty checks, counts and previews never change the edit state."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    window = open_mark(root)
    window.scans.switch_scan("scan_5", load_cloud=True)
    model = window.window().project_state.mark
    scans = window.window().project_state.view.scans
    docs = tuple(model.doc(scan.id) for scan in scans)
    window.scans.dirty_scan_ids()
    window.scans.has_dirty_planes()
    window.scan_markers.count("scan_6")
    window.stickers.refresh_marker_rows()
    window.browser.plane_tree.refresh_tree()
    assert tuple(model.doc(scan.id) for scan in scans) == docs
    with pytest.raises(TypeError):
        window.edits.planes[0]["name"] = "x"  # views are read-only
    with pytest.raises(AttributeError):
        window.edits.active_plane_id = 3


@pytest.mark.rendering
def test_switch_reuses_memory_cache(open_mark, tmp_path):
    """Switching back to a scan must not re-read its PLY.

    Scan switch reuses cloud from ram cache.
    """
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"), n_points=50)
    window = open_mark(root)
    with patch.object(window.browser.cloud, "load_cloud", wraps=window.browser.cloud.load_cloud) as load:
        window.scans.switch_scan("scan_6", load_cloud=True)
        window.scans.switch_scan("scan_5", load_cloud=True)
        window.scans.switch_scan("scan_6", load_cloud=True)
    assert load.call_count == 1


@pytest.mark.rendering
def test_switch_reloads_replaced_points(project_with_saved_sticker):
    window, _ = project_with_saved_sticker
    selected = window.scans.scan_cloud_path("scan_5")
    changed = window.state.full_points + [500, 0, 0]
    stat = selected.stat()
    write_ply_xyz(selected, changed)
    os.utime(selected, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    open_scan(window, "scan_6")
    open_scan(window, "scan_5")

    np.testing.assert_allclose(window.state.full_points, changed, atol=0.0001, rtol=0)


@pytest.mark.rendering
def test_inactive_save_refuses_replacement(project_with_saved_sticker):
    mark, root = project_with_saved_sticker
    model = mark.window().project_state.mark
    model.add_plane(np.arange(12), clicked=mark.state.full_points[0])
    selected = mark.scans.scan_cloud_path("scan_5")
    changed = mark.state.full_points + [500, 0, 0]
    stat = selected.stat()
    open_scan(mark, "scan_6")
    write_ply_xyz(selected, changed)
    os.utime(selected, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    with pytest.raises(OSError, match="the scan points changed"):
        mark.stickers.save_all_scans()

    assert model.is_dirty("scan_5")
    assert load_scan_docs(root, "scan_5") == []
    assert pending_scans(root) == {}
