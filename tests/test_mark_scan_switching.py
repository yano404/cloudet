from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.data.layout import scan_dir
from support import load_scan_docs
from scan_project_testbed import (
    open_scan,
    sticker_feature,
    plane_fit_record,
    write_scan_project,
    scan_rows,
    write_saved_features,
    replace_groups,
    open_mark,
)


@pytest.mark.rendering
def test_switching_keeps_session_and_save_all_writes_all(open_mark, tmp_path):
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_6"), [sticker_feature(0, (100.9, 0.2, 0.0))])
    win = open_mark(root)
    assert list(scan_rows(win)) == ["scan_5", "scan_6"]
    assert win.state.open_scan == "scan_5" and len(win.state.full_points) == 100

    open_scan(win, "scan_5")
    assert win.state.project_dir == scan_dir(root, "scan_5") and len(win.state.full_points) == 100
    assert win.edits.groups == () and not win.scans_panel.has_dirty_groups()

    replace_groups(win, [{"id": 0, "name": "G0", "indices": np.arange(10),
                       "fit": {"planes": [plane_fit_record()], "circles": [sticker_feature(0, (100.0, 0.0, 0.0))]}}])
    assert win.stickers.table.rowCount() == 2  # one live in scan_5, one saved in scan_6
    assert win.scans_panel.has_dirty_groups()

    # Switching keeps scan_5 edits in the session (no prompt).
    open_scan(win, "scan_6")
    assert win.state.open_scan == "scan_6" and len(win.edits.groups) == 1
    assert load_scan_docs(root, "scan_5") == []  # not on disk yet
    assert win.scans_panel.has_dirty_groups()  # scan_5 still dirty in session
    assert scan_rows(win)["scan_5"].text(1) == "1 markers · unsaved"

    # Back to scan_5 restores the session edit.
    open_scan(win, "scan_5")
    assert win.state.open_scan == "scan_5" and len(win.edits.groups) == 1
    assert win.edits.groups[0]["name"] == "G0"

    # Save All writes every dirty scan (here scan_5).
    win.stickers.save_all_scans()
    assert not win.scans_panel.has_dirty_groups()
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert scan_rows(win)["scan_5"].text(1) == "1 markers"

    # Empty scan_6 in session, then Save All clears it on disk.
    open_scan(win, "scan_6")
    replace_groups(win, [])
    assert win.scans_panel.has_dirty_groups()
    win.stickers.save_all_scans()
    assert not win.scans_panel.has_dirty_groups()
    assert load_scan_docs(root, "scan_6") == []


@pytest.mark.rendering
def test_clear_all_stays_empty_across_switch(open_mark, tmp_path):
    """Unsaved clear-all must remain empty (and dirty) after A→B→A."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    assert len(win.edits.groups) == 1
    replace_groups(win, [])
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    assert win.edits.groups == ()
    assert win.outer.project_state.mark.is_dirty("scan_5")


@pytest.mark.rendering
def test_switch_restores_active_group_id(open_mark, tmp_path):
    """Returning to a scan must reselect a group (Fit / UV need active_group_id)."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    win.outer.project_state.mark.add_group(np.arange(5), name="extra")
    win.outer.project_state.mark.select(0, "circle", 0)
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert win.edits.active_group_id is None
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    assert len(win.edits.groups) == 2
    assert win.edits.active_group_id == 0 and win.edits.focus_kind == "circle"
    assert win.outer.project_state.mark.doc().next_group_id == 2


@pytest.mark.rendering
def test_dirty_query_does_not_mutate_session(open_mark, tmp_path):
    """Dirty checks, counts and previews never change the edit state."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    model = win.outer.project_state.mark
    scans = win.outer.project_state.view.scans
    docs = tuple(model.doc(scan.id) for scan in scans)
    win.scans_panel.dirty_scan_ids()
    win.scans_panel.has_dirty_groups()
    win.scan_markers.count("scan_6")
    win.stickers.refresh_marker_rows()
    win.groups_panel.refresh_tree()
    assert tuple(model.doc(scan.id) for scan in scans) == docs
    with pytest.raises(TypeError):
        win.edits.groups[0]["name"] = "x"  # views are read-only
    with pytest.raises(AttributeError):
        win.edits.active_group_id = 3


@pytest.mark.rendering
def test_scan_switch_reuses_cloud_from_ram_cache(open_mark, tmp_path):
    """Switching back to a scan must not re-read its PLY."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"), n_points=50)
    win = open_mark(root)
    loads = {"n": 0}

    def counting_load(*, prepared=None):
        loads["n"] += 1
        from cloudet.gui.mark.state import display_key

        win.state.replace_cloud(np.zeros((50, 3)), path=win.state.cloud_edit_path, display=np.zeros((10, 3)),
                       display_key=display_key(win.state.settings.view), grid=object())  # grid: stand-in

    win.groups_panel.load_cloud = counting_load

    assert len(win.state.full_points) == 50  # scan_5, opened with the project
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert loads["n"] == 1
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert loads["n"] == 1  # both restored from RAM
    assert len(win.state.full_points) == 50
    assert win.state.grid is not None
