from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.layout import scan_dir
from cloudet.data.scan_projects import (
    add_scans,
    import_single_project,
    is_multiscan,
    is_new_project,
    ply_files_in,
    propose_scans,
    scan_display_xyz,
)
from tests.support.project_records import load_scan_docs
from cloudet.data.scans import load_scans
from tests.support.scan_project_testbed import open_scan, sticker_feature, write_scan_project, scan_rows, write_saved_features, open_mark


def test_new_project_references_input_files(tmp_path):
    """New project gets scans from files without copying."""
    root = tmp_path / "new"
    root.mkdir()
    (root / "settings.json").write_text("{}")
    assert is_new_project(root) and not is_multiscan(root)
    data = tmp_path / "data"
    data.mkdir()
    for k in (6, 5):
        write_ply_xyz(data / f"surface_scan_{k}.ply", np.zeros((10 + k, 3)))
    (data / "notes.txt").write_text("")
    files = ply_files_in(data)
    assert [f.name for f in files] == ["surface_scan_5.ply", "surface_scan_6.ply"]

    new = propose_scans(root, files)
    assert [(s.id, s.n_points, s.fixed) for s in new] == [("scan_5", 15, True), ("scan_6", 16, False)]
    assert new[0].cloud == "../data/surface_scan_5.ply"
    scans = add_scans(root, new)
    assert is_multiscan(root) and not is_new_project(root)
    assert scan_dir(root, "scan_6").is_dir() and not list(root.rglob("*.ply"))

    assert propose_scans(root, files, scans) == []
    other = tmp_path / "other"
    other.mkdir()
    write_ply_xyz(other / "scan_5.ply", np.zeros((3, 3)))
    (again,) = propose_scans(root, [other / "scan_5.ply"], scans)
    assert again.id == "scan_5_2" and not again.fixed

    old = tmp_path / "old"
    write_saved_features(old, [])
    assert not is_new_project(old)


def test_reopen_reuses_display_cache(tmp_path):
    """Reopening display points reuses the scan cache."""
    root = write_scan_project(tmp_path, n_points=500)
    scan = load_scans(root).get("scan_6")
    calls = []
    kw = dict(voxel_size=0.0, max_points=100, backend="numpy")
    xyz = scan_display_xyz(root, scan, on_decimate=calls.append, **kw)
    assert calls == [500] and 0 < len(xyz) <= 100
    again = scan_display_xyz(root, scan, on_decimate=calls.append, **kw)
    assert calls == [500] and np.array_equal(again, xyz)
    assert (scan_dir(root, "scan_6") / "cache").is_dir()


@pytest.fixture
def source_for_single_scan_import(tmp_path):
    project = write_scan_project(tmp_path)
    source = tmp_path / "single"
    write_saved_features(source, [sticker_feature(0, (0, 0, 0))])
    return project, source


def test_import_refuses_wrong_cloud_size(source_for_single_scan_import):
    """Import refuses groups from a cloud of the wrong size."""
    project, source = source_for_single_scan_import
    with pytest.raises(ValueError, match="100"):
        import_single_project(project, "scan_5", source, expected_n_points=99)


def test_groups_import_to_selected_scan(source_for_single_scan_import):
    """Import places groups in the selected scan."""
    project, source = source_for_single_scan_import
    destination = import_single_project(project, "scan_5", source, expected_n_points=100)
    assert destination == scan_dir(project, "scan_5")
    assert len(load_scan_docs(project, "scan_5")) == 1
    assert (destination / "manifest.json").is_file()
    assert is_multiscan(project) and not is_multiscan(source)
    assert load_scan_docs(project, "scan_6") == []


def test_import_refuses_to_overwrite_groups(source_for_single_scan_import):
    project, source = source_for_single_scan_import
    import_single_project(project, "scan_5", source, expected_n_points=100)
    with pytest.raises(FileExistsError):
        import_single_project(project, "scan_5", source, expected_n_points=100)


@pytest.mark.rendering
def test_open_loads_fixed_scan(open_mark, tmp_path):
    """The scan shown as open is: its groups and its cloud.

    Project open opens the fixed scan with its cloud.
    """
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    window = open_mark(root)
    assert window.state.open_scan == "scan_5"
    assert len(window.state.full_points) == 100
    assert len(window.edits.planes) == 1 and window.edits.planes[0]["fit"]["circles"]
    open_scan(window, "scan_5")  # Open again: the same cloud, kept
    assert len(window.state.full_points) == 100 and len(window.edits.planes) == 1


@pytest.fixture
def window_without_its_cloud(open_mark, tmp_path):
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (1, 2, 3))])
    (root / "ply" / "scan_5.ply").rename(root / "ply" / "away.ply")
    return open_mark(root)


@pytest.mark.rendering
def test_missing_cloud_still_loads_groups(window_without_its_cloud):
    """Opening without the cloud loads its groups."""
    window = window_without_its_cloud
    assert window.state.open_scan == "scan_5"
    assert len(window.state.full_points) == 0 and len(window.edits.planes) == 1


@pytest.mark.rendering
def test_missing_cloud_explains_no_points(window_without_its_cloud):
    """Opening without the cloud explains the missing points."""
    assert any("planes only, its cloud is not found" in message
               for message in window_without_its_cloud.status_messages)


@pytest.mark.rendering
def test_new_folder_starts_multiscan(open_mark, tmp_path):
    """New folder starts a multiscan project."""
    root = tmp_path / "new"
    root.mkdir()
    window = open_mark(root)
    assert not scan_rows(window)
    assert not window.scan_import.import_action.isEnabled() and window.window().add_ply_files_action.isEnabled()

    data = tmp_path / "data"
    data.mkdir()
    for k in (5, 6):
        write_ply_xyz(data / f"s_{k}.ply", np.zeros((20 + k, 3)))
    assert window.scan_import.add_clouds(ply_files_in(data), confirm=False) == ["scan_5", "scan_6"]
    assert window.state.open_scan == "scan_5" and len(window.state.full_points) == 25
    assert window.state.project_dir == scan_dir(root, "scan_5") and window.scan_import.import_action.isEnabled()
    assert list(scan_rows(window)) == ["scan_5", "scan_6"]

    window.scan_import.open_startup_cloud(data / "s_6.ply")
    assert window.state.open_scan == "scan_6" and len(window.state.full_points) == 26
    write_ply_xyz(data / "s_7.ply", np.zeros((27, 3)))
    window.scan_import.open_startup_cloud(data / "s_7.ply")
    assert window.state.open_scan == "scan_6" and list(scan_rows(window)) == ["scan_5", "scan_6", "scan_7"]
    open_scan(window, "scan_7")
    assert window.state.open_scan == "scan_7" and len(window.state.full_points) == 27


@pytest.mark.rendering
def test_converted_single_scan_opens(open_mark, tmp_path):
    """Every project is a multi-scan project (decisions D57): a single-scan folder opens without a scan until its cloud is added.

    A converted single scan folder opens as a project without scans.
    """
    d = tmp_path / "single"
    write_saved_features(d, [])
    before = {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    window = open_mark(d)
    assert window.window().project_state.view.root == d and window.scans.project_scan_ids() == []
    assert not window.scans.has_dirty_planes()
    assert any("single-scan project" in m for m in window.status_messages)
    assert window.window().close()
    assert {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()} == before
