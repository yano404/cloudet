from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import pytest
from cloudet.data.formats import MARK_PLANE
from tests.support.project_records import write_project_record
from cloudet.data.mark_planes import files as plane_files
from cloudet.data.mark_planes.fits import load_plane_fit
from cloudet.data.mark_planes.storage import load_plane_indices
from tests.support.project_records import save_plane
from tests.support.plane_storage_testbed import (
    PLANE_POINTS,
    assert_plane_complete,
    plane_record,
    load_plane_regions,
    open_saved_scan,
    plane_id_from_filename,
    write_plane_records,
    file_snapshot,
)


@pytest.fixture
def saved_plane_directory(tmp_path):
    return write_plane_records(tmp_path)


def test_json_names_generation_files(saved_plane_directory):
    """Saved json names the generation files."""
    plane_directory = saved_plane_directory
    for plane_id in (0, 1, 2):
        d = plane_record(plane_directory, plane_id)
        assert d["files"] == 2
        assert d["ply_file"] == f"plane_{plane_id:03d}_s1.ply"
        assert d["indices_file"] == f"plane_{plane_id:03d}_s1_indices.npy"
        assert_plane_complete(plane_directory, plane_id)


def test_invalid_vertex_keeps_generation(saved_plane_directory):
    plane_directory = saved_plane_directory
    before = file_snapshot(plane_directory)
    indices = np.array([-1, 0, 1])

    with pytest.raises(IndexError, match="vertex rows outside"):
        save_plane(plane_directory.parent, 0, "Panel", PLANE_POINTS[:len(indices)], indices, None, None)

    assert file_snapshot(plane_directory) == before


def test_loads_latest_generation(tmp_path):
    """Loading uses the latest group generation."""
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(40, 55))
    m.save()
    assert plane_record(plane_directory, 1)["indices_file"] == "plane_001_s2_indices.npy"
    assert_plane_complete(plane_directory, 1)
    np.testing.assert_array_equal(load_plane_indices(plane_directory.parent, 1), np.arange(40, 55))
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(40, 55))


def test_skips_interrupted_generations(tmp_path, monkeypatch):
    """Generation skips numbers left by a stopped save."""
    plane_directory = write_plane_records(tmp_path)
    (plane_directory / "plane_001_s5_indices.npy").write_bytes(b"left by a crash")
    m = open_saved_scan(tmp_path)
    m.update_plane(1, name="x")
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name == "plane_001_s5_indices.npy" else real(self, *a, **k))
    m.save()  # the leftover cannot be removed: its number is skipped, not overwritten
    assert plane_record(plane_directory, 1)["indices_file"] == "plane_001_s6_indices.npy"
    assert (plane_directory / "plane_001_s5_indices.npy").read_bytes() == b"left by a crash"
    monkeypatch.undo()
    m.update_plane(1, name="y")
    m.save()  # removable now: removed first, so the next number follows the json's
    assert not (plane_directory / "plane_001_s5_indices.npy").exists()
    assert plane_record(plane_directory, 1)["indices_file"] == "plane_001_s7_indices.npy"
    assert_plane_complete(plane_directory, 1)


def test_unchanged_groups_keep_their_files(tmp_path):
    plane_directory = write_plane_records(tmp_path)
    keep = {p.name: (p.stat().st_ino, p.read_bytes()) for p in plane_directory.iterdir() if plane_id_from_filename(p.name) != 1}
    m = open_saved_scan(tmp_path)
    m.update_plane(1, name="renamed")
    m.save()
    assert {n: ((plane_directory / n).stat().st_ino, (plane_directory / n).read_bytes()) for n in keep} == keep


def test_save_needs_no_links_or_copies(tmp_path, monkeypatch):
    """Saving needs neither hard links nor copies."""
    plane_directory = write_plane_records(tmp_path)

    def refuse(*a, **k):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(plane_files.os, "link", refuse)
    for name in ("copy", "copy2", "copyfile", "copytree"):
        monkeypatch.setattr(shutil, name, refuse)
    m = open_saved_scan(tmp_path)
    m.update_plane(0, indices=np.arange(3))
    m.delete_planes([2])
    m.save()
    assert set(load_plane_regions(tmp_path)) == {0, 1}
    assert_plane_complete(plane_directory, 0)


def test_no_inliers_ignores_old_file(tmp_path):
    """An older inlier file is not picked up after saving without inliers."""
    plane_directory = tmp_path / "scans" / "s1" / "planes"
    circle = {"circle_index": 0, "center": [0, 0, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "inlier_local": np.arange(4)}
    save_plane(plane_directory.parent, 0, "p0", PLANE_POINTS[:10], np.arange(10), None, None,
               fit_summary={"plane": None, "circles": [circle]})
    m = open_saved_scan(tmp_path)
    fit = m.doc().plane(0).fit
    circle = {k: v for k, v in dict(fit["circles"][0]).items() if not k.startswith("inlier")}
    m.update_plane(0, fit={"plane": None, "circles": [circle]})
    m.save()
    assert plane_record(plane_directory, 0)["fit"]["circles"][0]["inlier_indices_file"] is None
    assert not (plane_directory / "plane_000_s1_cir0_indices.npy").exists()
    fit = load_plane_fit(plane_directory.parent, 0, np.arange(10))
    assert "inlier_source" not in fit["circles"][0]


def test_missing_inlier_key_means_no_inliers(tmp_path):
    """A new format json without an inlier key has no inliers."""
    plane_directory = tmp_path / "scans" / "s1" / "planes"
    m = open_saved_scan(tmp_path)
    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
    m.add_plane(np.arange(10), fit={"plane": None, "circles": [circle]})
    m.save()
    d = plane_record(plane_directory, 0)
    d["fit"]["circles"][0].pop("inlier_indices_file")
    write_project_record(plane_directory / "plane_000.json", MARK_PLANE, d)
    np.save(plane_directory / "plane_000_cir0_indices.npy", np.arange(4))  # an old file left behind
    fit = open_saved_scan(tmp_path).doc().plane(0).fit
    assert "inlier_source" not in fit["circles"][0]


def test_model_excludes_disk_filenames(tmp_path):
    """Disk file names do not enter the model."""
    plane_directory = tmp_path / "scans" / "s1" / "planes"
    circle = {"circle_index": 0, "center": [0, 0, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "inlier_local": np.arange(4)}
    save_plane(plane_directory.parent, 0, "p0", PLANE_POINTS[:10], np.arange(10), None, None,
               fit_summary={"plane": None, "circles": [circle]})
    m = open_saved_scan(tmp_path)
    assert "inlier_indices_file" not in m.doc().plane(0).fit["circles"][0]
    assert not m.is_dirty()


@pytest.fixture(params=["missing", "empty", "short"])
def damaged_generation(tmp_path, request):
    damage = request.param
    plane_directory = write_plane_records(tmp_path)
    (plane_directory / "plane_001_s0_indices.npy").write_bytes(b"older copy")  # not a cloudet name: s0
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    m.save()  # group 1 is now s2; put a healthy s1 back as if the s2 data were lost in a power cut
    target = plane_directory / "plane_001_s2_indices.npy"
    np.save(plane_directory / "plane_001_s1_indices.npy", np.arange(10, 20))
    if damage == "missing":
        target.unlink()
    elif damage == "empty":
        target.write_bytes(b"")
    else:
        np.save(target, np.arange(3))  # not num_points long
    files = file_snapshot(plane_directory)
    return plane_directory, open_saved_scan(tmp_path), files


def test_broken_generation_is_unreadable(damaged_generation):
    """A broken generation marks the group unreadable."""
    _, m2, _ = damaged_generation
    assert set(m2.doc().unreadable) == {1}


def test_save_keeps_unreadable_files(damaged_generation):
    """Saving another group keeps the unreadable groups files."""
    plane_directory, m2, files = damaged_generation
    assert set(m2.doc().unreadable) == {1}
    m2.update_plane(0, name="other")
    m2.save()
    for name in files:
        if name.startswith("plane_001"):
            assert (plane_directory / name).read_bytes() == files[name], name


@pytest.fixture
def completed_group_cleanup(tmp_path):
    plane_directory = write_plane_records(tmp_path)
    (plane_directory / "plane_001.json").write_text("{ not json", encoding="utf-8")
    keep = {
        "plane_001_s1.ply", "plane_001_s1_indices.npy",          # files of the unreadable group
        "plane_001_p0_backup_indices.npy", "README", "plane_00.json",  # not cloudet's names
        "plane_007.ply", "plane_007_indices.npy",               # old names, no json: left as before
        "plane_000_s1.json", "plane_000.json.tmp", "plane_000_s07_indices.npy",  # not cloudet's names
    }
    for name in keep - set(file_snapshot(plane_directory)):
        (plane_directory / name).write_bytes(b"x")
    keep = {n: (plane_directory / n).read_bytes() for n in keep}
    (plane_directory / "plane_009_s3_indices.npy").write_bytes(b"orphan of a stopped save")
    m = open_saved_scan(tmp_path)
    assert set(m.doc().unreadable) == {1}
    m.update_plane(0, name="renamed")
    m.save()
    return plane_directory, keep


def test_cleanup_keeps_unrelated_files(completed_group_cleanup):
    """Cleanup preserves files unrelated to completed generations."""
    plane_directory, keep = completed_group_cleanup
    for name, data in keep.items():
        assert (plane_directory / name).read_bytes() == data, name


def test_cleanup_removes_orphan(completed_group_cleanup):
    """Cleanup removes a stopped saves orphan."""
    plane_directory, _ = completed_group_cleanup
    assert not (plane_directory / "plane_009_s3_indices.npy").exists()


@pytest.mark.parametrize("name", ["../x_indices.npy", "plane_002_s1_indices.npy", "sub/group_001_s1_indices.npy",
                                  "plane_001_indices.txt", "/tmp/group_001_s1_indices.npy",
                                  "plane_001_s9_indices.npy", "plane_001_s1_p0_indices.npy", "plane_001_s1.ply"])
def test_foreign_file_is_unreadable(tmp_path, name):
    """A json naming a file that is not its own is unreadable."""
    plane_directory = write_plane_records(tmp_path)
    d = plane_record(plane_directory, 1)
    d["indices_file"] = name
    write_project_record(plane_directory / "plane_001.json", MARK_PLANE, d)
    m = open_saved_scan(tmp_path)
    assert m.doc().ids == (0, 2) and set(m.doc().unreadable) == {1}


def test_single_save_uses_same_format(tmp_path):
    """Save group alone is one group saved the same way."""
    save_plane(tmp_path, 4, "p4", points=PLANE_POINTS[:5], indices=np.arange(5), coarse_plane=None, clicked=None)
    plane_directory = tmp_path / "planes"
    assert plane_record(plane_directory, 4)["indices_file"] == "plane_004_s1_indices.npy"
    save_plane(tmp_path, 4, "p4", points=PLANE_POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    assert_plane_complete(plane_directory, 4)
    np.testing.assert_array_equal(load_plane_indices(tmp_path, 4), np.arange(3))


def test_unreadable_group_cannot_be_replaced(tmp_path):
    """5: save_plane on an id whose json cannot be read changes nothing.

    Writing over an unreadable group is refused.
    """
    plane_directory = write_plane_records(tmp_path)
    (plane_directory / "plane_001.json").write_text("{ broken", encoding="utf-8")
    before = file_snapshot(plane_directory)
    with pytest.raises(ValueError, match="cannot be read"):
        save_plane(plane_directory.parent, 1, "p1", points=PLANE_POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    assert file_snapshot(plane_directory) == before


@pytest.mark.parametrize("damage", ["ply-truncated", "ply-count", "npy-short-payload"])
def test_mismatched_size_is_unreadable(tmp_path, damage):
    """6: what a power cut most often cuts is the largest file, the PLY.

    Files cut short or of the wrong size make the group unreadable.
    """
    from cloudet.core.plyio import write_ply_xyz

    plane_directory = write_plane_records(tmp_path)
    ply, idx = attached_file(plane_directory, 1, "ply_file"), attached_file(plane_directory, 1, "indices_file")
    if damage == "ply-truncated":
        data = ply.read_bytes()
        ply.write_bytes(data[: len(data) - 8])
    elif damage == "ply-count":
        write_ply_xyz(ply, PLANE_POINTS[:3])
    else:
        data = idx.read_bytes()
        idx.write_bytes(data[: len(data) - 8])
    m = open_saved_scan(tmp_path)
    assert set(m.doc().unreadable) == {1}


def attached_file(plane_directory, plane_id, key):
    return plane_directory / plane_record(plane_directory, plane_id)[key]


def test_foreign_generation_is_unreadable(tmp_path):
    """A json naming an existing file of another generation is unreadable."""
    plane_directory = write_plane_records(tmp_path)
    np.save(plane_directory / "plane_001_s9_indices.npy", np.arange(10, 20))  # there, of the right length
    d = plane_record(plane_directory, 1)
    d["indices_file"] = "plane_001_s9_indices.npy"
    write_project_record(plane_directory / "plane_001.json", MARK_PLANE, d)
    m = open_saved_scan(tmp_path)
    assert set(m.doc().unreadable) == {1} and "generation" in m.doc().unreadable[1]


def test_cleanup_keeps_uneditable_groups(tmp_path):
    """Design 8: a readable group with an older flat fit is not editable: its leftovers stay too.

    Cleanup leaves groups the editor cannot take.
    """
    plane_directory = write_plane_records(tmp_path)
    d = plane_record(plane_directory, 1)
    d["fit"] = {"normal": [0.0, 0.0, 1.0], "d": 0.0, "plane": None}
    write_project_record(plane_directory / "plane_001.json", MARK_PLANE, d)
    (plane_directory / "plane_001_s7_indices.npy").write_bytes(b"left")
    m = open_saved_scan(tmp_path)
    assert 1 in m.doc().unreadable
    m.update_plane(0, name="x")
    m.save()
    assert (plane_directory / "plane_001_s7_indices.npy").read_bytes() == b"left"


@pytest.fixture
def occupied_generation(tmp_path, monkeypatch):
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    real = plane_files.Stager.plane

    def taken(self, plane_id):
        w = real(self, plane_id)
        (self.gdir / plane_files.file_name(plane_id, w.gen, "ply")).write_bytes(b"somebody wrote it meanwhile")
        return w

    monkeypatch.setattr(plane_files.Stager, "plane", taken)
    before = {n: b for n, b in file_snapshot(plane_directory).items() if "_s2" not in n}
    with pytest.raises(RuntimeError, match="is taken"):
        m.save()
    monkeypatch.undo()
    return plane_directory, before


def test_occupied_generation_is_protected(occupied_generation):
    """Occupied generation is never overwritten."""
    plane_directory, _ = occupied_generation
    assert (plane_directory / "plane_001_s2.ply").read_bytes() == b"somebody wrote it meanwhile"  # not overwritten


def test_occupied_generation_keeps_records(occupied_generation):
    """Occupied generation keeps earlier records."""
    plane_directory, before = occupied_generation
    assert {n: b for n, b in file_snapshot(plane_directory).items() if "_s2" not in n} == before


def test_skips_incomplete_circles():
    """Fit record skips incomplete circular entries."""
    from cloudet.data.mark_planes.fit_records import fit_summary_record

    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0],
              "diameter_mm": 20.32}
    expected = fit_summary_record({"circles": [circle]})
    assert fit_summary_record({"circles": [None, circle, {}]}) == expected
