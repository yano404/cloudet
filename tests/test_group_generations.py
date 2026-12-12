from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
import pytest
from cloudet.data.group import files as group_files
from cloudet.data.group.fits import load_group_fit
from cloudet.data.group.storage import load_group_indices
from support import save_group
from group_storage_testbed import (
    GROUP_POINTS,
    assert_group_complete,
    group_record,
    write_ungenerated_group,
    load_group_regions,
    open_saved_scan,
    group_id_from_filename,
    write_group_records,
    file_snapshot,
)


def test_saved_json_names_the_generation_files(tmp_path):
    gdir = write_group_records(tmp_path)
    for gid in (0, 1, 2):
        d = group_record(gdir, gid)
        assert d["files"] == 2
        assert d["ply_file"] == f"group_{gid:03d}_s1.ply"
        assert d["indices_file"] == f"group_{gid:03d}_s1_indices.npy"
        assert_group_complete(gdir, gid)


def test_loading_uses_the_latest_group_generation(tmp_path):
    gdir = write_group_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_group(1, indices=np.arange(40, 55))
    m.save()
    assert group_record(gdir, 1)["indices_file"] == "group_001_s2_indices.npy"
    assert_group_complete(gdir, 1)
    np.testing.assert_array_equal(load_group_indices(gdir.parent, 1), np.arange(40, 55))
    np.testing.assert_array_equal(load_group_regions(tmp_path)[1], np.arange(40, 55))


def test_generation_skips_numbers_left_by_a_stopped_save(tmp_path, monkeypatch):
    gdir = write_group_records(tmp_path)
    (gdir / "group_001_s5_indices.npy").write_bytes(b"left by a crash")
    m = open_saved_scan(tmp_path)
    m.update_group(1, name="x")
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name == "group_001_s5_indices.npy" else real(self, *a, **k))
    m.save()  # the leftover cannot be removed: its number is skipped, not overwritten
    assert group_record(gdir, 1)["indices_file"] == "group_001_s6_indices.npy"
    assert (gdir / "group_001_s5_indices.npy").read_bytes() == b"left by a crash"
    monkeypatch.undo()
    m.update_group(1, name="y")
    m.save()  # removable now: removed first, so the next number follows the json's
    assert not (gdir / "group_001_s5_indices.npy").exists()
    assert group_record(gdir, 1)["indices_file"] == "group_001_s7_indices.npy"
    assert_group_complete(gdir, 1)


def test_unchanged_groups_keep_their_files(tmp_path):
    gdir = write_group_records(tmp_path)
    keep = {p.name: (p.stat().st_ino, p.read_bytes()) for p in gdir.iterdir() if group_id_from_filename(p.name) != 1}
    m = open_saved_scan(tmp_path)
    m.update_group(1, name="renamed")
    m.save()
    assert {n: ((gdir / n).stat().st_ino, (gdir / n).read_bytes()) for n in keep} == keep


def test_saving_needs_neither_hard_links_nor_copies(tmp_path, monkeypatch):
    gdir = write_group_records(tmp_path)

    def refuse(*a, **k):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(group_files.os, "link", refuse)
    for name in ("copy", "copy2", "copyfile", "copytree"):
        monkeypatch.setattr(shutil, name, refuse)
    m = open_saved_scan(tmp_path)
    m.update_group(0, indices=np.arange(3))
    m.delete_groups([2])
    m.save()
    assert set(load_group_regions(tmp_path)) == {0, 1}
    assert_group_complete(gdir, 0)


@pytest.fixture
def groups_without_generation_names(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    write_ungenerated_group(gdir, 0, np.arange(10), circle_inliers=np.arange(4))
    write_ungenerated_group(gdir, 1, np.arange(10, 20))
    inodes = {item.name: item.stat().st_ino for item in gdir.iterdir() if item.name.startswith("group_001")}
    return gdir, open_saved_scan(tmp_path), inodes


def test_old_group_names_keep_the_inliers(groups_without_generation_names):
    _, m, _ = groups_without_generation_names
    assert m.doc().ids == (0, 1)
    np.testing.assert_array_equal(m.doc().group(0).fit["circles"][0]["inlier_source"], np.arange(4))


def test_saving_upgrades_only_the_edited_group(groups_without_generation_names):
    gdir, m, inodes = groups_without_generation_names
    m.update_group(0, name="renamed")
    m.save()
    assert group_record(gdir, 0)["ply_file"] == "group_000_s1.ply"
    assert_group_complete(gdir, 0)
    assert not (gdir / "group_000.ply").exists() and not (gdir / "group_000_cir0_indices.npy").exists()
    assert {p.name: p.stat().st_ino for p in gdir.iterdir() if p.name.startswith("group_001")} == inodes


def test_an_older_inlier_file_is_not_picked_up_after_saving_without_inliers(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    write_ungenerated_group(gdir, 0, np.arange(10), circle_inliers=np.arange(4))
    m = open_saved_scan(tmp_path)
    fit = m.doc().group(0).fit
    circle = {k: v for k, v in dict(fit["circles"][0]).items() if not k.startswith("inlier")}
    m.update_group(0, fit={"planes": [], "circles": [circle]})
    m.save()
    assert group_record(gdir, 0)["fit"]["circles"][0]["inlier_indices_file"] is None
    assert not (gdir / "group_000_cir0_indices.npy").exists()
    fit = load_group_fit(gdir.parent, 0, np.arange(10))
    assert "inlier_source" not in fit["circles"][0]


def test_a_new_format_json_without_an_inlier_key_has_no_inliers(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    m = open_saved_scan(tmp_path)
    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
    m.add_group(np.arange(10), fit={"planes": [], "circles": [circle]})
    m.save()
    d = group_record(gdir, 0)
    d["fit"]["circles"][0].pop("inlier_indices_file")
    (gdir / "group_000.json").write_text(json.dumps(d), encoding="utf-8")
    np.save(gdir / "group_000_cir0_indices.npy", np.arange(4))  # an old file left behind
    fit = open_saved_scan(tmp_path).doc().group(0).fit
    assert "inlier_source" not in fit["circles"][0]


def test_disk_file_names_do_not_enter_the_model(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    write_ungenerated_group(gdir, 0, np.arange(10), circle_inliers=np.arange(4))
    m = open_saved_scan(tmp_path)
    assert "inlier_indices_file" not in m.doc().group(0).fit["circles"][0]
    assert not m.is_dirty()


@pytest.fixture(params=["missing", "empty", "short"])
def damaged_generation(tmp_path, request):
    damage = request.param
    gdir = write_group_records(tmp_path)
    (gdir / "group_001_s0_indices.npy").write_bytes(b"older copy")  # not a cloudet name: s0
    m = open_saved_scan(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    m.save()  # group 1 is now s2; put a healthy s1 back as if the s2 data were lost in a power cut
    target = gdir / "group_001_s2_indices.npy"
    np.save(gdir / "group_001_s1_indices.npy", np.arange(10, 20))
    if damage == "missing":
        target.unlink()
    elif damage == "empty":
        target.write_bytes(b"")
    else:
        np.save(target, np.arange(3))  # not num_points long
    files = file_snapshot(gdir)
    return gdir, open_saved_scan(tmp_path), files


def test_a_broken_generation_marks_the_group_unreadable(damaged_generation):
    _, m2, _ = damaged_generation
    assert set(m2.doc().unreadable) == {1}


def test_saving_another_group_keeps_the_unreadable_groups_files(damaged_generation):
    gdir, m2, files = damaged_generation
    assert set(m2.doc().unreadable) == {1}
    m2.update_group(0, name="other")
    m2.save()
    for name in files:
        if name.startswith("group_001"):
            assert (gdir / name).read_bytes() == files[name], name


@pytest.fixture
def completed_group_cleanup(tmp_path):
    gdir = write_group_records(tmp_path)
    (gdir / "group_001.json").write_text("{ not json", encoding="utf-8")
    keep = {
        "group_001_s1.ply", "group_001_s1_indices.npy",          # files of the unreadable group
        "group_001_p0_backup_indices.npy", "README", "group_00.json",  # not cloudet's names
        "group_007.ply", "group_007_indices.npy",               # old names, no json: left as before
        "group_000_s1.json", "group_000.json.tmp", "group_000_s07_indices.npy",  # not cloudet's names
    }
    for name in keep - set(file_snapshot(gdir)):
        (gdir / name).write_bytes(b"x")
    keep = {n: (gdir / n).read_bytes() for n in keep}
    (gdir / "group_009_s3_indices.npy").write_bytes(b"orphan of a stopped save")
    m = open_saved_scan(tmp_path)
    assert set(m.doc().unreadable) == {1}
    m.update_group(0, name="renamed")
    m.save()
    return gdir, keep


def test_cleanup_preserves_files_unrelated_to_completed_generations(completed_group_cleanup):
    gdir, keep = completed_group_cleanup
    for name, data in keep.items():
        assert (gdir / name).read_bytes() == data, name


def test_cleanup_removes_a_stopped_saves_orphan(completed_group_cleanup):
    gdir, _ = completed_group_cleanup
    assert not (gdir / "group_009_s3_indices.npy").exists()


@pytest.mark.parametrize("name", ["../x_indices.npy", "group_002_s1_indices.npy", "sub/group_001_s1_indices.npy",
                                  "group_001_indices.txt", "/tmp/group_001_s1_indices.npy",
                                  "group_001_s9_indices.npy", "group_001_s1_p0_indices.npy", "group_001_s1.ply"])
def test_a_json_naming_a_file_that_is_not_its_own_is_unreadable(tmp_path, name):
    gdir = write_group_records(tmp_path)
    d = group_record(gdir, 1)
    d["indices_file"] = name
    (gdir / "group_001.json").write_text(json.dumps(d), encoding="utf-8")
    m = open_saved_scan(tmp_path)
    assert m.doc().ids == (0, 2) and set(m.doc().unreadable) == {1}


def test_save_group_alone_is_one_group_saved_the_same_way(tmp_path):
    save_group(tmp_path, 4, "G4", points=GROUP_POINTS[:5], indices=np.arange(5), coarse_plane=None, clicked=None)
    gdir = tmp_path / "groups"
    assert group_record(gdir, 4)["indices_file"] == "group_004_s1_indices.npy"
    save_group(tmp_path, 4, "G4", points=GROUP_POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    assert_group_complete(gdir, 4)
    np.testing.assert_array_equal(load_group_indices(tmp_path, 4), np.arange(3))


def test_writing_over_an_unreadable_group_is_refused(tmp_path):
    """5: save_group on an id whose json cannot be read changes nothing."""
    gdir = write_group_records(tmp_path)
    (gdir / "group_001.json").write_text("{ broken", encoding="utf-8")
    before = file_snapshot(gdir)
    with pytest.raises(ValueError, match="cannot be read"):
        save_group(gdir.parent, 1, "G1", points=GROUP_POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    assert file_snapshot(gdir) == before


@pytest.mark.parametrize("damage", ["ply-truncated", "ply-count", "npy-short-payload"])
def test_files_cut_short_or_of_the_wrong_size_make_the_group_unreadable(tmp_path, damage):
    """6: what a power cut most often cuts is the largest file, the PLY."""
    from cloudet.core.plyio import write_ply_xyz

    gdir = write_group_records(tmp_path)
    ply, idx = attached_file(gdir, 1, "ply_file"), attached_file(gdir, 1, "indices_file")
    if damage == "ply-truncated":
        data = ply.read_bytes()
        ply.write_bytes(data[: len(data) - 8])
    elif damage == "ply-count":
        write_ply_xyz(ply, GROUP_POINTS[:3])
    else:
        data = idx.read_bytes()
        idx.write_bytes(data[: len(data) - 8])
    m = open_saved_scan(tmp_path)
    assert set(m.doc().unreadable) == {1}


def attached_file(gdir, gid, key):
    return gdir / group_record(gdir, gid)[key]


def test_a_json_naming_an_existing_file_of_another_generation_is_unreadable(tmp_path):
    gdir = write_group_records(tmp_path)
    np.save(gdir / "group_001_s9_indices.npy", np.arange(10, 20))  # there, of the right length
    d = group_record(gdir, 1)
    d["indices_file"] = "group_001_s9_indices.npy"
    (gdir / "group_001.json").write_text(json.dumps(d), encoding="utf-8")
    m = open_saved_scan(tmp_path)
    assert set(m.doc().unreadable) == {1} and "generation" in m.doc().unreadable[1]


def test_cleanup_leaves_groups_the_editor_cannot_take(tmp_path):
    """Design 8: a readable group with an older flat fit is not editable: its leftovers stay too."""
    gdir = write_group_records(tmp_path)
    d = group_record(gdir, 1)
    d["fit"] = {"normal": [0.0, 0.0, 1.0], "d": 0.0, "planes": []}
    (gdir / "group_001.json").write_text(json.dumps(d), encoding="utf-8")
    (gdir / "group_001_s7_indices.npy").write_bytes(b"left")
    m = open_saved_scan(tmp_path)
    assert 1 in m.doc().unreadable
    m.update_group(0, name="x")
    m.save()
    assert (gdir / "group_001_s7_indices.npy").read_bytes() == b"left"


@pytest.fixture
def occupied_generation(tmp_path, monkeypatch):
    gdir = write_group_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    real = group_files.Stager.group

    def taken(self, gid):
        w = real(self, gid)
        (self.gdir / group_files.file_name(gid, w.gen, "ply")).write_bytes(b"somebody wrote it meanwhile")
        return w

    monkeypatch.setattr(group_files.Stager, "group", taken)
    before = {n: b for n, b in file_snapshot(gdir).items() if "_s2" not in n}
    with pytest.raises(RuntimeError, match="is taken"):
        m.save()
    monkeypatch.undo()
    return gdir, before


def test_occupied_generation_is_never_overwritten(occupied_generation):
    gdir, _ = occupied_generation
    assert (gdir / "group_001_s2.ply").read_bytes() == b"somebody wrote it meanwhile"  # not overwritten


def test_occupied_generation_keeps_earlier_records(occupied_generation):
    gdir, before = occupied_generation
    assert {n: b for n, b in file_snapshot(gdir).items() if "_s2" not in n} == before


def test_fit_record_skips_incomplete_circular_entries():
    from cloudet.data.group.fit_records import fit_summary_record

    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0],
              "diameter_mm": 20.32}
    expected = fit_summary_record({"circles": [circle]})
    assert fit_summary_record({"circles": [None, circle, {}]}) == expected
