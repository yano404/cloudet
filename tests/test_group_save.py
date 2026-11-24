"""Saving groups without copying: new files under a new generation, group_<id>.json is the commit point.

design notes Each group reads as its previous or its new
state whatever step a save stops at; an exception while writing changes
nothing; unchanged groups, unreadable groups and foreign files are not
touched; leftovers of a stopped save are removed by the next save, never by
a read.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cloudet.project import group_files
from cloudet.project.model import DiskGroupRepository, ProjectModel
from cloudet.project.store import load_group_fit, load_group_indices, save_group

POINTS = np.random.default_rng(0).normal(size=(80, 3))


def _model(root: Path) -> ProjectModel:
    m = ProjectModel(DiskGroupRepository(root, points_for=lambda sid: POINTS))
    m.open_scan("s1")
    return m


def _saved_scan(root: Path, n_groups: int = 3) -> Path:
    m = _model(root)
    for k in range(n_groups):
        m.add_group(np.arange(10 * k, 10 * k + 10))
    m.save()
    return root / "scans" / "s1" / "groups"


def _snapshot(gdir: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(gdir.iterdir())}


def _doc(gdir: Path, gid: int) -> dict:
    return json.loads((gdir / f"group_{gid:03d}.json").read_text(encoding="utf-8"))


def _referenced(gdir: Path, gid: int) -> set[str]:
    d = _doc(gdir, gid)
    names = {d["ply_file"], d["indices_file"]}
    for kind in ("planes", "cylinders", "circles"):
        for e in (d.get("fit") or {}).get(kind) or []:
            names.add(e.get("inlier_indices_file"))
    return {n for n in names if n}


def _own_files(gdir: Path, gid: int) -> set[str]:
    return {p.name for p in gdir.iterdir() if group_files.owned_id(p.name) == gid}


def _consistent(gdir: Path, gid: int) -> None:
    """The group's json names existing files, and nothing else of the group is there."""
    ref = _referenced(gdir, gid)
    assert all((gdir / n).is_file() for n in ref), ref
    assert _own_files(gdir, gid) == ref | {f"group_{gid:03d}.json"}


def _loaded(root: Path) -> dict[int, np.ndarray]:
    return {g.id: g.indices for g in DiskGroupRepository(root).load("register", "s1").groups}


# -- names and generations -------------------------------------------------------------------------


def test_saved_json_names_generation_files_and_readers_follow_them(tmp_path):
    gdir = _saved_scan(tmp_path)
    for gid in (0, 1, 2):
        d = _doc(gdir, gid)
        assert d["files"] == 2
        assert d["ply_file"] == f"group_{gid:03d}_s1.ply"
        assert d["indices_file"] == f"group_{gid:03d}_s1_indices.npy"
        _consistent(gdir, gid)
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(40, 55))
    m.save()
    assert _doc(gdir, 1)["indices_file"] == "group_001_s2_indices.npy"
    _consistent(gdir, 1)
    np.testing.assert_array_equal(load_group_indices(gdir.parent, 1), np.arange(40, 55))
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(40, 55))


def test_generation_skips_numbers_left_by_a_stopped_save(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    (gdir / "group_001_s5_indices.npy").write_bytes(b"left by a crash")
    m = _model(tmp_path)
    m.update_group(1, name="x")
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name == "group_001_s5_indices.npy" else real(self, *a, **k))
    m.save()  # the leftover cannot be removed: its number is skipped, not overwritten
    assert _doc(gdir, 1)["indices_file"] == "group_001_s6_indices.npy"
    assert (gdir / "group_001_s5_indices.npy").read_bytes() == b"left by a crash"
    monkeypatch.undo()
    m.update_group(1, name="y")
    m.save()  # removable now: removed first, so the next number follows the json's
    assert not (gdir / "group_001_s5_indices.npy").exists()
    assert _doc(gdir, 1)["indices_file"] == "group_001_s7_indices.npy"
    _consistent(gdir, 1)


def test_unchanged_groups_keep_their_files(tmp_path):
    gdir = _saved_scan(tmp_path)
    keep = {p.name: (p.stat().st_ino, p.read_bytes()) for p in gdir.iterdir() if group_files.owned_id(p.name) != 1}
    m = _model(tmp_path)
    m.update_group(1, name="renamed")
    m.save()
    assert {n: ((gdir / n).stat().st_ino, (gdir / n).read_bytes()) for n in keep} == keep


def test_saving_needs_neither_hard_links_nor_copies(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)

    def refuse(*a, **k):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(group_files.os, "link", refuse)
    for name in ("copy", "copy2", "copyfile", "copytree"):
        monkeypatch.setattr(shutil, name, refuse)
    m = _model(tmp_path)
    m.update_group(0, indices=np.arange(3))
    m.delete_groups([2])
    m.save()
    assert set(_loaded(tmp_path)) == {0, 1}
    _consistent(gdir, 0)


# -- older projects ----------------------------------------------------------------------------------


def _legacy_group(gdir: Path, gid: int, indices, *, circle_inliers=None) -> None:
    """A group as the folder-swap version wrote it: fixed names, missing keys when there are no inliers."""
    from cloudet.core.plyio import write_ply_xyz

    gdir.mkdir(parents=True, exist_ok=True)
    write_ply_xyz(gdir / f"group_{gid:03d}.ply", POINTS[indices])
    np.save(gdir / f"group_{gid:03d}_indices.npy", np.asarray(indices, dtype=np.int64))
    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
    if circle_inliers is not None:
        np.save(gdir / f"group_{gid:03d}_cir0_indices.npy", np.asarray(circle_inliers, dtype=np.int64))
        circle |= {"inlier_indices_file": f"group_{gid:03d}_cir0_indices.npy", "inlier_n": len(circle_inliers)}
    doc = {"version": 1, "units": "mm", "group_id": gid, "name": f"G{gid}", "num_points": len(indices),
           "ply_file": f"group_{gid:03d}.ply", "indices_file": f"group_{gid:03d}_indices.npy",
           "fit": {"planes": [], "circles": [circle]}}
    (gdir / f"group_{gid:03d}.json").write_text(json.dumps(doc), encoding="utf-8")


def test_an_older_project_reads_and_only_changed_groups_get_new_names(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    _legacy_group(gdir, 0, np.arange(10), circle_inliers=np.arange(4))
    _legacy_group(gdir, 1, np.arange(10, 20))
    inodes = {p.name: p.stat().st_ino for p in gdir.iterdir() if p.name.startswith("group_001")}
    m = _model(tmp_path)
    assert m.doc().ids == (0, 1)
    np.testing.assert_array_equal(m.doc().group(0).fit["circles"][0]["inlier_source"], np.arange(4))
    m.update_group(0, name="renamed")
    m.save()
    assert _doc(gdir, 0)["ply_file"] == "group_000_s1.ply"
    _consistent(gdir, 0)
    assert not (gdir / "group_000.ply").exists() and not (gdir / "group_000_cir0_indices.npy").exists()
    assert {p.name: p.stat().st_ino for p in gdir.iterdir() if p.name.startswith("group_001")} == inodes


def test_an_older_inlier_file_is_not_picked_up_after_saving_without_inliers(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    _legacy_group(gdir, 0, np.arange(10), circle_inliers=np.arange(4))
    m = _model(tmp_path)
    fit = m.doc().group(0).fit
    circle = {k: v for k, v in dict(fit["circles"][0]).items() if not k.startswith("inlier")}
    m.update_group(0, fit={"planes": [], "circles": [circle]})
    m.save()
    assert _doc(gdir, 0)["fit"]["circles"][0]["inlier_indices_file"] is None
    assert not (gdir / "group_000_cir0_indices.npy").exists()
    fit = load_group_fit(gdir.parent, 0, np.arange(10))
    assert "inlier_source" not in fit["circles"][0]


def test_a_new_format_json_without_an_inlier_key_has_no_inliers(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    m = _model(tmp_path)
    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
    m.add_group(np.arange(10), fit={"planes": [], "circles": [circle]})
    m.save()
    d = _doc(gdir, 0)
    d["fit"]["circles"][0].pop("inlier_indices_file")
    (gdir / "group_000.json").write_text(json.dumps(d), encoding="utf-8")
    np.save(gdir / "group_000_cir0_indices.npy", np.arange(4))  # an old file left behind
    fit = _model(tmp_path).doc().group(0).fit
    assert "inlier_source" not in fit["circles"][0]


def test_disk_file_names_do_not_enter_the_model(tmp_path):
    gdir = tmp_path / "scans" / "s1" / "groups"
    _legacy_group(gdir, 0, np.arange(10), circle_inliers=np.arange(4))
    m = _model(tmp_path)
    assert "inlier_indices_file" not in m.doc().group(0).fit["circles"][0]
    assert not m.is_dirty()


# -- failures ------------------------------------------------------------------------------------------


def test_an_exception_while_writing_changes_nothing(tmp_path, monkeypatch):
    import cloudet.project.store as store

    gdir = _saved_scan(tmp_path)
    before = _snapshot(gdir)
    m = _model(tmp_path)
    for gid in (0, 1, 2):
        m.update_group(gid, indices=np.arange(gid, gid + 20))
    m.delete_groups([2])
    real, n = store.write_ply_xyz, {"calls": 0}

    def flaky(path, pts, *a, **k):
        n["calls"] += 1
        if n["calls"] == 2:
            raise OSError("disk full")
        return real(path, pts, *a, **k)

    monkeypatch.setattr(store, "write_ply_xyz", flaky)
    with pytest.raises(OSError):
        m.save()
    assert _snapshot(gdir) == before
    assert m.is_dirty()


@pytest.mark.parametrize("fail_at", [1, 2])
def test_an_exception_while_committing_leaves_each_group_whole(tmp_path, monkeypatch, fail_at):
    gdir = _saved_scan(tmp_path)
    old = {gid: _doc(gdir, gid) for gid in (0, 1, 2)}
    m = _model(tmp_path)
    m.update_group(0, indices=np.arange(30, 45))
    m.update_group(1, indices=np.arange(50, 70))
    real, n = group_files.os.replace, {"calls": 0}

    def flaky(a, b):
        if str(b).endswith(".json"):
            n["calls"] += 1
            if n["calls"] == fail_at:
                raise PermissionError("group json is open in another program")
        return real(a, b)

    monkeypatch.setattr(group_files.os, "replace", flaky)
    with pytest.raises(PermissionError if fail_at == 1 else group_files.PartialCommit):
        m.save()
    monkeypatch.setattr(group_files.os, "replace", real)
    for gid in (0, 1, 2):
        _consistent(gdir, gid)
    loaded = _loaded(tmp_path)
    new = {0: np.arange(30, 45), 1: np.arange(50, 70)}
    committed = [gid for gid in (0, 1) if _doc(gdir, gid) != old[gid]]
    assert committed == [0, 1][: fail_at - 1]
    for gid in (0, 1):
        want = new[gid] if gid in committed else np.arange(10 * gid, 10 * gid + 10)
        np.testing.assert_array_equal(loaded[gid], want)
    assert m.is_dirty()
    m.save()
    loaded = _loaded(tmp_path)
    for gid in (0, 1):
        np.testing.assert_array_equal(loaded[gid], new[gid])
        _consistent(gdir, gid)


def test_after_a_partial_commit_the_model_knows_what_reached_the_disk(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(0, name="B")
    new = m.add_group(np.arange(60, 70))
    m.delete_groups([1])  # deletions commit after the writes: this one fails
    real = group_files.os.replace

    def flaky(a, b):
        if Path(a).name == "group_001.json":
            raise PermissionError("open in another program")
        return real(a, b)

    monkeypatch.setattr(group_files.os, "replace", flaky)
    with pytest.raises(group_files.PartialCommit) as e:
        m.save()
    monkeypatch.setattr(group_files.os, "replace", real)
    assert e.value.committed == {0, new} and e.value.deleted == set()
    assert isinstance(e.value.cause, PermissionError)
    assert _doc(gdir, 0)["name"] == "B" and (gdir / "group_001.json").exists()
    assert m.is_dirty()
    m.update_group(0, name="G0")  # back to what was there before the failed save
    m.delete_groups([new])        # a new group that did reach the disk
    m.save()
    assert _doc(gdir, 0)["name"] == "G0"
    assert not (gdir / f"group_{new:03d}.json").exists() and not (gdir / "group_001.json").exists()
    assert [g.name for g in DiskGroupRepository(tmp_path).load("register", "s1").groups] == \
        [g.name for g in m.doc().groups] == ["G0", "G2"]


class Crash(BaseException):
    """A stop no handler catches (power cut, kill): nothing after it runs."""


def test_a_crash_while_writing_reads_as_before_and_the_next_save_clears_it(tmp_path, monkeypatch):
    import cloudet.project.store as store

    gdir = _saved_scan(tmp_path)
    before = _snapshot(gdir)
    m = _model(tmp_path)
    m.update_group(0, indices=np.arange(30, 45))
    m.update_group(1, indices=np.arange(50, 70))
    real, n = store.write_ply_xyz, {"calls": 0}

    def crash(path, pts, *a, **k):
        n["calls"] += 1
        if n["calls"] == 2:
            raise Crash
        return real(path, pts, *a, **k)

    monkeypatch.setattr(store, "write_ply_xyz", crash)
    monkeypatch.setattr(group_files, "_discard", lambda *a, **k: None)  # a crash cleans nothing up
    with pytest.raises(Crash):
        m.save()
    monkeypatch.undo()
    left = set(_snapshot(gdir)) - set(before)
    assert left  # the new generation of group 0 (and part of group 1)
    assert {gid: v.tolist() for gid, v in _loaded(tmp_path).items()} == \
        {gid: list(range(10 * gid, 10 * gid + 10)) for gid in (0, 1, 2)}
    assert set(_snapshot(gdir)) - set(before) == left  # reading removes nothing
    m2 = _model(tmp_path)
    m2.update_group(2, name="other")  # any save of the scan clears what was left
    m2.save()
    assert not (set(_snapshot(gdir)) & left)
    for gid in (0, 1, 2):
        _consistent(gdir, gid)


def test_a_crash_before_old_files_are_removed_reads_as_new(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    old_files = _own_files(gdir, 1) - {"group_001.json"}
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))

    def crash(*a, **k):
        raise Crash

    monkeypatch.setattr(group_files, "_remove_old_files", crash)
    with pytest.raises(Crash):
        m.save()
    monkeypatch.undo()
    assert old_files <= _own_files(gdir, 1)
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    m2 = _model(tmp_path)
    m2.update_group(0, name="other")
    m2.save()
    assert not (old_files & _own_files(gdir, 1))
    _consistent(gdir, 1)


def test_old_files_that_cannot_be_removed_do_not_fail_the_save(tmp_path, monkeypatch, caplog):
    gdir = _saved_scan(tmp_path)
    old_files = _own_files(gdir, 1) - {"group_001.json"}
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    real = Path.unlink

    def locked(self, *a, **k):
        if self.name in old_files:
            raise PermissionError("open in another program")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", locked)
    assert m.save() is True and not m.is_dirty()
    monkeypatch.undo()
    assert old_files <= _own_files(gdir, 1) and "could not be removed" in caplog.text
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    m2 = _model(tmp_path)
    m2.update_group(0, name="other")
    m2.save()
    _consistent(gdir, 1)


def test_json_lost_in_the_middle_of_replacing_reads_the_complete_tmp(tmp_path):
    """exFAT / Windows replace an existing name in two steps: the old json can be gone, the tmp still there."""
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    real = group_files.os.replace

    def half(a, b):
        if Path(b).name == "group_001.json":
            Path(b).unlink()
            raise Crash
        return real(a, b)

    group_files.os.replace = half
    try:
        with pytest.raises(Crash):
            m.save()
    finally:
        group_files.os.replace = real
    assert not (gdir / "group_001.json").exists() and list(gdir.glob("group_001_s2.json.tmp"))
    every = _snapshot(gdir)
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    assert _snapshot(gdir) == every  # reading writes nothing
    m2 = _model(tmp_path)
    m2.update_group(0, name="other")
    m2.save()
    assert (gdir / "group_001.json").exists()
    _consistent(gdir, 1)
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))


def test_an_incomplete_tmp_without_json_is_no_group_and_is_cleared(tmp_path):
    gdir = _saved_scan(tmp_path, n_groups=1)
    (gdir / "group_004_s1_indices.npy").write_bytes(b"\x93NUMPY")
    (gdir / "group_004_s1.json.tmp").write_text('{"group_id": 4, "files": 2, "ply_fi', encoding="utf-8")
    m = _model(tmp_path)
    assert m.doc().ids == (0,) and not m.doc().unreadable
    m.update_group(0, name="x")
    m.save()
    assert not list(gdir.glob("group_004*"))


def test_deleting_an_older_group_stopped_before_its_files_are_removed(tmp_path, monkeypatch):
    gdir = tmp_path / "scans" / "s1" / "groups"
    _legacy_group(gdir, 0, np.arange(10))
    _legacy_group(gdir, 2, np.arange(20, 30), circle_inliers=np.arange(20, 24))
    m = _model(tmp_path)
    m.delete_groups([2])
    monkeypatch.setattr(group_files, "_remove_old_files", lambda *a, **k: (_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):
        m.save()
    monkeypatch.undo()
    assert not (gdir / "group_002.json").exists() and list(gdir.glob("group_002_s*.deleted"))
    assert _model(tmp_path).doc().ids == (0,)
    m2 = _model(tmp_path)
    m2.update_group(0, name="x")
    m2.save()
    assert not list(gdir.glob("group_002*"))


def test_a_json_beside_a_tombstone_means_the_group_is_still_there(tmp_path):
    gdir = _saved_scan(tmp_path)
    (gdir / "group_002_s9.deleted").write_text("{}", encoding="utf-8")
    m = _model(tmp_path)
    assert m.doc().ids == (0, 1, 2)
    m.update_group(0, name="x")
    m.save()
    assert not (gdir / "group_002_s9.deleted").exists()
    _consistent(gdir, 2)


@pytest.mark.parametrize("damage", ["missing", "empty", "short"])
def test_a_json_naming_a_broken_file_is_unreadable_and_its_other_files_are_kept(tmp_path, damage):
    gdir = _saved_scan(tmp_path)
    (gdir / "group_001_s0_indices.npy").write_bytes(b"older copy")  # not a cloudet name: s0
    m = _model(tmp_path)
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
    files = _snapshot(gdir)
    m2 = _model(tmp_path)
    assert set(m2.doc().unreadable) == {1}
    m2.update_group(0, name="other")
    m2.save()
    for name in files:
        if name.startswith("group_001"):
            assert (gdir / name).read_bytes() == files[name], name


# -- what cleanup never touches --------------------------------------------------------------------


def test_cleanup_keeps_unreadable_groups_foreign_files_and_old_names_without_json(tmp_path):
    gdir = _saved_scan(tmp_path)
    (gdir / "group_001.json").write_text("{ not json", encoding="utf-8")
    keep = {
        "group_001_s1.ply", "group_001_s1_indices.npy",          # files of the unreadable group
        "group_001_p0_backup_indices.npy", "README", "group_00.json",  # not cloudet's names
        "group_007.ply", "group_007_indices.npy",               # old names, no json: left as before
        "group_000_s1.json", "group_000.json.tmp", "group_000_s07_indices.npy",  # not cloudet's names
    }
    for name in keep - set(_snapshot(gdir)):
        (gdir / name).write_bytes(b"x")
    keep = {n: (gdir / n).read_bytes() for n in keep}
    (gdir / "group_009_s3_indices.npy").write_bytes(b"orphan of a stopped save")
    m = _model(tmp_path)
    assert set(m.doc().unreadable) == {1}
    m.update_group(0, name="renamed")
    m.save()
    for name, data in keep.items():
        assert (gdir / name).read_bytes() == data, name
    assert not (gdir / "group_009_s3_indices.npy").exists()


@pytest.mark.parametrize("name", ["../x_indices.npy", "group_002_s1_indices.npy", "sub/group_001_s1_indices.npy",
                                  "group_001_indices.txt", "/tmp/group_001_s1_indices.npy",
                                  "group_001_s9_indices.npy", "group_001_s1_p0_indices.npy", "group_001_s1.ply"])
def test_a_json_naming_a_file_that_is_not_its_own_is_unreadable(tmp_path, name):
    gdir = _saved_scan(tmp_path)
    d = _doc(gdir, 1)
    d["indices_file"] = name
    (gdir / "group_001.json").write_text(json.dumps(d), encoding="utf-8")
    m = _model(tmp_path)
    assert m.doc().ids == (0, 2) and set(m.doc().unreadable) == {1}


# -- durability ------------------------------------------------------------------------------------


def test_new_files_reach_the_disk_before_the_json_is_replaced(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    events = []
    real_sync, real_replace = group_files._sync_file, group_files.os.replace
    monkeypatch.setattr(group_files, "_sync_file", lambda p: (events.append(("sync", Path(p).name)), real_sync(p)))
    monkeypatch.setattr(group_files.os, "replace",
                        lambda a, b: (events.append(("replace", Path(b).name)), real_replace(a, b)))
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    m.save()
    replaced_at = events.index(("replace", "group_001.json"))
    synced = {n for kind, n in events[:replaced_at] if kind == "sync"}
    new = _referenced(gdir, 1)
    tmp_json = [n for kind, n in events if kind == "sync" and n.endswith(".json.tmp")]
    assert new <= synced and tmp_json


def test_the_folder_reaches_the_disk_after_the_commit_and_before_any_removal(tmp_path, monkeypatch):
    _saved_scan(tmp_path)
    events = []
    real_dir, real_replace, real_unlink = group_files._sync_dir, group_files.os.replace, Path.unlink
    monkeypatch.setattr(group_files, "_sync_dir", lambda p: (events.append("sync dir"), real_dir(p)))
    monkeypatch.setattr(group_files.os, "replace", lambda a, b: (events.append("replace"), real_replace(a, b)))
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (events.append("unlink"), real_unlink(self, *a, **k)))
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    m.delete_groups([2])
    m.save()
    last_replace = max(i for i, e in enumerate(events) if e == "replace")
    first_unlink_after = min(i for i, e in enumerate(events) if e == "unlink" and i > last_replace)
    assert "sync dir" in events[last_replace:first_unlink_after]


def test_prune_groups_keeps_foreign_files_and_unreadable_groups(tmp_path):
    from cloudet.project.store import prune_groups

    gdir = _saved_scan(tmp_path)
    (gdir / "group_002_notes.txt").write_bytes(b"mine")
    (gdir / "group_001.json").write_text("{ broken", encoding="utf-8")
    prune_groups(gdir.parent, keep_ids=[0])
    assert (gdir / "group_002_notes.txt").read_bytes() == b"mine"
    assert (gdir / "group_001.json").read_text(encoding="utf-8") == "{ broken"
    assert not list(gdir.glob("group_002*.json")) and not list(gdir.glob("group_002_s*"))


def test_save_group_alone_is_one_group_saved_the_same_way(tmp_path):
    save_group(tmp_path, 4, "G4", points=POINTS[:5], indices=np.arange(5), coarse_plane=None, clicked=None)
    gdir = tmp_path / "groups"
    assert _doc(gdir, 4)["indices_file"] == "group_004_s1_indices.npy"
    save_group(tmp_path, 4, "G4", points=POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    _consistent(gdir, 4)
    np.testing.assert_array_equal(load_group_indices(tmp_path, 4), np.arange(3))


# -- second design review: A-E --------------------------------------------------------------------


def test_a_new_groups_tmp_left_by_a_failed_save_never_becomes_the_group(tmp_path, monkeypatch):
    """A: a new group's whole tmp is written, a later group fails, the tmp cannot be removed (Windows)."""
    from cloudet.project.store import stage_group

    gdir = _saved_scan(tmp_path, n_groups=2)
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name.endswith(".json.tmp") else real(self, *a, **k))

    def stage(stager):
        stage_group(stager.group(9), 9, "G9", POINTS[:5], np.arange(5), None, None)
        stage_group(stager.group(1), 1, "G1", POINTS[:5], np.arange(5), None, None)
        raise OSError("disk full")

    with pytest.raises(OSError):
        group_files.commit_groups(gdir.parent, stage, replaced={1, 9})
    monkeypatch.undo()
    assert (gdir / "group_009_s1.json.tmp").exists() and not (gdir / "group_009.json").exists()
    assert set(_loaded(tmp_path)) == {0, 1}  # the failed save changed nothing readable
    m = _model(tmp_path)
    m.update_group(0, name="x")
    m.save()
    assert not list(gdir.glob("group_009*")) and set(_loaded(tmp_path)) == {0, 1}


def test_a_new_groups_whole_tmp_without_json_is_garbage(tmp_path):
    gdir = _saved_scan(tmp_path, n_groups=1)
    m = _model(tmp_path)
    m.add_group(np.arange(60, 70))
    m.save()
    (gdir / "group_001.json").rename(gdir / "group_001_s1.json.tmp")  # as if the commit never ran
    d = json.loads((gdir / "group_001_s1.json.tmp").read_text())
    assert d["replaces"] is None
    m2 = _model(tmp_path)
    assert m2.doc().ids == (0,) and not m2.doc().unreadable
    m2.update_group(0, name="x")
    m2.save()
    assert not list(gdir.glob("group_001*"))


def _replace_then(gdir, name, *, rename_first):
    real = group_files.os.replace

    def broken(a, b):
        if Path(b).name == name:
            if rename_first:
                real(a, b)
            else:
                Path(b).unlink()  # the old name removed, the new one not given
            raise OSError("the disk went away")
        return real(a, b)

    return broken


def test_a_rename_that_removed_the_old_json_and_failed_loses_nothing(tmp_path, monkeypatch):
    """B: on exFAT / Windows the replace removes the old name, then fails."""
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(0, name="B")
    m.update_group(1, indices=np.arange(50, 70))
    monkeypatch.setattr(group_files.os, "replace", _replace_then(gdir, "group_001.json", rename_first=False))
    assert m.save() is True  # group 1 reads as saved, from its tmp: all of it reached the disk
    monkeypatch.undo()
    assert not (gdir / "group_001.json").exists() and (gdir / "group_001_s2.json.tmp").exists()
    assert (gdir / "group_001_s1_indices.npy").exists()  # kept until the rename is finished
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    assert not m.is_dirty()
    m2 = _model(tmp_path)
    m2.update_group(2, name="x")
    m2.save()
    _consistent(gdir, 1)
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))


def test_a_rename_that_happened_and_then_raised_counts_as_committed(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(0, name="B")
    m.update_group(1, indices=np.arange(50, 70))
    monkeypatch.setattr(group_files.os, "replace", _replace_then(gdir, "group_000.json", rename_first=True))
    with pytest.raises(group_files.PartialCommit) as e:
        m.save()
    monkeypatch.undo()
    assert e.value.committed == {0}
    _consistent(gdir, 0)
    assert _doc(gdir, 0)["name"] == "B"
    m.save()  # only group 1 is left to write
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    assert not m.is_dirty()


def test_a_folder_that_cannot_reach_the_disk_keeps_the_old_files_and_the_save(tmp_path, monkeypatch, caplog):
    """C: the commit is done; the old files wait for the next save."""
    gdir = _saved_scan(tmp_path)
    old = _own_files(gdir, 1) - {"group_001.json"}
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    monkeypatch.setattr(group_files, "_sync_dir", lambda p: False)
    assert m.save() is True and not m.is_dirty()
    monkeypatch.undo()
    assert old <= _own_files(gdir, 1) and "could not be flushed" in caplog.text
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    m.update_group(0, name="x")
    m.save()
    _consistent(gdir, 1)


def test_a_tombstone_stays_until_every_file_of_the_group_is_gone(tmp_path, monkeypatch):
    """D."""
    gdir = tmp_path / "scans" / "s1" / "groups"
    _legacy_group(gdir, 0, np.arange(10))
    _legacy_group(gdir, 2, np.arange(20, 30), circle_inliers=np.arange(20, 24))
    m = _model(tmp_path)
    m.delete_groups([2])
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name == "group_002.ply" else real(self, *a, **k))
    m.save()
    monkeypatch.undo()
    assert (gdir / "group_002.ply").exists() and list(gdir.glob("group_002_s*.deleted"))
    assert _model(tmp_path).doc().ids == (0,)
    m2 = _model(tmp_path)
    m2.update_group(0, name="x")
    m2.save()
    assert not list(gdir.glob("group_002*"))


def test_only_the_newest_tmp_is_a_candidate(tmp_path):
    """E: an incomplete newest tmp beside an older whole one: unreadable, nothing removed."""
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    m.save()  # group 1: s2; keep a whole s2 tmp as if left, and an incomplete s3 one
    (gdir / "group_001_s2.json.tmp").write_text(
        json.dumps(_doc(gdir, 1) | {"replaces": 1}), encoding="utf-8")
    (gdir / "group_001.json").unlink()
    np.save(gdir / "group_001_s1_indices.npy", np.arange(10, 20))
    (gdir / "group_001_s3.json.tmp").write_text("{ cut", encoding="utf-8")
    files = {p.name: p.read_bytes() for p in gdir.glob("group_001*")}
    m2 = _model(tmp_path)
    assert set(m2.doc().unreadable) == {1}
    m2.update_group(0, name="x")
    m2.save()
    assert {p.name: p.read_bytes() for p in gdir.glob("group_001*")} == files


# -- code review -----------------------------------------------------------------------------------


def test_a_committed_group_whose_json_cannot_be_read_back_keeps_its_files(tmp_path, monkeypatch):
    """1: after the second rename fails, reading the first json back fails once: nothing of it is removed."""
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(0, indices=np.arange(30, 45))
    m.update_group(1, indices=np.arange(50, 70))
    real_replace, real_gen = group_files.os.replace, group_files._json_gen

    def flaky(a, b):
        if Path(b).name == "group_001.json":
            raise OSError("EIO")
        return real_replace(a, b)

    monkeypatch.setattr(group_files.os, "replace", flaky)
    monkeypatch.setattr(group_files, "_json_gen", lambda p: None if Path(p).name == "group_000.json" else real_gen(p))
    with pytest.raises(group_files.PartialCommit) as e:
        m.save()
    monkeypatch.undo()
    assert 0 in e.value.unknown and 1 not in e.value.committed
    np.testing.assert_array_equal(_loaded(tmp_path)[0], np.arange(30, 45))  # its new files are still there
    m.save()
    np.testing.assert_array_equal(_loaded(tmp_path)[1], np.arange(50, 70))
    for gid in (0, 1, 2):
        _consistent(gdir, gid)


def test_a_failure_after_the_commit_is_no_failure_of_the_save(tmp_path, monkeypatch):
    """2: removing the old files fails (the disk went away for a moment): the save is done."""
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(0, name="NEW")
    real_list, real_remove = group_files._Folder.list, group_files._remove_old_files

    def remove_with_the_disk_gone(*a, **k):
        group_files._Folder.list = staticmethod(lambda g: (_ for _ in ()).throw(OSError("the disk went away")))
        try:
            return real_remove(*a, **k)
        finally:
            group_files._Folder.list = real_list

    monkeypatch.setattr(group_files, "_remove_old_files", remove_with_the_disk_gone)
    assert m.save() is True and not m.is_dirty()
    monkeypatch.undo()
    assert _doc(gdir, 0)["name"] == "NEW"
    m.update_group(0, name="G0")
    assert m.is_dirty()
    m.save()
    assert _doc(gdir, 0)["name"] == "G0"
    _consistent(gdir, 0)


def test_load_groups_reads_the_folder_it_is_given(tmp_path):
    """3: a groups folder of another name is read itself, not its sibling groups/."""
    from cloudet.project.groups import load_groups

    save_group(tmp_path, 0, "G0", points=POINTS[:4], indices=np.arange(4), coarse_plane=None, clicked=None)
    other = tmp_path / "other"
    save_group(other, 7, "G7", points=POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    (other / "groups").rename(tmp_path / "set_b")
    assert [g.group_id for g in load_groups(tmp_path / "set_b")] == [7]
    alone = tmp_path / "alone"
    (tmp_path / "set_b").rename(alone)
    assert [g.group_id for g in load_groups(alone)] == [7]
    assert [g.group_id for g in load_groups(tmp_path)] == [0]


def test_an_odd_tmp_hides_no_other_group(tmp_path):
    """4: a whole tmp of unexpected shape makes that one id unreadable or garbage, never a crash."""
    gdir = _saved_scan(tmp_path)
    d = _doc(gdir, 1) | {"replaces": 1}
    d["fit"] = {"planes": [{"plane_index": None, "normal": [0.0, 0.0, 1.0], "d": 0.0}]}
    (gdir / "group_001.json").unlink()
    (gdir / "group_001_s2.json.tmp").write_text(json.dumps(d), encoding="utf-8")
    m = _model(tmp_path)
    assert set(m.doc().ids) == {0, 2}
    m.update_group(0, name="x")
    m.save()
    assert _doc(gdir, 0)["name"] == "x"


def test_writing_over_an_unreadable_group_is_refused(tmp_path):
    """5: save_group on an id whose json cannot be read changes nothing."""
    gdir = _saved_scan(tmp_path)
    (gdir / "group_001.json").write_text("{ broken", encoding="utf-8")
    before = _snapshot(gdir)
    with pytest.raises(ValueError, match="cannot be read"):
        save_group(gdir.parent, 1, "G1", points=POINTS[:3], indices=np.arange(3), coarse_plane=None, clicked=None)
    assert _snapshot(gdir) == before


@pytest.mark.parametrize("damage", ["ply-truncated", "ply-count", "npy-short-payload"])
def test_files_cut_short_or_of_the_wrong_size_make_the_group_unreadable(tmp_path, damage):
    """6: what a power cut most often cuts is the largest file, the PLY."""
    from cloudet.core.plyio import write_ply_xyz

    gdir = _saved_scan(tmp_path)
    ply, idx = _file_of(gdir, 1, "ply_file"), _file_of(gdir, 1, "indices_file")
    if damage == "ply-truncated":
        data = ply.read_bytes()
        ply.write_bytes(data[: len(data) - 8])
    elif damage == "ply-count":
        write_ply_xyz(ply, POINTS[:3])
    else:
        data = idx.read_bytes()
        idx.write_bytes(data[: len(data) - 8])
    m = _model(tmp_path)
    assert set(m.doc().unreadable) == {1}


def _file_of(gdir, gid, key):
    return gdir / _doc(gdir, gid)[key]


def test_a_json_naming_an_existing_file_of_another_generation_is_unreadable(tmp_path):
    gdir = _saved_scan(tmp_path)
    np.save(gdir / "group_001_s9_indices.npy", np.arange(10, 20))  # there, of the right length
    d = _doc(gdir, 1)
    d["indices_file"] = "group_001_s9_indices.npy"
    (gdir / "group_001.json").write_text(json.dumps(d), encoding="utf-8")
    m = _model(tmp_path)
    assert set(m.doc().unreadable) == {1} and "generation" in m.doc().unreadable[1]


def test_a_whole_tmp_whose_replaced_files_are_gone_is_kept_and_reported(tmp_path):
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    m.save()
    d = _doc(gdir, 1) | {"replaces": 5}  # names s2 files that exist; s5 files do not
    (gdir / "group_001.json").unlink()
    (gdir / "group_001_s2.json.tmp").write_text(json.dumps(d), encoding="utf-8")
    files = {p.name: p.read_bytes() for p in gdir.glob("group_001*")}
    m2 = _model(tmp_path)
    assert set(m2.doc().unreadable) == {1}
    m2.update_group(0, name="x")
    m2.save()
    assert {p.name: p.read_bytes() for p in gdir.glob("group_001*")} == files


def test_a_tmp_without_the_files_marker_is_no_save_of_this_kind(tmp_path):
    gdir = _saved_scan(tmp_path)
    d = _doc(gdir, 1) | {"replaces": 1}
    d.pop("files")
    (gdir / "group_001.json").unlink()
    (gdir / "group_001_s2.json.tmp").write_text(json.dumps(d), encoding="utf-8")
    m = _model(tmp_path)
    assert 1 not in m.doc().ids


def test_cleanup_leaves_groups_the_editor_cannot_take(tmp_path):
    """Design 8: a readable group with an older flat fit is not editable: its leftovers stay too."""
    gdir = _saved_scan(tmp_path)
    d = _doc(gdir, 1)
    d["fit"] = {"normal": [0.0, 0.0, 1.0], "d": 0.0, "planes": []}
    (gdir / "group_001.json").write_text(json.dumps(d), encoding="utf-8")
    (gdir / "group_001_s7_indices.npy").write_bytes(b"left")
    m = _model(tmp_path)
    assert 1 in m.doc().unreadable
    m.update_group(0, name="x")
    m.save()
    assert (gdir / "group_001_s7_indices.npy").read_bytes() == b"left"


def test_a_taken_generation_fails_the_save_and_changes_nothing(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.update_group(1, indices=np.arange(50, 70))
    real = group_files.Stager.group

    def taken(self, gid):
        w = real(self, gid)
        (self.gdir / group_files.file_name(gid, w.gen, "ply")).write_bytes(b"somebody wrote it meanwhile")
        return w

    monkeypatch.setattr(group_files.Stager, "group", taken)
    before = {n: b for n, b in _snapshot(gdir).items() if "_s2" not in n}
    with pytest.raises(RuntimeError, match="is taken"):
        m.save()
    monkeypatch.undo()
    assert (gdir / "group_001_s2.ply").read_bytes() == b"somebody wrote it meanwhile"  # not overwritten
    assert {n: b for n, b in _snapshot(gdir).items() if "_s2" not in n} == before


def test_a_partial_commit_with_a_deletion_is_reflected_in_the_model(tmp_path, monkeypatch):
    gdir = _saved_scan(tmp_path)
    m = _model(tmp_path)
    m.delete_groups([1, 2])
    real = group_files.os.replace

    def flaky(a, b):
        if Path(a).name == "group_002.json":
            raise OSError("open in another program")
        return real(a, b)

    monkeypatch.setattr(group_files.os, "replace", flaky)
    with pytest.raises(group_files.PartialCommit) as e:
        m.save()
    monkeypatch.undo()
    assert e.value.deleted == {1} and not e.value.committed
    assert m.doc().deleted_ids() == (2,)  # group 1 is known gone: only group 2 is left to delete
    m.save()
    assert not (gdir / "group_002.json").exists() and not (gdir / "group_001.json").exists()
    assert [g.id for g in DiskGroupRepository(tmp_path).load("register", "s1").groups] == [0]
