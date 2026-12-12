from __future__ import annotations

import json
import numpy as np
import pytest
from cloudet.mark.group_model import DiskGroupRepository, ProjectModel, ScanDoc, fingerprint
from support import InMemoryRepository
from support import read_project_json
from mark_model_testbed import fit_record, group


def test_disk_repository_roundtrip(tmp_path):
    points = np.random.default_rng(0).normal(size=(50, 3))
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    assert repo.load("s1").groups == ()
    m = ProjectModel(repo)
    m.open_scan("s1")
    g0 = m.add_group(np.arange(10), coarse_plane=[0, 0, 1, 0], clicked=[0, 0, 0])
    m.add_group(np.arange(10, 30), name="wall")
    m.save()
    loaded = repo.load("s1").groups
    assert [g.name for g in loaded] == ["G0", "wall"]
    assert fingerprint(loaded) == m.doc().disk_fp
    m.delete_groups([g0])
    m.save()
    assert [g.name for g in repo.load("s1").groups] == ["wall"]
    assert not list((tmp_path / "scans" / "s1" / "groups").glob("group_000*"))


def test_disk_repository_rejects_out_of_range_indices(tmp_path):
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: np.zeros((5, 3)))
    with pytest.raises(ValueError):
        repo.save("s1", [group(0, n=10)])
    assert not (tmp_path / "scans" / "s1" / "groups").exists()


def write_saved_groups(tmp_path, n_groups=3):
    points = np.random.default_rng(0).normal(size=(60, 3))
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    for k in range(n_groups):
        m.add_group(np.arange(10 * k, 10 * k + 10))
    m.save()
    return points, tmp_path / "scans" / "s1" / "groups"


def file_snapshot(gdir):
    return {p.name: p.read_bytes() for p in sorted(gdir.iterdir())}


def attached_file(gdir, gid, key="indices_file"):
    """The file group ``gid``'s json names under ``key``."""
    import json

    return gdir / read_project_json(gdir / f"group_{gid:03d}.json")[key]


def test_unreadable_group_survives_saving_the_scan(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    attached_file(gdir, 1).unlink()  # lost
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    assert m.doc().ids == (0, 2)
    assert set(m.doc().unreadable) == {1} and "indices" in m.doc().unreadable[1]
    assert [s.id for s in m.summaries("s1")] == [0, 2]  # previews agree with load

    m.update_group(0, name="edited")
    m.save()
    assert (gdir / "group_001.json").exists() and attached_file(gdir, 1, "ply_file").exists()

    assert m.add_group(np.arange(5)) == 3  # the unreadable id is not reused
    m.delete_groups([2])
    m.save()
    assert not list(gdir.glob("group_002*"))
    assert (gdir / "group_001.json").exists()


def test_corrupt_group_json_does_not_hide_the_other_groups(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    (gdir / "group_007.json").write_text("{ not json", encoding="utf-8")
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1, 2)
    assert set(m.doc().unreadable) == {7}
    m.update_group(1, name="x")
    m.save()
    assert (gdir / "group_007.json").read_text(encoding="utf-8") == "{ not json"


def test_save_deletes_only_groups_deleted_in_the_session():
    calls = []

    class Recording(InMemoryRepository):
        def save(self, sid, groups, *, delete=()):
            calls.append(sorted(delete))
            super().save(sid, groups, delete=delete)

    m = ProjectModel(Recording({"a": (group(0), group(1), group(2))}))
    m.open_scan("a")
    m.delete_groups([1])
    new = m.add_group(np.arange(3))
    m.delete_groups([new])  # never on disk: nothing to delete
    m.save()
    m.delete_groups([2])
    m.save()
    assert calls == [[1], [2]]


def test_failed_save_leaves_the_files_as_they_were(tmp_path, monkeypatch):
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    for gid in (0, 1, 2):
        m.update_group(gid, indices=np.arange(gid, gid + 20))
    m.delete_groups([2])

    import cloudet.data.group.storage as store

    real = store.write_ply_xyz
    n = {"calls": 0}

    def flaky(path, pts, *a, **k):
        n["calls"] += 1
        if n["calls"] == 2:
            raise OSError("disk full")
        return real(path, pts, *a, **k)

    monkeypatch.setattr(store, "write_ply_xyz", flaky)
    with pytest.raises(OSError):
        m.save()
    assert file_snapshot(gdir) == before
    assert not [p for p in gdir.parent.rglob("*") if "staging" in p.name or p.suffix == ".tmp"]
    assert m.is_dirty()


def test_group_with_an_entity_that_cannot_be_read_is_kept_whole(tmp_path):
    import json

    points, gdir = write_saved_groups(tmp_path, n_groups=2)
    doc = read_project_json(gdir / "group_000.json")
    doc["fit"] = {"planes": [{"axis": "invalid format"}]}
    (gdir / "group_000.json").write_text(json.dumps(doc), encoding="utf-8")
    before = file_snapshot(gdir)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (1,)
    assert "planes" in m.doc().unreadable[0]
    m.update_group(1, name="renamed")
    m.save()
    after = file_snapshot(gdir)
    assert {k: v for k, v in after.items() if k.startswith("group_000")} == {
        k: v for k, v in before.items() if k.startswith("group_000")
    }


def test_saving_rewrites_only_the_groups_that_changed(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(1, name="renamed")
    m.save()
    after = file_snapshot(gdir)
    for name, data in before.items():
        if not name.startswith("group_001"):
            assert after[name] == data, name
    assert after["group_001.json"] != before["group_001.json"]


def test_files_cloudet_does_not_own_survive_saving(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    foreign = {"group_000.json.bak": b"backup", "group_001_notes.txt": b"notes", "README": b"x"}
    for name, data in foreign.items():
        (gdir / name).write_bytes(data)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(0, name="edited")
    m.delete_groups([1])
    m.save()
    for name, data in foreign.items():
        assert (gdir / name).read_bytes() == data, name
    assert not (gdir / "group_001.json").exists()


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda gdir: (gdir / "group_000.json").write_text("[]", encoding="utf-8"),
        lambda gdir: (gdir / "group_000.json").write_text('{"group_id": "zero"}', encoding="utf-8"),
        lambda gdir: attached_file(gdir, 0).write_bytes(b""),
        lambda gdir: attached_file(gdir, 0).write_bytes(b"\x93NUMPY garbage"),
    ],
    ids=["json-list", "json-bad-id", "indices-empty", "indices-garbage"],
)
def test_any_broken_group_is_unreadable_not_fatal(tmp_path, corrupt):
    points, gdir = write_saved_groups(tmp_path)
    corrupt(gdir)
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    assert m.doc().ids == (1, 2) and set(m.doc().unreadable) == {0}
    assert [s.id for s in repo.peek("s1")] == [1, 2]


def test_save_interrupted_between_the_two_renames_is_recovered_on_read(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)
    gdir.rename(gdir.parent / ".groups-old")  # what a crash between the renames leaves
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1, 2)
    assert file_snapshot(gdir) == before


def test_unreadable_highest_id_is_not_reused(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    lost = attached_file(gdir, 2)
    lost.unlink()
    g2 = {p.name: p.read_bytes() for p in gdir.glob("group_002*")}
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1)
    assert m.add_group(np.arange(5)) == 3
    m.save()
    assert {p.name: p.read_bytes() for p in gdir.glob("group_002*")} == g2  # G2 untouched, still unreadable
    assert (gdir / "group_003.json").exists()


def test_scandoc_refuses_ids_of_unreadable_groups():
    with pytest.raises(ValueError, match="unreadable"):
        ScanDoc.make([group(1)], disk={}, unreadable={1: "broken"})


def test_every_reader_agrees_on_which_groups_exist(tmp_path, caplog):
    """Registration and markers skip the groups the GUI cannot read (no crash on a bad one).

    A group written without point indices is readable everywhere but not
    editable in the GUI, which keeps it untouched.
    """
    import json

    from support import load_group_docs
    from support import load_scan_docs

    points, gdir = write_saved_groups(tmp_path)
    (gdir / "group_000.json").write_text("[]", encoding="utf-8")
    doc = read_project_json(gdir / "group_001.json")
    doc["fit"] = {"circles": [{"broken": True}]}
    (gdir / "group_001.json").write_text(json.dumps(doc), encoding="utf-8")
    doc2 = read_project_json(gdir / "group_002.json")
    (gdir / doc2["indices_file"]).unlink()  # written without point indices
    doc2["indices_file"] = None
    (gdir / "group_002.json").write_text(json.dumps(doc2), encoding="utf-8")
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == () and set(m.doc().unreadable) == {0, 1, 2}
    assert "not editable" in m.doc().unreadable[2]
    assert [d["group_id"] for d in load_scan_docs(tmp_path, "s1")] == [2]
    assert [d["group_id"] for d in load_group_docs(tmp_path / "scans" / "s1")] == [2]
    assert "group 0" in caplog.text and "group 1" in caplog.text


def test_inlier_positions_match_the_reference_lookup(tmp_path):
    """load_group_fit maps saved inliers to group positions exactly as the dict lookup did."""
    from cloudet.data.group.fits import load_group_fit
    from support import save_group

    rng = np.random.default_rng(4)

    def reference(gidx, src):
        lookup = {int(v): i for i, v in enumerate(gidx)}
        local = np.array([lookup[int(s)] for s in src if int(s) in lookup], dtype=np.int64)
        return local if len(local) == len(src) else None

    cases = [
        rng.permutation(5000)[:3000],  # unsorted, unique
        np.sort(rng.choice(10**7, 4000, replace=False)),  # sorted, sparse
        np.concatenate([np.arange(100), np.arange(50, 80)]),  # repeated values
    ]
    for k, gidx in enumerate(cases):
        d = tmp_path / f"p{k}"
        inl_ok = rng.choice(gidx, size=min(500, len(gidx)), replace=False)
        fit = {"planes": [{"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.0,
                           "inlier_source": inl_ok}]}
        save_group(d, 0, "g", np.zeros((len(gidx), 3)), gidx, None, None, fit_summary=fit)
        got = load_group_fit(d, 0, gidx)["planes"][0]
        want = reference(gidx, got["inlier_source"])
        assert want is not None and np.array_equal(got["inlier_local"], want)
        # an inlier outside the group: no local positions, as before
        bad = np.concatenate([got["inlier_source"], [int(gidx.max()) + 7]])
        with open(d / "groups" / "group_000_s1_p0_indices.npy", "wb") as f:
            np.save(f, bad)
        got = load_group_fit(d, 0, gidx)["planes"][0]
        assert reference(gidx, bad) is None and "inlier_local" not in got


def replace_fit_record(gdir, gid, fit):
    import json

    p = gdir / f"group_{gid:03d}.json"
    doc = read_project_json(p)
    doc["fit"] = fit
    p.write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def project_with_a_flat_fit(tmp_path):
    points, groups = write_saved_groups(tmp_path, n_groups=2)
    replace_fit_record(groups, 0, {"normal": [0, 0, 1], "d": 0.5, "status": "ok"})
    record = groups / "group_000.json"
    before = record.read_bytes()
    model = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")
    return model, record, before


def test_a_flat_fit_cannot_be_edited(project_with_a_flat_fit):
    model, _, _ = project_with_a_flat_fit
    assert model.doc().ids == (1,) and "not editable" in model.doc().unreadable[0]


def test_saving_another_group_preserves_the_flat_fit(tmp_path, project_with_a_flat_fit):
    from support import load_scan_docs

    model, record, before = project_with_a_flat_fit
    model.update_group(1, name="renamed")
    model.save()
    assert record.read_bytes() == before
    assert 0 in [doc["group_id"] for doc in load_scan_docs(tmp_path, "s1")]


def test_unchanged_groups_keep_their_files(tmp_path):
    """Saving rewrites only changed groups: the others keep the very same files (inodes)."""
    points, gdir = write_saved_groups(tmp_path)
    inodes = {p.name: p.stat().st_ino for p in gdir.iterdir() if not p.name.startswith("group_001")}
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(1, name="renamed")
    m.save()
    assert {n: (gdir / n).stat().st_ino for n in inodes} == inodes


def test_files_near_cloudet_names_survive_saving_a_fitted_group(tmp_path):
    points, gdir = write_saved_groups(tmp_path, n_groups=2)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(1, fit=fit_record(1))
    m.save()
    keep = {"group_001_p0_backup_indices.npy": b"mine", "group_00.json": (gdir / "group_000.json").read_bytes(),
            "group_01.json": b"{}"}
    for name, data in keep.items():
        (gdir / name).write_bytes(data)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")  # group_00.json is not a second group 0
    assert m.doc().ids == (0, 1)
    m.update_group(1, name="renamed")
    m.delete_groups([0])
    m.save()
    for name, data in keep.items():
        assert (gdir / name).read_bytes() == data, name


def test_save_reads_the_source_before_touching_groups(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)

    def moved(sid):
        raise FileNotFoundError("the PLY was moved")

    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points, source_for=moved,
                               detection_for=lambda: None)
    m = ProjectModel(repo)
    m.open_scan("s1")
    m.delete_groups([2])
    with pytest.raises(FileNotFoundError):
        m.save()
    assert file_snapshot(gdir) == before and m.is_dirty()


def test_manifest_failure_after_the_swap_does_not_fail_the_save(tmp_path, monkeypatch, caplog):
    import cloudet.mark.group_repository as repository
    from cloudet.core.picking import PickParams
    from cloudet.data.manifest import SourceInfo

    points, gdir = write_saved_groups(tmp_path)
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points,
                               source_for=lambda sid: SourceInfo(path="x.ply", n_points=len(points)),
                               detection_for=PickParams)

    def broken(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr(repository, "save_manifest", broken)
    m = ProjectModel(repo)
    m.open_scan("s1")
    m.delete_groups([2])
    assert m.save() is True and not m.is_dirty()
    assert not (gdir / "group_002.json").exists()
    assert "manifest.json could not be written" in caplog.text


def test_marker_table_reports_groups_it_cannot_read(tmp_path):
    from cloudet.mark.sticker_table import sticker_table

    points, gdir = write_saved_groups(tmp_path)
    (gdir / "group_001.json").write_text("[]", encoding="utf-8")
    _rows, merged = sticker_table(tmp_path, ["s1"])
    # said, and the scan's stickers in markers.json kept as they are (a group not read removes nothing)
    assert any("s1: group 1 cannot be read" in w and "kept as they are" in w for w in merged.warnings), merged.warnings


def test_open_ignores_saved_cylinder_without_rewriting_group(tmp_path):
    points, folder = write_saved_groups(tmp_path, n_groups=1)
    path = folder / "group_000.json"
    record = read_project_json(path)
    record["fit"] = {"cylinders": [{"axis": "old format"}]}
    path.write_text(json.dumps(record), encoding="utf-8")
    before = file_snapshot(folder)

    model = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")

    assert model.doc().ids == (0,)
    assert "cylinders" not in (model.doc().group(0).fit or {})
    assert file_snapshot(folder) == before
