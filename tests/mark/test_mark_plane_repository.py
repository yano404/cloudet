from __future__ import annotations

import numpy as np
import pytest

import cloudet.data.mark_planes.reader as plane_reader
import cloudet.data.mark_planes.storage as store
import cloudet.mark.plane_repository as repository
from cloudet.core.picking import PickParams
from cloudet.data.formats import MARK_PLANE
from cloudet.data.manifest import SourceInfo
from cloudet.data.mark_planes.fits import load_plane_fit
from cloudet.data.osfiles import is_os_junk
from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel, ScanDoc, fingerprint
from cloudet.mark.sticker_table import sticker_table
from tests.support.mark_model_testbed import fit_record, plane_region
from tests.support.project_records import (
    InMemoryRepository, load_plane_docs, load_scan_docs, read_project_json, save_plane, write_project_record,
)


def test_disk_repository_roundtrip(tmp_path):
    points = np.random.default_rng(0).normal(size=(50, 3))
    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: points)
    assert repo.load("s1").planes == ()
    m = ProjectModel(repo)
    m.open_scan("s1")
    g0 = m.add_plane(np.arange(10), coarse_plane=[0, 0, 1, 0], clicked=[0, 0, 0])
    m.add_plane(np.arange(10, 30), name="wall")
    m.save()
    loaded = repo.load("s1").planes
    assert [g.name for g in loaded] == ["p0", "wall"]
    assert fingerprint(loaded) == m.doc().disk_fp
    m.delete_planes([g0])
    m.save()
    assert [g.name for g in repo.load("s1").planes] == ["wall"]
    assert not list((tmp_path / "scans" / "s1" / "planes").glob("plane_000*"))


def test_rejects_out_of_range_indices(tmp_path):
    """Disk repository rejects out of range indices."""
    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: np.zeros((5, 3)))
    with pytest.raises(ValueError):
        repo.save("s1", [plane_region(0, n=10)])
    assert not (tmp_path / "scans" / "s1" / "planes").exists()


def write_saved_groups(tmp_path, n_groups=3):
    points = np.random.default_rng(0).normal(size=(60, 3))
    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    for k in range(n_groups):
        m.add_plane(np.arange(10 * k, 10 * k + 10))
    m.save()
    return points, tmp_path / "scans" / "s1" / "planes"


def test_edit_reads_plane_indices_without_buffering_attachment_bytes(tmp_path, monkeypatch):
    points, folder = write_saved_groups(tmp_path, n_groups=1)
    repo = DiskPlaneRepository(tmp_path, points_for=lambda _scan: points)
    path = folder / "plane_000_s1_indices.npy"
    original = plane_reader.read_bytes

    def read_other_inputs(source):
        assert source != path
        return original(source)

    monkeypatch.setattr(plane_reader, "read_bytes", read_other_inputs)
    loaded, = repo.load("s1").planes
    np.testing.assert_array_equal(loaded.indices, np.arange(10))

    np.save(path, np.arange(10) - 1)
    damaged = repo.load("s1")
    assert not damaged.planes
    assert "plane 0: vertex rows outside" in damaged.unreadable[0]


def test_preview_reloads_after_rename(tmp_path, monkeypatch):
    points, _ = write_saved_groups(tmp_path, n_groups=1)
    writer = DiskPlaneRepository(tmp_path, points_for=lambda _scan: points)
    model = ProjectModel(writer)
    model.open_scan("s1")
    original = repository.scan_plane_files
    scans = []

    def read_then_save(folder, *, editable=False):
        version = original(folder, editable=editable)
        if editable:
            scans.append(folder)
            if len(scans) == 1:
                model.update_plane(0, name="renamed")
                model.save()
        return version

    monkeypatch.setattr(repository, "scan_plane_files", read_then_save)
    reader = DiskPlaneRepository(tmp_path)

    assert [plane.name for plane in reader.peek("s1")] == ["p0"]
    assert [plane.name for plane in reader.peek("s1")] == ["renamed"]
    assert [plane.name for plane in reader.peek("s1")] == ["renamed"]
    assert scans == [reader.folder("s1")] * 2


def file_snapshot(gdir):
    return {p.name: p.read_bytes() for p in sorted(gdir.iterdir())}


def attached_file(gdir, gid, key="indices_file"):
    """The file group ``gid``'s json names under ``key``."""
    return gdir / read_project_json(gdir / f"plane_{gid:03d}.json")[key]


def test_save_keeps_unreadable_group(tmp_path):
    """Unreadable group survives saving the scan."""
    points, gdir = write_saved_groups(tmp_path)
    attached_file(gdir, 1).unlink()  # lost
    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    assert m.doc().ids == (0, 2)
    assert set(m.doc().unreadable) == {1} and "indices" in m.doc().unreadable[1]
    assert [s.id for s in m.summaries("s1")] == [0, 2]  # previews agree with load

    m.update_plane(0, name="edited")
    m.save()
    assert (gdir / "plane_001.json").exists() and attached_file(gdir, 1, "ply_file").exists()

    assert m.add_plane(np.arange(5)) == 3  # the unreadable id is not reused
    m.delete_planes([2])
    m.save()
    assert not list(gdir.glob("plane_002*"))
    assert (gdir / "plane_001.json").exists()


def test_corrupt_json_keeps_other_groups(tmp_path):
    """Corrupt group json does not hide the other groups."""
    points, gdir = write_saved_groups(tmp_path)
    (gdir / "plane_007.json").write_text("{ not json", encoding="utf-8")
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1, 2)
    assert set(m.doc().unreadable) == {7}
    m.update_plane(1, name="x")
    m.save()
    assert (gdir / "plane_007.json").read_text(encoding="utf-8") == "{ not json"


def test_save_removes_only_deleted_groups():
    """Save deletes only groups deleted in the session."""
    calls = []

    class Recording(InMemoryRepository):
        def save(self, sid, groups, *, delete=()):
            calls.append(sorted(delete))
            super().save(sid, groups, delete=delete)

    m = ProjectModel(Recording({"a": (plane_region(0), plane_region(1), plane_region(2))}))
    m.open_scan("a")
    m.delete_planes([1])
    new = m.add_plane(np.arange(3))
    m.delete_planes([new])  # never on disk: nothing to delete
    m.save()
    m.delete_planes([2])
    m.save()
    assert calls == [[1], [2]]


def test_failed_save_keeps_files(tmp_path, monkeypatch):
    """Failed save leaves the files as they were."""
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    for gid in (0, 1, 2):
        m.update_plane(gid, indices=np.arange(gid, gid + 20))
    m.delete_planes([2])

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


def test_partial_entity_keeps_group_whole(tmp_path):
    """Group with an entity that cannot be read is kept whole."""
    points, gdir = write_saved_groups(tmp_path, n_groups=2)
    doc = read_project_json(gdir / "plane_000.json")
    doc["fit"] = {"plane": {"axis": "invalid format"}}
    write_project_record(gdir / "plane_000.json", MARK_PLANE, doc)
    before = file_snapshot(gdir)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (1,)
    assert "plane record" in m.doc().unreadable[0]
    m.update_plane(1, name="renamed")
    m.save()
    after = file_snapshot(gdir)
    assert {k: v for k, v in after.items() if k.startswith("plane_000")} == {
        k: v for k, v in before.items() if k.startswith("plane_000")
    }


def test_save_rewrites_only_edited_groups(tmp_path):
    """Saving rewrites only the groups that changed."""
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_plane(1, name="renamed")
    m.save()
    after = file_snapshot(gdir)
    for name, data in before.items():
        if not name.startswith("plane_001") and not is_os_junk(gdir / name):
            assert after[name] == data, name
    assert after["plane_001.json"] != before["plane_001.json"]


def test_save_keeps_unowned_files(tmp_path):
    """Files cloudet does not own survive saving."""
    points, gdir = write_saved_groups(tmp_path)
    foreign = {"plane_000.json.bak": b"backup", "plane_001_notes.txt": b"notes", "README": b"x"}
    for name, data in foreign.items():
        (gdir / name).write_bytes(data)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_plane(0, name="edited")
    m.delete_planes([1])
    m.save()
    for name, data in foreign.items():
        assert (gdir / name).read_bytes() == data, name
    assert not (gdir / "plane_001.json").exists()


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda gdir: (gdir / "plane_000.json").write_text("[]", encoding="utf-8"),
        lambda gdir: (gdir / "plane_000.json").write_text('{"plane_id": "zero"}', encoding="utf-8"),
        lambda gdir: attached_file(gdir, 0).write_bytes(b""),
        lambda gdir: attached_file(gdir, 0).write_bytes(b"\x93NUMPY garbage"),
    ],
    ids=["json-list", "json-bad-id", "indices-empty", "indices-garbage"],
)
def test_broken_groups_are_nonfatal(tmp_path, corrupt):
    """Any broken group is unreadable not fatal."""
    points, gdir = write_saved_groups(tmp_path)
    corrupt(gdir)
    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    assert m.doc().ids == (1, 2) and set(m.doc().unreadable) == {0}
    assert [s.id for s in repo.peek("s1")] == [1, 2]


def test_unreadable_highest_id_is_not_reused(tmp_path):
    points, gdir = write_saved_groups(tmp_path)
    lost = attached_file(gdir, 2)
    lost.unlink()
    g2 = {p.name: p.read_bytes() for p in gdir.glob("plane_002*")}
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1)
    assert m.add_plane(np.arange(5)) == 3
    m.save()
    assert {p.name: p.read_bytes() for p in gdir.glob("plane_002*")} == g2  # G2 untouched, still unreadable
    assert (gdir / "plane_003.json").exists()


def test_rejects_unreadable_group_ids():
    """Scandoc refuses ids of unreadable groups."""
    with pytest.raises(ValueError, match="unreadable"):
        ScanDoc.make([plane_region(1)], disk={}, unreadable={1: "broken"})


def test_readers_agree_on_group_ids(tmp_path, caplog):
    """Registration and markers skip the groups the GUI cannot read (no crash on a bad one).

    A group written without point indices is readable everywhere but not
    editable in the GUI, which keeps it untouched.

    Every reader agrees on which groups exist.
    """

    points, gdir = write_saved_groups(tmp_path)
    (gdir / "plane_000.json").write_text("[]", encoding="utf-8")
    doc = read_project_json(gdir / "plane_001.json")
    doc["fit"] = {"circles": [{"broken": True}]}
    write_project_record(gdir / "plane_001.json", MARK_PLANE, doc)
    doc2 = read_project_json(gdir / "plane_002.json")
    (gdir / doc2["indices_file"]).unlink()  # written without point indices
    doc2["indices_file"] = None
    write_project_record(gdir / "plane_002.json", MARK_PLANE, doc2)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == () and set(m.doc().unreadable) == {0, 1, 2}
    assert "cannot be edited" in m.doc().unreadable[2]
    assert [d["plane_id"] for d in load_scan_docs(tmp_path, "s1")] == [2]
    assert [d["plane_id"] for d in load_plane_docs(tmp_path / "scans" / "s1")] == [2]
    assert "plane 0" in caplog.text and "plane 1" in caplog.text


def test_inlier_positions_match_lookup(tmp_path):
    """load_plane_fit maps saved inliers to group positions exactly as the dict lookup did.

    Inlier positions match the reference lookup.
    """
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
        fit = {"plane": {"normal": [0.0, 0.0, 1.0], "d": 0.0,
                           "inlier_source": inl_ok}}
        save_plane(d, 0, "g", np.zeros((len(gidx), 3)), gidx, None, None, fit_summary=fit)
        got = load_plane_fit(d, 0, gidx)["plane"]
        want = reference(gidx, got["inlier_source"])
        assert want is not None and np.array_equal(got["inlier_local"], want)
        # an inlier outside the group: no local positions, as before
        bad = np.concatenate([got["inlier_source"], [int(gidx.max()) + 7]])
        with open(d / "planes" / "plane_000_s1_plane_indices.npy", "wb") as f:
            np.save(f, bad)
        got = load_plane_fit(d, 0, gidx)["plane"]
        assert reference(gidx, bad) is None and "inlier_local" not in got


def replace_fit_record(gdir, gid, fit):
    p = gdir / f"plane_{gid:03d}.json"
    doc = read_project_json(p)
    doc["fit"] = fit
    write_project_record(p, MARK_PLANE, doc)


@pytest.fixture
def project_with_a_flat_fit(tmp_path):
    points, groups = write_saved_groups(tmp_path, n_groups=2)
    replace_fit_record(groups, 0, {"normal": [0, 0, 1], "d": 0.5, "status": "ok"})
    record = groups / "plane_000.json"
    before = record.read_bytes()
    model = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")
    return model, record, before


def test_saves_changed_inlier_rows(project_with_a_flat_fit):
    model, record, _ = project_with_a_flat_fit
    fit = fit_record()
    fit["plane"]["inlier_local"] = np.array([0, 1, 2])
    model.update_plane(1, fit=fit)
    assert model.save()
    fit["plane"]["inlier_local"] = np.array([3, 4, 5])
    model.update_plane(1, fit=fit)
    assert model.save()
    saved = record.with_name("plane_001.json")
    entry = read_project_json(saved)["fit"]["plane"]
    np.testing.assert_array_equal(np.load(saved.parent / entry["inlier_indices_file"], allow_pickle=False), [13, 14, 15])


def test_save_refuses_negative_inliers(project_with_a_flat_fit):
    model, record, _ = project_with_a_flat_fit
    before = file_snapshot(record.parent)
    fit = fit_record()
    fit["plane"]["inlier_source"] = [-1, 11, 12]

    with pytest.raises(IndexError, match="nonnegative"):
        model.update_plane(1, fit=fit)
        model.save()

    assert file_snapshot(record.parent) == before


def test_read_refuses_negative_inliers(project_with_a_flat_fit):
    model, record, _ = project_with_a_flat_fit
    fit = fit_record()
    fit["plane"]["inlier_local"] = [0, 1, 2]
    model.update_plane(1, fit=fit)
    model.save()
    plane = read_project_json(record.with_name("plane_001.json"))
    attachment = record.parent / plane["fit"]["plane"]["inlier_indices_file"]
    np.save(attachment, [-1, 11, 12])

    with pytest.raises(IndexError, match="nonnegative"):
        load_plane_fit(record.parent.parent, 1)


def test_a_flat_fit_cannot_be_edited(project_with_a_flat_fit):
    model, _, _ = project_with_a_flat_fit
    assert model.doc().ids == (1,) and "one plane" in model.doc().unreadable[0]


def test_another_save_preserves_flat_fit(tmp_path, project_with_a_flat_fit):
    """Saving another group preserves the flat fit."""
    model, record, before = project_with_a_flat_fit
    model.update_plane(1, name="renamed")
    model.save()
    assert record.read_bytes() == before
    assert 0 not in [doc["plane_id"] for doc in load_scan_docs(tmp_path, "s1")]


def test_save_preserves_similar_filenames(tmp_path):
    """Files near cloudet names survive saving a fitted group."""
    points, gdir = write_saved_groups(tmp_path, n_groups=2)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_plane(1, fit=fit_record(1))
    m.save()
    keep = {"plane_001_p0_backup_indices.npy": b"mine", "plane_00.json": (gdir / "plane_000.json").read_bytes(),
            "plane_01.json": b"{}"}
    for name, data in keep.items():
        (gdir / name).write_bytes(data)
    m = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")  # group_00.json is not a second group 0
    assert m.doc().ids == (0, 1)
    m.update_plane(1, name="renamed")
    m.delete_planes([0])
    m.save()
    for name, data in keep.items():
        assert (gdir / name).read_bytes() == data, name


def test_source_read_precedes_group_write(tmp_path):
    """Save reads the source before touching groups."""
    points, gdir = write_saved_groups(tmp_path)
    before = file_snapshot(gdir)

    def moved(sid):
        raise FileNotFoundError("the PLY was moved")

    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: points, source_for=moved,
                               detection_for=lambda: None)
    m = ProjectModel(repo)
    m.open_scan("s1")
    m.delete_planes([2])
    with pytest.raises(FileNotFoundError):
        m.save()
    assert file_snapshot(gdir) == before and m.is_dirty()


def test_late_manifest_failure_keeps_save(tmp_path, monkeypatch, caplog):
    """Manifest failure after the swap does not fail the save."""
    points, gdir = write_saved_groups(tmp_path)
    repo = DiskPlaneRepository(tmp_path, points_for=lambda sid: points,
                               source_for=lambda sid: SourceInfo(path="x.ply", n_points=len(points)),
                               detection_for=PickParams)

    def broken(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr(repository, "save_manifest", broken)
    m = ProjectModel(repo)
    m.open_scan("s1")
    m.delete_planes([2])
    assert m.save() is True and not m.is_dirty()
    assert not (gdir / "plane_002.json").exists()
    assert "manifest.json could not be written" in caplog.text


def test_table_reports_unreadable_group(tmp_path):
    """Marker table reports groups it cannot read."""
    points, gdir = write_saved_groups(tmp_path)
    (gdir / "plane_001.json").write_text("[]", encoding="utf-8")
    _rows, merged = sticker_table(tmp_path, ["s1"])
    # said, and the scan's stickers in markers.json kept as they are (a group not read removes nothing)
    assert any("s1: plane 1 cannot be read" in w and "kept as they are" in w for w in merged.warnings), merged.warnings


def test_unreadable_cylinder_is_retained(tmp_path):
    """Plane with cylinder data is kept unreadable."""
    points, folder = write_saved_groups(tmp_path, n_groups=1)
    path = folder / "plane_000.json"
    record = read_project_json(path)
    record["fit"] = {"cylinders": [{"axis": "old format"}]}
    write_project_record(path, MARK_PLANE, record)
    before = file_snapshot(folder)

    model = ProjectModel(DiskPlaneRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")

    assert set(model.doc().unreadable) == {0}
    assert file_snapshot(folder) == before
