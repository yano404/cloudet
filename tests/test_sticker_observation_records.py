from __future__ import annotations

import json
import numpy as np
import pytest
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.scans import Scan, ScanSet
from cloudet.register.adjust import AdjustOptions, adjust
from support import read_project_json
from cloudet.data.markers import parse_markers_text
from cloudet.core.se3 import apply, make_transform, so3_exp


def sticker_observation(scan="scan_1", marker="S001", face=(4.0, 5.0, 6.0), h=0.2, **kw):
    """A version 3 sticker observation: xyz = face_xyz + h_dot · normal."""
    return Observation(scan, marker, (face[0], face[1], face[2] + h), kind="sticker", normal=(0.0, 0.0, 1.0),
                       offset_mm=h, face_xyz=face, offset_n=kw.pop("offset_n", 800),
                       offset_sigma_mm=kw.pop("offset_sigma_mm", 0.002), **kw)


def test_observation_schema_roundtrip(tmp_path):
    obs = [Observation("scan_1", "T1", (1.0, 2.0, 3.0)),
           sticker_observation(sigma_mm=0.05, fit_sigma_mm=0.012)]
    save_markers(tmp_path, MarkerSet(obs, sigma_mm=0.02))
    doc = read_project_json(tmp_path / "registration" / "markers.json")
    assert doc["version"] == 3 and "class" not in doc["observations"][0]
    assert doc["observations"][1] == {
        "scan": "scan_1", "marker": "S001", "xyz": [4.0, 5.0, 6.2], "sigma_mm": 0.05, "class": "sticker",
        "normal": [0.0, 0.0, 1.0], "offset_mm": 0.2, "fit_sigma_mm": 0.012,
        "face_xyz": [4.0, 5.0, 6.0], "offset_n": 800, "offset_sigma_mm": 0.002,
    }
    back = load_markers(tmp_path)
    assert back.observations == obs and back.classes() == ["cone", "sticker"]


def test_a_sticker_xyz_must_be_its_face_point_plus_the_dot_height(tmp_path):
    """face_xyz, normal and offset_mm rebuild xyz. Writing a sticker where they
    disagree is refused; reading one keeps the rest of the file usable and
    reads that sticker as not used, with a note."""
    from cloudet.data.markers import markers_path

    bad = Observation("scan_1", "S001", (4.0, 5.0, 6.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.2,
                      face_xyz=(4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="S001.*xyz.*face_xyz"):
        save_markers(tmp_path, MarkerSet([bad]))
    assert not markers_path(tmp_path).exists()
    save_markers(tmp_path, MarkerSet([sticker_observation(), sticker_observation(marker="S002", face=(9.0, 9.0, 9.0))]))
    doc = read_project_json(markers_path(tmp_path))
    doc["observations"][1]["xyz"][2] += 0.1                       # edited by hand
    markers_path(tmp_path).write_text(json.dumps(doc))
    ok, edited = load_markers(tmp_path).observations
    assert ok.use and ok == sticker_observation()
    assert not edited.use and "xyz is not face_xyz + offset_mm * normal" in edited.note
    with pytest.raises(ValueError, match="offset_n"):
        sticker_observation(offset_n=-1)
    with pytest.raises(ValueError, match="offset_sigma_mm"):
        sticker_observation(offset_sigma_mm=-0.1)


def test_class_column_in_text_and_validation():
    rows = parse_markers_text("scan,marker,x,y,z,class\nscan_1,S1,0,0,0,Sticker\nscan_1,T1,1,1,1,\n")
    assert [o.kind for o in rows] == ["sticker", "cone"]
    with pytest.raises(ValueError, match="class"):
        Observation("scan_1", "X", (0, 0, 0), kind="Bad Name")
    with pytest.raises(ValueError, match="normal"):
        Observation("scan_1", "X", (0, 0, 0), normal=(0, 0, 0))


def test_sticker_class_gets_its_own_variance_factor():
    rng = np.random.default_rng(3)
    truth = {"s1": np.eye(4), "s2": make_transform(so3_exp([2e-4, -1e-4, 3e-4]), [0.3, -0.2, 0.1])}
    world = {f"T{k}": rng.uniform(-400, 400, 3) for k in range(6)}
    world |= {f"S{k}": rng.uniform(-600, 600, 3) for k in range(10)}
    obs = []
    for m, X in world.items():
        sticker = m.startswith("S")
        for s in ("s1", "s2"):
            noise = rng.normal(scale=0.1 if sticker else 0.02, size=3)
            x = apply(np.linalg.inv(truth[s]), X) + noise
            obs.append(Observation(s, m, tuple(x), kind="sticker" if sticker else "cone",
                                   sigma_mm=0.05 if sticker else None))
    scans = ScanSet([Scan("s1", "a.ply", fixed=True), Scan("s2", "b.ply")])
    res = adjust(scans, MarkerSet(obs, sigma_mm=0.02), options=AdjustOptions(variance_components=True))
    assert set(res.classes) == {"markers", "markers:sticker"}  # no edges: not reported
    assert res.classes["markers:sticker"].count == 20
    assert res.classes["markers:sticker"].weight_scale == pytest.approx(0.25, rel=0.6)  # (0.05/0.1)^2
    assert res.classes["markers"].weight_scale == pytest.approx(1.0, rel=0.6)
    assert {o.kind for o in res.observations} == {"cone", "sticker"}

    held = adjust(scans, MarkerSet(obs, sigma_mm=0.02), options=AdjustOptions(variance_components=True,
                  fixed_variance=("markers:sticker",)))
    assert held.classes["markers:sticker"].weight_scale == 1.0
    assert held.classes["markers:sticker"].variance_factor > 2.0
    # over-weighted stickers pull the pose; the cones absorb it
    assert held.classes["markers"].weight_scale < res.classes["markers"].weight_scale


def test_older_markers_are_read_in_memory_and_migrate_preserves_the_original(tmp_path):
    """Versions 1 and 2 stored a sticker at the black print's height (or at the
    face): there is no silver-dot point to convert to. Both kinds of
    migration retain those stickers as unused and keep the cones as they are."""
    from cloudet.data.schema import migrate_project
    from cloudet.data.markers import markers_path

    path = markers_path(tmp_path)
    path.parent.mkdir(parents=True)
    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]}))
    for version in (1, 2):
        path.write_text(json.dumps({"version": version, "observations": [
            {"scan": "a", "marker": "T1", "xyz": [1, 2, 3]},
            {"scan": "a", "marker": "S001", "xyz": [1, 2, 3.3], "class": "sticker", "normal": [0, 0, 1],
             "offset_mm": 0.3, "note": "mine"},
        ]}))
        original = path.read_bytes()
        before = load_markers(tmp_path)
        assert path.read_bytes() == original and not before.observations[1].use
        assert migrate_project(tmp_path, dry_run=True) == [str(path)]
        assert read_project_json(path)["version"] == version  # a dry run writes nothing
        assert migrate_project(tmp_path) == [str(path)]
        assert migrate_project(tmp_path) == []                       # converted once
        assert path.with_suffix(f".v{version}.bak.json").read_bytes() == original
        assert load_markers(tmp_path) == before
        cone, st = load_markers(tmp_path).observations
        assert cone.use and cone.xyz == (1.0, 2.0, 3.0)
        assert not st.use and st.xyz == (1.0, 2.0, 3.3)
        assert st.note == f"version {version} sticker: not at its silver dot; not used, export the stickers again (mine)"
        doc = read_project_json(path)
        doc["observations"][1]["use"] = True                 # set to use by hand
        path.write_text(json.dumps(doc))
        again = load_markers(tmp_path).observations[1]
        assert not again.use and again.note == st.note       # still unused; the note once
    # a version 3 sticker without its silver-dot point is not used either
    path.write_text(json.dumps({"version": 3, "observations": [
        {"scan": "a", "marker": "S002", "xyz": [1, 2, 3], "class": "sticker"}]}))
    assert not load_markers(tmp_path).observations[0].use


def test_migration_reads_groups_from_the_scan_folder(tmp_path):
    from cloudet.data.schema import migrate_project

    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]}))
    paths = [tmp_path / folder / "a" / "groups" / "group_000.json" for folder in ("scans", "measure")]
    old = json.dumps({"group_id": 0, "fit": {"planes": [
        {"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -2.0]}]}})
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_text(old)

    assert migrate_project(tmp_path) == [str(paths[0])]
    assert paths[1].read_text() == old
    assert migrate_project(tmp_path) == []


def test_cloudet_migrate_goes_on_past_a_file_it_cannot_read_and_names_it(tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.data.schema import MigrationError, migrate_project
    from cloudet.data.markers import markers_path

    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}, {"id": "b", "cloud": "b.ply"}]}))
    ga, gb = tmp_path / "scans" / "a" / "groups", tmp_path / "scans" / "b" / "groups"
    ga.mkdir(parents=True)
    gb.mkdir(parents=True)
    (ga / "group_000.json").write_text(json.dumps({"group_id": 0, "fit": {"planes": [
        {"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -2.0]}]}}))
    (gb / "group_000.json").write_text("{\n broken")
    mp = markers_path(tmp_path)
    mp.parent.mkdir()
    mp.write_text(json.dumps({"version": 2, "observations": [
        {"scan": "a", "marker": "S001", "xyz": [1, 2, 3.3], "class": "sticker"}]}))
    with pytest.raises(MigrationError) as e:
        migrate_project(tmp_path, dry_run=True)
    assert str(gb / "group_000.json") in e.value.errors[0] and len(e.value.changed) == 2
    assert main(["migrate", str(tmp_path)]) == 1
    out = capsys.readouterr()
    assert "updated 2 file(s)" in out.out and str(gb / "group_000.json") in out.err
    doc = read_project_json(mp)
    assert doc["version"] == 3 and doc["observations"][0]["use"] is False  # written on disk, not only on reading
    assert (gb / "group_000.json").read_text() == "{\n broken"


def test_cloudet_migrate_leaves_a_markers_file_of_the_wrong_shape_as_it_is(tmp_path):
    from cloudet.data.schema import MigrationError, migrate_project
    from cloudet.data.markers import markers_path

    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]}))
    mp = markers_path(tmp_path)
    mp.parent.mkdir()
    for bad in ({"version": 2, "observations": {"keep": "me"}}, {"version": 1, "observations": ["x"]}):
        mp.write_text(json.dumps(bad))
        before = mp.read_bytes()
        with pytest.raises(MigrationError, match="observations"):
            migrate_project(tmp_path)
        assert mp.read_bytes() == before
