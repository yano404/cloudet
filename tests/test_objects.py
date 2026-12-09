"""The objects layer (layout design 2026-12-01): objects → faces → sources, reference points, runs."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.register.assign import MarkFace
from cloudet.measure.pick_routing import PickInfo, add_pick, face_geom, route_pick
from cloudet.data.objects import Face, Obj, Objects, Source, load_objects, save_objects
from cloudet.register.plane_levels import level_proposals
from cloudet.data.rules import RuleValues
from cloudet.data.references import References, World, import_table, load_references, save_references
from cloudet.data.objects import to_json
from cloudet.data.input_versions import INPUTS, input_versions
from cloudet.data.solutions import check_solution, load_solutions, record_solution, save_solution
from support import read_project_json


def _square(name0: str, centre, u, v, n=4, size=200.0):
    """``n`` photogrammetry points on a square face: name0 + 1…n."""
    c, u, v = (np.asarray(x, float) for x in (centre, u, v))
    off = [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0.5), (0.5, 0)]
    return {f"{name0}{k + 1}": c + size / 2 * (a * u + b * v) for k, (a, b) in enumerate(off[:n])}


def _points():
    """BOX left (x = 0) and upstream (z = 0) faces, Block One downstream with two levels 24 mm apart (z = 1000 and
    1024; face numbers 1 and 2 as written), and the FRAME (written SQ)."""
    p = {}
    p.update(_square("ZBOXL1", (0, 0, 500), (0, 1, 0), (0, 0, 1)))
    p.update(_square("ZBOXU1", (300, 0, 0), (1, 0, 0), (0, 1, 0)))
    p.update(_square("ZBL1D1", (300, 0, 1000), (1, 0, 0), (0, 1, 0), n=5))
    p.update(_square("ZBL1D2", (300, 0, 1024), (1, 0, 0), (0, 1, 0), size=80.0))
    p.update(_square("ZFRD1", (900, 0, 2000), (1, 0, 0), (0, 1, 0)))
    return p


def _sample_objects(points):
    layouts = (
        ("B1", "Block", (("D", "end", "ZBL1D"),)),
        ("BOX", "Tracker", (("L", "left", "ZBOXL"), ("U", "upstream", "ZBOXU"))),
        ("FRAME", "Frame", (("D", "end", "ZFRD"),)),
    )
    objects = Objects(objects=[Obj(oid, label, faces=[
        Face(f"{oid}_{fid}", name, direction=fid, photo=tuple(p for p in points if p.startswith(prefix)))
        for fid, name, prefix in faces
    ]) for oid, label, faces in layouts])
    objects.proposals = list(level_proposals(objects, points, RuleValues()).values())
    return objects


def test_rename_move_and_the_file_keep_every_hand_made_change(tmp_path):
    objs = _sample_objects(_points())
    objs.rename_object("BOX", "BOX (beam tracker)", at="t1")
    objs.rename_face("BOX_L", "BOX left", at="t2")
    other = objs.add_object("chamber", at="t3")
    objs.move_face("FRAME_D", other.id, at="t4")
    objs.move_face("BOX_U", None, at="t5")
    face, added = add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(10)), {}, add_to="BOX_L"),
                           PickInfo("s1", np.arange(10)))
    assert added == 10
    assert [(e["op"], e["before"], e["after"]) for e in objs.edits] == [
        ("rename object", "Tracker", "BOX (beam tracker)"), ("rename face", "left", "BOX left"),
        ("add object", None, "chamber"), ("move face", "FRAME", "chamber"), ("move face", "BOX", None)]
    save_objects(tmp_path, objs)
    back = load_objects(tmp_path)
    assert back.edits == objs.edits and back.proposals == objs.proposals
    assert back.object("chamber").faces[0].id == "FRAME_D" and back.unassigned[0].id == "BOX_U"
    np.testing.assert_array_equal(back.face("BOX_L").picks("s1")[0].region, np.arange(10))
    assert read_project_json(tmp_path / "objects" / "objects.json")["version"] == 1


# ---------------------------------------------------------------------- Mark faces


# ---------------------------------------------------------------------- Measure's P


def _geoms(objs, pts):
    return {f.id: face_geom(f.id, np.array([pts[n] for n in f.photo])) for _o, f in objs.faces() if len(f.photo) >= 3}


def _plane_pick(scan, idx, centre, u, v, normal, size=100.0, photo=()):
    c, u, v = (np.asarray(x, float) for x in (centre, u, v))
    g = np.linspace(-size / 2, size / 2, 5)
    P = np.array([c + a * u + b * v for a in g for b in g])
    return PickInfo(scan, np.asarray(idx), tuple(photo), np.asarray(normal, float), P)


def test_where_a_p_goes_rules_1_to_4_and_the_notices():
    pts = _points()
    objs = _sample_objects(pts)
    geoms = _geoms(objs, pts)
    on_left = _plane_pick("s6", range(100), (0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    # 2: the stickers in the range
    r = route_pick(objs, _plane_pick("s6", range(5), (0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0),
                                     photo=("ZBOXL11", "ZBOXL12")), geoms)
    assert (r.face, r.rule) == ("BOX_L", 2) and not r.notices
    # 3: no sticker inside, but it lies on BOX_L within 3 mm and 2 mrad.
    r = route_pick(objs, _plane_pick("s7", range(5), (2.0, 50, 480), (0, 1, 0), (0, 0, 1), (1, 0, np.tan(.0019))), geoms)
    assert (r.face, r.rule) == ("BOX_L", 3)
    from cloudet.data.rules import RuleValues

    just_outside = _plane_pick("s7", range(5), (2.0, 50, 480), (0, 1, 0), (0, 0, 1), (1, 0, np.tan(.0021)))
    assert route_pick(objs, just_outside, geoms).rule == 4
    assert route_pick(objs, just_outside, geoms, values=RuleValues(same_plane_deg=20)).rule == 4
    assert route_pick(objs, just_outside, geoms, values=RuleValues(pick_angle_mrad=3)).rule == 3
    # … not 3 when 4 mm off, or 12° off, or beside it on the same plane
    assert route_pick(objs, _plane_pick("s7", [1], (4.0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0)), geoms).rule == 4
    tilt = np.array([1.0, 0.0, np.tan(np.radians(12))])
    assert route_pick(objs, _plane_pick("s7", [1], (0, 0, 500), (0, 1, 0), (0, 0, 1), tilt), geoms).rule == 4
    assert route_pick(objs, _plane_pick("s7", [1], (0, 0, 1500), (0, 1, 0), (0, 0, 1), (1, 0, 0)), geoms).rule == 4
    # 4: nothing → a new Unassigned face "face 1"; a second P overlapping it goes there by 3
    lone = _plane_pick("s7", range(50), (5000, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    r = route_pick(objs, lone, geoms)
    assert (r.face, r.rule) == (None, 4)
    face, n = add_pick(objs, r, lone)
    assert face.name == "face 1" and objs.owner(face.id) is None and n == 50
    geoms[face.id] = face_geom(face.id, lone.points)
    again = _plane_pick("s11", range(1000, 1020), (5010, 5, 1.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert route_pick(objs, again, geoms).face == face.id
    # 1: the selected face wins; 2 or 3 disagreeing are said, not followed
    r = route_pick(objs, _plane_pick("s6", [1], (0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0),
                                     photo=("ZBOXL11",)), geoms, add_to="BOX_U")
    assert (r.face, r.rule) == ("BOX_U", 1) and "BOX_L" in r.notices[0]
    r = route_pick(objs, on_left, geoms, add_to="FRAME_D")
    assert (r.face, r.rule) == ("FRAME_D", 1) and "overlaps BOX_L" in r.notices[0]
    assert not route_pick(objs, on_left, geoms, add_to="BOX_L").notices
    # stickers on two faces: not added, said (with a face selected: added there, said)
    two = _plane_pick("s6", [1], (0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0), photo=("ZBOXL11", "ZBOXU11"))
    r = route_pick(objs, two, geoms)
    assert r.rule == "refused" and r.face is None and "two faces" in r.why
    assert add_pick(objs, r, two) == (None, 0)
    r = route_pick(objs, two, geoms, add_to="BOX_L")
    assert r.face == "BOX_L" and "two faces" in r.notices[0]


def test_the_same_place_picked_again_is_a_union_no_point_counted_twice():
    objs = _sample_objects(_points())
    r = route_pick(objs, PickInfo("s6", np.arange(0, 100)), {}, add_to="BOX_L")
    f, n1 = add_pick(objs, r, PickInfo("s6", np.arange(0, 100)))
    _, n2 = add_pick(objs, r, PickInfo("s6", np.arange(50, 150)))  # half again
    _, n3 = add_pick(objs, r, PickInfo("s6", np.arange(0, 150)))  # all again
    _, n4 = add_pick(objs, r, PickInfo("s7", np.arange(0, 100)))  # another scan: its own source
    assert (n1, n2, n3, n4) == (100, 50, 0, 100)
    (s6,) = f.picks("s6")
    np.testing.assert_array_equal(s6.region, np.arange(150))
    assert [s.scan for s in f.sources] == ["s6", "s7"]


# ---------------------------------------------------------------------- reference points


def test_a_covariance_not_in_the_file_is_not_a_zero_one(tmp_path):
    table = "scan,marker,x,y,z,use,class,note\ns1,T1,1,2,3,true,cone,\ns2,T1,4,5,6,true,cone,\n"
    refs, checks = import_table(table, scans=["s1", "s2"])
    assert all(o.covariance is None for o in refs.point("T1").observations)
    assert [c.text for c in checks] == ["T1: no σ (its covariance is not in the file)"] * 2
    refs2, checks2 = import_table("id,x,y,z,sigma\nW1,1,2,3,0\nW2,1,2,3,0.5\n")  # no scan column: world positions
    w1, w2 = refs2.point("W1").world, refs2.point("W2").world
    assert w1.use == "none" and np.array_equal(w1.covariance, np.zeros((3, 3))) and not checks2
    assert np.allclose(w2.covariance, np.eye(3) * 0.25)
    refs.points.append(refs2.point("W1"))
    refs.set_world("T1", (7, 8, 9), at="t0")  # typed: covariance not given
    save_references(tmp_path, refs)
    back = load_references(tmp_path)
    assert back.point("T1").world.covariance is None
    assert np.array_equal(back.point("W1").world.covariance, np.zeros((3, 3)))
    assert all(o.covariance is None for o in back.point("T1").observations)
    doc = read_project_json(tmp_path / "objects" / "references.json")
    assert "covariance" not in doc["points"][0]["world"] and doc["points"][1]["world"]["covariance"] == [[0.0] * 3] * 3
    assert back.edits == [{"at": "t0", "op": "set world", "target": "T1", "before": None,
                           "after": {"xyz": [7.0, 8.0, 9.0], "use": "none"}}]
    with pytest.raises(ValueError):
        World((0, 0, 0), None, "uncertain")  # used with its uncertainty: needs one


def test_cones_import_csv_is_read_as_it_is_and_each_row_checked(tmp_path):
    text = ("scan,marker,x,y,z,use,class,note\n"
            "scan_1a,T1,-827.6270,133.5620,409.7990,true,cone,scan_1 → scan_1a\n"
            "scan_8,T1,1.0,2.0,3.0,true,cone,\n"
            "scan_8,T1,1.0,2.0,3.0,true,cone,\n"  # twice
            "scan_99,T2,1,2,3,true,cone,\n"  # unknown scan
            "scan_8,T3,1,abc,3,true,cone,\n"  # not a number
            "scan_8,T4,1,2,3,false,cone,\n")  # tied to nothing
    p = tmp_path / "cones_import.csv"
    p.write_text(text, encoding="utf-8")
    refs, checks = import_table(p, scans=["scan_1a", "scan_8"], known_ids={"T1", "T3"})
    assert [p.name for p in refs.points] == ["T1", "T4"]
    t1 = refs.point("T1")
    assert [o.scan for o in t1.observations] == ["scan_1a", "scan_8"] and t1.observations[0].xyz == (-827.627, 133.562, 409.799)
    assert t1.observations[0].source == "cones_import.csv:2" and t1.world is None
    assert refs.point("T4").observations[0].use is False
    errors = {c.row: c.text for c in checks if c.level == "error"}
    assert "twice" in errors[4] and "unknown scan" in errors[5] and "not a number" in errors[6]
    assert any(c.row == 7 and "tied to no marker" in c.text for c in checks)


# ---------------------------------------------------------------------- runs


def _run_project(tmp_path):
    (tmp_path / "registration" / "edges").mkdir(parents=True)
    (tmp_path / "registration" / "edges" / "index.json").write_text('{"pairs": []}')
    (tmp_path / "registration" / "edges" / "a__b.npz").write_bytes(b"x")
    (tmp_path / "registration" / "photogrammetry.json").write_text('{"points": []}')
    (tmp_path / "registration" / "photogrammetry_matches.json").write_text('{"pairs": []}')
    (tmp_path / "registration" / "markers.json").write_text('{"observations": [1]}')
    (tmp_path / "scans.json").write_text('{"scans": ["a", "b"]}')
    (tmp_path / "settings.json").write_text(json.dumps({"registration": {"voxel_mm": 5}, "view": {"a": 1}}))


def test_a_solution_knows_when_its_inputs_changed(tmp_path):
    _run_project(tmp_path)
    run = record_solution("r1", input_versions(tmp_path), note="first")
    save_solution(tmp_path, run)
    (back,) = load_solutions(tmp_path)
    assert check_solution(tmp_path, back)[0] is False
    with pytest.raises(FileExistsError):
        save_solution(tmp_path, run)
    # the same content written again, and the view's settings changed: the same inputs
    (tmp_path / "registration" / "markers.json").write_text('{"observations": [1]}')
    (tmp_path / "settings.json").write_text(json.dumps({"view": {"a": 2}, "registration": {"voxel_mm": 5}}, indent=2))
    assert not check_solution(tmp_path, back)[0]
    # each of the adjustment's inputs changed is seen
    for path, text in (("registration/markers.json", '{"observations": [1, 2]}'),
                       ("registration/photogrammetry_matches.json", '{"pairs": [1]}'),
                       ("scans.json", '{"scans": ["a"]}'),
                       ("registration/edges/a__b.npz", "y"),
                       ("settings.json", json.dumps({"registration": {"voxel_mm": 4}}))):
        old = (tmp_path / path).read_bytes()
        (tmp_path / path).write_text(text)
        stale, checks = check_solution(tmp_path, back)
        assert stale and [c.input for c in checks if c.status != "same"] == \
            [next(k for k, v in INPUTS.items()
                  if path.startswith(v))], path
        (tmp_path / path).write_bytes(old)
    assert not check_solution(tmp_path, back)[0]
    # a reference table appears, the photogrammetry goes, the settings cannot be read
    save_references(tmp_path, References())
    (tmp_path / "registration" / "photogrammetry.json").unlink()
    (tmp_path / "settings.json").write_text("{broken")
    st = {c.input: c.status for c in check_solution(tmp_path, back)[1]}
    assert (st["references"], st["photogrammetry"], st["settings"]) == ("new", "gone", "unreadable")
    with pytest.raises(ValueError):
        record_solution("r2", input_versions(tmp_path))  # an input not readable: no record
    (tmp_path / "settings.json").write_text("{}")
    other = record_solution("r2", input_versions(tmp_path), id="not this", version=99, created="nor this")
    save_solution(tmp_path, other)
    assert [r.id for r in load_solutions(tmp_path)] == ["r1", "r2"]  # side by side: no parent
    assert not check_solution(tmp_path, load_solutions(tmp_path)[1])[0]


def test_legacy_solutions_are_loaded_without_moving_the_originals(tmp_path):
    folder = tmp_path / "objects"
    old = folder / "runs" / "r0001.json"
    old.parent.mkdir(parents=True)
    names = folder / "run_names.json"
    record = b'{"version": 1, "id": "r0001", "created": "2026-12-01T00:00:00+00:00", "inputs": {}}'
    old.write_bytes(record)
    names.write_text('{"names": {"r0001": "base"}}')
    from cloudet.register.solution_store import solution_names

    assert [r.id for r in load_solutions(tmp_path)] == ["r0001"]
    assert solution_names(tmp_path) == {"r0001": "base"}
    assert old.read_bytes() == record
    assert not (folder / "solutions").exists()


def test_the_versions_are_those_read_not_those_at_the_end(tmp_path):
    """A run records the inputs as it read them: markers.json saved while it computed makes it stale."""
    _run_project(tmp_path)
    read = input_versions(tmp_path)  # the run reads its inputs …
    (tmp_path / "registration" / "markers.json").write_text('{"observations": [9]}')  # … Mark saves meanwhile
    run = record_solution("r1", read)  # … the run ends
    stale, checks = check_solution(tmp_path, run)
    assert stale and {c.input for c in checks if c.status == "changed"} == {"markers"}


# ---------------------------------------------------------------------- faces.json


def test_cloudet_objects_shows_a_project(tmp_path, capsys):
    """The CLI on a test project (no objects.json, no run record): it reads, prints and writes nothing."""
    import test_named_faces as tnf
    from cloudet.cli import main

    root = tnf._project(tmp_path)
    csv = tmp_path / "photo.csv"
    csv.write_text("name,x,y,z,sx,sy,sz\n" + "".join(f"{n},{x:.3f},{y:.3f},{z:.3f},0.1,0.1,0.1\n"
                                                    for n, (x, y, z) in _points().items()))
    def state():
        return {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()} | \
            {str(p): "dir" for p in root.rglob("*") if p.is_dir()}

    before = state()
    assert main(["objects", str(root), "--photogrammetry", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "== Objects › faces › sources" in out and "Objects: none saved" in out
    assert "Block One  [B1]" not in out and "faces.json" not in out
    assert "== Mark faces:" in out and "== Solutions" in out and "no solution record" in out
    assert state() == before  # no file written, changed or touched


# ---------------------------------------------------------------------- what the review found (dabb823)


def _with_regions():
    objs = _sample_objects(_points())
    for fid, r in (("BOX_L", np.arange(0, 10)), ("BOX_U", np.arange(500, 503))):
        add_pick(objs, route_pick(objs, PickInfo("s1", r), {}, add_to=fid), PickInfo("s1", r))
    return objs


def test_ids_are_unique_ignoring_case_and_regions_never_share_a_file(tmp_path):
    objs = _with_regions()
    a = objs.add_face(__import__("cloudet.data.objects", fromlist=["Face"]).Face("fj_U", "U"))
    b = objs.add_face(__import__("cloudet.data.objects", fromlist=["Face"]).Face("fj_u", "u"))
    assert (a.id, b.id) == ("fj_U", "fj_u_2")  # exFAT / APFS: one file name for both otherwise
    for f, r in ((a, np.arange(7)), (b, np.arange(100, 104))):
        add_pick(objs, route_pick(objs, PickInfo("s__1", r), {}, add_to=f.id), PickInfo("s__1", r))
    save_objects(tmp_path, objs)
    back = load_objects(tmp_path)
    for fid, r in (("BOX_L", np.arange(10)), ("BOX_U", np.arange(500, 503)), ("fj_U", np.arange(7)),
                   ("fj_u_2", np.arange(100, 104))):
        (src,) = back.face(fid).sources
        np.testing.assert_array_equal(src.region, r)
    objs.face("fj_u_2").id = "FJ_U"  # by hand: two ids differing in case only
    with pytest.raises(ValueError, match="ignoring case"):
        save_objects(tmp_path, objs)


def test_a_save_stopped_half_way_leaves_the_old_objects_and_their_regions(tmp_path, monkeypatch):
    objs = _with_regions()
    save_objects(tmp_path, objs)
    old = to_json(load_objects(tmp_path))
    for fid in ("BOX_L", "BOX_U"):  # both regions change
        add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(20, 30)), {}, add_to=fid), PickInfo("s1", np.arange(20, 30)))
    real, calls = np.save, []

    def failing(fh, a, *k, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(fh, a, *k, **kw)

    monkeypatch.setattr(np, "save", failing)
    with pytest.raises(OSError):
        save_objects(tmp_path, objs)
    monkeypatch.setattr(np, "save", real)
    assert to_json(load_objects(tmp_path)) == old  # the old file, with the regions it was written with
    save_objects(tmp_path, objs)  # done: the new one, the old regions removed
    assert len(list((tmp_path / "objects" / "picks").glob("*.npy"))) == 2
    np.testing.assert_array_equal(load_objects(tmp_path).face("BOX_U").sources[0].region,
                                  np.union1d(np.arange(500, 503), np.arange(20, 30)))
    # a region file not the one written (changed by hand): refused, not read as if it were
    f = next((tmp_path / "objects" / "picks").glob("*.npy"))
    real(f, np.arange(3))
    with pytest.raises(ValueError, match="not the one objects.json was written with"):
        load_objects(tmp_path)


def test_a_split_with_wrong_arguments_changes_nothing():
    from cloudet.data.objects import Face

    objs = _sample_objects(_points())
    objs.add_face(Face("B1_existing", "existing"), "B1")
    add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(5)), {}, add_to="B1_D"), PickInfo("s1", np.arange(5)))
    parts = objs.proposals[0]["parts"]
    before = to_json(objs)
    for kw in ({"names": ["only"]}, {"picks_to": 2}, {"picks_to": -1}, {"names": ["a", "a"]},
               {"names": ["existing", "x"]}):  # a name another face of Block One has
        with pytest.raises(ValueError):
            objs.split_face("B1_D", parts, **kw)
        assert to_json(objs) == before, kw


def test_undo_split_restores_the_original_face(tmp_path):
    objects = Objects()
    left = objects.add_object("Left")
    right = objects.add_object("Right")
    original = Face("top", "Top", direction="T", photo=("pic-a", "pic-b"),
                    sources=[Source("pick", "scan", region=np.array([1, 2, 8]))],
                    made={"by": "measured"}, assumed_error_mm=0.05, excluded_photo=("pic-b",))
    objects.add_face(original, left.id)
    parts = objects.split_face("top", [["pic-a"], ["pic-b"]])
    for part in parts:
        objects.move_face(part.id, right.id)
    save_objects(tmp_path, objects)
    loaded = load_objects(tmp_path)
    restored = loaded.undo_split("top")
    assert (loaded.owner("top").id, restored.made, restored.assumed_error_mm, restored.excluded_photo) == (
        left.id, original.made, original.assumed_error_mm, original.excluded_photo)
    np.testing.assert_array_equal(restored.sources[0].region, original.sources[0].region)


def test_undo_split_refuses_a_changed_pick(tmp_path):
    objects = Objects(unassigned=[Face("top", "Top", photo=("pic-a", "pic-b"),
                                      sources=[Source("pick", "scan", region=np.array([1, 2, 8]))])])
    first, second = objects.split_face("top", [["pic-a"], ["pic-b"]])
    first.sources = [Source("pick", "scan", region=np.array([9, 10, 11]))]
    save_objects(tmp_path, objects)
    loaded = load_objects(tmp_path)
    with pytest.raises(ValueError, match="sources changed"):
        loaded.undo_split("top")
    assert [face.id for face in loaded.unassigned] == [first.id, second.id]
    assert len(list((tmp_path / "objects" / "picks").glob("*.npy"))) == 2


def test_face_names_are_scoped_and_collisions_leave_the_project_intact(tmp_path):
    from cloudet.data.objects import Face

    objs = Objects()
    objs.add_object("Block One", oid="B1")
    objs.add_object("BOX", oid="BOX")
    b1 = objs.add_face(Face("D", "D"), "B1")
    box = objs.add_face(Face("D", "D"), "BOX")
    other = objs.add_face(Face("U", "U"), "BOX")
    detached = objs.add_face(Face("loose", "D"))
    assert b1.id != box.id and not objs.problems()
    before = to_json(objs)
    with pytest.raises(ValueError, match="Block One"):
        objs.add_face(Face("b1d2", "D"), "B1")
    with pytest.raises(ValueError, match="BOX"):
        objs.rename_face(other.id, "D")
    with pytest.raises(ValueError, match="BOX"):
        objs.move_face(b1.id, "BOX")
    with pytest.raises(ValueError, match="Unassigned"):
        objs.move_face(b1.id, None)
    assert to_json(objs) == before
    objs.move_face(other.id, "B1")
    objs.rename_face(other.id, "upstream")
    save_objects(tmp_path, objs)
    saved = load_objects(tmp_path)
    assert saved.face(b1.id).name == saved.face(box.id).name == saved.face(detached.id).name == "D"
    assert saved.owner(other.id).id == "B1"
    saved.object("B1").faces.append(Face("duplicate", "D"))
    assert any("Block One" in issue and "two faces named 'D'" in issue for issue in saved.problems())
