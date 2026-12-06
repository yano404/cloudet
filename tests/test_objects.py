"""The objects layer (layout design 2026-12-01): objects → faces → sources, reference points, runs."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.objects.assign import (MarkFace, PickInfo, add_pick, face_geom, route_pick)
from cloudet.objects.legacy_view import assign_mark_faces_from_stickers
from cloudet.objects.migrate import migrate_faces
from cloudet.objects.model import Objects, load_objects, save_objects
from cloudet.objects.names import parse_photo_name
from cloudet.objects.photo import objects_from_photo
from cloudet.objects.references import (References, World, import_table, load_references, save_references)
from cloudet.objects.model import to_json
from cloudet.objects.solutions import check_solution, input_versions, load_solutions, migrate_runs, record_solution, save_solution
from cloudet.registration.named_faces import FaceMember, NamedFaces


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


# ---------------------------------------------------------------------- names, objects from names


def test_names_follow_the_rule_and_sq_is_the_frame():
    a = parse_photo_name("ZFRD18")
    assert (a.symbol, a.written, a.direction, a.detector, a.known) == ("FRAME", "SQ", "D", "FRAME", True)
    b = parse_photo_name("ZBOXU20")
    assert (b.symbol, b.direction, b.face_number, b.marker_number) == ("BOX", "U", 2, 0)
    assert parse_photo_name("ZBL1D11").detector == "Block One"
    c = parse_photo_name("ZDBD21")  # DB: the table's BD, misprinted (decision 2026-12-01)
    assert (c.symbol, c.written, c.detector, c.known) == ("BD", "DB", "Duct between blocks", True)
    d = parse_photo_name("ZQQD21")  # not in the table: kept as written, said
    assert (d.symbol, d.known) == ("QQ", False)
    assert parse_photo_name("S012") is None and parse_photo_name("ZBOX") is None


def test_objects_are_made_from_the_names_and_a_stepped_face_is_only_proposed():
    objs, notes = objects_from_photo(_points())
    assert [o.id for o in objs.objects] == ["B1", "BOX", "FRAME"]
    assert objs.object("FRAME").name == "FRAME" and [f.id for f in objs.object("FRAME").faces] == ["FRAME_D"]
    assert objs.face("FRAME_D").photo == ("ZFRD11", "ZFRD12", "ZFRD13", "ZFRD14")
    b1d = objs.face("B1_D")  # one face until a person splits it
    assert len(b1d.photo) == 9
    (pr,) = objs.proposals
    assert pr["face"] == "B1_D" and pr["status"] == "proposed" and pr["parallel"]
    assert sorted(map(sorted, pr["parts"])) == [[f"ZBL1D1{k}" for k in range(1, 6)], [f"ZBL1D2{k}" for k in range(1, 5)]]
    assert abs(abs(pr["distance_mm"]["ZBL1D21"]) - 24.0) < 1e-6 and abs(pr["distance_mm"]["ZBL1D11"]) < 1e-6
    objs2, notes2 = objects_from_photo({**_points(), **_square("ZQQD1", (0, 900, 0), (1, 0, 0), (0, 0, 1))})
    assert any("'QQ'" in n and "not in the table" in n for n in notes2)
    # the person applies it: two faces, the edit kept
    objs.split_face("B1_D", pr["parts"], names=["B1_D_lower", "B1_D_upper"], at="2026-12-01T00:00:00+00:00")
    assert [f.id for f in objs.object("B1").faces] == ["B1_D_lower", "B1_D_upper"]
    assert objs.proposals[0]["status"] == "applied"
    assert objs.edits[-1]["op"] == "split face" and objs.edits[-1]["before"]["photo"] == list(b1d.photo)


def test_rename_move_and_the_file_keep_every_hand_made_change(tmp_path):
    objs, _ = objects_from_photo(_points())
    objs.rename_object("BOX", "BOX (beam tracker)", at="t1")
    objs.rename_face("BOX_L", "BOX left", at="t2")
    other = objs.add_object("chamber", at="t3")
    objs.move_face("FRAME_D", other.id, at="t4")
    objs.move_face("BOX_U", None, at="t5")
    face, added = add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(10)), {}, add_to="BOX_L"),
                           PickInfo("s1", np.arange(10)))
    assert added == 10
    assert [(e["op"], e["before"], e["after"]) for e in objs.edits] == [
        ("rename object", "BOX", "BOX (beam tracker)"), ("rename face", "BOX_L", "BOX left"),
        ("add object", None, "chamber"), ("move face", "FRAME", "chamber"), ("move face", "BOX", None)]
    save_objects(tmp_path, objs)
    back = load_objects(tmp_path)
    assert back.edits == objs.edits and back.proposals == objs.proposals
    assert back.object("chamber").faces[0].id == "FRAME_D" and back.unassigned[0].id == "BOX_U"
    np.testing.assert_array_equal(back.face("BOX_L").picks("s1")[0].region, np.arange(10))
    assert json.loads((tmp_path / "objects" / "objects.json").read_text())["version"] == 1


# ---------------------------------------------------------------------- Mark faces


def test_a_mark_face_is_given_by_its_stickers_and_not_when_they_point_to_two_faces():
    objs, _ = objects_from_photo(_points())
    marks = [MarkFace("s1", 0, 0, "G0", 2, ("S1", "S2"), ("ZBOXL11", "ZBOXL12")),
             MarkFace("s1", 1, 0, "G1", 2, ("S3", "S4"), ("ZBOXL13", "ZBOXU11")),  # an edge: two faces
             MarkFace("s1", 2, 0, "G2"),  # no stickers
             MarkFace("s1", 3, 0, "G3", 3),  # circles not exported
             MarkFace("s1", 4, 0, "G4", 1, ("S9",))]  # a sticker matched to nothing
    a = assign_mark_faces_from_stickers(objs, marks)
    assert a.given == {("s1", 0, 0): "BOX_L"}
    why = {m.group_id: w for m, w in a.not_given}
    assert "BOX_L" in why[1] and "BOX_U" in why[1] and "not used" in why[1]
    assert len(a.warnings) == 1 and "G1" in a.warnings[0]
    assert why[2] == "no stickers found on it" and "markers.json" in why[3] and "S9" in why[4]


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
    objs, _ = objects_from_photo(pts)
    geoms = _geoms(objs, pts)
    on_left = _plane_pick("s6", range(100), (0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    # 2: the stickers in the range
    r = route_pick(objs, _plane_pick("s6", range(5), (0, 0, 500), (0, 1, 0), (0, 0, 1), (1, 0, 0),
                                     photo=("ZBOXL11", "ZBOXL12")), geoms)
    assert (r.face, r.rule) == ("BOX_L", 2) and not r.notices
    # 3: no sticker inside, but it lies on BOX_L within 3 mm and 2 mrad.
    r = route_pick(objs, _plane_pick("s7", range(5), (2.0, 50, 480), (0, 1, 0), (0, 0, 1), (1, 0, np.tan(.0019))), geoms)
    assert (r.face, r.rule) == ("BOX_L", 3)
    from cloudet.project.rules import RuleValues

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
    objs, _ = objects_from_photo(_points())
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
    doc = json.loads((tmp_path / "objects" / "references.json").read_text())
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
            [next(k for k, v in __import__("cloudet.objects.solutions", fromlist=["INPUTS"]).INPUTS.items()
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


def test_a_project_opened_before_solutions_were_named_so_is_moved_once(tmp_path):
    (tmp_path / "objects" / "runs").mkdir(parents=True)
    (tmp_path / "objects" / "runs" / "r0001.json").write_text(json.dumps(
        {"version": 1, "id": "r0001", "parent": None, "created": "2026-12-01T00:00:00+00:00", "inputs": {}}))
    (tmp_path / "objects" / "run_names.json").write_text(json.dumps({"names": {"r0001": "base"}}))
    said = migrate_runs(tmp_path)
    assert "objects/runs/ → objects/solutions/" in said and "names.json" in said
    assert [r.id for r in load_solutions(tmp_path)] == ["r0001"]  # names.json is not a record
    assert not (tmp_path / "objects" / "runs").exists() and migrate_runs(tmp_path) == ""  # once
    (tmp_path / "objects" / "runs").mkdir()  # both there: not moved, and said
    assert "still there beside objects/solutions/" in migrate_runs(tmp_path)


def test_the_versions_are_those_read_not_those_at_the_end(tmp_path):
    """A run records the inputs as it read them: markers.json saved while it computed makes it stale."""
    _run_project(tmp_path)
    read = input_versions(tmp_path)  # the run reads its inputs …
    (tmp_path / "registration" / "markers.json").write_text('{"observations": [9]}')  # … Mark saves meanwhile
    run = record_solution("r1", read)  # … the run ends
    stale, checks = check_solution(tmp_path, run)
    assert stale and {c.input for c in checks if c.status == "changed"} == {"markers"}


# ---------------------------------------------------------------------- faces.json


def test_faces_json_is_migrated_without_losing_anything():
    pts = _points()
    objs, _ = objects_from_photo(pts)
    f = NamedFaces()
    f = f.with_member("B1_D_1", FaceMember("s2", "measure", "B1_D_1", 0, "x"))
    f = f.with_member("B1_D_1", FaceMember("s3", "measure", "B1_D_1", 0, "x"))
    f = f.with_member("B1_D_2", FaceMember("s3", "measure", "B1_D_2", 0, "x"))
    f = f.with_settings("B1_D_1", stickers=["ZBL1D11", "ZBL1D12", "ZBL1D13"], delta_mm=0.12)
    f = f.with_settings("B1_D_2", stickers=["ZBL1D21", "ZBL1D22"], excluded_scans=["s9"])
    f = f.with_member("BOX_L_st", FaceMember("s6", "measure", "BOX_L_st", 0))
    f = f.with_settings("BOX_L_st", stickers=["ZBOXL11", "ZBOXL12", "ZBOXL13"])
    f = f.with_member("SQ_D", FaceMember("s4", "measure", "SQ_D", 0))  # no stickers: by its name (SQ is the FRAME)
    f = f.with_member("U", FaceMember("s6", "measure", "U", 0))  # no stickers, no known name
    f = f.with_member("floor28", FaceMember("s2", "register", "G0", 0))
    f = f.with_member("floor28", FaceMember("s8", "register", "G7", 0))
    notes = migrate_faces(objs, f, group_ids={("s2", "G0"): 0, ("s8", "G7"): 7},
                          suggest=lambda name: [("BOX_U", 0.2, 0.1)] if name == "U" else [], at="t")
    # B1_D split as faces.json and the proposal agree; each part keeps its picks and settings
    assert [g.id for g in objs.object("B1").faces] == ["B1_D_1", "B1_D_2"]
    d1, d2 = objs.face("B1_D_1"), objs.face("B1_D_2")
    assert len(d1.photo) == 5 and len(d2.photo) == 4  # all the face's points, as the proposal shares them
    assert [(s.scan, s.refs) for s in d1.sources] == [("s2", (("measure", "B1_D_1", 0, "x"),)),
                                                      ("s3", (("measure", "B1_D_1", 0, "x"),))]
    (r1,), (r2,) = d1.made["faces.json"], d2.made["faces.json"]
    assert r1["settings"] == {"stickers": ["ZBL1D11", "ZBL1D12", "ZBL1D13"], "delta_mm": 0.12}
    assert r2["settings"] == {"stickers": ["ZBL1D21", "ZBL1D22"], "excluded_scans": ["s9"]}
    assert objs.proposals[0]["status"] == "applied" and "faces.json agrees" in objs.edits[0]["op"]
    assert [s.refs for s in objs.face("BOX_L").sources] == [(("measure", "BOX_L_st", 0, ""),)]
    assert [s.scan for s in objs.face("FRAME_D").sources] == ["s4"]
    u = next(g for g in objs.unassigned if g.name == "U")
    assert u.sources[0].refs == (("measure", "U", 0, ""),) and any("U: unassigned; it overlaps BOX_U" in n for n in notes)
    fl = next(g for g in objs.unassigned if g.name == "floor28")
    assert [(s.kind, s.scan, s.group_id, s.group) for s in fl.sources] == [("mark", "s2", 0, "G0"), ("mark", "s8", 7, "G7")]
    assert any("SQ_D: no stickers; into FRAME_D by its name" == n for n in notes)


def test_faces_json_names_not_following_the_levels_are_joined_and_said():
    objs, _ = objects_from_photo(_points())
    f = NamedFaces().with_member("B1_D", FaceMember("s2", "measure", "B1_D", 0))
    f = f.with_settings("B1_D", stickers=["ZBL1D11", "ZBL1D21"])  # both levels in one name
    notes = migrate_faces(objs, f, at="t")
    assert objs.proposals[0]["status"] == "proposed" and [g.id for g in objs.object("B1").faces] == ["B1_D"]
    assert objs.face("B1_D").sources[0].scan == "s2" and not any("joined into it" in n for n in notes)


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
    objs, _ = objects_from_photo(_points())
    for fid, r in (("BOX_L", np.arange(0, 10)), ("BOX_U", np.arange(500, 503))):
        add_pick(objs, route_pick(objs, PickInfo("s1", r), {}, add_to=fid), PickInfo("s1", r))
    return objs


def test_ids_are_unique_ignoring_case_and_regions_never_share_a_file(tmp_path):
    objs = _with_regions()
    a = objs.add_face(__import__("cloudet.objects.model", fromlist=["Face"]).Face("fj_U", "U"))
    b = objs.add_face(__import__("cloudet.objects.model", fromlist=["Face"]).Face("fj_u", "u"))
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
    from cloudet.objects.model import Face

    objs, _ = objects_from_photo(_points())
    objs.add_face(Face("B1_existing", "existing"), "B1")
    add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(5)), {}, add_to="B1_D"), PickInfo("s1", np.arange(5)))
    parts = objs.proposals[0]["parts"]
    before = to_json(objs)
    for kw in ({"names": ["only"]}, {"picks_to": 2}, {"picks_to": -1}, {"names": ["a", "a"]},
               {"names": ["existing", "x"]}):  # a name another face of Block One has
        with pytest.raises(ValueError):
            objs.split_face("B1_D", parts, **kw)
        assert to_json(objs) == before, kw


def test_a_register_plane_is_in_one_face_and_a_face_has_one_pick_per_scan():
    objs, _ = objects_from_photo(_points())
    f = NamedFaces().with_member("floor28", FaceMember("s1", "register", "G0", 0, "fp0"))
    f = f.with_member("BOX_L_st", FaceMember("s1", "register", "G3", 0, "fp3"))
    f = f.with_member("BOX_L_st", FaceMember("s6", "measure", "BOX_L_st", 0, "fpm"))
    f = f.with_member("BOX_L_x", FaceMember("s6", "measure", "BOX_L_x", 0, "fpx"))
    f = f.with_settings("BOX_L_st", stickers=["ZBOXL11"])
    f = f.with_settings("BOX_L_x", stickers=["ZBOXL12"])
    migrate_faces(objs, f, group_ids={("s1", "G0"): 0, ("s1", "G3"): 3}, at="t")
    left = objs.face("BOX_L")
    (pk,) = left.picks("s6")  # two names of faces.json, one scan: one pick, both planes as its union
    assert pk.refs == (("measure", "BOX_L_st", 0, "fpm"), ("measure", "BOX_L_x", 0, "fpx"))
    marks = [MarkFace("s1", 0, 0, "G0", 2, ("S1",), ("ZBOXU11",)),  # named floor28; its stickers: BOX_U
             MarkFace("s1", 3, 0, "G3", 2, ("S2",), ("ZBOXL13",))]  # named into BOX_L; its stickers: BOX_L too
    a = assign_mark_faces_from_stickers(objs, marks)
    assert a.given == {}
    why = {m.group_id: w for m, w in a.not_given}
    assert "named fj_floor28" in why[0] and "BOX_U" in why[0] and len(a.warnings) == 1
    assert "not given twice" in why[3]
    # a P of s6 on that face: joined to the pick there (its region, the planes kept)
    face, n = add_pick(objs, route_pick(objs, PickInfo("s6", np.arange(10)), {}, add_to="BOX_L"),
                       PickInfo("s6", np.arange(10)))
    (pk,) = face.picks("s6")
    assert n == 10 and len(pk.region) == 10 and len(pk.refs) == 2 and not objs.problems()


def test_the_migration_keeps_every_member_fingerprint_and_setting():
    objs, _ = objects_from_photo(_points())
    f = NamedFaces().with_member("B1_D_1", FaceMember("s2", "measure", "B1_D_1", 0, "a1"))
    f = f.with_member("B1_D_2", FaceMember("s3", "measure", "B1_D_2", 0, "a2"))
    f = f.with_settings("B1_D_1", stickers=["ZBL1D11"], planes={"1": {"scans": ["s2"], "stickers": []}}, llp="both")
    f = f.with_settings("B1_D_2", stickers=["ZBL1D21"])
    f = f.with_member("gone", FaceMember("s9", "register", "G42", 0, "g"))  # its Register group is not there
    notes = migrate_faces(objs, f, group_ids={}, at="t")
    records = {r["name"]: r for _o, g in objs.faces() for r in (g.made.get("faces.json") or [])}
    assert sorted(records) == f.names()
    for name in f.names():
        assert records[name]["members"] == [m.to_json() for m in f.faces[name]]
        assert records[name]["settings"] == dict(f.settings.get(name) or {})
    assert any("gone" in n and "G42" in n and "kept in its record" in n for n in notes)


def test_face_names_are_scoped_and_collisions_leave_the_project_intact(tmp_path):
    from cloudet.objects.model import Face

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
