"""Named faces (measure/faces.json): Measure refers to Mark's planes, names them, checks them."""

from __future__ import annotations

import json

import numpy as np
import pytest

from support import save_group
from support import read_project_json
from cloudet.measure.multiscan import face_relation, run_multiscan_reduction, suggest_face_merges
from cloudet.data.layout import scan_dir
from cloudet.measure.named_faces import (
    FaceMember,
    NamedFaces,
    check_faces,
    compare_members,
    current_planes,
    faces_path,
    load_faces,
    member_for,
    recipe_from_faces,
    save_faces,
)
from cloudet.data.pose_files import load_pose_covariance

import test_reduction_multiscan as trm
import test_registration_faces as tf


def _project(tmp_path):
    """trm's project plus Mark's planes (scans/<id>/groups): the registered face z = 700 seen by a, b
    and c (R_<scan>), and a second face 60 mm above it in a (R2_a)."""
    root = trm._project(tmp_path)
    T = load_pose_covariance(root).transforms
    rng = np.random.default_rng(21)
    faces = [(sid, 3, f"R_{sid}", cw) for sid, cw in trm.MERGED.items()]
    faces.append(("a", 4, "R2_a", (300.0, 1000.0, 760.0)))
    for sid, gid, name, cw in faces:
        R, tr = T[sid][:3, :3], T[sid][:3, 3]
        c, u, v = R.T @ (np.asarray(cw) - tr), R.T @ np.array([1.0, 0, 0]), R.T @ np.array([0, 1.0, 0])
        pts, plane = tf._face(rng, c, u, v)
        save_group(scan_dir(root, sid), gid, name, points=pts, indices=np.arange(len(pts)) + 500,
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    return root


def _named(root):
    planes = current_planes(root)
    f = NamedFaces()
    for sid in ("a", "b", "c"):
        f = f.with_member("floor", member_for(planes, sid, "register", f"R_{sid}"))
    f = f.with_member("top", member_for(planes, "a", "register", "R2_a"))
    f = f.with_member("x_b", member_for(planes, "b", "measure", "X_b"))  # a Measure face Mark has not
    return f, planes


def test_faces_json_round_trips_and_is_written_whole(tmp_path):
    root = _project(tmp_path)
    f, _planes = _named(root)
    save_faces(root, f)
    path = faces_path(root)
    assert path == root / "measure" / "faces.json" and not path.with_name("faces.json.writing").exists()
    back = load_faces(root)
    assert back == f and back.names() == ["floor", "top", "x_b"]
    doc = read_project_json(path)
    assert doc["version"] == 2 and "settings" not in doc
    assert isinstance(doc["faces"]["floor"][0].pop("group_id"), int)
    assert doc["faces"]["floor"][0] == {
        "scan": "a", "phase": "register", "group": "R_a", "plane_index": 0,
        "fingerprint": f.faces["floor"][0].fingerprint}


def test_a_plane_belongs_to_one_name_and_names_change_by_new_values():
    m = FaceMember("a", "register", "G1", 0, "x")
    f = NamedFaces().with_member("one", m)
    with pytest.raises(ValueError, match="already in face 'one'"):
        f.with_member("two", m)
    g = f.renamed("one", "uno")
    assert f.names() == ["one"] and g.names() == ["uno"]  # values, not edits in place
    assert f.ids["one"] == g.ids["uno"]
    assert g.without_member("uno", m.key).names() == []


def test_a_refitted_or_removed_plane_is_said(tmp_path):
    root = _project(tmp_path)
    f, planes = _named(root)
    assert {c.status for rows in check_faces(f, planes).values() for c in rows} == {"ok"}
    # Mark refits R_b (another plane) and removes R2_a's group
    gdir = scan_dir(root, "b") / "groups"
    doc_path = next(p for p in gdir.glob("group_*.json") if read_project_json(p).get("name") == "R_b")
    doc = read_project_json(doc_path)
    doc["fit"]["planes"][0]["d"] = float(doc["fit"]["planes"][0]["d"]) + 0.05
    doc_path.write_text(json.dumps(doc))
    top = next(p for p in (scan_dir(root, "a") / "groups").glob("group_*.json")
               if read_project_json(p).get("name") == "R2_a")
    top.unlink()
    rows = check_faces(f, current_planes(root))
    assert {c.member.group: c.status for c in rows["floor"]} == {"R_a": "ok", "R_b": "changed", "R_c": "ok"}
    assert rows["top"][0].status == "missing"


def test_same_name_planes_are_compared_in_the_registered_frame(tmp_path):
    root = _project(tmp_path)
    f, planes = _named(root)
    rows = compare_members(root, f, "floor", planes)
    q = planes[("a", "register", "R_a", 0)][1]
    assert q["inlier_fraction"] == pytest.approx(1.0) and q["mad_um"] == pytest.approx(30.0)
    assert len(rows) == 3
    for r in rows:
        assert abs(r["diff_um"]) < 30 and r["angle_deg"] < 0.05 and r["sigma_um"] > 0
        assert r["ratio"] == pytest.approx(r["diff_um"] / r["sigma_um"])
        assert r["sigma_um"] ** 2 == pytest.approx(r["sigma_connection_um"] ** 2 + r["sigma_fit_um"] ** 2, rel=1e-6)


def test_a_recipe_from_the_names_reduces_as_a_hand_written_one(tmp_path):
    root = _project(tmp_path)
    f, _planes = _named(root)
    auto = recipe_from_faces(f, ["floor", "top", "x_b"])
    assert auto["version"] == 3 and auto["faces"]["floor"]["scans"][1] == {
        "scan": "b", "phase": "register", "name": "R_b", "plane_index": 0}
    hand = {"version": 3, "units": "mm", "faces": {
        "floor": {"from": "group", "kind": "plane", "scans": [
            {"scan": s, "phase": "register", "name": f"R_{s}"} for s in ("a", "b", "c")]},
        "top": {"from": "group", "kind": "plane", "scan": "a", "phase": "register", "name": "R2_a"},
        "x_b": {"from": "group", "kind": "plane", "scan": "b", "name": "X_b"}},  # measure by default
        "construct": [], "export": ["floor", "top", "x_b"]}
    for spec in hand["faces"].values():  # a named face's surface error is its own (85 µm unless set), not long_sigma (D73)
        spec["face_sigma_mm"] = 0.085
        spec["llp"] = "position"  # and its LLP planes by their position (D74)
    ra, rh = run_multiscan_reduction(root, auto), run_multiscan_reduction(root, hand)
    for name in ("floor", "top", "x_b"):
        assert ra.planes[name]["normal"] == pytest.approx(rh.planes[name]["normal"])
        assert ra.planes[name]["d"] == pytest.approx(rh.planes[name]["d"])
        assert ra.planes[name]["sigma"]["total_mm"] == pytest.approx(rh.planes[name]["sigma"]["total_mm"])
    assert [o["phase"] for o in ra.planes["floor"]["observations"]] == ["register"] * 3
    assert ra.planes["x_b"]["observations"][0]["phase"] == "measure"


def test_the_relation_of_two_names_has_its_1sigma_split(tmp_path):
    root = _project(tmp_path)
    f, _planes = _named(root)
    rel = face_relation(root, recipe_from_faces(f, ["floor", "top"]), "floor", "top")
    assert abs(rel["distance_um"]) == pytest.approx(60_000, abs=100)  # 60 mm apart
    assert rel["angle_deg"] < 0.05
    t, c, fi = (rel[f"distance_sigma_{k}_um"] for k in ("total", "connection", "fit"))
    assert t ** 2 == pytest.approx(c ** 2 + fi ** 2, rel=1e-6) and fi > 0 and c > 0
    assert rel["angle_sigma_total_deg"] > 0 and rel["distance_sigma_photogrammetry_um"] is None


def test_suggestions_of_one_plane_seen_where_scans_do_not_overlap(tmp_path):
    root = _project(tmp_path)
    near = suggest_face_merges(root, phases=("register",))
    far = suggest_face_merges(root, phases=("register",), require_overlap=False, max_angle_deg=0.5, max_gap_mm=1.0)
    pairs_far = {frozenset(s["faces"]) for s in far}
    assert frozenset(("register:a/R_a/p0", "register:c/R_c/p0")) in pairs_far  # 1.4 m apart: no overlap
    assert len(far) > len(near)
    s = far[0]
    assert {"angle_deg", "gap_mm", "centre_distance_mm", "overlap", "ratio"} <= set(s)
    assert s["spec"]["scans"][0]["phase"] == "register"


def test_cli_names_faces_lists_them_and_makes_the_recipe(tmp_path, capsys):
    from cloudet.cli import main

    root = _project(tmp_path)
    for sid in ("a", "b", "c"):
        assert main(["faces", str(root), "add", "floor", sid, f"R_{sid}", "--phase", "register"]) == 0
    assert main(["faces", str(root), "add", "top", "a", "R2_a", "--phase", "register"]) == 0
    assert main(["faces", str(root), "add", "top", "a", "R_a", "--phase", "register"]) == 1  # already in floor
    capsys.readouterr()
    assert main(["faces", str(root), "list"]) == 0
    out = capsys.readouterr().out
    assert "floor" in out and "register:b/R_b/p0" in out and "ok" in out and "ratio" in out
    recipe = tmp_path / "r.json"
    assert main(["faces", str(root), "recipe", "-o", str(recipe)]) == 0
    from cloudet.measure.reduction_session import load_recipe

    assert read_project_json(recipe) == recipe_from_faces(load_faces(root))
    assert load_recipe(recipe)["version"] == 3
    assert main(["faces", str(root), "relation", "floor", "top"]) == 0
    assert "distance" in capsys.readouterr().out
    assert main(["faces", str(root), "suggest", "--phase", "register", "--no-overlap"]) == 0
    assert "register:a/R_a/p0" in capsys.readouterr().out
    assert main(["faces", str(root), "rename", "top", "upper"]) == 0
    assert main(["faces", str(root), "remove", "upper", "a", "R2_a", "--phase", "register"]) == 0
    assert load_faces(root).names() == ["floor"]


def test_a_version_1_file_reads_and_settings_round_trip(tmp_path):
    """Stage 2: faces.json version 2 keeps settings per name (stickers, surface error, llp, thickness); a version 1 file
    (names only) still reads, with the defaults; settings follow a rename and go with the name."""
    from cloudet.measure.named_faces import face_spec

    root = tmp_path
    (root / "measure").mkdir()
    faces_path(root).write_text(json.dumps({"version": 1, "faces": {"top": [
        {"scan": "a", "phase": "measure", "group": "top", "plane_index": 0, "fingerprint": ""}]}}))
    f = load_faces(root)
    spec = face_spec(f, "top")
    assert spec["face_sigma_mm"] == 0.085 and spec["llp"] == "position" and "photogrammetry" not in spec
    f = f.with_settings("top", stickers=["ZT11", "ZT12", "ZT13"], face_sigma_mm=0.12, llp="position")
    save_faces(root, f)
    back = load_faces(root)
    assert back == f and read_project_json(faces_path(root))["version"] == 2
    spec = face_spec(back, "top")
    assert spec["photogrammetry"] == {"points": ["ZT11", "ZT12", "ZT13"], "thickness_mm": 0.285,
                                      "thickness_sigma_mm": 0.02}
    assert spec["face_sigma_mm"] == 0.12 and spec["llp"] == "position"
    moved = back.renamed("top", "upper")
    assert moved.setting("upper", "llp") == "position" and moved.setting("top", "llp") is None
    gone = moved.without_member("upper", ("a", "measure", "top", 0))
    assert gone.faces["upper"] == () and gone.settings["upper"]["stickers"]  # its stickers keep the face


def test_renaming_or_removing_a_name_keeps_every_settings_and_a_face_of_stickers_only():
    """Review 1: the dock changes faces.json only through these: a rename carries the name's settings and its
    Measure groups' names; removing a name keeps the others' settings; a face with stickers stays when its
    last LLP plane goes."""
    m = FaceMember("a", "measure", "A", 0, "x")
    f = (NamedFaces({"A": (m,), "B": (FaceMember("b", "measure", "B"),), "S": ()},
                    {"A": {"face_sigma_mm": 0.14, "llp": "position", "stickers": ["Z1", "Z2", "Z3"]},
                     "B": {"face_sigma_mm": 0.12}, "S": {"stickers": ["Y1", "Y2", "Y3"]}}))
    g = f.renamed("A", "A2", groups=True)
    assert g.settings["A2"] == f.settings["A"] and g.settings["B"] == {"face_sigma_mm": 0.12} and "S" in g.faces
    assert g.faces["A2"][0].group == "A2"
    h = g.without_name("B")
    assert set(h.faces) == {"A2", "S"} and h.settings["A2"]["llp"] == "position" and h.settings["S"]["stickers"]
    k = h.without_member("A2", ("a", "measure", "A2", 0))
    assert k.faces["A2"] == () and k.settings["A2"]["stickers"] == ["Z1", "Z2", "Z3"]


def test_scans_left_out_and_the_planes_p1_of_a_name(tmp_path):
    """Stage 4 (D91): a name's "excluded_scans" leave those scans out of its recipe face (their members kept);
    its "planes" give its planes p1… — plane k of each listed scan's Measure group of the name, with the
    stickers listed (none: no photogrammetry plane) — recorded as "plane": k and followed by name; a file
    without these settings reads as before (p0, every scan)."""
    from cloudet.measure.named_faces import face_planes, face_spec, follow_names

    ms = (FaceMember("a", "measure", "Top", 0), FaceMember("b", "measure", "Top", 0),
          FaceMember("c", "measure", "Top", 0), FaceMember("a", "register", "G0", 0))
    f = NamedFaces({"Top": ms}, {"Top": {"stickers": ["Z1", "Z2", "Z3"]}})
    assert face_planes(f, "Top") == [0] and [o["scan"] for o in face_spec(f, "Top")["scans"]] == ["a", "b", "c", "a"]
    f = f.with_settings("Top", excluded_scans=["c"], planes={"1": {"scans": ["a", "c"], "stickers": []},
                                                              "2": {"scans": ["b"], "stickers": ["Z1", "Z2", "Z3"]}})
    save_faces(tmp_path, f)
    f = load_faces(tmp_path)
    assert face_planes(f, "Top") == [0, 1, 2]
    p0 = face_spec(f, "Top")
    assert [(o["scan"], o["phase"]) for o in p0["scans"]] == [("a", "measure"), ("b", "measure"), ("a", "register")]
    assert "plane" not in p0 and p0["photogrammetry"]["points"] == ["Z1", "Z2", "Z3"]
    p1 = face_spec(f, "Top", 1)
    assert p1["scans"] == [{"scan": "a", "phase": "measure", "name": "Top", "plane_index": 1}]  # c left out
    assert p1["plane"] == 1 and "photogrammetry" not in p1
    p2 = face_spec(f, "Top", 2)
    assert [o["scan"] for o in p2["scans"]] == ["b"] and p2["photogrammetry"]["points"] == ["Z1", "Z2", "Z3"]
    with pytest.raises(KeyError):
        face_spec(f, "Top", 3)
    # a recipe naming Top/p1 follows the name's p1 as saved now; one naming a plane gone is kept as it was
    recipe = {"version": 3, "faces": {"Top_p1": {**p1, "scans": []}, "Old_p3": {**p1, "plane": 3}}}
    out, changed = follow_names(tmp_path, recipe)
    assert out["faces"]["Top_p1"]["scans"] == p1["scans"] and changed == ["Top"]
    assert out["faces"]["Old_p3"] == recipe["faces"]["Old_p3"]
    f = f.with_settings("Top", excluded_scans=None, planes=None)
    assert face_planes(f, "Top") == [0] and len(face_spec(f, "Top")["scans"]) == 4


def test_the_planes_to_show_are_those_asked_thinned_with_the_same_quality(tmp_path):
    """current_planes(keys=…, thin=…) (Measure's view, switch_timing.md): only the planes asked, each with at most
    about ``thin`` of its own inliers (read from the group's files without the rest), and the same quality as the
    full read; a group whose indices are not in order is read right."""
    root = _project(tmp_path)
    rng = np.random.default_rng(5)
    pts, plane = tf._face(rng, (0.0, 0.0, 0.0), (1.0, 0, 0), (0, 1.0, 0))
    idx = rng.permutation(len(pts)) * 3 + 7  # source indices not in order
    keep = np.flatnonzero(rng.random(len(pts)) < 0.6)
    plane = {**plane, "inlier_local": keep, "n_points": len(keep)}
    save_group(scan_dir(root, "b"), 9, "Shuffled", points=pts, indices=idx, coarse_plane=None, clicked=None,
               fit_summary={"planes": [plane]})
    full = current_planes(root, with_points=True)
    keys = {("a", "register", "R_a", 0), ("b", "register", "Shuffled", 0), ("b", "measure", "X_b", 0)}
    shown = current_planes(root, scans={"a", "b"}, with_points=True, keys=keys, thin=300)
    assert set(shown) == keys
    for key in keys:
        q, q0 = shown[key][1], full[key][1]
        for x in ("n_points", "mad_um", "status", "fingerprint", "inliers_known"):
            assert q[x] == q0[x], (key, x)
        assert q["n_inliers"] == len(q0["points"]) and q["inlier_fraction"] == pytest.approx(q0["inlier_fraction"])
        assert 150 <= len(q["points"]) <= 300
        rows = {tuple(r) for r in q0["points"]}
        assert all(tuple(r) in rows for r in q["points"])  # its own inliers only
        np.testing.assert_array_equal(shown[key][0].normal, full[key][0].normal)
    assert current_planes(root, keys=set(), thin=300) == {}
