"""Reduction across scans with 1σ."""

from __future__ import annotations

from pathlib import Path

import copy
import json

import numpy as np
import pytest

from support import save_group
from cloudet.reduction.multiscan import (
    reduction_registration_stale,
    run_multiscan_reduction,
    scan_face_specs,
    suggest_face_merges,
)
from cloudet.registration.multiscan import measure_dir
from cloudet.registration.propagate import PlaneObservation, load_pose_covariance
from support import merge_planes

import test_registration_faces as tf

EXTRA = {  # (scan, group id, name, centre, u, v): faces across x and y beside the z faces of tf._project
    ("a", 5, "X_a", (200.0, 1000.0, 700.0), (0, 1, 0), (0, 0, 1)),
    ("a", 6, "Y_a", (300.0, 900.0, 700.0), (0, 0, 1), (1, 0, 0)),
    ("b", 5, "X_b", (950.0, 1000.0, 700.0), (0, 1, 0), (0, 0, 1)),
    ("c", 6, "Y_c", (1700.0, 950.0, 700.0), (0, 0, 1), (1, 0, 0)),
    ("c", 7, "Z_c", (1000.0, 1000.0, 700.0), (1, 0, 0), (0, 1, 0)),  # F_b1's face, seen by c too
    ("b", 6, "Y_b", (1000.0, 900.0, 700.0), (0, 0, 1), (1, 0, 0)),
    ("b", 7, "Z2_b", (1000.0, 1000.0, 760.0), (1, 0, 0), (0, 1, 0)),
}


MERGED = {"a": (300.0, 1000.0, 700.0), "b": (1000.0, 1000.0, 700.0), "c": (1700.0, 1000.0, 700.0)}


def _project(tmp_path, *, photo=False):
    """tf._project plus EXTRA (in scan frames) and M_<scan>: one registered-frame face z = 700 seen by
    a, b and c, put into each scan's frame by its transform (so the three agree)."""
    root = tf._project(tmp_path, photo=photo)
    rng = np.random.default_rng(11)
    for sid, gid, name, c, u, v in sorted(EXTRA):
        pts, plane = tf._face(rng, c, u, v)
        save_group(measure_dir(root, sid), gid, name, points=pts, indices=np.arange(len(pts)) + 100 * gid,
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    T = load_pose_covariance(root).transforms
    for sid, cw in MERGED.items():
        R, tr = T[sid][:3, :3], T[sid][:3, 3]
        c, u, v = R.T @ (np.asarray(cw) - tr), R.T @ np.array([1.0, 0, 0]), R.T @ np.array([0, 1.0, 0])
        pts, plane = tf._face(rng, c, u, v)
        save_group(measure_dir(root, sid), 9, f"M_{sid}", points=pts, indices=np.arange(len(pts)) + 900,
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    return root


def _obs(scan, name):
    return {"scan": scan, "name": name, "plane_index": 0}


def _recipe(*, merged=True):
    """Z: the z = 700 face (merged over a, b, c, or a's alone); X (b), Y (c): a corner P = Z ∩ X ∩ Y;
    measures: P to a's upper face Z2, and the angle between X and Z."""
    z = {"from": "group", "kind": "plane", "scans": [_obs("a", "M_a"), _obs("b", "M_b"), _obs("c", "M_c")]}
    if not merged:
        z = {"from": "group", "kind": "plane", "scan": "a", "name": "M_a"}
    return {
        "version": 3, "units": "mm",
        "faces": {"Z": z, "X": {"from": "group", "kind": "plane", **_obs("b", "X_b")},
                  "Y": {"from": "group", "kind": "plane", **_obs("c", "Y_c")},
                  "Z2": {"from": "group", "kind": "plane", **_obs("a", "F_a2")}},
        "construct": [{"op": "intersect_three_planes", "id": "P", "plane_a": "Z", "plane_b": "X", "plane_c": "Y"}],
        "measures": [{"id": "d", "op": "distance_point_plane", "point": "P", "plane": "Z2"},
                     {"id": "ang", "op": "angle_planes", "plane_a": "X", "plane_b": "Z"}],
    }


def _same_scan_recipe():
    """Everything in scan b (not the fixed scan): P = F_b1 ∩ X_b ∩ Y_b, its distance to Z2_b."""
    f = {"Z": _obs("b", "F_b1"), "X": _obs("b", "X_b"), "Y": _obs("b", "Y_b"), "Z2": _obs("b", "Z2_b")}
    return {"version": 3, "units": "mm", "faces": {k: {"from": "group", "kind": "plane", **v} for k, v in f.items()},
            "construct": [{"op": "intersect_three_planes", "id": "P", "plane_a": "Z", "plane_b": "X", "plane_c": "Y"}],
            "measures": [{"id": "d", "op": "distance_point_plane", "point": "P", "plane": "Z2"}]}


def _measure(result, mid):
    return next(m for m in result.measures if m["id"] == mid)


# --------------------------------------------------------------------------- recipe


def test_single_scan_recipes_are_not_taken_for_multiscan_ones():
    assert scan_face_specs({"faces": {"A": {"from": "group", "name": "G0"}}}) is None


def test_a_recipe_mixing_faces_with_and_without_scans_or_naming_scans_for_cylinders_is_refused():
    with pytest.raises(ValueError, match="name no scan"):
        scan_face_specs({"version": 3, "faces": {"A": {"scan": "a", "name": "G0"}, "B": {"name": "G1"}}})
    with pytest.raises(ValueError, match="only planes"):
        scan_face_specs({"version": 3, "faces": {"A": {"scan": "a", "name": "G0", "kind": "cylinder"}}})
    with pytest.raises(ValueError, match="listed twice"):
        scan_face_specs({"version": 3, "faces": {"A": {"scans": [_obs("a", "G0"), _obs("a", "G0")]}}})


# --------------------------------------------------------------------------- 1σ


def test_a_merged_face_has_the_offset_variance_of_the_gls_merge(tmp_path):
    """The face's 1σ at its reference point (the GLS-weighted centroid) is the merge's offset 1σ."""
    root = _project(tmp_path)
    res = run_multiscan_reduction(root, _recipe())
    sig = res.planes["Z"]["sigma"]
    from cloudet.registration.faces import load_face_planes

    planes = {p.label: p for p in load_face_planes(root)}
    obs = [PlaneObservation(p.scan, p.normal, p.center, n_points=p.n_points, face_sigma_mm=0.05,
                            sigma_point_mm=p.sigma_point_mm) for p in
           (planes["a/M_a/p0"], planes["b/M_b/p0"], planes["c/M_c/p0"])]
    m = merge_planes(obs, load_pose_covariance(root))
    assert sig["total_mm"] == pytest.approx(m.offset_sigma_mm, rel=1e-4)
    assert sig["connection_mm"] ** 2 == pytest.approx(m.offset_var_pose_mm2, rel=1e-3)
    assert [o["scan"] for o in res.planes["Z"]["observations"]] == ["a", "b", "c"]


def test_the_parts_add_up_and_linearisation_matches_monte_carlo(tmp_path):
    root = _project(tmp_path)
    models = []
    res = run_multiscan_reduction(root, _recipe(), model_out=models)
    for key, unit in (("d", "mm"), ("ang", "deg")):
        s = _measure(res, key)["sigma"]
        assert s[f"total_{unit}"] ** 2 == pytest.approx(s[f"connection_{unit}"] ** 2 + s[f"fit_{unit}"] ** 2, rel=1e-9)
    model = models[0]
    from cloudet.reduction.multiscan import _layout, _outputs, _session_for

    records = {a: {"group_name": a, "group_id": -1, "plane_index": 0, "quality": {}} for a in model.faces}
    nominal = _session_for(_recipe(), model.planes(), records)
    lay = _layout(nominal, model.ref_points)
    C = np.zeros((model.size, model.size))
    C[:model.n_pose, :model.n_pose] = model.pose_block()
    C[model.n_pose:, model.n_pose:] = model.fit_block()
    L = np.linalg.cholesky(C + 1e-30 * np.eye(model.size))
    rng = np.random.default_rng(5)
    ys = [_outputs(_session_for(_recipe(), model.planes(L @ rng.standard_normal(model.size)), records), lay)
          for _ in range(600)]
    std = np.std(ys, axis=0)
    r = lay.rows[("measure", "d")]
    assert std[r][0] == pytest.approx(_measure(res, "d")["sigma"]["total_mm"], rel=0.1)
    r = lay.rows[("point", "P")]
    lin = np.sqrt(np.diag(np.cov(np.asarray(ys)[:, r].T)))
    assert lin == pytest.approx(res.points["P"]["sigma"]["axes_mm"], rel=0.1)


def test_dropping_the_blocks_between_scans_changes_the_result(tmp_path):
    root = _project(tmp_path)
    full = _measure(run_multiscan_reduction(root, _recipe()), "d")["sigma"]["connection_mm"]
    diag = _measure(run_multiscan_reduction(root, _recipe(), include_cross=False), "d")["sigma"]["connection_mm"]
    assert abs(full - diag) > 0.02 * full


def test_quantities_within_one_scan_have_no_scan_connection_part(tmp_path):
    """b is not fixed: its corner P moves with b's pose, its distance to b's other face does not."""
    root = _project(tmp_path)
    res = run_multiscan_reduction(root, _same_scan_recipe())
    assert res.points["P"]["sigma"]["connection_mm"] > 0.01
    s = _measure(res, "d")["sigma"]
    assert s["connection_mm"] < 1e-6 and s["fit_mm"] > 0.05  # surface error of the faces stays
    assert s["total_mm"] == pytest.approx(s["fit_mm"])


def test_merging_the_face_over_scans_changes_its_1sigma(tmp_path):
    root = _project(tmp_path)
    one = run_multiscan_reduction(root, _recipe(merged=False)).planes["Z"]["sigma"]
    three = run_multiscan_reduction(root, _recipe()).planes["Z"]["sigma"]
    assert three["fit_mm"] < one["fit_mm"]  # three independent fits of one face


def test_the_photogrammetry_share_of_the_connection(tmp_path, monkeypatch):
    """From the perfect-photogrammetry covariance saved with the adjustment: Reduce adjusts nothing."""
    import importlib

    import cloudet.registration.faces as faces_mod
    import cloudet.registration.inputs as inputs_mod
    import cloudet.registration.results as run_mod

    adjust_mod = importlib.import_module("cloudet.registration.adjust")  # the package exports a function of that name

    root = _project(tmp_path, photo=True)
    no_photo = _project(tmp_path / "np")
    assert (root / "registration" / "covariance_perfect_photogrammetry.npz").is_file()

    def no_adjust(*a, **k):
        raise AssertionError("Reduce must not adjust")

    monkeypatch.setattr(adjust_mod, "adjust", no_adjust)
    monkeypatch.setattr(inputs_mod, "adjust", no_adjust)
    monkeypatch.setattr(faces_mod, "_perfect_photogrammetry_pose", no_adjust)
    res = run_multiscan_reduction(root, _recipe())
    s = _measure(res, "d")["sigma"]
    assert res.uncertainty["photogrammetry"] and s["photogrammetry_mm"] is not None
    assert 0.0 <= s["photogrammetry_mm"] <= s["connection_mm"] + 1e-12
    assert _measure(run_multiscan_reduction(no_photo, _recipe()), "d")["sigma"]["photogrammetry_mm"] is None


# --------------------------------------------------------------------------- output, staleness, suggestions


def test_geometry_json_keeps_its_keys_and_adds_the_1sigma_and_the_registration(tmp_path):
    from cloudet.reduction import write_geometry_json

    root = _project(tmp_path)
    res = run_multiscan_reduction(root, _recipe())
    doc = json.loads(write_geometry_json(tmp_path / "g.json", res).read_text())
    for key in ("version", "units", "source_project", "recipe", "planes", "lines", "points", "measures"):
        assert key in doc
    assert {"xyz", "provenance", "sigma"} <= set(doc["points"]["P"])  # the record as before, plus sigma
    reg = doc["uncertainty"]["registration"]
    assert reg["transforms_sha256"] and reg["covariance_sha256"]
    assert reduction_registration_stale(doc, root) is None
    t = root / "registration" / "transforms.json"
    t.write_text(t.read_text() + " ")  # another registration
    assert "registration changed" in reduction_registration_stale(doc, root)
    assert reduction_registration_stale({"planes": {}}, root) is None  # a single-scan geometry.json


def test_suggestions_pair_one_face_seen_by_two_scans_and_merge_nothing(tmp_path):
    root = _project(tmp_path)
    got = suggest_face_merges(root)
    pairs = [sorted(s["faces"]) for s in got]
    assert ["b/F_b1/p0", "c/Z_c/p0"] in pairs
    assert all(s["spec"]["scans"][0]["scan"] != s["spec"]["scans"][1]["scan"] for s in got)


def test_the_recipe_is_not_modified(tmp_path):
    root = _project(tmp_path)
    recipe = _recipe()
    before = copy.deepcopy(recipe)
    run_multiscan_reduction(root, recipe)
    assert recipe == before


def test_observations_that_are_not_one_face_are_not_merged(tmp_path):
    """The z = 700 face of a with b's face 60 mm above it: refused with the numbers, not averaged."""
    root = _project(tmp_path)
    bad = _recipe()
    bad["faces"]["Z"]["scans"][1] = _obs("b", "Z2_b")
    with pytest.raises(ValueError, match="disagree"):
        run_multiscan_reduction(root, bad)
    m = run_multiscan_reduction(root, _recipe()).planes["Z"]["merge"]
    assert m["dof"] == 2 and m["chi2"] < m["chi2_limit"] and m["max_angle_deg"] < 0.1


def test_old_entry_points_refuse_a_face_that_names_a_scan(tmp_path):
    """run_reduction (a scan's folder) would bind another scan's group of that name: refused."""
    from cloudet.reduction import run_reduction

    root = _project(tmp_path)
    with pytest.raises(ValueError, match="names a scan"):
        run_reduction(measure_dir(root, "b"), _recipe())


def test_a_scan_without_pose_covariance_that_is_not_fixed_is_refused(tmp_path):
    root = _project(tmp_path)
    path = root / "registration" / "covariance.npz"
    z = dict(np.load(path))
    keep = [k for k, s in enumerate(z["scan_ids"]) if str(s) != "c"]
    z["scan_ids"], z["scan_columns"] = z["scan_ids"][keep], z["scan_columns"][keep]
    np.savez(path, **z)
    with pytest.raises(KeyError, match="neither fixed nor in covariance"):
        run_multiscan_reduction(root, _recipe())


def test_a_refit_group_makes_the_result_stale(tmp_path):
    from cloudet.reduction import write_geometry_json

    root = _project(tmp_path)
    doc = json.loads(write_geometry_json(tmp_path / "g.json", run_multiscan_reduction(root, _recipe())).read_text())
    rel = doc["uncertainty"]["groups"]["b/X_b/p0"][0]
    (root / rel).write_text((root / rel).read_text() + " ")
    assert "saved again" in reduction_registration_stale(doc, root)


def test_line_and_point_parts_add_up_and_lines_are_measured_near_the_faces(tmp_path):
    root = _project(tmp_path)
    r = _recipe()
    r["construct"].append({"op": "intersect_planes", "id": "L", "plane_a": "X", "plane_b": "Z"})
    res = run_multiscan_reduction(root, r)
    for rec in (res.points["P"], res.lines["L"]):
        s = rec["sigma"]
        assert s["total_mm"] ** 2 == pytest.approx(s["connection_mm"] ** 2 + s["fit_mm"] ** 2, rel=1e-9)
    ref = np.asarray(res.lines["L"]["sigma"]["reference_point"])
    assert np.linalg.norm(ref - np.array([950.0, 1000.0, 700.0])) < 400.0  # by the faces, not the origin


def test_a_value_where_it_folds_gets_no_1sigma(tmp_path):
    """The angle of two coplanar faces sits at the fold of |·| (0°): its derivative jumps there."""
    root = _project(tmp_path)
    r = _recipe()
    r["measures"].append({"id": "flat", "op": "angle_planes", "plane_a": "Z", "plane_b": "Z2"})
    s = _measure(run_multiscan_reduction(root, r), "flat")["sigma"]
    assert s["total_deg"] is None or "fold" in s.get("note", "")


# --------------------------------------------------------------------------- CLI


def test_cli_reduces_across_scans_with_the_1sigma_table(tmp_path, capsys):
    from cloudet.cli import main

    root = _project(tmp_path)
    recipe = tmp_path / "r.json"
    recipe.write_text(json.dumps(_recipe()))
    out = tmp_path / "g.json"
    assert main(["reduce", str(root), "--recipe", str(recipe), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "1σ" in text and "connection" in text and " d " in text and " P " in text
    assert json.loads(out.read_text())["measures"][0]["sigma"]["total_mm"] > 0
    assert main(["reduce", str(root), "--check", str(out)]) == 0
    assert "up to date" in capsys.readouterr().out
    t = root / "registration" / "transforms.json"
    t.write_text(t.read_text() + " ")
    assert main(["reduce", str(root), "--check", str(out)]) == 1
    assert "registration changed" in capsys.readouterr().out


def test_cli_suggests_faces_to_merge(tmp_path, capsys):
    from cloudet.cli import main

    root = _project(tmp_path)
    assert main(["reduce", str(root), "--suggest-faces"]) == 0
    text = capsys.readouterr().out
    assert "b/F_b1/p0" in text and "c/Z_c/p0" in text and '"scans"' in text


def test_cli_needs_a_recipe_unless_it_checks_or_suggests(tmp_path, capsys):
    from cloudet.cli import main

    assert main(["reduce", str(tmp_path)]) == 2


# --------------------------------------------------------------------------- tilt errors


def test_face_tilt_covariance_from_regions_of_block_size_or_delta():
    """The tilt of a face fitted to its regions' offsets: a 200 × 100 face cut into 100 mm regions
    (2 × 2: too few to measure their scatter) gets surface error per region; σ²(tilt about a1) = var / Σ v²."""
    from cloudet.reduction.multiscan import face_tilt_covariance

    rng = np.random.default_rng(2)
    pts = tf._bumpy_face(rng, 0.0, n=20000, noise=0.01)
    plane = tf._face_plane_of(pts, noise=0.01)
    cov, info = face_tilt_covariance(pts, plane, region_mm=100.0, face_sigma_mm=0.05)
    assert info["source"] == "delta" and info["n_regions"] == 4
    var = 0.05 ** 2 + 0.01 ** 2 / 5000
    assert np.sqrt(cov[0, 0]) == pytest.approx(np.sqrt(var / (4 * 50.0 ** 2)), rel=0.05)  # along a1 (200 mm)
    assert np.sqrt(cov[1, 1]) == pytest.approx(np.sqrt(var / (4 * 25.0 ** 2)), rel=0.05)  # along a2 (100 mm)
    # 25 mm regions (8 × 4): enough to measure their scatter; a bumpy face shows its own surface error
    bumpy = tf._bumpy_face(rng, 0.08, grid=4, n=40000, noise=0.01)
    cov_b, info_b = face_tilt_covariance(bumpy, tf._face_plane_of(bumpy, 0.01), region_mm=50.0, face_sigma_mm=0.05)
    assert info_b["source"] == "regions" and 0.02 < info_b["region_sigma_mm"] < 0.14  # surface error/√2 ≈ 0.057, 5 dof
    flat = tf._bumpy_face(rng, 0.0, grid=4, n=40000, noise=0.01)
    _cov_f, info_f = face_tilt_covariance(flat, tf._face_plane_of(flat, 0.01), region_mm=50.0, face_sigma_mm=0.05)
    assert info_f["source"] == "regions" and info_f["region_sigma_mm"] < 0.01


TILTED = {("a", 8, "A60", (300.0, 1100.0, 700.0), (1, 0, 0), (0, 1, 0)),
          ("b", 8, "B60", (1000.0, 1100.0, 700.0), (0.5, 0, -0.8660254), (0, 1, 0))}


def test_the_angle_of_faces_in_two_scans_has_the_tilt_1sigma_of_their_size_and_delta(tmp_path):
    """Faces at 60° in scans a and b: the angle's plane-fit 1σ is that of each face's tilt about the
    axis both normals turn around, from its size and surface error (100 mm regions, 2 × 2)."""
    root = _project(tmp_path)
    rng = np.random.default_rng(4)
    for sid, gid, name, c, u, v in sorted(TILTED):
        pts, plane = tf._face(rng, c, u, v, noise=0.01)
        plane["mad_sigma_mm"] = 0.01
        save_group(measure_dir(root, sid), gid, name, points=pts, indices=np.arange(len(pts)) + 800,
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    r = {"version": 3, "units": "mm",
         "faces": {"A": {"from": "group", "kind": "plane", **_obs("a", "A60")},
                   "B": {"from": "group", "kind": "plane", **_obs("b", "B60")}},
         "construct": [], "measures": [{"id": "ang", "op": "angle_planes", "plane_a": "A", "plane_b": "B"}]}
    m = _measure(run_multiscan_reduction(root, r), "ang")
    assert m["value"] == pytest.approx(60.0, abs=0.5)
    var = 0.05 ** 2 + 0.01 ** 2 / 1000  # σ_surface² + σ²/N per region (4000 points, 4 regions)
    tilt = np.sqrt(var / (4 * 50.0 ** 2))  # each face turns about y: its 200 mm axis lever
    assert m["sigma"]["fit_deg"] == pytest.approx(np.degrees(np.sqrt(2) * tilt), rel=0.1)



# --------------------------------------------------------------------------- recipe version


def test_a_recipe_naming_scans_is_version_3_and_older_recipes_keep_theirs(tmp_path):
    """Version 3 = faces may name scans (older cloudet refuses it: "unsupported recipe version");
    single-scan recipes stay version 2 when written, and older ones read as before."""
    from cloudet.project.schema import MULTISCAN_RECIPE_VERSION, RECIPE_VERSION, migrate_recipe
    from cloudet.reduction import ReductionSession, load_recipe

    assert (RECIPE_VERSION, MULTISCAN_RECIPE_VERSION) == (2, 3)
    old = {**_recipe(), "version": 2}
    with pytest.raises(ValueError, match="version 3"):
        scan_face_specs(old)
    assert migrate_recipe(_recipe())["version"] == 3
    assert migrate_recipe({"version": 1, "faces": {"A": {"name": "G0"}}})["version"] == 2
    path = tmp_path / "r.json"
    path.write_text(json.dumps(_recipe()))
    assert load_recipe(path)["version"] == 3
    with pytest.raises(ValueError, match="unsupported recipe version"):
        migrate_recipe({**_recipe(), "version": 4})
    sess = ReductionSession()
    from cloudet.core.plane import Plane

    sess.bind_scanned("A", Plane(np.array([0, 0, 1.0]), 0.0), group_name="G0", group_id=0)
    assert sess.to_recipe()["version"] == 2  # a single-scan recipe is still written as version 2


def test_line_and_point_fit_parts_match_monte_carlo_of_offset_and_tilt_errors(tmp_path):
    """Only the faces' offset and tilt errors drawn at random (poses held): the spread of the corner
    P and of the line L = X ∩ Z is their plane-fit 1σ."""
    from cloudet.reduction.multiscan import _layout, _outputs, _session_for

    root = _project(tmp_path)
    r = _recipe()
    r["construct"].append({"op": "intersect_planes", "id": "L", "plane_a": "X", "plane_b": "Z"})
    models = []
    res = run_multiscan_reduction(root, r, model_out=models)
    model = models[0]
    records = {a: {"group_name": a, "group_id": -1, "plane_index": 0, "quality": {}} for a in model.faces}
    lay = _layout(_session_for(r, model.planes(), records), model.ref_points)
    F = model.fit_block()
    assert np.count_nonzero(F[1::3, 1::3]) > 0  # tilts are in
    L = np.linalg.cholesky(F + 1e-30 * np.eye(len(F)))
    rng = np.random.default_rng(8)
    ys = []
    for _ in range(800):
        z = np.zeros(model.size)
        z[model.n_pose:] = L @ rng.standard_normal(len(F))
        ys.append(_outputs(_session_for(r, model.planes(z), records), lay))
    ys = np.asarray(ys)
    for rec, key, head in ((res.points["P"], ("point", "P"), 3), (res.lines["L"], ("line", "L"), 2)):
        # the parts are given along the total's largest direction (so that they add up)
        v = np.linalg.eigh(np.asarray(rec["sigma"]["covariance"])[:head, :head])[1][:, -1]
        mc = np.cov(ys[:, lay.rows[key]][:, :head].T)
        assert np.sqrt(v @ mc @ v) == pytest.approx(rec["sigma"]["fit_mm"], rel=0.1), key
    assert res.lines["L"]["sigma"]["tilt_urad"] > 0



def test_without_a_saved_perfect_photogrammetry_covariance_the_share_is_not_given(tmp_path):
    root = _project(tmp_path, photo=True)
    perfect = root / "registration" / "covariance_perfect_photogrammetry.npz"
    z = dict(np.load(perfect))
    z["adjustment_id"] = np.array("another")  # saved with another registration
    np.savez(perfect, **z)
    res = run_multiscan_reduction(root, _recipe())
    assert _measure(res, "d")["sigma"]["photogrammetry_mm"] is None
    assert any("another registration" in n for n in res.uncertainty["notes"])
    perfect.unlink()
    res = run_multiscan_reduction(root, _recipe())
    assert _measure(res, "d")["sigma"]["photogrammetry_mm"] is None
    assert any("not saved" in n for n in res.uncertainty["notes"])


def test_an_adjustment_without_photogrammetry_leaves_no_perfect_covariance(tmp_path):
    from cloudet.registration.run import EdgeSet, adjust_project

    root = _project(tmp_path, photo=True)
    perfect = root / "registration" / "covariance_perfect_photogrammetry.npz"
    assert perfect.is_file()
    (root / "registration" / "photogrammetry.json").unlink()
    adjust_project(root, tf.PARAMS, EdgeSet())
    assert not perfect.exists()  # it would belong to the previous registration


# --------------------------------------------------------------------------- shared surface error with ICP


def test_faces_in_an_accepted_icp_overlap_are_warned_about(tmp_path, monkeypatch, capsys):
    """A face merged over two scans whose ICP edge is accepted, or a face where another scan's thinned
    cloud of an accepted edge lies: its surface error is in the edge too (warned; the 1σ is unchanged)."""
    import cloudet.reduction.multiscan as ms
    from cloudet.cli import main
    from cloudet.reduction import write_geometry_json

    root = _project(tmp_path)
    assert run_multiscan_reduction(root, _recipe()).uncertainty["warnings"] == []
    monkeypatch.setattr(ms, "_accepted_edge_pairs", lambda _root, _params: {frozenset(("a", "b")), frozenset(("b", "c"))})
    T = load_pose_covariance(root).transforms
    # c's thinned cloud covers X_b's face (b's frame → registered → c's frame)
    from cloudet.registration.faces import load_face_planes

    xb = next(p for p in load_face_planes(root) if p.label == "b/X_b/p0")
    grid = np.array([[0.0, u, v] for u in np.linspace(-90, 90, 19) for v in np.linspace(-45, 45, 10)])
    a1, a2 = xb.corners[1] - xb.corners[0], xb.corners[3] - xb.corners[0]
    a1, a2 = a1 / np.linalg.norm(a1), a2 / np.linalg.norm(a2)
    pts_b = xb.center + grid[:, 1:2] * a1 + grid[:, 2:3] * a2
    pts_w = pts_b @ T["b"][:3, :3].T + T["b"][:3, 3]
    pts_c = (pts_w - T["c"][:3, 3]) @ T["c"][:3, :3]
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.registration.edge_cache import scan_cloud_identity
    from cloudet.registration.scans import load_scans, resolve_cloud_path

    sc = next(x for x in load_scans(root).scans if x.id == "c")
    ply = resolve_cloud_path(root, sc)
    ply.parent.mkdir(parents=True, exist_ok=True)
    write_ply_xyz(ply, pts_c)
    cache = root / "scans" / "c" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / f"register_v{tf.PARAMS.voxel_mm:g}.npy", pts_c)
    meta = cache / f"register_v{tf.PARAMS.voxel_mm:g}.json"
    meta.write_text(json.dumps(scan_cloud_identity(root, sc)))
    res = run_multiscan_reduction(root, _recipe())
    w = res.uncertainty["warnings"]
    assert any("faces.Z" in x and "a and b" in x for x in w)  # merged over a and b, edge a–b accepted
    assert any("faces.X" in x and "b/X_b/p0" in x and "c" in x for x in w)  # c's cloud of edge b–c covers it
    assert not any("faces.Z2" in x for x in w)
    meta.write_text(json.dumps({"size_bytes": 1, "content_sha1": "0"}))  # a cache of another cloud: not used
    assert not any("faces.X" in x for x in run_multiscan_reduction(root, _recipe()).uncertainty["warnings"])
    meta.write_text(json.dumps(scan_cloud_identity(root, sc)))
    recipe = tmp_path / "r.json"
    recipe.write_text(json.dumps(_recipe()))
    assert main(["reduce", str(root), "--recipe", str(recipe), "-o", str(tmp_path / "g.json")]) == 0
    assert "warning:" in capsys.readouterr().out


# --------------------------------------------------------------------------- aligned frame


def test_aligned_1sigma_of_points_planes_and_lines_moves_with_the_frame(tmp_path):
    """Frame: axis L = X ∩ Z, origin P (all from the faces). In it, P is the origin (no 1σ left) while
    its survey 1σ is that of the scans; planes and lines get an aligned 1σ too."""
    from cloudet.reduction.session import build_frame_spec

    root = _project(tmp_path)
    r = _recipe()
    r["construct"].append({"op": "intersect_planes", "id": "L", "plane_a": "X", "plane_b": "Z"})
    r["frame"] = build_frame_spec(axis="L", origin="P")
    res = run_multiscan_reduction(root, r)
    assert res.points["P"]["sigma"]["total_mm"] > 0.1
    al = res.aligned
    assert al["points"]["P"]["sigma"]["total_mm"] < 1e-6
    for kind, eid in (("planes", "Y"), ("planes", "Z2"), ("lines", "L")):
        s = al[kind][eid]["sigma"]
        assert s["total_mm"] is not None and "reference_point" in s, (kind, eid)
    assert al["planes"]["Y"]["sigma"]["total_mm"] != pytest.approx(res.planes["Y"]["sigma"]["total_mm"], rel=0.05)


# --------------------------------------------------------------------------- GUI table


def test_the_table_rows_say_which_scans_each_result_comes_from_and_its_1sigma(tmp_path):
    pytest.importorskip("PySide6")
    from cloudet.ui.across_scans_panel import result_rows

    root = _project(tmp_path)
    rows = {r[0]: r for r in result_rows(run_multiscan_reduction(root, _recipe()))}
    z = rows["Z"]
    assert z[1] == "plane" and "a/M_a + b/M_b + c/M_c" in z[2] and "merged 3" in z[2]
    assert float(z[3]) > 0 and float(z[4]) >= 0 and float(z[5]) > 0 and z[6] == "—"
    assert rows["X"][2] == "b/X_b" and rows["P"][2] == "(constructed)"
    # a point's 1σ along x, y and z (µm), besides its largest direction (§5); the largest is not below any
    xyz = [float(x) for x in rows["P"][7].split(" / ")]
    assert len(xyz) == 3 and all(x > 0 for x in xyz) and float(rows["P"][3]) >= max(xyz) - 0.05
    assert rows["Z"][7] == "" and rows["d"][7] == ""
    assert rows["d"][1].startswith("distance_point_plane = ") and float(rows["d"][3]) > 0


# --------------------------------------------------------------------------- perfect photogrammetry, saved files


def test_the_saved_perfect_photogrammetry_covariance_matches_a_perfect_adjustment(tmp_path):
    """Conditioning the posterior on the photogrammetry's marker layout (up to its similarity) is the
    limit of an adjustment with a perfect photogrammetry: the photogrammetry share agrees with it."""
    import cloudet.registration.faces as faces_mod
    from cloudet.registration.propagate import PoseCovariance

    root = _project(tmp_path, photo=True)
    res = run_multiscan_reduction(root, _recipe())
    s = _measure(res, "d")["sigma"]
    assert s["photogrammetry_mm"] > 1e-4
    readj = faces_mod._perfect_photogrammetry_pose(root, tf.PARAMS)
    assert isinstance(readj, PoseCovariance)
    import cloudet.reduction.multiscan as ms

    real = ms._saved_perfect_photogrammetry
    ms._saved_perfect_photogrammetry = lambda root, reg, pose: (PoseCovariance(readj.covariance, readj.origin,
                                                                               readj.scan_columns, pose.transforms), "")
    try:
        ref = _measure(run_multiscan_reduction(root, _recipe()), "d")["sigma"]["photogrammetry_mm"]
    finally:
        ms._saved_perfect_photogrammetry = real
    assert s["photogrammetry_mm"] == pytest.approx(ref, rel=0.02)


def test_registration_files_of_different_adjustments_are_refused(tmp_path):
    """transforms.json is written last, after the files it names by its adjustment id; a covariance
    left from another adjustment (a save cut short) is refused, not mixed."""
    root = _project(tmp_path, photo=True)
    reg = json.loads((root / "registration" / "transforms.json").read_text())
    cov = root / "registration" / "covariance.npz"
    z = dict(np.load(cov))
    assert str(z["adjustment_id"]) == reg["adjustment_id"]
    z["adjustment_id"] = np.array("another")
    np.savez(cov, **z)
    with pytest.raises(ValueError, match="different adjustments"):
        run_multiscan_reduction(root, _recipe())


def test_a_save_cut_before_transforms_json_leaves_the_previous_registration(tmp_path, monkeypatch):
    import cloudet.registration.inputs as inputs_mod
    import cloudet.registration.results as run_mod
    from cloudet.registration.run import EdgeSet, adjust_project

    root = _project(tmp_path, photo=True)
    before = (root / "registration" / "transforms.json").read_text()

    real = run_mod.write_json_atomic

    def cut(path, *a, **k):
        if Path(path).name == "transforms.json":
            raise OSError("disk full")
        return real(path, *a, **k)

    monkeypatch.setattr(run_mod, "write_json_atomic", cut)
    with pytest.raises(OSError):
        adjust_project(root, tf.PARAMS, EdgeSet())
    monkeypatch.undo()
    assert (root / "registration" / "transforms.json").read_text() == before
    # the failed save was undone at once: the covariance files are the old ones again, not a mix
    run_multiscan_reduction(root, _recipe())
    assert not (root / "registration" / "previous.new").exists()

    # without that undo (a crash), the mix is refused, and the next recovery makes the set whole
    from cloudet.registration.run import save_registration

    monkeypatch.setattr(run_mod, "write_json_atomic", cut)
    monkeypatch.setattr(run_mod, "_undo", lambda root: None)
    with pytest.raises(OSError):
        adjust_project(root, tf.PARAMS, EdgeSet())
    monkeypatch.undo()
    with pytest.raises(ValueError, match="different adjustments"):
        run_multiscan_reduction(root, _recipe())  # the new covariance files with the old transforms.json
    run_mod.recover_previous(root)
    assert (root / "registration" / "transforms.json").read_text() == before
    run_multiscan_reduction(root, _recipe())



def test_the_summary_has_each_entitys_1sigma():
    from cloudet.reduction.session import ReductionResult, geometry_summary_dict

    r = ReductionResult(points={"P": {"xyz": [1.0, 2.0, 3.0], "sigma": {"total_mm": 0.25}}},
                        planes={"A": {"normal": [0, 0, 1.0], "d": 0.0}})
    out = geometry_summary_dict(r)
    assert out["points"]["P"]["sigma_mm"] == 0.25 and "sigma_mm" not in out["planes"]["A"]


def test_a_large_face_counts_at_most_max_tilt_regions_regions():
    """Regions are not independent over a whole face (warps): a face cut into more regions than the
    cap (default 9, as 3 × 3) has the tilt error of the cap's count, not smaller."""
    from cloudet.reduction.multiscan import DEFAULT_MAX_TILT_REGIONS, face_tilt_covariance

    rng = np.random.default_rng(6)
    pts = tf._bumpy_face(rng, 0.05, grid=8, n=60000, noise=0.01, size=(400.0, 200.0))
    plane = tf._face_plane_of(pts, noise=0.01)
    free, info_free = face_tilt_covariance(pts, plane, region_mm=50.0, face_sigma_mm=0.05, max_regions=None)
    capped, info = face_tilt_covariance(pts, plane, region_mm=50.0, face_sigma_mm=0.05)
    assert DEFAULT_MAX_TILT_REGIONS == 9 and info_free["n_regions"] == 32
    assert info["counted_regions"] == 9
    assert capped == pytest.approx(free * 32 / 9)
    small, info_small = face_tilt_covariance(pts, plane, region_mm=200.0, face_sigma_mm=0.05)  # 2 × 2: under the cap
    assert info_small["counted_regions"] == info_small["n_regions"] == 4


def test_cli_sets_the_cap_of_tilt_regions(tmp_path):
    from cloudet.cli import main

    root = _project(tmp_path)
    recipe = tmp_path / "r.json"
    recipe.write_text(json.dumps(_recipe()))
    out = tmp_path / "g.json"
    assert main(["reduce", str(root), "--recipe", str(recipe), "-o", str(out), "--max-tilt-regions", "4"]) == 0
    doc = json.loads(out.read_text())
    assert doc["uncertainty"]["max_tilt_regions"] == 4


def test_a_project_of_one_scan_reduces_across_scans_without_a_registration(tmp_path):
    """One scan, never registered (Mark and Register skipped): Reduce across scans holds it fixed — the
    identity, no pose uncertainty — and the results are the faces' own, with only the fit's 1σ."""
    from cloudet.registration.scans import Scan, ScanSet, save_scans

    root = tmp_path / "proj"
    root.mkdir()
    save_scans(root, ScanSet([Scan("only", "only.ply", fixed=False)]))
    rng = np.random.default_rng(3)
    for gid, name, c, u, v in ((0, "Z", (0.0, 0.0, 700.0), (1, 0, 0), (0, 1, 0)),
                               (1, "X", (200.0, 0.0, 700.0), (0, 1, 0), (0, 0, 1)),
                               (2, "Y", (0.0, 200.0, 700.0), (0, 0, 1), (1, 0, 0))):
        pts, plane = tf._face(rng, c, u, v)
        save_group(measure_dir(root, "only"), gid, name, points=pts, indices=np.arange(len(pts)) + 100 * gid,
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    recipe = {"version": 3, "units": "mm",
              "faces": {k: {"from": "group", "kind": "plane", "scan": "only", "name": k} for k in ("Z", "X", "Y")},
              "construct": [{"op": "intersect_three_planes", "id": "P", "plane_a": "Z", "plane_b": "X",
                             "plane_c": "Y"}]}
    assert not (root / "registration").exists()
    res = run_multiscan_reduction(root, recipe)
    sig = res.points["P"]["sigma"]
    assert sig["connection_mm"] == pytest.approx(0.0, abs=1e-12) and sig["total_mm"] > 0
    assert any("no registration" in n for n in res.uncertainty["notes"])
    assert reduction_registration_stale(res.to_dict(), root) is None  # still no registration: up to date
    (root / "registration").mkdir()
    (root / "registration" / "transforms.json").write_text("{}")
    assert "registration was made since" in reduction_registration_stale(res.to_dict(), root)
    (root / "registration" / "transforms.json").unlink()
    # a second scan, disabled: still the lone enabled scan (up to date); enabled instead of it: stale
    save_scans(root, ScanSet([Scan("only", "only.ply"), Scan("other", "other.ply", enabled=False)]))
    assert reduction_registration_stale(res.to_dict(), root) is None
    assert run_multiscan_reduction(root, recipe).points["P"]["sigma"]["connection_mm"] == pytest.approx(0.0, abs=1e-12)
    save_scans(root, ScanSet([Scan("only", "only.ply", enabled=False), Scan("other", "other.ply")]))
    assert "no longer the project's only enabled scan" in reduction_registration_stale(res.to_dict(), root)
    # two scans enabled and no registration: refused as before
    save_scans(root, ScanSet([Scan("only", "only.ply"), Scan("other", "other.ply")]))
    with pytest.raises(FileNotFoundError, match="no readable registration"):
        run_multiscan_reduction(root, recipe)


def test_only_offsets_rotations_and_the_frame_depend_on_a_faces_sign():
    """§4 (D63): the faces an offset, a rotation or the frame is built from (directly or through steps)."""
    from cloudet.reduction.multiscan import sign_dependent_faces

    faces = {k: {"from": "group", "kind": "plane", "scan": "a", "name": k} for k in "ABCDE"}
    recipe = {"version": 3, "faces": faces, "construct": [
        {"op": "intersect_planes", "id": "L", "plane_a": "A", "plane_b": "B"},
        {"op": "intersect_line_plane", "id": "P", "line": "L", "plane": "C"},
        {"op": "offset", "id": "D5", "plane": "D", "distance_mm": 5.0},
    ]}
    assert sign_dependent_faces(recipe) == {"D"}
    recipe["construct"].append({"op": "rotate_point_about_line", "id": "Q", "point": "P", "line": "L",
                                "angle_deg": 30.0})
    assert sign_dependent_faces(recipe) == {"A", "B", "C", "D"}
    assert sign_dependent_faces({"faces": faces, "construct": [], "frame": {"axis": "E"}}) == {"E"}


def test_a_face_whose_sign_convention_flips_is_refused_only_where_it_matters():
    """A scan turned 180° about z: its +x face is −x registered (another sign by Plane's rule). Its centre or
    an intersection does not depend on that; an offset of it does (refused, as before)."""
    from cloudet.reduction.multiscan import MultiScanModel
    from cloudet.registration.faces import FacePlane
    from cloudet.registration.propagate import PoseCovariance

    T = np.eye(4)
    T[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {"a": T})
    corners = np.array([[0, -50, -50], [0, 50, -50], [0, 50, 50], [0, -50, 50]], float) + [10.0, 0, 0]
    face = FacePlane("a", "X", 0, np.array([1.0, 0, 0]), np.array([10.0, 0, 0]), corners, 5000, 0.02)
    MultiScanModel(pose, {"X": [face]}, 0.05, fixed=frozenset({"a"}), sign_faces=frozenset())
    with pytest.raises(ValueError, match="sign convention"):
        MultiScanModel(pose, {"X": [face]}, 0.05, fixed=frozenset({"a"}), sign_faces=frozenset({"X"}))
    with pytest.raises(ValueError, match="sign convention"):  # None: every face (as before)
        MultiScanModel(pose, {"X": [face]}, 0.05, fixed=frozenset({"a"}))


def test_a_face_saved_by_name_follows_the_name_and_old_recipes_still_run(tmp_path):
    """§3: a recipe face {"face": name, "scans": [...]} takes the name's members as faces.json has them now
    (a re-pick is followed); a name no longer there keeps the saved members; version 2 / 3 recipes without
    names are unchanged. named_face_plane is the GLS merge of the name's members."""
    from cloudet.reduction.multiscan import named_face_plane
    from cloudet.registration.named_faces import (FaceMember, NamedFaces, face_spec, follow_names, load_faces,
                                                  save_faces)

    root = _project(tmp_path)
    save_faces(root, NamedFaces({"Top": tuple(FaceMember(s, "measure", f"M_{s}") for s in "abc")}))
    spec = face_spec(load_faces(root), "Top")
    assert spec["face"] == "Top" and [o["scan"] for o in spec["scans"]] == ["a", "b", "c"]
    old = {"version": 3, "units": "mm", "faces": {"Z": {"from": "group", "kind": "plane", "face": "Top",
                                                         "scans": [_obs("a", "M_a")]}}, "construct": [], "export": ["Z"]}
    followed, changed = follow_names(root, old)
    assert changed == ["Top"] and len(followed["faces"]["Z"]["scans"]) == 3 and len(old["faces"]["Z"]["scans"]) == 1
    res = run_multiscan_reduction(root, old)
    assert len(res.planes["Z"]["observations"]) == 3
    save_faces(root, NamedFaces({}))  # the name is gone: the members saved in the recipe
    assert len(run_multiscan_reduction(root, old).planes["Z"]["observations"]) == 1
    assert len(run_multiscan_reduction(root, _recipe()).planes["Z"]["observations"]) == 3  # no names: as before
    save_faces(root, NamedFaces({"Top": tuple(FaceMember(s, "measure", f"M_{s}") for s in "abc")}))
    plane, rec = named_face_plane(root, "Top")
    n = np.asarray(plane.normal) * np.sign(plane.normal[2])
    assert np.allclose(n, [0, 0, 1], atol=1e-3) and abs(-plane.d * np.sign(plane.normal[2]) - 700.0) < 0.05
    assert rec["sigma"]["total_mm"] > 0 and len(rec["observations"]) == 3


def test_merged_observations_are_compared_at_one_common_point_with_their_tilts():
    """§2 of the range request (D69): two scans' fits of one face 1 m apart, b's tilted 1 mrad (within its
    tilt 1σ of 1 mrad). Compared at their own centres (as before) the offsets would differ by 0.5 mm against
    a 50 µm surface error; at the common point (the centre of both extents) the difference is b's tilt over its 500 mm
    lever arm, which its tilt covariance holds: accepted. Without the tilt error it is refused."""
    from cloudet.reduction.multiscan import MultiScanModel
    from cloudet.registration.faces import FacePlane
    from cloudet.registration.propagate import PoseCovariance

    pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {"a": np.eye(4), "b": np.eye(4)})
    sq = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], float)
    a = FacePlane("a", "F", 0, np.array([0, 0, 1.0]), np.zeros(3), sq, 20000, 0.02)
    t = 1e-3
    nb = np.array([np.sin(t), 0, np.cos(t)])
    b = FacePlane("b", "F", 0, nb, np.array([1000.0, 0, 0]), sq + [1000.0, 0, 0], 20000, 0.02)
    tilt = np.diag([1e-6, 1e-6])
    m = MultiScanModel(pose, {"F": [a, b]}, 0.05, fixed=frozenset({"a", "b"}), tilts={a.label: tilt, b.label: tilt})
    c = m.consistency["F"]
    assert np.allclose(c["at"], [500.0, 0, 0]) and c["chi2"] < c["chi2_limit"]
    assert abs(c["residuals_mm"][0] - c["residuals_mm"][1]) == pytest.approx(0.5, abs=0.01)
    with pytest.raises(ValueError, match="disagree"):
        MultiScanModel(pose, {"F": [a, b]}, 0.05, fixed=frozenset({"a", "b"}))


def test_saved_face_and_explicit_face_id_reduce_to_the_same_plane(tmp_path):
    from shutil import copytree

    from cloudet.cli import main
    from cloudet.objects.model import Face, Objects, Source, save_objects
    from cloudet.objects.reduction_io import load_reduction_inputs
    from cloudet.reduction.multiscan import reduce_observations
    from cloudet.registration.faces import scan_groups_dir
    from cloudet.registration.named_faces import FaceMember, NamedFaces, recipe_from_faces, save_faces

    root = _project(tmp_path)
    copytree(scan_groups_dir(root, "a", "measure"), scan_groups_dir(root, "a", "register"), dirs_exist_ok=True)
    named = NamedFaces().with_member("Platform", FaceMember("a", "register", "M_a", 0))
    save_faces(root, named)
    expected = run_multiscan_reduction(root, recipe_from_faces(named)).planes["Platform"]

    model = Objects(unassigned=[Face("top-face", "Renamed platform", sources=[Source("mark", "a", group_id=9)])])
    save_objects(root, model)
    recipe = {"version": 3, "faces": {"Platform": {"face_id": "top-face", "face_sigma_mm": 0.085}}}
    inputs = load_reduction_inputs(root, recipe)
    actual = reduce_observations(recipe, inputs).planes["Platform"]
    np.testing.assert_allclose(actual["normal"], expected["normal"], atol=1e-9, rtol=0)
    assert actual["d"] == pytest.approx(expected["d"], abs=1e-6)
    assert actual["sigma"] == expected["sigma"]
    np.testing.assert_allclose(inputs.observations["Platform"][0].face.normal, expected["normal"], atol=1e-9)

    file = tmp_path / "recipe.json"
    file.write_text(json.dumps(recipe))
    out = tmp_path / "geometry.json"
    assert main(["reduce", str(root), "--objects", "--recipe", str(file), "-o", str(out)]) == 0
    assert json.loads(out.read_text())["planes"]["Platform"]["d"] == actual["d"]


def test_object_reduction_accepts_picked_vertices_and_a_photo_only_face(tmp_path):
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.objects.model import Face, Objects, Source, save_objects
    from cloudet.objects.reduction_io import load_reduction_inputs
    from cloudet.reduction.multiscan import reduce_observations
    from cloudet.registration.files import transforms_path
    from cloudet.registration.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
    from cloudet.registration.scans import scan_cloud_path

    root = _project(tmp_path)
    x, y = np.meshgrid(np.linspace(800, 1100, 42), np.linspace(850, 1150, 42))
    cloud = np.c_[x.ravel(), y.ravel(), np.full(x.size, 800.0)]
    write_ply_xyz(scan_cloud_path(root, "a"), cloud)
    save_objects(root, Objects(unassigned=[
        Face("pick-a", "Picked", sources=[Source("pick", "a", region=np.arange(len(cloud)))]),
        Face("photo-a", "Photo only", photo=("A", "B", "C", "D", "E")),
    ]))
    save_photogrammetry(root, PhotoSet([
        PhotoPoint("A", (0., 0., 600.)), PhotoPoint("B", (100., 0., 600.)), PhotoPoint("C", (0., 100., 600.)),
        PhotoPoint("D", (100., 100., 800.), use=False), PhotoPoint("E", (200., 200., 800.)),
    ], sigma_mm=0.2))
    path = transforms_path(root)
    reg = json.loads(path.read_text())
    reg["reference"] = {"kind": "photogrammetry"}
    reg["photogrammetry"] = {"similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.]}}
    path.write_text(json.dumps(reg))
    recipe = {"version": 3, "faces": {"pick-a": {}, "photo-a": {"photogrammetry": {"exclude": ["E"]}}}}
    inputs = load_reduction_inputs(root, recipe)
    np.testing.assert_array_equal(inputs.observations["pick-a"][0].points, cloud)
    assert inputs.photo["photo-a"].names == ("A", "B", "C")
    assert inputs.face_sigma_mm == 0.0 and inputs.observations["photo-a"] == []
    result = reduce_observations(recipe, inputs)
    assert result.planes["pick-a"]["d"] == pytest.approx(-800.)
    assert result.planes["photo-a"]["d"] == pytest.approx(-600.)
