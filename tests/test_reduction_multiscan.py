"""Reduction across scans with 1σ (design notes)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from cloudet.project.store import save_group
from cloudet.reduction.multiscan import (
    reduction_registration_stale,
    run_multiscan_reduction,
    scan_face_specs,
    suggest_face_merges,
)
from cloudet.registration.multiscan import measure_dir
from cloudet.registration.propagate import PlaneObservation, load_pose_covariance, merge_planes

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
        "version": 2, "units": "mm",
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
    return {"version": 2, "units": "mm", "faces": {k: {"from": "group", "kind": "plane", **v} for k, v in f.items()},
            "construct": [{"op": "intersect_three_planes", "id": "P", "plane_a": "Z", "plane_b": "X", "plane_c": "Y"}],
            "measures": [{"id": "d", "op": "distance_point_plane", "point": "P", "plane": "Z2"}]}


def _measure(result, mid):
    return next(m for m in result.measures if m["id"] == mid)


# --------------------------------------------------------------------------- recipe


def test_single_scan_recipes_are_not_taken_for_multiscan_ones():
    assert scan_face_specs({"faces": {"A": {"from": "group", "name": "G0"}}}) is None


def test_a_recipe_mixing_faces_with_and_without_scans_or_naming_scans_for_cylinders_is_refused():
    with pytest.raises(ValueError, match="name no scan"):
        scan_face_specs({"faces": {"A": {"scan": "a", "name": "G0"}, "B": {"name": "G1"}}})
    with pytest.raises(ValueError, match="only planes"):
        scan_face_specs({"faces": {"A": {"scan": "a", "name": "G0", "kind": "cylinder"}}})
    with pytest.raises(ValueError, match="listed twice"):
        scan_face_specs({"faces": {"A": {"scans": [_obs("a", "G0"), _obs("a", "G0")]}}})


# --------------------------------------------------------------------------- 1σ


def test_a_merged_face_has_the_offset_variance_of_the_gls_merge(tmp_path):
    """The face's 1σ at its reference point (the GLS-weighted centroid) is the merge's offset 1σ."""
    root = _project(tmp_path)
    res = run_multiscan_reduction(root, _recipe())
    sig = res.planes["Z"]["sigma"]
    from cloudet.registration.faces import load_face_planes

    planes = {p.label: p for p in load_face_planes(root)}
    obs = [PlaneObservation(p.scan, p.normal, p.center, n_points=p.n_points, delta_mm=0.05,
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
    assert s["connection_mm"] < 1e-6 and s["fit_mm"] > 0.05  # δ of the faces stays
    assert s["total_mm"] == pytest.approx(s["fit_mm"])


def test_merging_the_face_over_scans_changes_its_1sigma(tmp_path):
    root = _project(tmp_path)
    one = run_multiscan_reduction(root, _recipe(merged=False)).planes["Z"]["sigma"]
    three = run_multiscan_reduction(root, _recipe()).planes["Z"]["sigma"]
    assert three["fit_mm"] < one["fit_mm"]  # three independent fits of one face


def test_the_photogrammetry_share_of_the_connection(tmp_path):
    root = _project(tmp_path, photo=True)
    res = run_multiscan_reduction(root, _recipe())
    s = _measure(res, "d")["sigma"]
    assert res.uncertainty["photogrammetry"] and s["photogrammetry_mm"] is not None
    assert 0.0 <= s["photogrammetry_mm"] <= s["connection_mm"] + 1e-12
    assert _measure(run_multiscan_reduction(_project(tmp_path / "np"), _recipe()), "d")["sigma"]["photogrammetry_mm"] is None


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
