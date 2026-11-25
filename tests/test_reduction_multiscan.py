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


def _project(tmp_path, *, photo=False):
    root = tf._project(tmp_path, photo=photo)
    rng = np.random.default_rng(11)
    for sid, gid, name, c, u, v in sorted(EXTRA):
        pts, plane = tf._face(rng, c, u, v)
        save_group(measure_dir(root, sid), gid, name, points=pts, indices=np.arange(len(pts)) + 100 * gid,
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    return root


def _obs(scan, name):
    return {"scan": scan, "name": name, "plane_index": 0}


def _recipe(*, merged=True):
    """Z: the z = 700 face (merged over a, b, c, or a's alone); X (b), Y (c): a corner P = Z ∩ X ∩ Y;
    measures: P to a's upper face Z2, and the angle between X and Z."""
    z = {"from": "group", "kind": "plane", "scans": [_obs("a", "F_a1"), _obs("b", "F_b1"), _obs("c", "F_c1")]}
    if not merged:
        z = {"from": "group", "kind": "plane", "scan": "a", "name": "F_a1"}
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
           (planes["a/F_a1/p0"], planes["b/F_b1/p0"], planes["c/F_c1/p0"])]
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
