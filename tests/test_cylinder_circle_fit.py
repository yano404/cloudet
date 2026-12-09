"""Synthetic tests for cylinder and circle fitting (diameter-based API)."""

from __future__ import annotations


import numpy as np
import pytest

from cloudet.core.circle import Circle, robust_fit_circle
from cloudet.core.cylinder import Cylinder, distances_to_axis, refine_cylinder_geometric
from cloudet.core.picking import PickParams
from cloudet.data.store import SourceInfo, load_fitted_circle, save_manifest
from cloudet.data.schema import circle_from_json, circle_to_json
from support import save_group
from support import read_project_json


def _circle_cloud(
    *,
    center=None,
    normal=None,
    diameter_mm: float = 50.0,
    n: int = 400,
    noise: float = 0.05,
    seed: int = 1,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    nrm = np.array([0.0, 0.0, 1.0]) if normal is None else np.asarray(normal, dtype=np.float64)
    nrm = nrm / np.linalg.norm(nrm)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(nrm, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1)
    r = 0.5 * diameter_mm
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    # Slight radial jitter around the ring
    rr = r + rng.normal(0.0, noise, size=n)
    pts = c + rr[:, None] * np.cos(theta)[:, None] * e1 + rr[:, None] * np.sin(theta)[:, None] * e2
    pts += rng.normal(0.0, 0.5 * noise, size=pts.shape) * nrm
    return pts


def test_distances_to_axis_matches_cross():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(2000, 3))
    p = np.array([0.1, -0.2, 0.3])
    u = np.array([0.2, 0.8, -0.3])
    u = u / np.linalg.norm(u)
    got = distances_to_axis(pts, p, u)
    ref = np.linalg.norm(np.cross(pts - p, u), axis=1)
    assert got == pytest.approx(ref, rel=1e-12, abs=1e-12)


def test_refine_recovers_center_on_short_arc():
    true_d = 80.0
    r = 0.5 * true_d
    rng = np.random.default_rng(21)
    # ~70° arc only (algebraic circle bias is severe here).
    theta = rng.uniform(-0.6, 0.6, size=300)
    z = rng.uniform(-30.0, 30.0, size=300)
    pts = np.column_stack([
        r * np.cos(theta) + rng.normal(0, 0.15, size=300),
        r * np.sin(theta) + rng.normal(0, 0.15, size=300),
        z,
    ])
    # Biased init: axis OK, center shifted outward (typical algebraic failure).
    init = Cylinder(
        point=np.array([15.0, 0.0, 0.0]),
        direction=np.array([0.0, 0.0, 1.0]),
        diameter_mm=true_d,
        diameter_fixed=True,
    )
    geo = refine_cylinder_geometric(
        pts, init, diameter_mm=true_d, diameter_fixed=True, lock_direction=True
    )
    err_geo = float(np.linalg.norm(geo.point[:2]))
    assert err_geo < 5.0


def test_robust_fit_circle_free_and_fixed():
    true_d = 50.0
    pts = _circle_cloud(diameter_mm=true_d, seed=11)
    free = robust_fit_circle(pts, threshold=0.5, seed=0, ransac_iterations=300)
    assert abs(free.circle.diameter_mm - true_d) < 1.5
    assert abs(abs(free.circle.normal[2]) - 1.0) < 0.1

    fixed = robust_fit_circle(
        pts,
        threshold=0.5,
        seed=0,
        diameter_mm=true_d,
        diameter_fixed=True,
        ransac_iterations=300,
    )
    assert fixed.circle.diameter_fixed
    assert fixed.circle.diameter_mm == pytest.approx(true_d)
    assert np.linalg.norm(fixed.circle.center[:2]) < 1.0


def test_robust_fit_circle_locks_provided_plane():
    """UV / Groups face: center must stay on the given plane (no plane re-fit)."""
    from cloudet.core.plane import Plane

    true_d = 50.0
    # Tilted support plane; points have small out-of-plane noise so a re-fit
    # would drift the normal if it were allowed.
    n = np.array([0.2, -0.1, 1.0], dtype=np.float64)
    n = n / np.linalg.norm(n)
    plane = Plane(n, -3.0)
    origin = -plane.d * plane.normal
    # Build an orthonormal UV on the locked plane.
    tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, tmp)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    rng = np.random.default_rng(7)
    theta = rng.uniform(0, 2 * np.pi, size=180)
    r = 0.5 * true_d
    xy = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    pts = origin + xy[:, 0:1] * u + xy[:, 1:2] * v
    pts = pts + rng.normal(0.0, 0.15, size=pts.shape) * n  # out-of-plane only
    pts = pts + rng.normal(0.0, 0.05, size=pts.shape)  # tiny isotropic

    res = robust_fit_circle(
        pts,
        threshold=0.8,
        seed=0,
        plane=plane,
        diameter_mm=true_d,
        diameter_fixed=True,
        ransac_iterations=400,
    )
    assert abs(float(res.circle.normal @ plane.normal)) > 0.999
    assert abs(float(plane.signed_distances(res.circle.center.reshape(1, 3))[0])) < 1e-9
    assert res.circle.diameter_mm == pytest.approx(true_d)


def test_recipe_binds_a_circle(tmp_path):
    from cloudet.measure.reduction_session import ReductionSession

    params = PickParams()
    cir_pts = _circle_cloud(n=200, seed=1)
    cir = Circle(
        center=[0, 0, 0],
        normal=[0, 0, 1],
        diameter_mm=50.0,
        diameter_fixed=True,
    )
    save_group(
        tmp_path,
        1,
        "hole",
        cir_pts,
        None,
        None,
        None,
        detection=params,
        fit_summary={
            "circles": [
                {
                    "circle_index": 0,
                    **circle_to_json(cir),
                    "n_points": 200,
                    "status": "ok",
                }
            ]
        },
    )
    save_manifest(tmp_path, SourceInfo(path="s.ply", n_points=200), params, n_groups=1)
    recipe = {
        "version": 2,
        "units": "mm",
        "faces": {
            "hole_center": {
                "from": "group",
                "name": "hole",
                "kind": "circle",
                "diameter_mm": 50.0,
                "diameter_fixed": True,
            },
        },
        "construct": [],
        "export": ["hole_center"],
    }
    sess = ReductionSession.from_recipe(recipe, project_dir=tmp_path)
    assert sess.kind_of("hole_center") == "point"
    assert sess._face_specs["hole_center"]["diameter_fixed"] is True


def test_circle_json_roundtrip(tmp_path):
    cir = Circle(
        center=[1.0, 2.0, 3.0],
        normal=[0.0, 0.0, 1.0],
        diameter_mm=50.0,
        diameter_fixed=False,
    )
    assert circle_from_json(circle_to_json(cir)).diameter_mm == 50.0

    pts = _circle_cloud(n=100, seed=0)
    params = PickParams()
    fit = {
        "planes": [],
        "circles": [
            {
                "circle_index": 0,
                **circle_to_json(cir),
                "n_points": 50,
                "status": "ok",
                "reasons": [],
                "mad_sigma_mm": 0.04,
                "threshold_mm": 0.5,
            }
        ],
    }
    save_group(
        tmp_path,
        0,
        "bore",
        pts,
        None,
        None,
        None,
        detection=params,
        fit_summary=fit,
    )
    save_manifest(tmp_path, SourceInfo(path="s.ply", n_points=100), params, n_groups=1)
    loaded_r = load_fitted_circle(tmp_path, name="bore")
    assert loaded_r.circle.diameter_mm == pytest.approx(50.0)
    doc = read_project_json(tmp_path / "groups" / "group_000.json")
    assert "circles" in doc["fit"]

    from cloudet.data.store import load_group_fit

    restored = load_group_fit(tmp_path, 0)
    assert restored is not None
    assert len(restored.get("circles") or []) == 1
    assert restored["circles"][0]["diameter_mm"] == pytest.approx(50.0)


def test_load_fitted_circle_by_index(tmp_path):
    from cloudet.core.circle import Circle
    from cloudet.data.schema import circle_to_json
    from cloudet.data.store import load_fitted_circle, save_manifest
    from support import save_group
    from cloudet.data.store import SourceInfo
    from cloudet.core.picking import PickParams

    pts = np.zeros((30, 3), dtype=np.float64)
    pts[:, 0] = np.linspace(-10, 10, 30)
    cir0 = Circle(center=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0], diameter_mm=40.0)
    cir1 = Circle(center=[100.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0], diameter_mm=55.0)
    fit = {
        "planes": [],
        "circles": [
            {"circle_index": 0, **circle_to_json(cir0), "n_points": 10, "status": "ok"},
            {"circle_index": 1, **circle_to_json(cir1), "n_points": 12, "status": "ok"},
        ],
    }
    save_group(
        tmp_path, 0, "face", pts, None, None, None,
        detection=PickParams(), fit_summary=fit,
    )
    save_manifest(tmp_path, SourceInfo(path="s.ply", n_points=30), PickParams(), n_groups=1)
    r0 = load_fitted_circle(tmp_path, name="face", circle_index=0)
    r1 = load_fitted_circle(tmp_path, name="face", circle_index=1)
    assert r0.circle.diameter_mm == pytest.approx(40.0)
    assert r1.circle.diameter_mm == pytest.approx(55.0)
    assert r1.circle_index == 1


def test_circle_inlier_indices_roundtrip(tmp_path):
    """Circle inliers persist like plane ``*_p*_indices.npy``."""
    from cloudet.data.store import load_group_fit
    from support import load_inlier_indices

    pts = _circle_cloud(n=120, seed=9)
    group_idx = np.arange(500, 620, dtype=np.int64)
    local_cir = np.array([1, 3, 7], dtype=np.int64)
    cir = Circle(
        center=[0, 0, 0],
        normal=[0, 0, 1],
        diameter_mm=50.0,
        diameter_fixed=True,
    )
    params = PickParams()
    save_group(
        tmp_path,
        3,
        "mixed",
        pts,
        group_idx,
        None,
        None,
        detection=params,
        fit_summary={
            "planes": [],
            "circles": [
                {
                    "circle_index": 0,
                    **circle_to_json(cir),
                    "n_points": 3,
                    "status": "ok",
                    "support_plane_index": 0,
                    "inlier_local": local_cir,
                }
            ],
        },
    )
    src_cir = load_inlier_indices(tmp_path, 3, "circles", 0)
    assert np.array_equal(src_cir, group_idx[local_cir])

    doc = read_project_json(tmp_path / "groups" / "group_003.json")
    assert doc["fit"]["circles"][0]["inlier_indices_file"] == "group_003_s1_cir0_indices.npy"

    restored = load_group_fit(tmp_path, 3, group_idx)
    assert restored is not None
    assert np.array_equal(restored["circles"][0]["inlier_local"], local_cir)
    save_group(
        tmp_path,
        3,
        "mixed",
        pts,
        group_idx,
        None,
        None,
        detection=params,
        fit_summary={
            "planes": [],
        },
    )
    doc2 = read_project_json(tmp_path / "groups" / "group_003.json")
    assert "circles" not in doc2["fit"] or not doc2["fit"]["circles"]
    left = sorted(p.name for p in (tmp_path / "groups").glob("group_003_*_indices.npy"))
    assert left == ["group_003_s2_indices.npy"]
