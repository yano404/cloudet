"""Synthetic tests for cylinder and circle fitting."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.circle import Circle, robust_fit_circle
from cloudet.core.cylinder import Cylinder, distances_to_axis, refine_cylinder_geometric
from cloudet.core.picking import PickParams
from cloudet.core.plane import Plane
from cloudet.data.manifest import SourceInfo, save_manifest
from cloudet.data.mark_planes.fits import load_plane_fit
from cloudet.data.schema import circle_from_json, circle_to_json
from tests.support.project_records import load_inlier_indices, read_project_json, save_plane


def _circle_cloud(
    *,
    center=None,
    normal=None,
    diameter_mm: float = 50.0,
    point_count: int = 400,
    noise: float = 0.05,
    seed: int = 1,
) -> np.ndarray:
    random = np.random.default_rng(seed)
    centre = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    unit_normal = np.array([0.0, 0.0, 1.0]) if normal is None else np.asarray(normal, dtype=np.float64)
    unit_normal = unit_normal / np.linalg.norm(unit_normal)
    reference_axis = np.array([1.0, 0.0, 0.0]) if abs(unit_normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first_axis = np.cross(unit_normal, reference_axis)
    first_axis /= np.linalg.norm(first_axis)
    second_axis = np.cross(unit_normal, first_axis)
    radius = 0.5 * diameter_mm
    theta = random.uniform(0.0, 2.0 * np.pi, size=point_count)
    # Slight radial jitter around the ring
    varied_radii = radius + random.normal(0.0, noise, size=point_count)
    points = (centre + varied_radii[:, None] * np.cos(theta)[:, None] * first_axis
              + varied_radii[:, None] * np.sin(theta)[:, None] * second_axis)
    points += random.normal(0.0, 0.5 * noise, size=points.shape) * unit_normal
    return points


def test_distances_to_axis_matches_cross():
    random = np.random.default_rng(0)
    points = random.normal(size=(2000, 3))
    axis_point = np.array([0.1, -0.2, 0.3])
    axis_direction = np.array([0.2, 0.8, -0.3])
    axis_direction = axis_direction / np.linalg.norm(axis_direction)
    distances = distances_to_axis(points, axis_point, axis_direction)
    cross_distances = np.linalg.norm(np.cross(points - axis_point, axis_direction), axis=1)
    assert distances == pytest.approx(cross_distances, rel=1e-12, abs=1e-12)


def test_refine_recovers_center_on_short_arc():
    diameter = 80.0
    radius = 0.5 * diameter
    random = np.random.default_rng(21)
    # ~70° arc only (algebraic circle bias is severe here).
    theta = random.uniform(-0.6, 0.6, size=300)
    z = random.uniform(-30.0, 30.0, size=300)
    points = np.column_stack([
        radius * np.cos(theta) + random.normal(0, 0.15, size=300),
        radius * np.sin(theta) + random.normal(0, 0.15, size=300),
        z,
    ])
    # Biased init: axis OK, center shifted outward (typical algebraic failure).
    initial_cylinder = Cylinder(
        point=np.array([15.0, 0.0, 0.0]),
        direction=np.array([0.0, 0.0, 1.0]),
        diameter_mm=diameter,
        diameter_fixed=True,
    )
    refined = refine_cylinder_geometric(
        points, initial_cylinder, diameter_mm=diameter, diameter_fixed=True, lock_direction=True
    )
    centre_error = float(np.linalg.norm(refined.point[:2]))
    assert centre_error < 5.0


@pytest.fixture(scope="module")
def fifty_mm_circle():
    return 50.0, _circle_cloud(diameter_mm=50.0, seed=11)


def test_free_fit_estimates_diameter(fifty_mm_circle):
    """Free circle fit estimates the diameter."""
    diameter, points = fifty_mm_circle
    fit = robust_fit_circle(points, threshold=0.5, seed=0, ransac_iterations=300)
    assert abs(fit.circle.diameter_mm - diameter) < 1.5
    assert abs(abs(fit.circle.normal[2]) - 1.0) < 0.1


def test_fixed_fit_keeps_diameter(fifty_mm_circle):
    """Fixed circle fit respects the diameter."""
    diameter, points = fifty_mm_circle
    fit = robust_fit_circle(points, threshold=0.5, seed=0, diameter_mm=diameter,
                            diameter_fixed=True, ransac_iterations=300)
    assert fit.circle.diameter_fixed
    assert fit.circle.diameter_mm == pytest.approx(diameter)
    assert np.linalg.norm(fit.circle.center[:2]) < 1.0


def test_robust_fit_keeps_given_plane():
    """A fit with a given plane keeps its centre and normal on that plane."""

    diameter = 50.0
    # Tilted support plane; points have small out-of-plane noise so a re-fit
    # would drift the normal if it were allowed.
    normal = np.array([0.2, -0.1, 1.0], dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    plane = Plane(normal, -3.0)
    origin = -plane.d * plane.normal
    # Build an orthonormal UV on the locked plane.
    reference_axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, reference_axis)
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    random = np.random.default_rng(7)
    theta = random.uniform(0, 2 * np.pi, size=180)
    radius = 0.5 * diameter
    xy = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
    points = origin + xy[:, 0:1] * u + xy[:, 1:2] * v
    points = points + random.normal(0.0, 0.15, size=points.shape) * normal  # out-of-plane only
    points = points + random.normal(0.0, 0.05, size=points.shape)  # tiny isotropic

    fit = robust_fit_circle(
        points,
        threshold=0.8,
        seed=0,
        plane=plane,
        diameter_mm=diameter,
        diameter_fixed=True,
        ransac_iterations=400,
    )
    assert abs(float(fit.circle.normal @ plane.normal)) > 0.999
    assert abs(float(plane.signed_distances(fit.circle.center.reshape(1, 3))[0])) < 1e-9
    assert fit.circle.diameter_mm == pytest.approx(diameter)


def test_circle_json_roundtrip(tmp_path):
    circle = Circle(
        center=[1.0, 2.0, 3.0],
        normal=[0.0, 0.0, 1.0],
        diameter_mm=50.0,
        diameter_fixed=False,
    )
    assert circle_from_json(circle_to_json(circle)).diameter_mm == 50.0

    points = _circle_cloud(point_count=100, seed=0)
    params = PickParams()
    fit = {
        "plane": None,
        "circles": [
            {
                "circle_index": 0,
                **circle_to_json(circle),
                "n_points": 50,
                "status": "ok",
                "reasons": [],
                "mad_sigma_mm": 0.04,
                "threshold_mm": 0.5,
            }
        ],
    }
    save_plane(
        tmp_path,
        0,
        "bore",
        points,
        None,
        None,
        None,
        detection=params,
        fit_summary=fit,
    )
    save_manifest(tmp_path, SourceInfo(path="s.ply", n_points=100), params, n_planes=1)
    doc = read_project_json(tmp_path / "planes" / "plane_000.json")
    assert "circles" in doc["fit"]

    restored = load_plane_fit(tmp_path, 0)
    assert restored is not None
    assert len(restored.get("circles") or []) == 1
    assert restored["circles"][0]["diameter_mm"] == pytest.approx(50.0)


def test_saved_circles_keep_their_indices(tmp_path):

    points = np.zeros((30, 3), dtype=np.float64)
    points[:, 0] = np.linspace(-10, 10, 30)
    first_circle = Circle(center=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0], diameter_mm=40.0)
    second_circle = Circle(center=[100.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0], diameter_mm=55.0)
    fit = {
        "plane": None,
        "circles": [
            {"circle_index": 0, **circle_to_json(first_circle), "n_points": 10, "status": "ok"},
            {"circle_index": 1, **circle_to_json(second_circle), "n_points": 12, "status": "ok"},
        ],
    }
    save_plane(
        tmp_path, 0, "face", points, None, None, None,
        detection=PickParams(), fit_summary=fit,
    )
    save_manifest(tmp_path, SourceInfo(path="s.ply", n_points=30), PickParams(), n_planes=1)
    circles = load_plane_fit(tmp_path, 0)["circles"]
    assert {circle["circle_index"]: circle["diameter_mm"] for circle in circles} == {0: 40.0, 1: 55.0}


def test_circle_inlier_indices_roundtrip(tmp_path):
    """Circle inliers retain their source and plane-local indices on save."""

    points = _circle_cloud(point_count=120, seed=9)
    plane_indices = np.arange(500, 620, dtype=np.int64)
    local_circle_indices = np.array([1, 3, 7], dtype=np.int64)
    circle = Circle(
        center=[0, 0, 0],
        normal=[0, 0, 1],
        diameter_mm=50.0,
        diameter_fixed=True,
    )
    params = PickParams()
    save_plane(
        tmp_path,
        3,
        "mixed",
        points,
        plane_indices,
        None,
        None,
        detection=params,
        fit_summary={
            "plane": None,
            "circles": [
                {
                    "circle_index": 0,
                    **circle_to_json(circle),
                    "n_points": 3,
                    "status": "ok",
                    "inlier_local": local_circle_indices,
                }
            ],
        },
    )
    source_circle_indices = load_inlier_indices(tmp_path, 3, "circles", 0)
    assert np.array_equal(source_circle_indices, plane_indices[local_circle_indices])

    doc = read_project_json(tmp_path / "planes" / "plane_003.json")
    assert doc["fit"]["circles"][0]["inlier_indices_file"] == "plane_003_s1_cir0_indices.npy"

    restored = load_plane_fit(tmp_path, 3, plane_indices)
    assert restored is not None
    assert np.array_equal(restored["circles"][0]["inlier_local"], local_circle_indices)
    save_plane(
        tmp_path,
        3,
        "mixed",
        points,
        plane_indices,
        None,
        None,
        detection=params,
        fit_summary={
            "plane": None,
        },
    )
    updated_document = read_project_json(tmp_path / "planes" / "plane_003.json")
    assert "circles" not in updated_document["fit"] or not updated_document["fit"]["circles"]
    remaining_indices_files = sorted(p.name for p in (tmp_path / "planes").glob("plane_003_*_indices.npy"))
    assert remaining_indices_files == ["plane_003_s2_indices.npy"]
