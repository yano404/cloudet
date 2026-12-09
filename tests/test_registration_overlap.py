"""Overlap check of two registered scans: surface differences per cube against the predicted 1σ."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.register.overlap_analysis import check_overlap_points, section, write_overlap
from cloudet.core.pose_uncertainty import PoseCovariance


def _plane_points(rng, n, size=(2000.0, 1000.0), noise=0.01):
    xy = (rng.uniform(-0.5, 0.5, (n, 2)) * size)
    return np.c_[xy, rng.normal(0, noise, n)]


def _pose(qa=1e-8, qb=1e-8, qab=0.0):
    C = np.zeros((12, 12))
    C[:6, :6] = np.eye(6) * qa
    C[6:, 6:] = np.eye(6) * qb
    C[:6, 6:] = C[6:, :6] = np.eye(6) * qab
    return PoseCovariance(C, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})


def _rot_x(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def test_a_known_offset_and_tilt_come_back():
    """B is A's surface moved 100 µm along the normal and turned 100 µrad about x: the cubes'
    differences are 100 µm at the centre, the tilt 100 µrad (along y)."""
    rng = np.random.default_rng(1)
    a = _plane_points(rng, 400_000)
    b = _plane_points(rng, 400_000) @ _rot_x(1e-4).T + [0, 0, 0.1]
    res = check_overlap_points("a", "b", a, b, _pose())
    s = res.summary
    assert s["n_cells"] >= 150
    assert s["offset_um"] == pytest.approx(100.0, abs=3.0)
    assert s["tilt_urad"] == pytest.approx(100.0, abs=5.0)
    assert abs(s["tilt_v_urad"] if abs(s["tilt_v_urad"]) > abs(s["tilt_u_urad"]) else s["tilt_u_urad"]) == pytest.approx(100.0, abs=5.0)
    centre = min(res.cells, key=lambda c: np.hypot(c.center[0], c.center[1]))
    assert centre.median_um == pytest.approx(100.0, abs=10.0) and centre.n_b > 100
    assert all(c.spread_um < 20 for c in res.cells)  # 10 µm noise per point


def test_the_predicted_sigma_uses_the_blocks_between_the_two_scans():
    rng = np.random.default_rng(2)
    a = _plane_points(rng, 50_000, size=(500.0, 500.0))
    b = _plane_points(rng, 50_000, size=(500.0, 500.0))
    free = check_overlap_points("a", "b", a, b, _pose(1e-8, 1e-8, 0.0))
    tied = check_overlap_points("a", "b", a, b, _pose(1e-8, 1e-8, 1e-8))  # the same pose error: no relative one
    assert free.summary["mean_sigma_um"] > 0.05 and tied.summary["mean_sigma_um"] < 1e-6
    assert free.cells[0].ratio == pytest.approx(free.cells[0].median_um / free.cells[0].sigma_um)


def test_a_step_in_the_surface_does_not_mix_its_two_levels():
    """Two parallel levels 2 mm apart (inside the overlap radius) in every cube: each point of B is
    compared with A's local plane where it is, so B moved 50 µm reads 50 µm, not a mix of the levels."""
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 600, (300_000, 2))
    z = np.where((xy[:, 0] // 37) % 2 == 0, 0.0, 2.0) + rng.normal(0, 0.01, len(xy))
    a = np.c_[xy, z]
    xy_b = rng.uniform(0, 600, (300_000, 2))
    b = np.c_[xy_b, np.where((xy_b[:, 0] // 37) % 2 == 0, 0.0, 2.0) + 0.05 + rng.normal(0, 0.01, len(xy_b))]
    res = check_overlap_points("a", "b", a, b, _pose())
    assert res.summary["n_cells"] >= 25
    assert res.summary["median_um"] == pytest.approx(50.0, abs=3.0)
    assert all(c.spread_um < 25 for c in res.cells)


def test_the_section_gives_both_scans_points_along_a_line():
    rng = np.random.default_rng(4)
    a = _plane_points(rng, 200_000, size=(400.0, 400.0))
    b = _plane_points(rng, 200_000, size=(400.0, 400.0)) + [0, 0, 0.2]
    cut = section(a, b, [0, 0, 0], [1, 0, 0], [0, 0, 1], length_mm=300.0, half_mm=1.0)
    sa, ha = cut["a"]
    sb, hb = cut["b"]
    assert len(sa) > 300 and len(sb) > 300 and np.abs(sa).max() <= 150.0
    assert np.median(hb) - np.median(ha) == pytest.approx(200.0, abs=5.0)  # µm


def test_write_overlap_writes_json_csv_and_a_markdown_table(tmp_path):
    rng = np.random.default_rng(5)
    a = _plane_points(rng, 50_000, size=(500.0, 500.0))
    res = check_overlap_points("a", "b", a, a + [0, 0, 0.05], _pose())
    files = write_overlap([res], tmp_path)
    exported = json.loads((tmp_path / "overlap_a_b.json").read_text())
    assert exported["format"] == "cloudet.export.overlap"
    doc = exported["body"]
    assert doc["summary"]["n_cells"] == len(doc["cells"]) > 0 and "ratio" in doc["cells"][0]
    assert (tmp_path / "overlap_a_b.csv").read_text().splitlines()[0].startswith("x_mm,")
    assert "| a–b |" in (tmp_path / "summary.md").read_text()
    assert len(files) == 3


def test_cli_checks_pairs_and_all_edges(tmp_path, capsys):
    """A registered project whose scans a and b see one face (written into each scan's frame by its
    transform): their overlap differs by ~0; --all-edges takes every saved ICP edge."""
    from cloudet.cli import main
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.pose_files import load_pose_covariance
    from cloudet.data.scans import load_scans, resolve_cloud_path

    import test_registration_faces as tf

    root = tf._project(tmp_path)
    T = load_pose_covariance(root).transforms
    rng = np.random.default_rng(6)
    for sid in ("a", "b"):
        world = _plane_points(rng, 100_000, size=(600.0, 600.0)) + [1000.0, 1000.0, 700.0]
        local = (world - T[sid][:3, 3]) @ T[sid][:3, :3]
        scan = next(s for s in load_scans(root).scans if s.id == sid)
        path = resolve_cloud_path(root, scan)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_ply_xyz(path, local)
    out = tmp_path / "out"
    assert main(["check-overlap", str(root), "--pair", "a", "b", "--out", str(out)]) == 0
    exported = json.loads((out / "overlap_a_b.json").read_text())
    assert exported["format"] == "cloudet.export.overlap"
    doc = exported["body"]
    assert doc["summary"]["n_cells"] >= 25 and abs(doc["summary"]["median_um"]) < 5.0
    assert "a–b" in capsys.readouterr().out
    assert main(["check-overlap", str(root), "--all-edges", "--out", str(out)]) == 0  # no edges saved: says so
    assert "no ICP edges" in capsys.readouterr().out



def test_a_surface_crossing_a_s_does_not_count_near_their_intersection():
    """B sees the floor sparsely and walls standing on it densely (as scan_11 near scan_8's floor): B's
    wall points within the overlap radius of the floor near a wall's foot are not floor points (B's
    local plane there faces another way), so they do not move the floor's difference."""
    rng = np.random.default_rng(7)
    floor_a = np.c_[rng.uniform(0, 300, (200_000, 2)), rng.normal(0, 0.01, 200_000)]
    floor_b = np.c_[rng.uniform(0, 300, (20_000, 2)), 0.05 + rng.normal(0, 0.01, 20_000)]
    walls = [np.c_[x0 + rng.normal(0, 0.01, 150_000), rng.uniform(0, 300, 150_000), rng.uniform(0, 100, 150_000)]
             for x0 in (50.0, 250.0)]  # walls x = x0 rising from the floor
    res = check_overlap_points("a", "b", floor_a, np.vstack([floor_b, *walls]), _pose())
    assert res.summary["n_cells"] >= 4
    assert max(abs(c.median_um - 50.0) for c in res.cells) < 15.0
