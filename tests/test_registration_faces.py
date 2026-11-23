"""Pairs of fitted faces across scans: the 1σ of their relative position along the normal."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.project.store import RegistrationParams, save_group
from cloudet.registration.faces import evaluate_faces, load_face_planes
from cloudet.registration.multiscan import measure_dir
from cloudet.registration.photogrammetry import match_project
from cloudet.registration.run import EdgeSet, adjust_project

import test_registration_photogrammetry as tp

PARAMS = RegistrationParams(variance_components=False)


def _face(rng, centre, u, v, size=(200.0, 100.0), n=4000, noise=0.03):
    """Points of a flat face (scan frame), a plane fit entry and its normal."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    nrm = np.cross(u, v)
    a = rng.uniform(-0.5, 0.5, (n, 2)) * size
    pts = np.asarray(centre) + a[:, :1] * u + a[:, 1:] * v + rng.normal(0, noise, (n, 1)) * nrm
    return pts, {"plane_index": 0, "normal": nrm.tolist(), "d": float(-nrm @ np.asarray(centre)),
                 "n_points": n, "status": "ok", "mad_sigma_mm": noise, "threshold_mm": 0.1,
                 "inlier_local": np.arange(n)}


def _project(tmp_path, *, photo=False):
    """The photogrammetry test network (scans a, b, c), adjusted, with a face
    group in Measure: a: two parallel faces (F_a1, F_a2), b and c: one each."""
    root, _truth = tp._project(tmp_path)
    if not photo:
        (root / "registration" / "photogrammetry.json").unlink()
    adjust_project(root, PARAMS, EdgeSet())
    if photo:
        match_project(root, PARAMS)
        adjust_project(root, PARAMS, EdgeSet())
    rng = np.random.default_rng(3)
    faces = {"a": [((300.0, 1000.0, 700.0), (1, 0, 0), (0, 1, 0)), ((300.0, 1000.0, 760.0), (1, 0, 0), (0, 1, 0))],
             "b": [((1000.0, 1000.0, 700.0), (1, 0, 0), (0, 1, 0))],
             "c": [((1700.0, 1000.0, 700.0), (1, 0, 0), (0, 1, 0))]}
    for sid, items in faces.items():
        for gid, (c, u, v) in enumerate(items):
            pts, plane = _face(rng, c, u, v)
            save_group(measure_dir(root, sid), gid, f"F_{sid}{gid + 1}", points=pts, indices=np.arange(len(pts)) + 10 * gid,
                       coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
    return root


def test_face_planes_are_read_from_the_measure_groups(tmp_path):
    root = _project(tmp_path)
    planes = load_face_planes(root)
    assert sorted(p.label for p in planes) == ["a/F_a1/p0", "a/F_a2/p0", "b/F_b1/p0", "c/F_c1/p0"]
    p = next(p for p in planes if p.label == "a/F_a1/p0")
    np.testing.assert_allclose(p.center, [300.0, 1000.0, 700.0], atol=3.0)
    assert p.corners.shape == (4, 3) and p.n_points == 4000 and p.sigma_point_mm == pytest.approx(0.03)
    assert np.ptp(p.corners[:, 0]) == pytest.approx(200.0, rel=0.1)


def test_a_pair_in_one_scan_has_no_scan_connection_term_but_keeps_the_surface_error(tmp_path):
    """Within one scan the pose cancels; the plane fits keep δ (long_sigma_mm)
    however many points they have."""
    root = _project(tmp_path)
    res = evaluate_faces(root, params=PARAMS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1/p0", "a/F_a2/p0"})
    assert pair.same_scan and pair.pose_um == pytest.approx(0.0, abs=1e-6)
    delta = PARAMS.long_sigma_mm
    assert pair.fit_um >= np.sqrt(2) * delta * 1e3 * 0.999          # two faces, δ each, not reduced by N
    assert abs(pair.gap_mm) == pytest.approx(60.0, abs=0.5)  # signed along n_B
    assert pair.photo_um is None


def test_a_pair_across_scans_has_a_scan_connection_term_evaluated_at_the_worst_corner(tmp_path):
    root = _project(tmp_path)
    res = evaluate_faces(root, params=PARAMS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1/p0", "c/F_c1/p0"})
    assert not pair.same_scan and pair.pose_um > 0
    assert pair.sigma_um == pytest.approx(np.hypot(pair.pose_um, pair.fit_um), rel=1e-6)
    assert pair.worst_point in ("centre", "corner 1", "corner 2", "corner 3", "corner 4")
    centre_only = evaluate_faces(root, params=PARAMS, corners=False)
    same = next(r for r in centre_only.pairs if {r.a, r.b} == {"a/F_a1/p0", "c/F_c1/p0"})
    assert pair.pose_um >= same.pose_um - 1e-9


def test_pairs_over_the_limit_say_what_dominates(tmp_path):
    root = _project(tmp_path)
    res = evaluate_faces(root, params=PARAMS, limit_um=1.0)
    over = res.over_limit()
    assert over and all(r.sigma_um > 1.0 for r in over)
    assert all(r.dominant in ("scan connection", "plane fit", "photogrammetry") for r in over)
    same = next(r for r in over if r.same_scan)
    assert same.dominant == "plane fit"


def test_the_photogrammetry_share_of_the_scan_connection(tmp_path):
    """With photogrammetry in the registration, the share it leaves in the scan
    connection (the difference from a perfect photogrammetry) is split out."""
    root = _project(tmp_path, photo=True)
    res = evaluate_faces(root, params=PARAMS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1/p0", "c/F_c1/p0"})
    assert pair.photo_um is not None and 0 < pair.photo_um <= pair.pose_um + 1e-9
    no_photo = evaluate_faces(root, params=replace(PARAMS, use_photogrammetry=False))
    assert all(r.photo_um is None for r in no_photo.pairs)


def test_cli_evaluates_the_faces(tmp_path, capsys):
    from cloudet.cli import main

    root = _project(tmp_path)
    out = tmp_path / "faces.json"
    assert main(["evaluate-faces", str(root), "--limit-um", "1", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "4 faces" in text and "6 pairs" in text and "a/F_a1/p0" in text
    doc = json.loads(out.read_text())
    assert len(doc["pairs"]) == 6 and {"sigma_um", "pose_um", "fit_um", "photo_um", "dominant"} <= set(doc["pairs"][0])
    assert main(["evaluate-faces", str(tmp_path / "nothing")]) == 1
