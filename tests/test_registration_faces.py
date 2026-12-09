"""Pairs of fitted faces across scans: the 1σ of their relative position along the normal."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.store import RegistrationParams
from support import save_group
from support import read_project_json
from cloudet.measure.saved_faces import evaluate_faces, load_face_planes
from cloudet.data.layout import measure_dir
from cloudet.register.photo_matching import match_project
from cloudet.register.run import EdgeSet, adjust_project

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
    """Within one scan the pose cancels; the plane fits keep surface error (face_sigma_mm)
    however many points they have."""
    root = _project(tmp_path)
    res = evaluate_faces(root, params=PARAMS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1/p0", "a/F_a2/p0"})
    assert pair.same_scan and pair.pose_um == pytest.approx(0.0, abs=1e-6)
    delta = PARAMS.face_sigma_mm
    assert pair.fit_um >= np.sqrt(2) * delta * 1e3 * 0.999          # two faces, surface error each, not reduced by N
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


def test_explicit_coordinate_convention_is_checked_in_plain_json(tmp_path):
    from cloudet.data.registration_files import load_registration, transforms_path

    path = transforms_path(tmp_path)
    path.parent.mkdir()
    path.write_text(json.dumps({"transforms": {"a": np.eye(4).tolist()},
                               "coordinate_convention": "registration_to_scan_export"}))
    with pytest.raises(ValueError, match="unsupported coordinate convention"):
        load_registration(tmp_path)


def test_cli_evaluates_the_faces(tmp_path, capsys):
    from cloudet.cli import main

    root = _project(tmp_path)
    out = tmp_path / "faces.json"
    assert main(["evaluate-faces", str(root), "--limit-um", "1", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "4 faces" in text and "6 pairs" in text and "a/F_a1/p0" in text
    exported = json.loads(out.read_text())
    assert exported["format"] == "cloudet.export.face_evaluation"
    doc = exported["body"]
    assert len(doc["pairs"]) == 6 and {"sigma_um", "pose_um", "fit_um", "photo_um", "dominant"} <= set(doc["pairs"][0])
    assert main(["evaluate-faces", str(tmp_path / "nothing")]) == 1


# --- measuring surface error ---------------------------------------------------------------


def test_delta_from_gaps_recovers_delta_beside_known_variances():
    from cloudet.measure.saved_faces import delta_from_gaps

    rng = np.random.default_rng(0)
    v0 = rng.uniform(0.02, 0.08, 2000) ** 2                    # pose + noise, 20-80 um, known per pair
    for delta in (0.05, 0.1):
        g = rng.normal(size=2000) * np.sqrt(v0 + 2 * delta ** 2)
        d2, se = delta_from_gaps(g, v0)
        assert abs(d2 - delta ** 2) < 3 * se and np.sqrt(d2) == pytest.approx(delta, rel=0.15)
    g = rng.normal(size=2000) * np.sqrt(v0)                     # no surface error
    d2, se = delta_from_gaps(g, v0)
    assert d2 >= 0.0 and d2 < 3 * se
    # the standard error is the estimate's scatter over repeated surveys
    v0 = rng.uniform(0.02, 0.08, 300) ** 2
    est = [delta_from_gaps(rng.normal(size=300) * np.sqrt(v0 + 2 * 0.1 ** 2), v0) for _ in range(300)]
    assert np.std([d for d, _ in est]) == pytest.approx(np.mean([s for _, s in est]), rel=0.15)


def _bumpy_face(rng, delta, *, grid=3, n=9000, noise=0.03, tilt=(0.0, 0.0), size=(200.0, 100.0)):
    """A face z = tilt·(x, y) whose grid × grid regions are offset by N(0, surface error)."""
    xy = rng.uniform(0, 1, (n, 2)) * size
    cell = np.minimum((xy / size * grid).astype(int), grid - 1)
    off = rng.normal(scale=delta, size=(grid, grid)) if delta > 0 else np.zeros((grid, grid))
    z = xy @ np.asarray(tilt) + off[cell[:, 0], cell[:, 1]] + rng.normal(scale=noise, size=n)
    return np.c_[xy, z]


def _face_plane_of(pts, noise=0.03):
    from cloudet.measure.saved_faces import FacePlane

    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2] * np.sign(vt[2][2])
    a1 = vt[0]
    a2 = np.cross(n, a1)
    e1, e2 = (pts - c) @ a1, (pts - c) @ a2
    corners = np.array([c + s1 * a1 + s2 * a2 for s1, s2 in
                        ((e1.min(), e2.min()), (e1.max(), e2.min()), (e1.max(), e2.max()), (e1.min(), e2.max()))])
    return FacePlane("s", "F", 0, n, c, corners, len(pts), noise)


def test_region_offsets_measure_the_surface_error_at_the_region_scale():
    from cloudet.measure.saved_faces import region_offsets

    rng = np.random.default_rng(1)
    scat, noise = [], []
    for _ in range(30):                                          # pooled: 30 faces × 6 degrees of freedom
        pts = _bumpy_face(rng, 0.05)
        off, cnt = region_offsets(pts, _face_plane_of(pts))
        assert len(off) == 9 and cnt.sum() == len(pts)
        scat.append(np.sum(off ** 2) / (len(off) - 3))
        noise.append(np.mean(0.03 ** 2 / cnt))
    assert np.sqrt(np.mean(scat) - np.mean(noise)) == pytest.approx(0.05, rel=0.2)
    for tilt in ((0.0, 0.0), (0.01, -0.02)):                     # flat, and tilted as a whole: nothing
        pts = _bumpy_face(rng, 0.0, tilt=tilt)
        off, cnt = region_offsets(pts, _face_plane_of(pts))
        assert np.sqrt(np.sum(off ** 2) / 6) < 0.005


def _delta_project(tmp_path, *, delta_faces, delta_regions, n_faces=40):
    """The photogrammetry network, adjusted; ``n_faces`` faces each seen by
    scans a, b and c (each scan's fit of a face off by N(0, delta_faces)
    along the normal), and 20 faces seen by scan a only whose regions are
    off by N(0, delta_regions)."""
    from cloudet.core.se3 import apply

    root, _truth = tp._project(tmp_path)
    adjust_project(root, PARAMS, EdgeSet())
    match_project(root, PARAMS)
    adjust_project(root, PARAMS, EdgeSet())
    rng = np.random.default_rng(7)
    gid = {s: 0 for s in tp.TRUE_POSES}

    def save(sid, world_pts, name):
        pts = apply(np.linalg.inv(tp.TRUE_POSES[sid]), world_pts)
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        n = vt[2]
        plane = {"plane_index": 0, "normal": n.tolist(), "d": float(-n @ c), "n_points": len(pts), "status": "ok",
                 "mad_sigma_mm": 0.03, "threshold_mm": 0.1, "inlier_local": np.arange(len(pts))}
        save_group(measure_dir(root, sid), gid[sid], name, points=pts, indices=np.arange(len(pts)),
                   coarse_plane=None, clicked=None, fit_summary={"planes": [plane]})
        gid[sid] += 1

    def frame(rng):
        from cloudet.core.se3 import so3_exp

        R = so3_exp(rng.normal(size=3))
        return R, rng.uniform(200, 1800, 3)

    for k in range(n_faces):
        R, t = frame(rng)
        local = _bumpy_face(rng, 0.0, n=3000)
        for sid in tp.TRUE_POSES:
            lp = local + [0.0, 0.0, rng.normal(scale=delta_faces)]
            save(sid, (lp - [100.0, 50.0, 0.0]) @ R.T + t, f"F{k}")
    for k in range(20):
        R, t = frame(rng)
        save("a", (_bumpy_face(rng, delta_regions) - [100.0, 50.0, 0.0]) @ R.T + t, f"G{k}")
    return root


def test_delta_is_measured_from_faces_in_several_scans_and_from_regions(tmp_path):
    from cloudet.measure.saved_faces import estimate_delta

    root = _delta_project(tmp_path, delta_faces=0.3, delta_regions=0.08)
    est = estimate_delta(root, max_gap_mm=3.0)
    assert len(est.pairs) == 3 * 40                              # a-b, a-c, b-c of each face, nothing else
    assert all(p.a.split("/")[1] == p.b.split("/")[1] for p in est.pairs)
    assert est.multi_delta_um == pytest.approx(300.0, rel=0.3) and est.multi_sigma_um > 0
    single = [r for r in est.regions if r.single_scan]
    assert len(single) == 20 and all(r.face.split("/")[1].startswith("G") for r in single)
    assert est.single_delta_um == pytest.approx(80.0, rel=0.12)       # K − 3 dof (K would give 0.82×)
    doc = est.to_json()
    assert {"multi_delta_um", "single_delta_um", "pairs", "regions"} <= set(doc)


def test_cli_estimates_delta(tmp_path, capsys):
    from cloudet.cli import main

    root = _delta_project(tmp_path, delta_faces=0.3, delta_regions=0.08, n_faces=10)
    out = tmp_path / "delta.json"
    assert main(["evaluate-faces", str(root), "--estimate-delta", "--max-gap-mm", "3", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "faces in 2+ scans" in text and "faces in one scan" in text
    exported = json.loads(out.read_text())
    assert exported["format"] == "cloudet.export.face_surface_error"
    assert exported["body"]["pairs"]


def test_faces_an_edge_aligned_are_compared_without_that_edge(tmp_path, monkeypatch):
    """An ICP edge between a and b aligns their overlapping faces, so in the
    registration their gaps are residuals; surface error comes from the adjustment
    without the a–b edge (with it, surface error is too small)."""
    import cloudet.measure.surface_error as faces_mod
    import cloudet.register.adjustment_inputs as inputs_mod
    import cloudet.register.run as run_mod
    from cloudet.measure.saved_faces import estimate_delta
    from cloudet.register.icp import IcpResult
    from cloudet.register.run import EdgeRecord
    from cloudet.data.registration_files import load_transforms
    from cloudet.core.se3 import make_transform, so3_exp

    root = _delta_project(tmp_path, delta_faces=0.3, delta_regions=0.0, n_faces=6)  # 6 faces: the edge's 6 dof
    params = replace(PARAMS, icp_shared_sigma_mm=0.0)
    T = load_transforms(root)
    planes = {(p.scan, p.group): p for p in load_face_planes(root)}
    T0 = np.linalg.inv(T["b"]) @ T["a"]                    # a's frame -> b's frame
    rows, rhs = [], []
    for (sid, g), pa in planes.items():
        if sid != "a" or (("b", g)) not in planes:
            continue
        pb = planes[("b", g)]
        y = T0[:3, :3] @ pa.center + T0[:3, 3]
        rows.append(np.r_[np.cross(y, pb.normal), pb.normal])
        rhs.append(-pb.normal @ (y - pb.center))
    xi, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    Tab = make_transform(so3_exp(xi[:3]), xi[3:]) @ T0     # aligns a's faces onto b's, including surface error
    H = np.diag([1e12, 1e12, 1e12, 1e4, 1e4, 1e4])
    res = IcpResult(Tab, H, (0.0, 0.0, 0.0), 10 ** 5, 10 ** 5, 10 ** 5, 0.01, 0.01, 1.0, n_blocks=100,
                    shape_information=np.eye(6))
    edges = run_mod.EdgeSet({("a", "b"): EdgeRecord("a", "b", "ok", 10 ** 5, result=res)})
    adjust_project(root, params, edges)
    monkeypatch.setattr(inputs_mod, "load_edges", lambda root, scans=None: edges)  # what adjustment_inputs reads

    def ab_rms(e):
        g = [p.gap_um for p in e.pairs if {p.a[0], p.b[0]} == {"a", "b"}]
        assert len(g) == 6
        return float(np.sqrt(np.mean(np.square(g))))

    est = estimate_delta(root, params=params, max_gap_mm=3.0)
    assert len(est.pairs) == 18 and ab_rms(est) > 150.0           # surface error √2 ≈ 420 um, not absorbed
    monkeypatch.setattr(faces_mod, "_edge_pairs", lambda root, params: set())  # as before: the edge kept
    kept = estimate_delta(root, params=params, max_gap_mm=3.0)
    assert ab_rms(kept) < 30.0                                    # the edge made them residuals
    assert kept.multi_delta_um < est.multi_delta_um


def test_regions_need_the_faces_own_inliers_and_the_delta_sigma_is_continuous(tmp_path):
    from cloudet.measure.saved_faces import estimate_delta

    root = _delta_project(tmp_path, delta_faces=0.0, delta_regions=0.05, n_faces=2)
    f = next((root / "measure" / "a" / "groups").glob("group_*.json"), None) or next(
        p for p in (root).rglob("group_*.json") if "/a/" in str(p))
    doc = read_project_json(f)
    for pl in doc["fit"]["planes"]:
        pl.pop("inlier_indices_file", None)
    f.write_text(json.dumps(doc))
    est = estimate_delta(root, max_gap_mm=3.0)
    assert any("inlier indices are missing" in n for n in est.notes)
    assert len(est.regions) == 3 * 2 + 20 - 1
    assert est.multi_sigma_um is not None and est.multi_sigma_um > 0


def test_the_photogrammetry_share_comes_from_the_covariance_saved_with_the_adjustment(tmp_path, monkeypatch):
    """evaluate-faces adjusts nothing: it reads covariance_perfect_photogrammetry.npz; without it the
    share is not given and the report says why."""
    import importlib

    import cloudet.register.adjustment_inputs as inputs_mod
    import cloudet.register.run as run_mod

    root = _project(tmp_path, photo=True)
    adjust_mod = importlib.import_module("cloudet.register.adjust")

    def no_adjust(*a, **k):
        raise AssertionError("evaluate-faces must not adjust")

    monkeypatch.setattr(adjust_mod, "adjust", no_adjust)
    monkeypatch.setattr(inputs_mod, "adjust", no_adjust)
    res = evaluate_faces(root, params=PARAMS)
    assert res.photogrammetry and any(p.photo_um for p in res.pairs)
    (root / "registration" / "covariance_perfect_photogrammetry.npz").unlink()
    res = evaluate_faces(root, params=PARAMS)
    assert not res.photogrammetry and all(p.photo_um is None for p in res.pairs)
    assert any("photogrammetry share not given" in n for n in res.notes)
