"""Pairs of fitted faces across scans: the 1σ of their relative position along the normal."""

from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

import cloudet.register.adjustment_inputs as inputs_mod
import cloudet.register.saved_plane_review as saved_review
import cloudet.register.surface_error as faces_mod
from cloudet.cli import main
from cloudet.core.plane_uncertainty import delta_from_gaps, region_offsets
from cloudet.core.se3 import apply, make_transform, so3_exp
from cloudet.data.files import ProjectWriteBusy, content_digest, project_writer
from cloudet.data.formats import MARK_PLANE, TRANSFORMS
from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.files import plane_files_for_id
from cloudet.data.overlap_files import IcpResult
from cloudet.data.registration_files import (
    load_registration, load_transforms, perfect_photogrammetry_path, transforms_path,
)
from cloudet.register.fitted_face_inputs import FacePlane, load_face_planes
from cloudet.register.overlaps import EdgeRecord, EdgeSet
from cloudet.register.photo_matching import match_project
from cloudet.register.results import adjust_project
from cloudet.register.saved_plane_review import evaluate_faces
from cloudet.register.surface_error import estimate_delta
from tests.support.face_gap_testbed import sample_fitted_plane, write_fitted_face_project
from tests.support.photo_network_testbed import PHOTO_SETTINGS, TRUE_POSES, write_photo_network
from tests.support.project_records import read_project_json, save_plane, write_project_record

def test_loads_planes_from_saved_groups(tmp_path):
    """Face planes are read from saved scan groups."""
    root = write_fitted_face_project(tmp_path)
    planes = load_face_planes(root)
    assert sorted(p.label for p in planes) == ["a/F_a1", "a/F_a2", "b/F_b1", "c/F_c1"]
    p = next(p for p in planes if p.label == "a/F_a1")
    np.testing.assert_allclose(p.center, [300.0, 1000.0, 700.0], atol=3.0)
    assert p.corners.shape == (4, 3) and p.n_points == 4000 and p.sigma_point_mm == pytest.approx(0.03)
    assert np.ptp(p.corners[:, 0]) == pytest.approx(200.0, rel=0.1)


@pytest.mark.parametrize(("damage", "reason"), [
    ("negative", "vertex rows outside"),
    ("foreign", "inliers do not belong"),
    ("count", "n_points"),
])
def test_unreadable_face_inliers(tmp_path, caplog, damage, reason):
    root = write_fitted_face_project(tmp_path)
    plane = plane_files_for_id(scan_dir(root, "a"), 0)
    attachment = plane.inliers["plane", None]
    if damage == "count":
        payload = read_project_json(plane.source)
        payload["fit"]["plane"]["n_points"] -= 1
        write_project_record(plane.source, MARK_PLANE, payload)
    else:
        rows = np.load(attachment, allow_pickle=False)
        rows[-1] = -1 if damage == "negative" else rows.max() + 1
        np.save(attachment, rows)

    planes = load_face_planes(root)

    assert sorted(p.label for p in planes) == ["a/F_a2", "b/F_b1", "c/F_c1"]
    assert "plane 0 is not loaded" in caplog.text
    assert reason in caplog.text


def test_one_scan_keeps_only_surface_error(tmp_path):
    """Within one scan the pose cancels; the plane fits keep surface error (face_sigma_mm)
    however many points they have.

    A pair in one scan has no scan connection term but keeps the surface error.
    """
    root = write_fitted_face_project(tmp_path)
    res = evaluate_faces(root, params=PHOTO_SETTINGS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1", "a/F_a2"})
    assert pair.same_scan and pair.pose_um == pytest.approx(0.0, abs=1e-6)
    delta = PHOTO_SETTINGS.face_sigma_mm
    assert pair.fit_um >= np.sqrt(2) * delta * 1e3 * 0.999          # two faces, surface error each, not reduced by N
    assert abs(pair.gap_mm) == pytest.approx(60.0, abs=0.5)  # signed along n_B
    assert pair.photo_um is None


def test_equal_names_keep_separate_errors(tmp_path):
    root = write_fitted_face_project(tmp_path)
    rng = np.random.default_rng(12)
    for identity, noise in enumerate((0.05, 0.40)):
        points, fit = sample_fitted_plane(rng, (0., 0., 60. * identity), (1, 0, 0), (0, 1, 0), n=4, noise=noise)
        save_plane(scan_dir(root, "a"), identity, "Panel", points, np.arange(4), None, None, fit_summary={"plane": fit})
    report = evaluate_faces(root, params=PHOTO_SETTINGS)
    pair = next(pair for pair in report.pairs if pair.a_key == ("a", 0) and pair.b_key == ("a", 1))
    expected = np.sqrt(2 * PHOTO_SETTINGS.face_sigma_mm ** 2 + (0.05 ** 2 + 0.40 ** 2) / 4) * 1000
    assert pair.fit_um == pytest.approx(expected)


def test_cross_scan_uses_worst_corner(tmp_path):
    """A pair across scans has a scan connection term evaluated at the worst corner."""
    root = write_fitted_face_project(tmp_path)
    res = evaluate_faces(root, params=PHOTO_SETTINGS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1", "c/F_c1"})
    assert not pair.same_scan and pair.pose_um > 0
    assert pair.sigma_um == pytest.approx(np.hypot(pair.pose_um, pair.fit_um), rel=1e-6)
    assert pair.worst_point in ("centre", "corner 1", "corner 2", "corner 3", "corner 4")
    centre_only = evaluate_faces(root, params=PHOTO_SETTINGS, corners=False)
    same = next(r for r in centre_only.pairs if {r.a, r.b} == {"a/F_a1", "c/F_c1"})
    assert pair.pose_um >= same.pose_um - 1e-9


def test_reports_dominant_error_over_limit(tmp_path):
    """Pairs over the limit say what dominates."""
    root = write_fitted_face_project(tmp_path)
    res = evaluate_faces(root, params=PHOTO_SETTINGS, limit_um=1.0)
    over = res.over_limit()
    assert over and all(r.sigma_um > 1.0 for r in over)
    assert all(r.dominant in ("scan connection", "plane fit", "photogrammetry") for r in over)
    same = next(r for r in over if r.same_scan)
    assert same.dominant == "plane fit"


def test_photo_share_of_connection_error(tmp_path):
    """With photogrammetry in the registration, the share it leaves in the scan
    connection (the difference from a perfect photogrammetry) is split out.

    The photogrammetry share of the scan connection.
    """
    root = write_fitted_face_project(tmp_path, photo=True)
    res = evaluate_faces(root, params=PHOTO_SETTINGS)
    pair = next(r for r in res.pairs if {r.a, r.b} == {"a/F_a1", "c/F_c1"})
    assert pair.photo_um is not None and 0 < pair.photo_um <= pair.pose_um + 1e-9
    no_photo = evaluate_faces(root, params=replace(PHOTO_SETTINGS, use_photogrammetry=False))
    assert all(r.photo_um is None for r in no_photo.pairs)



def test_cli_evaluates_photo_faces_from_one_adjustment(tmp_path, monkeypatch):
    root = write_fitted_face_project(tmp_path, photo=True)
    output = tmp_path / "faces-with-photo.json"
    snapshots = []
    read_snapshot = saved_review.read_pose_snapshot
    read_photo_covariance = saved_review.load_perfect_photogrammetry_pose

    def try_project_write():
        with project_writer(root, wait=False):
            pass

    with ThreadPoolExecutor(max_workers=1) as writer:
        def read_locked_snapshot(project):
            with pytest.raises(ProjectWriteBusy):
                writer.submit(try_project_write).result(timeout=5)
            snapshot = read_snapshot(project)
            snapshots.append(snapshot)
            return snapshot

        def read_locked_photo_covariance(project, snapshot):
            assert len(snapshots) == 1 and snapshot is snapshots[0]
            with pytest.raises(ProjectWriteBusy):
                writer.submit(try_project_write).result(timeout=5)
            return read_photo_covariance(project, snapshot)

        monkeypatch.setattr(saved_review, "read_pose_snapshot", read_locked_snapshot)
        monkeypatch.setattr(saved_review, "load_perfect_photogrammetry_pose", read_locked_photo_covariance)

        assert main(["evaluate-faces", str(root), "--json", str(output)]) == 0
        writer.submit(try_project_write).result(timeout=5)

    document = json.loads(output.read_bytes())
    assert document["body"]["photogrammetry"]
    assert len(snapshots) == 1
    attachment = perfect_photogrammetry_path(root)
    inputs = {entry["path"]: entry["digest"] for entry in document["inputs"]}
    assert inputs[attachment.relative_to(root).as_posix()] == content_digest(attachment.read_bytes())


def test_checks_json_coordinate_convention(tmp_path):
    """Explicit coordinate convention is checked in plain json."""
    path = transforms_path(tmp_path)
    path.parent.mkdir()
    write_project_record(path, TRANSFORMS, {"transforms": {"a": np.eye(4).tolist()},
                               "coordinate_convention": "registration_to_scan_export"})
    with pytest.raises(ValueError, match="unsupported coordinate convention"):
        load_registration(tmp_path)


def test_cli_evaluates_the_faces(tmp_path, capsys):
    root = write_fitted_face_project(tmp_path)
    out = tmp_path / "faces.json"
    assert main(["evaluate-faces", str(root), "--limit-um", "1", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "4 faces" in text and "6 pairs" in text and "a/F_a1" in text
    exported = json.loads(out.read_text())
    assert exported["format"] == "cloudet.export.face_evaluation"
    doc = exported["body"]
    assert len(doc["pairs"]) == 6 and {"sigma_um", "pose_um", "fit_um", "photo_um", "dominant"} <= set(doc["pairs"][0])
    assert main(["evaluate-faces", str(tmp_path / "nothing")]) == 1


# --- measuring surface error ---------------------------------------------------------------


def test_gap_delta_accounts_for_known_errors():
    """Delta from gaps recovers delta beside known variances."""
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
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2] * np.sign(vt[2][2])
    a1 = vt[0]
    a2 = np.cross(n, a1)
    e1, e2 = (pts - c) @ a1, (pts - c) @ a2
    corners = np.array([c + s1 * a1 + s2 * a2 for s1, s2 in
                        ((e1.min(), e2.min()), (e1.max(), e2.min()), (e1.max(), e2.max()), (e1.min(), e2.max()))])
    return FacePlane("s", "F", 0, n, c, corners, len(pts), noise)


def test_offsets_measure_local_surface_error():
    """Region offsets measure the surface error at the region scale."""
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

    root, _truth = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    match_project(root, PHOTO_SETTINGS)
    adjust_project(root, PHOTO_SETTINGS)
    rng = np.random.default_rng(7)
    gid = {s: 0 for s in TRUE_POSES}

    def save(sid, world_pts, name):
        pts = apply(np.linalg.inv(TRUE_POSES[sid]), world_pts)
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        n = vt[2]
        plane = {"normal": n.tolist(), "d": float(-n @ c), "n_points": len(pts), "status": "ok",
                 "mad_sigma_mm": 0.03, "threshold_mm": 0.1, "inlier_local": np.arange(len(pts))}
        save_plane(scan_dir(root, sid), gid[sid], name, points=pts, indices=np.arange(len(pts)),
                   coarse_plane=None, clicked=None, fit_summary={"plane": plane})
        gid[sid] += 1

    def frame(rng):
        R = so3_exp(rng.normal(size=3))
        return R, rng.uniform(200, 1800, 3)

    for k in range(n_faces):
        R, t = frame(rng)
        local = _bumpy_face(rng, 0.0, n=3000)
        for sid in TRUE_POSES:
            lp = local + [0.0, 0.0, rng.normal(scale=delta_faces)]
            save(sid, (lp - [100.0, 50.0, 0.0]) @ R.T + t, f"F{k}")
    for k in range(20):
        R, t = frame(rng)
        save("a", (_bumpy_face(rng, delta_regions) - [100.0, 50.0, 0.0]) @ R.T + t, f"p{k}")
    return root


@pytest.fixture(scope="module")
def surface_error_estimate(tmp_path_factory):
    root = _delta_project(tmp_path_factory.mktemp("surface-estimate"), delta_faces=0.3, delta_regions=0.08)
    return estimate_delta(root, max_gap_mm=3.0)


def test_matching_faces_estimate_delta(surface_error_estimate):
    """Delta from matching faces across scans."""
    estimate = surface_error_estimate
    assert len(estimate.pairs) == 3 * 40
    assert all(pair.a.split("/")[1] == pair.b.split("/")[1] for pair in estimate.pairs)
    assert estimate.multi_delta_um == pytest.approx(300.0, rel=0.3)
    assert estimate.multi_sigma_um > 0


def test_delta_from_regions_in_one_scan(surface_error_estimate):
    estimate = surface_error_estimate
    single = [region for region in estimate.regions if region.single_scan]
    assert len(single) == 20
    assert all(region.face.split("/")[1].startswith("p") for region in single)
    assert estimate.single_delta_um == pytest.approx(80.0, rel=0.12)  # K − 3 dof


def test_delta_export_includes_sources(surface_error_estimate):
    """Delta export contains estimates with sources."""
    assert {"multi_delta_um", "single_delta_um", "pairs", "regions"} <= set(surface_error_estimate.surface_error_payload())


def test_cli_estimates_delta(tmp_path, capsys):
    root = _delta_project(tmp_path, delta_faces=0.3, delta_regions=0.08, n_faces=10)
    out = tmp_path / "delta.json"
    assert main(["evaluate-faces", str(root), "--estimate-delta", "--max-gap-mm", "3", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "faces in 2+ scans" in text and "faces in one scan" in text
    exported = json.loads(out.read_text())
    assert exported["format"] == "cloudet.export.face_surface_error"
    assert exported["body"]["pairs"]


def test_compare_omits_aligning_edge(tmp_path, monkeypatch):
    """An ICP edge between a and b aligns their overlapping faces, so in the
    registration their gaps are residuals; surface error comes from the adjustment
    without the a–b edge (with it, surface error is too small).

    Faces an edge aligned are compared without that edge.
    """

    root = _delta_project(tmp_path, delta_faces=0.3, delta_regions=0.0, n_faces=6)  # 6 faces: the edge's 6 dof
    params = replace(PHOTO_SETTINGS, icp_shared_sigma_mm=0.0, use_edges=True)
    T = load_transforms(root)
    planes = {(p.scan, p.plane): p for p in load_face_planes(root)}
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
    edges = EdgeSet({("a", "b"): EdgeRecord("a", "b", "ok", 10 ** 5, result=res)})
    monkeypatch.setattr(inputs_mod, "load_edges", lambda root, scans=None, **settings: edges)
    adjust_project(root, params)

    def ab_rms(e):
        g = [p.gap_um for p in e.pairs if {p.a[0], p.b[0]} == {"a", "b"}]
        assert len(g) == 6
        return float(np.sqrt(np.mean(np.square(g))))

    est = estimate_delta(root, params=params, max_gap_mm=3.0)
    assert len(est.pairs) == 18 and ab_rms(est) > 150.0           # surface error √2 ≈ 420 um, not absorbed
    monkeypatch.setattr(faces_mod, "accepted_overlap_pairs", lambda root, params: set())  # as before: the edge kept
    kept = estimate_delta(root, params=params, max_gap_mm=3.0)
    assert ab_rms(kept) < 30.0                                    # the edge made them residuals
    assert kept.multi_delta_um < est.multi_delta_um


@pytest.fixture
def estimate_missing_face_inliers(tmp_path):
    root = _delta_project(tmp_path, delta_faces=0.0, delta_regions=0.05, n_faces=2)
    face_file = next((scan_dir(root, "a") / "planes").glob("plane_*.json"))
    document = read_project_json(face_file)
    for plane in (document["fit"]["plane"],):
        plane.pop("inlier_indices_file", None)
    write_project_record(face_file, MARK_PLANE, document)
    return estimate_delta(root, max_gap_mm=3.0)


def test_region_requires_its_face_inliers(estimate_missing_face_inliers):
    estimate = estimate_missing_face_inliers
    assert any("inlier indices are missing" in note for note in estimate.notes)
    assert len(estimate.regions) == 3 * 2 + 20 - 1


def test_equal_faces_keep_delta_uncertainty(estimate_missing_face_inliers):
    """Equal faces have nonzero delta uncertainty."""
    sigma = estimate_missing_face_inliers.multi_sigma_um
    assert sigma is not None and sigma > 0


def test_photo_share_uses_saved_covariance(tmp_path, monkeypatch):
    """evaluate-faces adjusts nothing: it reads covariance_perfect_photogrammetry.npz; without it the
    share is not given and the report says why.

    The photogrammetry share comes from the covariance saved with the adjustment.
    """


    root = write_fitted_face_project(tmp_path, photo=True)
    adjust_mod = importlib.import_module("cloudet.register.adjust")

    def no_adjust(*a, **k):
        raise AssertionError("evaluate-faces must not adjust")

    monkeypatch.setattr(adjust_mod, "adjust", no_adjust)
    monkeypatch.setattr(inputs_mod, "adjust", no_adjust)
    res = evaluate_faces(root, params=PHOTO_SETTINGS)
    assert res.photogrammetry and any(p.photo_um for p in res.pairs)
    (root / "registration" / "covariance_perfect_photogrammetry.npz").unlink()
    res = evaluate_faces(root, params=PHOTO_SETTINGS)
    assert not res.photogrammetry and all(p.photo_um is None for p in res.pairs)
    assert any("photogrammetry share not given" in n for n in res.notes)
