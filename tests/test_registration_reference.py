"""The reference of an adjustment (a fixed scan or the photogrammetry frame) and the leave-one-out
test of every observation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cloudet.register.adjust import adjust
from cloudet.register.adjust import PairEdge
from cloudet.data.markers import MarkerSet
from cloudet.core.se3 import skew
from test_registration_photogrammetry import TRUE_PHOTO, TRUE_POSES, _network, _photo


def _edges(rng):
    """ICP-like edges a→b, b→c from the true poses, with a little noise."""
    out = []
    for s, t in (("a", "b"), ("b", "c")):
        Tij = np.linalg.inv(TRUE_POSES[t]) @ TRUE_POSES[s]
        noise = np.eye(4)
        noise[:3, 3] = rng.normal(scale=0.01, size=3)
        A = rng.normal(size=(6, 6))
        H = A @ A.T + np.diag([1e7, 1e7, 1e7, 1e3, 1e3, 1e3])
        out.append(PairEdge(s, t, noise @ Tij, H, information_origin=(1000.0, 1000.0, 700.0)))
    return out


def _case(seed=0):
    scans, markers, names, xyz = _network(seed)
    xyz = xyz * TRUE_PHOTO.scale  # same units as the scans: the scale can be held
    return scans, markers, names, xyz, _edges(np.random.default_rng(seed + 7))


def _diff_cov(a, s1, s2, x):
    """Covariance of T_s2 @ x − T_s1 @ x (x registered, a: the adjustment) from its joint covariance."""
    J = np.zeros((3, a.covariance.shape[0]))
    for s, sign in ((s1, -1.0), (s2, 1.0)):
        if s in a.scan_columns:
            k = a.scan_columns[s]
            J[:, k : k + 6] += sign * np.hstack([-skew(x - a.origin), np.eye(3)])
    return J @ a.covariance @ J.T


def test_the_photogrammetry_frame_keeps_the_scans_relative_positions_and_their_errors():
    scans, markers, names, xyz, edges = _case()
    photo = _photo(names, xyz, fixed_scale=True)
    by_scan = adjust(scans, markers, edges, photogrammetry=photo)
    by_photo = adjust(scans, markers, edges, photogrammetry=photo, photogrammetry_datum=True)
    S = by_scan.photogrammetry.similarity  # photogrammetry → scan a's frame
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = S.rotation, S.translation
    # the photogrammetry frame: the similarity is the identity, every scan carried by S⁻¹
    assert by_photo.photogrammetry.similarity.scale == 1.0
    np.testing.assert_array_equal(by_photo.photogrammetry.similarity.rotation, np.eye(3))
    for s in TRUE_POSES:  # within 0.1 µm (the edges' linearisation differs a little between the two)
        np.testing.assert_allclose(G @ by_photo.transforms[s], by_scan.transforms[s], atol=1e-4)
    # relative positions and their covariance unchanged (turned by S's rotation)
    probe = np.array([900.0, 1000.0, 700.0])
    for s1, s2 in (("a", "b"), ("b", "c"), ("a", "c")):
        rel_s = np.linalg.inv(by_scan.transforms[s1]) @ by_scan.transforms[s2]
        rel_p = np.linalg.inv(by_photo.transforms[s1]) @ by_photo.transforms[s2]
        np.testing.assert_allclose(rel_p, rel_s, atol=1e-4)
        x_s = by_scan.transforms[s1][:3, :3] @ probe + by_scan.transforms[s1][:3, 3]
        x_p = by_photo.transforms[s1][:3, :3] @ probe + by_photo.transforms[s1][:3, 3]
        C_s = _diff_cov(by_scan, s1, s2, x_s)
        C_p = S.rotation @ _diff_cov(by_photo, s1, s2, x_p) @ S.rotation.T
        np.testing.assert_allclose(C_p, C_s, rtol=1e-4, atol=1e-5 * np.trace(C_s))
    # the fit is the same; each scan's own position 1σ is not (scan a is no longer exact)
    for k, c in by_scan.classes.items():
        assert by_photo.classes[k].chi2 == pytest.approx(c.chi2, rel=1e-4)
    assert by_scan.scans["a"].fixed and by_scan.scans["a"].translation_std_max_mm == 0.0
    assert not by_photo.scans["a"].fixed and by_photo.scans["a"].translation_std_max_mm > 0.0
    assert all(d.hops == 1 for d in by_photo.scans.values())  # every scan sees a photogrammetry sticker
    # the tests do not depend on the reference
    for o1, o2 in zip(by_scan.observations, by_photo.observations):
        assert (o1.test is None) == (o2.test is None)
        if o1.test is not None:
            assert o2.test.chi2 == pytest.approx(o1.test.chi2, rel=1e-4, abs=1e-6)
    for r1, r2 in zip(by_scan.photogrammetry.residuals, by_photo.photogrammetry.residuals):
        assert r2.test.chi2 == pytest.approx(r1.test.chi2, rel=1e-4, abs=1e-6)
        np.testing.assert_allclose(S.rotation @ r2.residual_mm, r1.residual_mm, atol=1e-5)


def test_the_photogrammetry_frame_needs_the_photogrammetry_with_its_scale_held():
    scans, markers, names, xyz, edges = _case()
    with pytest.raises(ValueError, match="photogrammetry points"):
        adjust(scans, markers, edges, photogrammetry_datum=True)
    with pytest.raises(ValueError, match="scale held"):
        adjust(scans, markers, edges, photogrammetry=_photo(names, xyz), photogrammetry_datum=True)


def _photo_prediction(a, k_name, p_xyz, C_k):
    """The gap of photogrammetry point (p_xyz, its sticker's estimate) in adjustment ``a`` (made
    without it) and its predicted covariance: C_k plus that of the prediction."""
    ph = a.photogrammetry
    S = ph.similarity
    m = k_name
    Y = S.scale * S.rotation @ (p_xyz - ph.centroid)
    gap = S.apply(p_xyz) - a.markers[m]
    n = a.covariance.shape[0]
    w = ph.covariance.shape[0]
    J = np.zeros((3, n))
    J[:, n - w : n - w + 3] = -skew(Y)
    J[:, n - w + 3 : n - w + 6] = np.eye(3)
    if w == 7:
        J[:, n - 1] = Y
    k = a.marker_columns[m]
    J[:, k : k + 3] = -np.eye(3)
    return gap, C_k + J @ a.covariance @ J.T


def test_the_photogrammetry_test_is_the_gap_to_the_adjustment_without_the_point():
    scans, markers, names, xyz, edges = _case()
    xyz = xyz.copy()
    bad = 4
    xyz[bad] += np.array([1.2, -0.8, 0.5])  # a wrong point (or a wrong pair)
    photo = _photo(names, xyz, fixed_scale=False)
    a = adjust(scans, markers, edges, photogrammetry=photo)
    for i in (bad, 11):
        keep = [j for j in range(len(names)) if j != i]
        rows = [3 * j + c for j in keep for c in range(3)]
        without = replace(photo, names=tuple(photo.names[j] for j in keep),
                          markers=tuple(photo.markers[j] for j in keep), xyz=photo.xyz[keep],
                          covariance=photo.covariance[np.ix_(rows, rows)])
        b = adjust(scans, markers, edges, photogrammetry=without)
        gap, C = _photo_prediction(b, names[i], photo.xyz[i], photo.covariance[3 * i : 3 * i + 3, 3 * i : 3 * i + 3])
        chi2 = float(gap @ np.linalg.solve(C, gap))
        t = a.photogrammetry.residuals[i].test
        assert t.dof == 3
        assert t.chi2 == pytest.approx(chi2, rel=2e-3), i
    assert a.photogrammetry.residuals[bad].test.level == "strong"
    assert sum(r.test.level != "ok" for r in a.photogrammetry.residuals) <= 2  # the other 29: ~1 % chance each


def test_a_cone_observations_test_is_its_gap_to_the_adjustment_without_it():
    scans, markers, names, xyz, edges = _case()
    obs = list(markers.observations)
    i = next(k for k, o in enumerate(obs) if o.scan == "b" and o.kind == "cone")
    obs[i] = replace(obs[i], xyz=tuple(np.asarray(obs[i].xyz) + np.array([2.5, 0.0, -1.5])))
    markers = MarkerSet(obs)
    a = adjust(scans, markers, edges)
    o = obs[i]
    b = adjust(scans, MarkerSet(obs[:i] + obs[i + 1 :]), edges)
    T = b.transforms["b"]
    y = T[:3, :3] @ np.asarray(o.xyz) + T[:3, 3]
    gap = y - b.markers[o.marker]
    n = b.covariance.shape[0]
    J = np.zeros((3, n))
    k = b.scan_columns["b"]
    J[:, k : k + 6] = np.hstack([-skew(y - b.origin), np.eye(3)])
    k = b.marker_columns[o.marker]
    J[:, k : k + 3] = -np.eye(3)
    C = o.sigma_mm**2 * np.eye(3) + J @ b.covariance @ J.T
    chi2 = float(gap @ np.linalg.solve(C, gap))
    r = next(r for r in a.observations if r.scan == "b" and r.marker == o.marker)
    assert r.test.chi2 == pytest.approx(chi2, rel=2e-3)
    assert r.test.level == "strong"


def test_an_observation_nothing_else_checks_is_not_tested():
    """A sticker seen by one scan, without photogrammetry: its observation decides its position alone."""
    scans, markers, names, xyz, edges = _case()
    a = adjust(scans, markers, edges)
    once = [r for r in a.observations if r.kind == "sticker"]
    assert once and all(r.test is None for r in once)
    cones = [r for r in a.observations if r.kind == "cone"]
    assert all(r.test is not None and r.test.dof == 3 for r in cones)


# ---------------------------------------------------------------- in a project


from cloudet.data.settings import RegistrationParams  # noqa: E402
from cloudet.data.markers import save_markers  # noqa: E402
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.register.photo_matching import match_project  # noqa: E402
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.register.adjustment_inputs import in_use, photogrammetry_reference_problem
from cloudet.data.scans import save_scans  # noqa: E402
from support import read_project_json

HELD = RegistrationParams(use_edges=False, variance_components=False, photogrammetry_fixed_scale=True)


def _project(root, photo_covariance=None):
    """``photo_covariance``: every point's 3×3 covariance (default: σ 0.1 mm in each axis)."""
    scans, markers, names, xyz, _edges_ = _case()
    save_scans(root, scans)
    save_markers(root, markers)
    cov = None if photo_covariance is None else tuple(map(tuple, np.asarray(photo_covariance, float)))
    save_photogrammetry(root, PhotoSet([PhotoPoint(f"P{k:02d}", tuple(p), covariance=cov) for k, p in enumerate(xyz)],
                                       sigma_mm=0.1))
    adjust_project(root, HELD)  # the stickers' frame, for matching
    match_project(root, HELD)
    return root


def test_a_project_adjusted_in_the_photogrammetry_frame_keeps_its_relative_result(tmp_path):
    root = _project(tmp_path)
    by_scan = adjust_project(root, HELD).adjustment
    photo = replace(HELD, reference="photogrammetry")
    assert photogrammetry_reference_problem(root, photo) == ""
    by_photo = adjust_project(root, photo).adjustment
    doc = load_registration(root)
    assert doc["reference"] == {"kind": "photogrammetry"}
    assert not any(d["fixed"] for d in doc["scans"].values()) and doc["scans"]["a"]["translation_std_max_mm"] > 0
    assert doc["photogrammetry"]["similarity"]["scale"] == 1.0
    np.testing.assert_allclose(doc["photogrammetry"]["similarity"]["rotation"], np.eye(3), atol=1e-12)
    for s1, s2 in (("a", "b"), ("b", "c")):
        rel = [np.linalg.inv(a.transforms[s1]) @ a.transforms[s2] for a in (by_scan, by_photo)]
        np.testing.assert_allclose(rel[1], rel[0], atol=1e-4)
    # the stickers now sit on the photogrammetry's coordinates
    from cloudet.data.photogrammetry import load_photogrammetry

    pts = {p.name: np.asarray(p.xyz) for p in load_photogrammetry(root).points}
    for p in doc["photogrammetry"]["points"][:5]:
        assert np.linalg.norm(np.asarray(doc["markers"][p["marker"]]) - pts[p["name"]]) < 1.0
    assert in_use(root, RegistrationParams())[0].reference == "photogrammetry"
    # and back to a scan: b fixed
    by_b = adjust_project(root, replace(HELD, reference="b")).adjustment
    assert by_b.scans["b"].fixed and not by_b.scans["a"].fixed
    assert load_registration(root)["reference"] == {"kind": "scan", "scan": "b"}
    rel = [np.linalg.inv(a.transforms["a"]) @ a.transforms["c"] for a in (by_scan, by_b)]
    np.testing.assert_allclose(rel[1], rel[0], atol=1e-4)


def test_the_photogrammetry_frame_is_refused_with_the_reason(tmp_path):
    root = _project(tmp_path)
    for params, why in ((replace(HELD, photogrammetry_fixed_scale=False), "scale"),
                        (replace(HELD, use_photogrammetry=False), "not used"),
                        (replace(HELD, use_stickers=False), "stickers")):
        assert why in photogrammetry_reference_problem(root, params)
        with pytest.raises(ValueError, match="cannot be the reference"):
            adjust_project(root, replace(params, reference="photogrammetry"), save=False)
    with pytest.raises(ValueError, match="no such scan"):
        adjust_project(root, replace(HELD, reference="zz"), save=False)


def test_an_adjustment_saved_before_the_reference_was_a_choice_is_read_with_its_fixed_scan(tmp_path):
    root = _project(tmp_path)
    path = root / "registration" / "transforms.json"
    import json

    doc = read_project_json(path)
    doc["params"].pop("reference")
    doc.pop("reference")
    path.write_text(json.dumps(doc))
    assert in_use(root, replace(HELD, reference="photogrammetry"))[0].reference == "a"  # the scan it held fixed


def test_the_saved_tests_and_the_cli_list_the_suspect_points(tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.data.settings import load_settings, save_settings
    from cloudet.data.photogrammetry import load_photogrammetry

    root = _project(tmp_path)
    pts = load_photogrammetry(root)
    bad = pts.points[3]
    pts = replace(pts, points=[replace(p, xyz=tuple(np.asarray(p.xyz) + [1.5, 0, -1.0])) if p is bad else p
                               for p in pts.points])
    save_photogrammetry(root, pts)
    s = load_settings(root)
    s.registration = HELD
    save_settings(root, s)
    # the pair now points at a moved point: matched again (it stays paired, 1.8 mm off)
    match_project(root, replace(HELD, photogrammetry_match_mm=5.0))
    capsys.readouterr()
    assert main(["register", str(root), "--adjust-only", "--no-edges", "--reference", "photogrammetry"]) == 0
    out = capsys.readouterr().out
    assert "reference: the photogrammetry frame" in out
    assert "leave-one-out, photogrammetry: 1 suspect (1 strongly) of 30 tested (quick" in out
    assert f"strongly suspect  {bad.name} (sticker" in out
    doc = load_registration(root)
    t = next(p["test"] for p in doc["photogrammetry"]["points"] if p["name"] == bad.name)
    assert t["level"] == "strong" and t["dof"] == 3 and t["p"] < 1e-3
    before = path_mtime = (root / "registration" / "transforms.json").stat().st_mtime_ns
    assert main(["register", str(root), "--check"]) == 0
    out = capsys.readouterr().out
    assert "exact check" in out and "leave-one-out, photogrammetry: 1 suspect (1 strongly) of 30 tested\n" in out
    assert "leave-one-out, cones" in out and f"strongly suspect  {bad.name} (sticker" in out
    from cloudet.data.checks import leave_one_out_path

    path = leave_one_out_path(root, doc["adjustment_id"])
    assert path.name in out and path.is_file()
    assert (root / "registration" / "transforms.json").stat().st_mtime_ns == before == path_mtime  # not adjusted


def test_the_exact_check_adjusts_again_without_each_observation(tmp_path):
    """Without variance components the exact check is the update formula Adjust saved; with them it
    re-estimates the factors without the observation. Saved with the adjustment's id: another
    adjustment does not read it."""
    from cloudet.register.loo import leave_one_out, load_leave_one_out

    root = _project(tmp_path)
    adjust_project(root, HELD)
    doc = load_registration(root)
    res = leave_one_out(root, HELD)
    assert load_leave_one_out(root, doc) == res
    quick = {p["name"]: p["test"] for p in doc["photogrammetry"]["points"]}
    assert set(res["photogrammetry"]) == set(quick)
    for name, t in res["photogrammetry"].items():
        assert t["exact"] and t["chi2"] == pytest.approx(quick[name]["chi2"], rel=3e-3, abs=1e-3), name
    quick_obs = {f"{o['scan']}/{o['marker']}": o["test"] for o in doc["observations"] if o["test"]}
    assert set(res["observations"]) == set(quick_obs)  # the cones; a sticker seen once is not tested
    for k, t in res["observations"].items():
        assert t["chi2"] == pytest.approx(quick_obs[k]["chi2"], rel=3e-3, abs=1e-3), k
    vc = replace(HELD, variance_components=True)
    adjust_project(root, vc)
    new = load_registration(root)
    assert load_leave_one_out(root, new) is None  # it was the other adjustment's
    # shown as old (v2.3 E): its judgements marked stale, the adjustment's own quick test beside
    from cloudet.register import tables

    old = load_leave_one_out(root, new, old=True)
    assert old["stale"] and old["adjustment_id"] == doc["adjustment_id"] != new["adjustment_id"]
    assert old["adjustment_created"] == doc["created"]
    shown = tables.with_exact(new, old)
    p0, q0 = shown["photogrammetry"]["points"][0], new["photogrammetry"]["points"][0]
    assert p0["test"]["stale"] and p0["test"]["now"] == q0["test"]
    assert p0["test"]["chi2"] == res["photogrammetry"][p0["name"]]["chi2"]
    words, tip, _ = tables.judgement(p0["test"])
    assert words.endswith(" (old)") and tip.startswith("OLD") and "quick" in tip
    assert tables.judgement(res["photogrammetry"][p0["name"]])[0] in tables.LEVEL_WORDS.values()
    seen = []
    res = leave_one_out(root, vc, kinds=("photogrammetry",), progress=lambda m, f: seen.append(f))
    assert len(res["photogrammetry"]) == 30 and not res["observations"] and seen[-1] == 1.0
    assert leave_one_out(root, vc, cancelled=lambda: True) is None


# ---------------------------------------------------------------- after the independent review


def test_an_anisotropic_photogrammetry_weighs_along_its_own_axes_whatever_its_frame():
    """The photogrammetry frame turned (points and covariance alike) changes nothing: the weight is
    turned into the common frame with the points (before, the relative positions moved by 56 µm)."""
    from cloudet.core.se3 import so3_exp

    scans, markers, names, xyz, edges = _case()
    k = len(names)
    C = np.kron(np.eye(k), np.diag([0.22, 0.10, 0.18]) ** 2)
    base = replace(_photo(names, xyz, fixed_scale=True), covariance=C)
    Q = so3_exp([0.7, -0.4, 1.9])
    turned = replace(base, xyz=xyz @ Q.T, covariance=np.kron(np.eye(k), Q) @ C @ np.kron(np.eye(k), Q).T,
                     initial=replace(base.initial, rotation=base.initial.rotation @ Q.T))
    for datum in (False, True):
        a = adjust(scans, markers, edges, photogrammetry=base, photogrammetry_datum=datum)
        b = adjust(scans, markers, edges, photogrammetry=turned, photogrammetry_datum=datum)
        for s1, s2 in (("a", "b"), ("a", "c")):
            ra = np.linalg.inv(a.transforms[s1]) @ a.transforms[s2]
            rb = np.linalg.inv(b.transforms[s1]) @ b.transforms[s2]
            np.testing.assert_allclose(rb, ra, atol=1e-4)
        assert b.classes["photogrammetry"].chi2 == pytest.approx(a.classes["photogrammetry"].chi2, rel=1e-5)
        for ra_, rb_ in zip(a.photogrammetry.residuals, b.photogrammetry.residuals):
            assert rb_.test.chi2 == pytest.approx(ra_.test.chi2, rel=1e-4, abs=1e-6)


def _total_chi2(a):
    return sum(c.chi2 for c in a.classes.values())


def test_the_quick_test_is_the_drop_in_chi2_when_the_point_gets_a_bias_of_its_own():
    """Baarda's group test, correlated points too: the test of point i is how much the fit improves
    when point i alone is let go (its block's variance made huge): the same as freeing a bias for it."""
    scans, markers, names, xyz, edges = _case()
    xyz = xyz.copy()
    xyz[4] += [0.9, -0.5, 0.3]
    k = len(names)
    C = np.kron(np.eye(k), 0.1 ** 2 * np.eye(3)) + 0.05 ** 2 * np.kron(np.ones((k, k)), np.eye(3))  # correlated
    photo = replace(_photo(names, xyz), covariance=C)
    a = adjust(scans, markers, edges, photogrammetry=photo)
    for i in (4, 9):
        Ci = C.copy()
        Ci[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += 1e8 * np.eye(3)
        b = adjust(scans, markers, edges, photogrammetry=replace(photo, covariance=Ci))
        assert a.photogrammetry.residuals[i].test.chi2 == pytest.approx(_total_chi2(a) - _total_chi2(b), rel=2e-3), i


def test_marker_residuals_are_given_in_the_photogrammetry_frame_there():
    scans, markers, names, xyz, edges = _case()
    photo = _photo(names, xyz, fixed_scale=True)
    by_scan = adjust(scans, markers, edges, photogrammetry=photo)
    by_photo = adjust(scans, markers, edges, photogrammetry=photo, photogrammetry_datum=True)
    R = by_scan.photogrammetry.similarity.rotation
    for o1, o2 in zip(by_scan.observations, by_photo.observations):
        np.testing.assert_allclose(R @ o2.residual_mm, o1.residual_mm, atol=1e-5)
        if o1.normal is not None:
            np.testing.assert_allclose(R @ o2.normal, o1.normal, atol=1e-8)
            assert o2.residual_normal_mm == pytest.approx(o1.residual_normal_mm, abs=1e-5)


def test_the_check_refuses_inputs_changed_since_the_adjustment(tmp_path):
    """Check adjusts the adjustment in use again: markers or matches changed since (a pair excluded,
    a marker moved) would judge other data under its id. Nothing is saved; Adjust again."""
    from cloudet.data.markers import load_markers
    from cloudet.register.loo import leave_one_out

    root = _project(tmp_path)
    adjust_project(root, HELD)
    m = load_markers(root)
    i = next(k for k, o in enumerate(m.observations) if o.kind != "sticker" and o.scan == "b")
    obs = list(m.observations)
    obs[i] = replace(obs[i], xyz=tuple(np.asarray(obs[i].xyz) + [4.0, 0, 0]))
    save_markers(root, replace(m, observations=obs))
    with pytest.raises(ValueError, match="Adjust again"):
        leave_one_out(root, HELD)
    assert not list((root / "registration" / "checks").glob("*.json"))


def test_the_check_saves_nothing_when_the_registration_changes_meanwhile(tmp_path):
    from cloudet.register.loo import leave_one_out

    root = _project(tmp_path)
    adjust_project(root, HELD)
    seen = []

    def progress(msg, frac):  # another Adjust lands while the check runs
        if not seen:
            seen.append(1)
            adjust_project(root, HELD)

    with pytest.raises(ValueError, match="changed during the check"):
        leave_one_out(root, HELD, kinds=("photogrammetry",), progress=progress)
    assert not list((root / "registration" / "checks").glob("*.json"))


def test_an_old_adjustment_keeps_the_reference_it_was_made_with(tmp_path):
    """Without a recorded reference, an adjustment is read with the scan it held fixed (its own
    record), not with whatever scans.json marks now."""
    import json

    root = _project(tmp_path)
    adjust_project(root, replace(HELD, reference="b"))
    path = root / "registration" / "transforms.json"
    doc = read_project_json(path)
    doc["params"].pop("reference")
    doc.pop("reference")
    path.write_text(json.dumps(doc))
    assert in_use(root, HELD)[0].reference == "b"


def test_a_photogrammetry_matched_again_in_another_frame_starts_from_the_new_matching(tmp_path):
    """Re-imported in another frame and matched again: the photogrammetry frame starts from the new
    matching (not the old adjustment's similarity), so the scans are solved near their exported frames."""
    from cloudet.data.photogrammetry import load_photogrammetry
    from cloudet.core.se3 import so3_exp

    root = _project(tmp_path)
    photo = replace(HELD, reference="photogrammetry")
    adjust_project(root, photo)
    pts = load_photogrammetry(root)
    Q, t = so3_exp([1.2, 0.3, -2.0]), np.array([500.0, -9000.0, 40.0])
    save_photogrammetry(root, replace(pts, points=[replace(p, xyz=tuple(Q @ np.asarray(p.xyz) + t)) for p in pts.points]))
    match_project(root, HELD)
    a = adjust_project(root, photo).adjustment
    assert max(float(np.linalg.norm(d.displacement)) for d in a.scans.values()) < 5.0


def test_the_exact_check_with_variance_components_keeps_its_values(tmp_path):
    """The exact check's values with variance components (photogrammetry, stickers normal / in face,
    cones each weighed ≠ 1): the photogrammetry points, the stickers no other scan sees (predicted by
    their point, its weight scaled) and the cones. Pinned at the refactor of the observations
    (decisions D56): a weight scale left out or a point's covariance not turned changes them."""
    from cloudet.register.loo import leave_one_out

    root = _project(tmp_path)
    vc = replace(HELD, variance_components=True)
    a = adjust_project(root, vc).adjustment
    scales = {k: c.weight_scale for k, c in a.classes.items()}
    assert all(abs(s - 1.0) > 0.05 for s in scales.values()), scales  # every class weighs ≠ 1 here
    res = leave_one_out(root, vc)
    got = {**{k: v["chi2"] for k, v in res["photogrammetry"].items()},
           **{k: v["chi2"] for k, v in res["observations"].items()}}
    pinned = {"P00": 1.6384, "P01": 3.5835, "P02": 1.8633, "P03": 1.2072, "P04": 3.2788, "a/Sa5": 3.542,
              "a/T0": 8.7991, "a/T1": 4.0727, "b/Sb3": 1.8507, "b/T0": 5.1159, "b/T1": 0.3475, "c/Sc7": 1.231,
              "c/T0": 2.3649, "c/T1": 4.9769}
    for k, v in pinned.items():
        assert got[k] == pytest.approx(v, abs=2e-4), k


def test_the_exact_check_turns_an_anisotropic_point_into_the_common_frame(tmp_path):
    """The same with each photogrammetry point's σ different along its axes (as the delivered CSV): its
    covariance must be turned into the common frame where it is compared (pinned, D56)."""
    from cloudet.register.loo import leave_one_out

    root = _project(tmp_path, photo_covariance=np.diag([0.05, 0.1, 0.25]) ** 2)
    vc = replace(HELD, variance_components=True)
    result = adjust_project(root, vc)
    res = leave_one_out(root, vc, name=result.saved_solution_id or "")
    got = {**{k: v["chi2"] for k, v in res["photogrammetry"].items()},
           **{k: v["chi2"] for k, v in res["observations"].items()}}
    pinned = {"P00": 1.665, "P01": 3.575, "P02": 1.842, "P03": 1.2074, "P04": 3.2907, "a/Sa5": 3.5467,
              "a/T0": 8.7867, "b/Sb3": 1.8618, "b/T0": 5.1118, "c/Sc7": 1.2217, "c/T0": 2.3648}
    for k, v in pinned.items():
        assert got[k] == pytest.approx(v, abs=2e-4), k



def test_exhausting_vce_keeps_the_solution_out_of_measure(tmp_path):
    from cloudet.register.solution_store import use_in_measure

    root = _project(tmp_path, photo_covariance=np.diag([0.05, 0.1, 0.25]) ** 2)
    active_id = load_registration(root)["adjustment_id"]
    result = adjust_project(root, replace(HELD, variance_components=True))
    kept = load_registration(root, result.saved_solution_id)
    assert kept["pose_converged"] and kept["vce_status"] == "iteration limit"
    with pytest.raises(ValueError, match="did not converge"):
        use_in_measure(root, result.saved_solution_id)
    assert load_registration(root)["adjustment_id"] == active_id


def test_matching_the_same_points_keeps_the_adjustment_current(tmp_path):
    from cloudet.register.photo_matching import match_project
    from cloudet.register.solution_store import keep_solution, solution_stale

    root = _project(tmp_path)
    adjust_project(root, HELD)
    match_project(root, HELD)
    result = adjust_project(root, HELD, save=False)
    solution, _ = keep_solution(root, result, result.snapshot.versions())

    match_project(root, HELD)

    assert solution_stale(root, solution) == (False, [])


def test_restoring_an_observations_use_restores_the_adjustments_inputs(tmp_path):
    from cloudet.data.markers import load_markers
    from cloudet.register.solution_store import keep_solution, solution_stale
    from cloudet.register.use_switch import set_use

    root = _project(tmp_path)
    result = adjust_project(root, HELD, save=False)
    solution, _ = keep_solution(root, result, result.snapshot.versions())
    cone = next(row for row in load_markers(root).observations if row.kind == "cone" and row.use)
    key = "cone", cone.scan, cone.marker

    set_use(root, key, False, "leave out during inspection")
    assert solution_stale(root, solution)[0]
    set_use(root, key, True)

    assert solution_stale(root, solution) == (False, [])
