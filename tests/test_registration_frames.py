from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest
from cloudet.register.adjust import AdjustOptions, adjust
from cloudet.core.se3 import skew
from photo_network_testbed import TRUE_POSES, photo_observations
from cloudet.data.settings import RegistrationParams
from cloudet.data.photogrammetry import save_photogrammetry
from cloudet.register.photo_matching import match_project
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.register.adjustment_inputs import in_use, photogrammetry_reference_problem
from support import read_project_json
from reference_testbed import HELD, observation_case, saved_reference_project


def relative_pose_covariance(a, s1, s2, x):
    """Covariance of T_s2 @ x − T_s1 @ x (x registered, a: the adjustment) from its joint covariance."""
    J = np.zeros((3, a.covariance.shape[0]))
    for s, sign in ((s1, -1.0), (s2, 1.0)):
        if s in a.scan_columns:
            k = a.scan_columns[s]
            J[:, k : k + 6] += sign * np.hstack([-skew(x - a.origin), np.eye(3)])
    return J @ a.covariance @ J.T


def test_the_photogrammetry_frame_keeps_the_scans_relative_positions_and_their_errors():
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    by_scan = adjust(scans, markers, edges, photogrammetry=photo)
    by_photo = adjust(scans, markers, edges, photogrammetry=photo, options=AdjustOptions(photogrammetry_datum=True))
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
        C_s = relative_pose_covariance(by_scan, s1, s2, x_s)
        C_p = S.rotation @ relative_pose_covariance(by_photo, s1, s2, x_p) @ S.rotation.T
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
    scans, markers, names, xyz, edges = observation_case()
    with pytest.raises(ValueError, match="photogrammetry points"):
        adjust(scans, markers, edges, options=AdjustOptions(photogrammetry_datum=True))
    with pytest.raises(ValueError, match="scale held"):
        adjust(scans, markers, edges, photogrammetry=photo_observations(names, xyz), options=AdjustOptions(photogrammetry_datum=True))


def test_a_project_adjusted_in_the_photogrammetry_frame_keeps_its_relative_result(tmp_path):
    root = saved_reference_project(tmp_path)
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
    root = saved_reference_project(tmp_path)
    for params, why in ((replace(HELD, photogrammetry_fixed_scale=False), "scale"),
                        (replace(HELD, use_photogrammetry=False), "not used"),
                        (replace(HELD, use_stickers=False), "stickers")):
        assert why in photogrammetry_reference_problem(root, params)
        with pytest.raises(ValueError, match="cannot be the reference"):
            adjust_project(root, replace(params, reference="photogrammetry"), save=False)
    with pytest.raises(ValueError, match="no such scan"):
        adjust_project(root, replace(HELD, reference="zz"), save=False)


def test_an_adjustment_saved_before_the_reference_was_a_choice_is_read_with_its_fixed_scan(tmp_path):
    root = saved_reference_project(tmp_path)
    path = root / "registration" / "transforms.json"
    import json

    doc = read_project_json(path)
    doc["params"].pop("reference")
    doc.pop("reference")
    path.write_text(json.dumps(doc))
    assert in_use(root, replace(HELD, reference="photogrammetry"))[0].reference == "a"  # the scan it held fixed


def test_an_anisotropic_photogrammetry_weighs_along_its_own_axes_whatever_its_frame():
    """The photogrammetry frame turned (points and covariance alike) changes nothing: the weight is
    turned into the common frame with the points (before, the relative positions moved by 56 µm)."""
    from cloudet.core.se3 import so3_exp

    scans, markers, names, xyz, edges = observation_case()
    k = len(names)
    C = np.kron(np.eye(k), np.diag([0.22, 0.10, 0.18]) ** 2)
    base = replace(photo_observations(names, xyz, fixed_scale=True), covariance=C)
    Q = so3_exp([0.7, -0.4, 1.9])
    turned = replace(base, xyz=xyz @ Q.T, covariance=np.kron(np.eye(k), Q) @ C @ np.kron(np.eye(k), Q).T,
                     initial=replace(base.initial, rotation=base.initial.rotation @ Q.T))
    for datum in (False, True):
        a = adjust(scans, markers, edges, photogrammetry=base, options=AdjustOptions(photogrammetry_datum=datum))
        b = adjust(scans, markers, edges, photogrammetry=turned, options=AdjustOptions(photogrammetry_datum=datum))
        for s1, s2 in (("a", "b"), ("a", "c")):
            ra = np.linalg.inv(a.transforms[s1]) @ a.transforms[s2]
            rb = np.linalg.inv(b.transforms[s1]) @ b.transforms[s2]
            np.testing.assert_allclose(rb, ra, atol=1e-4)
        assert b.classes["photogrammetry"].chi2 == pytest.approx(a.classes["photogrammetry"].chi2, rel=1e-5)
        for ra_, rb_ in zip(a.photogrammetry.residuals, b.photogrammetry.residuals):
            assert rb_.test.chi2 == pytest.approx(ra_.test.chi2, rel=1e-4, abs=1e-6)


def test_marker_residuals_are_given_in_the_photogrammetry_frame_there():
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    by_scan = adjust(scans, markers, edges, photogrammetry=photo)
    by_photo = adjust(scans, markers, edges, photogrammetry=photo, options=AdjustOptions(photogrammetry_datum=True))
    R = by_scan.photogrammetry.similarity.rotation
    for o1, o2 in zip(by_scan.observations, by_photo.observations):
        np.testing.assert_allclose(R @ o2.residual_mm, o1.residual_mm, atol=1e-5)
        if o1.normal is not None:
            np.testing.assert_allclose(R @ o2.normal, o1.normal, atol=1e-8)
            assert o2.residual_normal_mm == pytest.approx(o1.residual_normal_mm, abs=1e-5)


def test_an_old_adjustment_keeps_the_reference_it_was_made_with(tmp_path):
    """Without a recorded reference, an adjustment is read with the scan it held fixed (its own
    record), not with whatever scans.json marks now."""
    import json

    root = saved_reference_project(tmp_path)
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

    root = saved_reference_project(tmp_path)
    photo = replace(HELD, reference="photogrammetry")
    adjust_project(root, photo)
    pts = load_photogrammetry(root)
    Q, t = so3_exp([1.2, 0.3, -2.0]), np.array([500.0, -9000.0, 40.0])
    save_photogrammetry(root, replace(pts, points=[replace(p, xyz=tuple(Q @ np.asarray(p.xyz) + t)) for p in pts.points]))
    match_project(root, HELD)
    a = adjust_project(root, photo).adjustment
    assert max(float(np.linalg.norm(d.displacement)) for d in a.scans.values()) < 5.0
