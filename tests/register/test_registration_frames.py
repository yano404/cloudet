from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.records import read_record
from tests.support.project_records import write_project_record
from cloudet.register.adjust import AdjustOptions, adjust
from cloudet.core.se3 import skew, so3_exp
from tests.support.photo_network_testbed import TRUE_POSES, photo_observations
from cloudet.data.settings import RegistrationParams
from cloudet.data.photo_matches import load_matches, save_matches
from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry
from cloudet.register.photo_matching import match_project
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.migrate.project_formats import migrate_project
from cloudet.register.precheck import precheck
from cloudet.register.results import adjust_project
from cloudet.register.adjustment_inputs import adjustment_inputs, in_use, photogrammetry_reference_problem
from tests.support.project_records import read_project_json
from tests.support.reference_testbed import HELD, observation_case, saved_reference_project


def relative_pose_covariance(a, s1, s2, x):
    """Covariance of T_s2 @ x − T_s1 @ x (x registered, a: the adjustment) from its joint covariance."""
    J = np.zeros((3, a.covariance.shape[0]))
    for s, sign in ((s1, -1.0), (s2, 1.0)):
        if s in a.scan_columns:
            k = a.scan_columns[s]
            J[:, k : k + 6] += sign * np.hstack([-skew(x - a.origin), np.eye(3)])
    return J @ a.covariance @ J.T


@pytest.fixture(scope="module")
def adjustments_in_each_frame():
    scans, markers, names, xyz, edges = observation_case()
    photos = photo_observations(names, xyz, fixed_scale=True)
    by_scan = adjust(scans, markers, edges, photogrammetry=photos)
    by_photo = adjust(scans, markers, edges, photogrammetry=photos, options=AdjustOptions(photogrammetry_datum=True))
    return by_scan, by_photo


def test_photo_datum_uses_photo_axes(adjustments_in_each_frame):
    """Photogrammetry datum maps scan poses to photo axes."""
    by_scan, by_photo = adjustments_in_each_frame
    similarity = by_scan.photogrammetry.similarity
    to_scan = np.eye(4)
    to_scan[:3, :3], to_scan[:3, 3] = similarity.rotation, similarity.translation
    assert by_photo.photogrammetry.similarity.scale == 1.0
    np.testing.assert_array_equal(by_photo.photogrammetry.similarity.rotation, np.eye(3))
    for scan in TRUE_POSES:
        np.testing.assert_allclose(to_scan @ by_photo.transforms[scan], by_scan.transforms[scan], atol=1e-4)


def test_relative_poses_ignore_datum(adjustments_in_each_frame):
    """Relative poses are independent of datum."""
    by_scan, by_photo = adjustments_in_each_frame
    for first, second in (("a", "b"), ("b", "c"), ("a", "c")):
        relative_scan = np.linalg.inv(by_scan.transforms[first]) @ by_scan.transforms[second]
        relative_photo = np.linalg.inv(by_photo.transforms[first]) @ by_photo.transforms[second]
        np.testing.assert_allclose(relative_photo, relative_scan, atol=1e-4)


def test_relative_covariance_rotates(adjustments_in_each_frame):
    """Relative pose covariance rotates with datum."""
    by_scan, by_photo = adjustments_in_each_frame
    rotation = by_scan.photogrammetry.similarity.rotation
    probe = np.array([900.0, 1000.0, 700.0])
    for first, second in (("a", "b"), ("b", "c"), ("a", "c")):
        scan_pose, photo_pose = by_scan.transforms[first], by_photo.transforms[first]
        in_scan = scan_pose[:3, :3] @ probe + scan_pose[:3, 3]
        in_photo = photo_pose[:3, :3] @ probe + photo_pose[:3, 3]
        scan_covariance = relative_pose_covariance(by_scan, first, second, in_scan)
        photo_covariance = rotation @ relative_pose_covariance(by_photo, first, second, in_photo) @ rotation.T
        np.testing.assert_allclose(photo_covariance, scan_covariance, rtol=1e-4, atol=1e-5 * np.trace(scan_covariance))


def test_centre_sigma_uses_placed_point(adjustments_in_each_frame):
    """Centre uncertainty uses the registered point."""
    for result in adjustments_in_each_frame:
        for scan in result.scan_columns:
            diagnostics = result.scans[scan]
            covariance = result.point_covariance(scan, diagnostics.center)
            sigma = np.sqrt(np.linalg.eigvalsh(covariance)[-1])
            assert diagnostics.translation_std_max_mm == pytest.approx(sigma, rel=1e-8)


def test_class_fit_is_datum_invariant(adjustments_in_each_frame):
    """Fit by observation class is independent of datum."""
    by_scan, by_photo = adjustments_in_each_frame
    for kind, result in by_scan.classes.items():
        assert by_photo.classes[kind].chi2 == pytest.approx(result.chi2, rel=1e-4)


def test_photo_datum_keeps_fixed_scan_sigma(adjustments_in_each_frame):
    """Photogrammetry datum leaves reference scan uncertain."""
    by_scan, by_photo = adjustments_in_each_frame
    assert by_scan.scans["a"].fixed and by_scan.scans["a"].translation_std_max_mm == 0.0
    assert not by_photo.scans["a"].fixed and by_photo.scans["a"].translation_std_max_mm > 0.0


def test_stickers_tie_scans_to_photo_datum(adjustments_in_each_frame):
    """Photo stickers connect each scan directly to datum."""
    _, by_photo = adjustments_in_each_frame
    assert all(scan.hops == 1 for scan in by_photo.scans.values())


def test_precheck_uses_singular_sticker(tmp_path):
    """Precheck names one direct sticker in the singular."""
    root = saved_reference_project(tmp_path)
    matches = load_matches(root)
    pairs = [pair for pair in matches.pairs if not pair.marker.startswith("Sc") or pair.marker == "Sc0"]
    save_matches(root, replace(matches, pairs=pairs))
    result = precheck(root, replace(HELD, reference="photogrammetry"))
    assert result.ok, result.reason
    scan = next(row for row in result.scans if row.scan == "c")

    assert scan.world == "directly · photogrammetry (1 sticker)"


def test_observation_tests_ignore_datum(adjustments_in_each_frame):
    """Observation tests are independent of datum."""
    by_scan, by_photo = adjustments_in_each_frame
    for scan_observation, photo_observation in zip(by_scan.observations, by_photo.observations):
        assert (scan_observation.test is None) == (photo_observation.test is None)
        if scan_observation.test is not None:
            assert photo_observation.test.chi2 == pytest.approx(scan_observation.test.chi2, rel=1e-4, abs=1e-6)
    for scan_residual, photo_residual in zip(by_scan.photogrammetry.residuals, by_photo.photogrammetry.residuals):
        assert photo_residual.test.chi2 == pytest.approx(scan_residual.test.chi2, rel=1e-4, abs=1e-6)


def test_photo_residuals_rotate_with_datum(adjustments_in_each_frame):
    by_scan, by_photo = adjustments_in_each_frame
    rotation = by_scan.photogrammetry.similarity.rotation
    for scan_residual, photo_residual in zip(by_scan.photogrammetry.residuals, by_photo.photogrammetry.residuals):
        np.testing.assert_allclose(rotation @ photo_residual.residual_mm, scan_residual.residual_mm, atol=1e-5)


def test_photo_datum_requires_fixed_scale():
    """The photogrammetry frame needs the photogrammetry with its scale held."""
    scans, markers, names, xyz, edges = observation_case()
    with pytest.raises(ValueError, match="photogrammetry points"):
        adjust(scans, markers, edges, options=AdjustOptions(photogrammetry_datum=True))
    with pytest.raises(ValueError, match="scale held"):
        adjust(scans, markers, edges, photogrammetry=photo_observations(names, xyz), options=AdjustOptions(photogrammetry_datum=True))


def test_photo_datum_keeps_relative_result(tmp_path):
    """A project adjusted in the photogrammetry frame keeps its relative result."""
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


def test_refused_photo_datum_explains_why(tmp_path):
    """The photogrammetry frame is refused with the reason."""
    root = saved_reference_project(tmp_path)
    for params, why in ((replace(HELD, photogrammetry_fixed_scale=False), "scale"),
                        (replace(HELD, use_photogrammetry=False), "not used"),
                        (replace(HELD, use_stickers=False), "stickers")):
        assert why in photogrammetry_reference_problem(root, params)
        with pytest.raises(ValueError, match="cannot be the reference"):
            adjust_project(root, replace(params, reference="photogrammetry"), save=False)
    with pytest.raises(ValueError, match="no such scan"):
        adjust_project(root, replace(HELD, reference="zz"), save=False)


def test_old_record_keeps_fixed_reference(tmp_path):
    """An adjustment saved before the reference was a choice is read with its fixed scan."""
    root = saved_reference_project(tmp_path)
    path = root / "registration" / "transforms.json"
    doc = read_project_json(path)
    doc["params"].pop("reference")
    doc.pop("reference")
    write_project_record(path, TRANSFORMS, doc)
    assert in_use(root, replace(HELD, reference="photogrammetry"))[0].reference == "a"  # the scan it held fixed


def test_anisotropy_uses_own_photo_axes():
    """The photogrammetry frame turned (points and covariance alike) changes nothing: the weight is
    turned into the common frame with the points (before, the relative positions moved by 56 µm).

    An anisotropic photogrammetry weighs along its own axes whatever its frame.
    """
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


def test_photo_datum_reports_photo_residuals():
    """Marker residuals are given in the photogrammetry frame there."""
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


def test_older_fit_keeps_original_reference(tmp_path):
    """Without a recorded reference, an adjustment is read with the scan it held fixed (its own
    record), not with whatever scans.json marks now.

    An old adjustment keeps the reference it was made with.
    """
    root = saved_reference_project(tmp_path)
    adjust_project(root, replace(HELD, reference="b"))
    path = root / "registration" / "transforms.json"
    doc = read_project_json(path)
    doc["params"].pop("reference")
    doc.pop("reference")
    write_project_record(path, TRANSFORMS, doc)
    assert in_use(root, HELD)[0].reference == "b"


@pytest.mark.parametrize("convert", [False, True], ids=["rematched", "converted after rematching"])
def test_rematch_uses_new_frame(tmp_path, convert):
    root = saved_reference_project(tmp_path)
    settings = replace(HELD, reference="photogrammetry")
    adjust_project(root, settings)
    if convert:
        path = transforms_path(root)
        document = read_record(path, TRANSFORMS)
        del document["body"]["fitted_photo_input_version"]
        store_payload(path, TRANSFORMS, document["body"], root=root, inputs=document["inputs"])
    photos = load_photogrammetry(root)
    rotation = so3_exp([1.2, 0.3, -2.0])
    offset = np.array([500.0, -9000.0, 40.0])
    points = [replace(point, xyz=tuple(rotation @ point.xyz + offset)) for point in photos.points]
    save_photogrammetry(root, replace(photos, points=points))
    match_project(root, HELD)
    before = adjustment_inputs(root, settings).photogrammetry.initial
    if convert:
        migrate_project(root)

    assert adjustment_inputs(root, settings).photogrammetry.initial == before
    adjustment = adjust_project(root, settings).adjustment
    assert max(float(np.linalg.norm(diagnostic.displacement)) for diagnostic in adjustment.scans.values()) < 5.0
