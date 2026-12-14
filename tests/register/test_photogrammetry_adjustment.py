from __future__ import annotations

import numpy as np
import pytest
from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry
from cloudet.data.photo_matches import Similarity, load_matches
from cloudet.register.adjust import AdjustOptions, adjust
from cloudet.register.adjust import PhotoObservations
from cloudet.data.markers import MarkerSet
from cloudet.core.se3 import apply
from dataclasses import replace
from cloudet.register.photo_matching import match_project
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from tests.support.photo_network_testbed import PHOTO_SETTINGS, TRUE_PHOTO, TRUE_POSES, photo_network, photo_observations, write_photo_network


def test_photo_ties_unshared_stickers():
    """Photogrammetry ties scans whose stickers no other scan sees."""
    scans, markers, names, xyz = photo_network()
    without = adjust(scans, markers)
    with_p = adjust(scans, markers, photogrammetry=photo_observations(names, xyz))
    for s in ("b", "c"):
        assert with_p.scans[s].translation_std_max_mm < 0.5 * without.scans[s].translation_std_max_mm, s
        probe = np.array([[300.0, 1000.0, 700.0], [1700.0, 200.0, 100.0]])
        err = np.linalg.norm(apply(with_p.transforms[s], probe) - apply(TRUE_POSES[s], probe), axis=1)
        sd = [np.sqrt(np.linalg.eigvalsh(with_p.point_covariance(s, x))[-1]) for x in probe]
        assert np.all(err < 3.5 * np.asarray(sd)), (s, err, sd)
    ph = with_p.photogrammetry
    assert abs(ph.similarity.scale - TRUE_PHOTO.scale) < 3.5 * TRUE_PHOTO.scale * ph.scale_std
    from cloudet.core.se3 import so3_log

    angle = np.linalg.norm(so3_log(ph.similarity.rotation @ TRUE_PHOTO.rotation.T))
    assert angle < 3.5 * ph.rotation_std_rad
    c = ph.centroid  # translation: at the photogrammetry centroid
    assert np.linalg.norm(ph.similarity.apply(c) - TRUE_PHOTO.apply(c)) < 3.5 * ph.translation_std_mm
    assert ph.scale_std is not None and 0 < ph.scale_std < 1e-4
    assert 0 < ph.rotation_std_rad < 1e-3 and 0 < ph.translation_std_mm < 0.2
    assert "photogrammetry" in with_p.classes and with_p.classes["photogrammetry"].count == 30
    r = ph.residuals[0]
    assert r.residual_normal_mm is not None and r.residual_tangent_mm >= 0
    assert abs(r.residual_normal_mm) <= np.linalg.norm(r.residual_mm) + 1e-12


def test_scale_can_be_fixed():
    """The photogrammetry scale can be held."""
    scans, markers, names, xyz = photo_network()
    xyz = xyz * TRUE_PHOTO.scale  # same units as the scans: scale 1
    res = adjust(scans, markers, photogrammetry=photo_observations(names, xyz, fixed_scale=True))
    ph = res.photogrammetry
    assert ph.similarity.scale == 1.0 and ph.scale_std is None
    assert ph.covariance.shape == (6, 6)
    np.testing.assert_allclose(ph.similarity.rotation, TRUE_PHOTO.rotation, atol=1e-4)


def test_variance_class_can_be_fixed():
    """The photogrammetry variance class is estimated or held."""
    scans, markers, names, xyz = photo_network(photo_sigma=0.3)
    est = adjust(scans, markers, photogrammetry=photo_observations(names, xyz, sigma=0.1), options=AdjustOptions(variance_components=True,
                 fixed_variance=("markers:sticker",)))  # the stickers' noise as given: the classes separate
    c = est.classes["photogrammetry"]
    assert 0.2 < 0.1 / np.sqrt(c.weight_scale) < 0.4  # stated 0.1, really 0.3
    held = adjust(scans, markers, photogrammetry=photo_observations(names, xyz, sigma=0.1), options=AdjustOptions(variance_components=True,
                  fixed_variance=("markers:sticker", "photogrammetry")))
    assert held.classes["photogrammetry"].weight_scale == 1.0


def test_photo_alone_ties_scan():
    """Scan c without cones: only the photogrammetry of its stickers ties it.

    Photogrammetry alone ties a scan to the others.
    """
    scans, markers, names, xyz = photo_network()
    markers = MarkerSet([o for o in markers.observations if not (o.scan == "c" and o.kind == "cone")])
    with pytest.raises(ValueError, match="not linked"):
        adjust(scans, markers)
    res = adjust(scans, markers, photogrammetry=photo_observations(names, xyz))
    assert res.scans["c"].hops == 1 and res.scans["c"].translation_std_max_mm < 0.5


def test_scale_sigma_matches_scatter():
    """The reported 1σ of the scale against the scatter of its estimate over
    repeated surveys (all noise drawn again: the scans' and the
    photogrammetry's), so the covariance is checked, not only the solution.

    The scale uncertainty matches its scatter.
    """
    scales, stds = [], []
    for seed in range(40):
        scans, markers, names, xyz = photo_network(seed=100 + seed)
        ph = adjust(scans, markers, photogrammetry=photo_observations(names, xyz)).photogrammetry
        scales.append(np.log(ph.similarity.scale))
        stds.append(ph.scale_std)
    assert 0.7 < np.std(scales) / np.mean(stds) < 1.4


def test_unknown_sticker_points_are_excluded():
    """Photogrammetry points of unknown stickers are left out."""
    scans, markers, names, xyz = photo_network()
    photo = photo_observations(names, xyz)
    photo = PhotoObservations(names=photo.names + ("PX",), markers=photo.markers + ("NOPE",),
                              xyz=np.vstack([photo.xyz, [0.0, 0.0, 0.0]]),
                              covariance=np.kron(np.eye(len(names) + 1), 0.01 * np.eye(3)), initial=photo.initial)
    res = adjust(scans, markers, photogrammetry=photo)
    assert res.photogrammetry.unused == ["PX"] and len(res.photogrammetry.residuals) == len(names)


@pytest.fixture
def photo_network_before_adjustment(tmp_path):
    return write_photo_network(tmp_path)


def test_matching_needs_registered_stickers(photo_network_before_adjustment):
    root, _ = photo_network_before_adjustment
    with pytest.raises(ValueError, match="Adjust"):
        match_project(root, PHOTO_SETTINGS)


@pytest.fixture
def matched_photo_network(photo_network_before_adjustment):
    root, truth = photo_network_before_adjustment
    first = adjust_project(root, PHOTO_SETTINGS)
    assert first.adjustment.photogrammetry is None
    matched = match_project(root, PHOTO_SETTINGS)
    return root, truth, first, matched


def test_matching_saves_project_pairs(matched_photo_network):
    """Matching records the pairs in the project."""
    root, truth, _, matched = matched_photo_network
    assert {pair.photo: pair.marker for pair in matched.pairs} == truth
    assert load_matches(root).pairs == matched.pairs


@pytest.fixture
def fitted_photo_network(matched_photo_network):
    root, _, prior, _ = matched_photo_network
    fitted = adjust_project(root, PHOTO_SETTINGS)
    assert fitted.adjustment.photogrammetry is not None
    return root, prior.adjustment, fitted.adjustment


def test_matching_reduces_translation_sigma(fitted_photo_network):
    """Matching photogrammetry reduces the translation uncertainty."""
    _, prior, fitted = fitted_photo_network
    for scan in ("b", "c"):
        assert fitted.scans[scan].translation_std_max_mm < prior.scans[scan].translation_std_max_mm


def test_adjustment_saves_photo_diagnostics(fitted_photo_network):
    """Saved adjustment contains its photogrammetry diagnostics."""
    root, _, _ = fitted_photo_network
    document = load_registration(root)
    photo = document["photogrammetry"]
    assert len(photo["points"]) == 30
    assert {"residual_normal_mm", "residual_tangent_mm", "normalized"} <= set(photo["points"][0])
    assert photo["similarity"]["scale"] == pytest.approx(TRUE_PHOTO.scale, abs=3e-4)
    assert {"rotation_urad", "translation_mm", "scale_ppm"} <= set(photo["std"])
    assert "photogrammetry" in document["classes"]


def test_settings_reach_adjustment(tmp_path):
    """Photogrammetry settings reach the adjustment."""
    root, _ = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    match_project(root, PHOTO_SETTINGS)
    off = adjust_project(root, replace(PHOTO_SETTINGS, use_photogrammetry=False), save=False)
    assert off.adjustment.photogrammetry is None
    held = adjust_project(root, replace(PHOTO_SETTINGS, photogrammetry_fixed_scale=True), save=False)
    assert held.adjustment.photogrammetry.similarity.scale == 1.0
    vc = replace(PHOTO_SETTINGS, variance_components=True, hold_photogrammetry=True)
    assert adjust_project(root, vc, save=False).adjustment.classes["photogrammetry"].weight_scale == 1.0
    loose = replace(PHOTO_SETTINGS, photogrammetry_sigma_mm=0.5)  # used where the file gives none
    save_photogrammetry(root, replace(load_photogrammetry(root), sigma_mm=None))
    ph = adjust_project(root, loose, save=False).adjustment.photogrammetry
    # as the residual: in the common frame (s R C Rᵀ s; isotropic here, so only the scale shows)
    np.testing.assert_allclose(ph.residuals[0].covariance, 0.25 * ph.similarity.scale ** 2 * np.eye(3), atol=1e-15)


def test_nonconverged_adjustment_is_separate(tmp_path, monkeypatch):
    """An adjustment that reaches the iteration limit is saved separately."""
    from cloudet.data.registration_files import transforms_path
    from cloudet.register.adjustment_inputs import AdjustmentInputs
    from cloudet.register.solution_commands import use_in_measure

    root, _ = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    in_use = transforms_path(root).read_bytes()
    normal_adjust = AdjustmentInputs.adjust

    def with_iteration_limit(inputs, params):
        options = replace(inputs.options(params), max_iterations=1, tol=0)
        return normal_adjust(inputs, params, options=options)

    monkeypatch.setattr(AdjustmentInputs, "adjust", with_iteration_limit)
    result = adjust_project(root, PHOTO_SETTINGS)
    assert result.saved_solution_id is not None
    with pytest.raises(ValueError, match="did not converge"):
        use_in_measure(root, result.saved_solution_id)
    assert transforms_path(root).read_bytes() == in_use


@pytest.mark.parametrize("datum", [False, True])
def test_pose_covariance_follows_photo_noise(datum):
    """D71: Cov(pose, photogrammetry point) from the solution equals (dx/dy) · C, here checked against the
    adjustment solved again with one coordinate moved (finite differences), in the frame of the result
    (the photogrammetry frame, or a fixed scan's).

    The poses covariance with the photogrammetry points is their sensitivity times the points noise.
    """
    from cloudet.core.se3 import skew

    scans, markers, names, xyz = photo_network()
    sigma = 0.1
    xyz = xyz * TRUE_PHOTO.scale
    photo = photo_observations(names, xyz, sigma=sigma, fixed_scale=True)
    if datum:
        photo = replace(photo, initial=Similarity(TRUE_PHOTO.rotation, TRUE_PHOTO.translation, 1.0))
    base = adjust(scans, markers, photogrammetry=photo, options=AdjustOptions(photogrammetry_datum=datum))
    assert base.photo_cross.shape == (base.covariance.shape[0], 3 * len(names)) and len(base.photo_names) == len(names)
    np.testing.assert_allclose(base.photo_covariance, photo.covariance)
    probe = np.array([300.0, 1000.0, 700.0])
    eps = 1e-3
    for s in ("b", "c"):
        k = base.scan_columns[s]
        y = apply(base.transforms[s], probe[None])[0]
        J = np.hstack([-skew(y - base.origin), np.eye(3)])
        for i, coord in ((0, 0), (7, 2), (15, 1)):
            moved = xyz.copy()
            moved[i, coord] += eps
            res = adjust(scans, markers, photogrammetry=replace(photo, xyz=moved), options=AdjustOptions(photogrammetry_datum=datum))
            dp = (apply(res.transforms[s], probe[None])[0] - y) / eps
            predicted = J @ base.photo_cross[k:k + 6, 3 * i + coord] / sigma ** 2
            np.testing.assert_allclose(dp, predicted, atol=2e-4 + 2e-3 * np.abs(predicted).max())


def test_only_excluded_objects_lose_points(tmp_path):
    """Observations omit only points assigned to the excluded objects."""
    from cloudet.data.settings import RegistrationParams
    from cloudet.data.markers import MarkerSet, Observation
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
    from cloudet.register.adjustment_inputs import photogrammetry_observations

    from cloudet.data.object_faces import Face, Obj
    from cloudet.data.objects import Objects
    from cloudet.data.object_storage import save_objects

    names = ["P1", "P2", "P3", "P4"]
    save_objects(tmp_path, Objects([Obj("rack", "Rack", faces=[Face("top", "Top", photo=("P1", "P3"))])]))
    pts = [PhotoPoint(n, (float(i), 0.0, 0.0), sigma_mm=0.1) for i, n in enumerate(names)]
    save_photogrammetry(tmp_path, PhotoSet(pts))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)),
                                       [MatchPair(n, f"S{i}", photo_xyz=p.xyz) for i, (n, p) in enumerate(zip(names, pts))],
                                       tolerance_mm=2.0))
    markers = MarkerSet([Observation("a", f"S{i}", (float(i), 0.0, 0.0), kind="sticker") for i in range(4)])
    every = photogrammetry_observations(tmp_path, RegistrationParams(), markers)
    assert list(every.names) == names
    some = photogrammetry_observations(tmp_path, RegistrationParams(photogrammetry_exclude=("rack",)), markers)
    assert list(some.names) == ["P2", "P4"] and some.covariance.shape == (6, 6)



def test_sticker_refit_keeps_photo_pair(matched_photo_network):
    """Refitting a sticker keeps the saved photogrammetry pair."""
    from cloudet.data.markers import load_markers, save_markers
    from cloudet.mark.stickers import StickerCircle, merge_stickers

    root, _, _, matches = matched_photo_network
    before = adjust_project(root, PHOTO_SETTINGS, save=False).adjustment
    markers = load_markers(root)
    paired = matches.used_pairs()[0]
    index, old = next((index, row) for index, row in enumerate(markers.observations)
                      if row.marker == paired.marker and row.kind == "sticker")
    old = replace(old, plane_id=1, circle_index=0)
    shift = np.array([0.05, 0., 0.])
    measurement = StickerCircle(old.scan, None, tuple(np.asarray(old.xyz) + shift), old.normal, old.offset_mm,
                                old.fit_sigma_mm, "p1/cir0", face_xyz=tuple(np.asarray(old.face_xyz) + shift),
                                plane_id=1, circle_index=0, diameter_mm=20.32)
    result = merge_stickers([measurement], MarkerSet([old]), sigma_mm=old.sigma_mm or markers.sigma_mm)
    markers.observations[index] = result.markers.observations[0]
    save_markers(root, markers)

    after = adjust_project(root, PHOTO_SETTINGS, save=False).adjustment

    assert load_matches(root).pairs == matches.pairs
    assert before.photogrammetry is not None and after.converged
    assert after.classes["photogrammetry"].count == before.classes["photogrammetry"].count
    assert result.markers.observations[0].marker == old.marker
