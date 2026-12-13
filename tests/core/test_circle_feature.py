import numpy as np
import pytest

from cloudet.core.circle_feature import (
    CircleFeatureParams,
    FeatureFrame,
    detect_circle_features,
    fit_circle_feature,
)

R = 10.16


def _frame():
    n = np.array([0.1, -0.2, 1.0])
    n /= np.linalg.norm(n)
    u = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return FeatureFrame.from_axes([5.0, -3.0, 20.0], u, v, n)


def _face(features, *, size=120.0, density=20.0, noise=0.015, seed=1):
    """Face in frame coords with discs ``(cu, cv, height)``; returns world xyz."""
    rng = np.random.default_rng(seed)
    n = int(size * size * density)
    uv = rng.uniform(-size / 2, size / 2, (n, 2))
    h = 0.0004 * uv[:, 0] - 0.0003 * uv[:, 1] + rng.normal(0, noise, n)
    keep = np.ones(n, dtype=bool)
    for cu, cv, dh in features:
        inside = np.hypot(uv[:, 0] - cu, uv[:, 1] - cv) < R
        h[inside] += dh
        # Dark stickers return fewer points.
        keep &= ~inside | (rng.random(n) < 0.3)
    uv, h = uv[keep], h[keep]
    fr = _frame()
    return fr.origin + uv[:, :1] * fr.u + uv[:, 1:] * fr.v + h[:, None] * fr.normal


@pytest.fixture(scope="module")
def clicked_feature():
    truth = (12.345, -7.89)
    points = _face([(*truth, 0.31)])
    fit = fit_circle_feature(points, _frame(), (truth[0] + 4.0, truth[1] - 3.0), 2 * R)
    assert fit is not None
    return truth, fit


def test_click_fit_recovers_the_centre(clicked_feature):
    truth, fit = clicked_feature
    assert np.hypot(*(fit.center_uv - truth)) < 0.02


def test_click_fit_recovers_the_height(clicked_feature):
    _, fit = clicked_feature
    assert fit.feature_height_mm == pytest.approx(0.31, abs=0.02)


def test_click_fit_reports_centre_sigma(clicked_feature):
    """Click fit reports a finite centre uncertainty."""
    _, fit = clicked_feature
    assert fit.ok, fit.warnings
    assert 0.0 < fit.center_sigma_mm < 0.03


def test_click_fit_keeps_diameter(clicked_feature):
    """Click fit keeps the requested diameter."""
    _, fit = clicked_feature
    assert fit.circle.diameter_fixed
    assert fit.circle.diameter_mm == pytest.approx(2 * R)


def test_click_fit_is_repeatable():
    """Click fit is repeatable for shifted clicks."""
    truth = (-20.0, 15.0)
    pts = _face([(*truth, 0.31)], seed=3)
    frame = _frame()
    clicks = [(0, 0), (3, 0), (-2, 4), (0, -5), (5, 5)]
    centres = np.array([
        fit_circle_feature(pts, frame, (truth[0] + a, truth[1] + b), 2 * R).center_uv
        for a, b in clicks
    ])
    spread = np.hypot(*(centres - centres.mean(axis=0)).T).max()
    assert spread < 0.02


def test_recess_requires_negative_threshold():
    truth = (0.0, 0.0)
    pts = _face([(*truth, -0.4)], seed=5)
    frame = _frame()
    assert fit_circle_feature(pts, frame, truth, 2 * R) is None
    fit = fit_circle_feature(
        pts, frame, truth, 2 * R, CircleFeatureParams(height_mm=-0.15)
    )
    assert fit is not None
    assert np.hypot(*fit.center_uv) < 0.03
    assert fit.feature_height_mm == pytest.approx(-0.4, abs=0.03)


def test_near_edge_is_warned():
    pts = _face([(52.0, 0.0, 0.31)], seed=7)
    fit = fit_circle_feature(pts, _frame(), (52.0, 0.0), 2 * R)
    assert fit is not None
    assert any("datum ring" in w for w in fit.warnings)


@pytest.fixture(scope="module")
def face_with_bumps():
    features = [(-30.0, -25.0, 0.31), (25.0, 20.0, 0.3), (25.0, -25.0, -0.4)]
    return _face(features, seed=11), _frame(), features


def test_detect_finds_the_two_protrusions(face_with_bumps):
    points, frame, features = face_with_bumps
    found = detect_circle_features(points, frame, 2 * R)
    centres = sorted((round(fit.center_uv[0]), round(fit.center_uv[1])) for fit in found)
    assert centres == [(-30, -25), (25, 20)]
    for fit in found:
        truth = next(np.array(known[:2]) for known in features
                     if np.hypot(*(np.array(known[:2]) - fit.center_uv)) < 1)
        assert np.hypot(*(fit.center_uv - truth)) < 0.03


def test_detect_skips_measured_centre(face_with_bumps):
    """Detect skips the previously measured centre."""
    points, frame, _ = face_with_bumps
    found = detect_circle_features(points, frame, 2 * R, exclude_uv=np.array([[-30.0, -25.0]]))
    assert len(found) == 1


def test_negative_height_finds_recesses(face_with_bumps):
    """Detect looks for recesses when the height is negative."""
    points, frame, _ = face_with_bumps
    found = detect_circle_features(points, frame, 2 * R, CircleFeatureParams(height_mm=-0.15))
    assert [(round(fit.center_uv[0]), round(fit.center_uv[1])) for fit in found] == [(25, -25)]
