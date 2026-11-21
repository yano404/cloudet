import numpy as np
import pytest

from cloudet.core.circular_feature import (
    CircularFeatureParams,
    FeatureFrame,
    detect_circular_features,
    fit_circular_feature,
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


def test_click_fit_recovers_centre_and_height():
    truth = (12.345, -7.89)
    pts = _face([(*truth, 0.31)])
    fit = fit_circular_feature(pts, _frame(), (truth[0] + 4.0, truth[1] - 3.0), 2 * R)
    assert fit is not None
    assert np.hypot(*(fit.center_uv - truth)) < 0.02
    assert fit.feature_height_mm == pytest.approx(0.31, abs=0.02)
    assert fit.ok, fit.warnings
    assert 0.0 < fit.center_sigma_mm < 0.03  # split halves never collapse to exactly 0
    assert fit.circle.diameter_fixed
    assert fit.circle.diameter_mm == pytest.approx(2 * R)


def test_click_fit_is_repeatable_for_shifted_clicks():
    truth = (-20.0, 15.0)
    pts = _face([(*truth, 0.31)], seed=3)
    frame = _frame()
    clicks = [(0, 0), (3, 0), (-2, 4), (0, -5), (5, 5)]
    centres = np.array([
        fit_circular_feature(pts, frame, (truth[0] + a, truth[1] + b), 2 * R).center_uv
        for a, b in clicks
    ])
    spread = np.hypot(*(centres - centres.mean(axis=0)).T).max()
    assert spread < 0.02


def test_recess_requires_negative_threshold():
    truth = (0.0, 0.0)
    pts = _face([(*truth, -0.4)], seed=5)
    frame = _frame()
    assert fit_circular_feature(pts, frame, truth, 2 * R) is None
    fit = fit_circular_feature(
        pts, frame, truth, 2 * R, CircularFeatureParams(height_mm=-0.15)
    )
    assert fit is not None
    assert np.hypot(*fit.center_uv) < 0.03
    assert fit.feature_height_mm == pytest.approx(-0.4, abs=0.03)


def test_near_edge_is_warned():
    pts = _face([(52.0, 0.0, 0.31)], seed=7)
    fit = fit_circular_feature(pts, _frame(), (52.0, 0.0), 2 * R)
    assert fit is not None
    assert any("datum ring" in w for w in fit.warnings)


def test_detect_finds_protrusions_only_and_skips_existing():
    feats = [(-30.0, -25.0, 0.31), (25.0, 20.0, 0.3), (25.0, -25.0, -0.4)]
    pts = _face(feats, seed=11)
    frame = _frame()
    found = detect_circular_features(pts, frame, 2 * R)
    got = sorted((round(f.center_uv[0]), round(f.center_uv[1])) for f in found)
    assert got == [(-30, -25), (25, 20)]
    for f in found:
        truth = next(np.array(t[:2]) for t in feats if np.hypot(*(np.array(t[:2]) - f.center_uv)) < 1)
        assert np.hypot(*(f.center_uv - truth)) < 0.03
    again = detect_circular_features(
        pts, frame, 2 * R, exclude_uv=np.array([[-30.0, -25.0]])
    )
    assert len(again) == 1
    rec = detect_circular_features(pts, frame, 2 * R, CircularFeatureParams(height_mm=-0.15))
    assert [(round(f.center_uv[0]), round(f.center_uv[1])) for f in rec] == [(25, -25)]
