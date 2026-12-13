from __future__ import annotations

import numpy as np
import pytest
from cloudet.core.circle import Circle, marker_circle_stats
from tests.support.sticker_testbed import STICKER_RADIUS_MM, sticker_circle, _lined_sticker


def sticker_cloud(rng, center=(5.0, -3.0, 0.0), height=0.3, noise=0.01):
    """Face z=0 with a raised disc (sticker) whose rim is dense; normal +z."""
    face = rng.uniform(-30, 30, size=(6000, 2))
    r = np.linalg.norm(face - np.asarray(center[:2]), axis=1)
    face = face[r > STICKER_RADIUS_MM + 0.3]
    disc = rng.uniform(-STICKER_RADIUS_MM, STICKER_RADIUS_MM, size=(3000, 2))
    disc = disc[np.linalg.norm(disc, axis=1) < STICKER_RADIUS_MM - 0.3] + np.asarray(center[:2])
    th = rng.uniform(0, 2 * np.pi, 800)
    rim = np.c_[np.cos(th), np.sin(th)] * STICKER_RADIUS_MM + np.asarray(center[:2])
    pts = np.vstack([
        np.c_[face, np.zeros(len(face))],
        np.c_[disc, np.full(len(disc), height)],
        np.c_[rim, np.zeros(len(rim))],
    ])
    return pts + rng.normal(scale=noise, size=pts.shape)


@pytest.fixture
def fitted_sticker_statistics():
    points = sticker_cloud(np.random.default_rng(0))
    circle = Circle(center=np.array([5.0, -3.0, 0.0]), normal=np.array([0, 0, 1.0]),
                    diameter_mm=2 * STICKER_RADIUS_MM, diameter_fixed=True)
    rim = np.abs(np.linalg.norm(points[:, :2] - [5.0, -3.0], axis=1) - STICKER_RADIUS_MM) < 0.05
    return marker_circle_stats(points, circle, rim)


def test_sticker_center_scatter_is_small(fitted_sticker_statistics):
    assert 0 < fitted_sticker_statistics["center_sigma_mm"] < 0.005


def test_height_is_measured_from_plane(fitted_sticker_statistics):
    """Sticker height is measured from plane."""
    assert fitted_sticker_statistics["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)


def test_band_uses_group_height():
    """Rim band selection takes height from the group."""
    rng = np.random.default_rng(1)
    group = sticker_cloud(rng)
    group = np.vstack([group, [[5.0, -3.0, 40.0]] * 20])  # other structure above: outside the slab
    c = Circle(center=np.array([5.0, -3.0, 0.0]), normal=np.array([0, 0, 1.0]),
               diameter_mm=2 * STICKER_RADIUS_MM, diameter_fixed=True)
    d = np.linalg.norm(group[:, :2] - [5.0, -3.0], axis=1)
    band = group[np.abs(d - STICKER_RADIUS_MM) < 0.4]  # what a rim selection holds
    rim = np.abs(np.linalg.norm(band[:, :2] - [5.0, -3.0], axis=1) - STICKER_RADIUS_MM) < 0.05
    assert marker_circle_stats(band, c, rim)["normal_offset_mm"] is None
    st = marker_circle_stats(band, c, rim, height_points=group)
    assert st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)
    assert st["center_sigma_mm"] is not None


def test_missing_ring_points_omit_offset():
    """Marker circle stats without ring points has no offset."""
    c = Circle(center=np.zeros(3), normal=np.array([0, 0, 1.0]), diameter_mm=2 * STICKER_RADIUS_MM)
    th = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    rim = np.c_[np.cos(th) * STICKER_RADIUS_MM, np.sin(th) * STICKER_RADIUS_MM, np.zeros(50)]
    st = marker_circle_stats(rim, c, np.ones(50, dtype=bool))
    assert st["normal_offset_mm"] is None


def test_off_centre_seed_can_find_rim():
    """Rim fit from seed finds the rim from off centre seeds."""
    from cloudet.core.circle import rim_fit_from_seed
    from cloudet.core.plane import Plane

    pts = sticker_cloud(np.random.default_rng(0))
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    for du, dv in [(0, 0), (2, 0), (5, -3), (8, 0)]:
        res, sel = rim_fit_from_seed(pts, plane, 2 * STICKER_RADIUS_MM, np.array([5.0 + du, -3.0 + dv, 0.7]), threshold=0.5)
        assert np.hypot(res.circle.center[0] - 5.0, res.circle.center[1] + 3.0) < 0.05
        assert res.circle.diameter_mm == pytest.approx(2 * STICKER_RADIUS_MM) and len(sel) == len(res.inlier_mask)
    with pytest.raises(ValueError, match="too few points"):
        rim_fit_from_seed(pts[:10], plane, 2 * STICKER_RADIUS_MM, np.zeros(3), threshold=0.5)


def test_coverage_measures_scan_line_spacing():
    """Scan line coverage measures the line spacing."""
    from cloudet.core.circle import scan_line_coverage

    c = Circle(np.zeros(3), np.array([0.0, 0.0, 1.0]), 2 * STICKER_RADIUS_MM, True)
    for spacing in (0.3, 1.5):
        pts, order = _lined_sticker(spacing=spacing)
        cov = scan_line_coverage(pts, order, c)
        assert cov["line_step_mm"] == pytest.approx(0.1, abs=0.01)
        assert cov["line_spacing_mm"] == pytest.approx(spacing, rel=0.05)
        assert cov["line_gap_mm"] == pytest.approx(spacing, rel=0.1)
        assert abs(cov["line_direction"][0]) == pytest.approx(1.0, abs=1e-3)
    pts, order = _lined_sticker(spacing=0.3)
    ys = np.arange(-30.0, 30.0, 0.3)
    hole = (ys > 1.0) & (ys < 2.5)
    gap = ys[np.flatnonzero(hole)[-1] + 1] - ys[np.flatnonzero(hole)[0] - 1]   # lines missing over 1.0-2.5 mm
    keep = ~((pts[:, 1] > 1.0) & (pts[:, 1] < 2.5))
    assert scan_line_coverage(pts[keep], order[keep], c)["line_gap_mm"] == pytest.approx(gap, abs=0.05)
    assert scan_line_coverage(pts[:3], order[:3], c)["line_gap_mm"] is None  # too few points
    # lines broken into pieces (dropped points): the pieces of one line are one line
    broken = np.arange(len(pts)) % 40 != 0
    assert scan_line_coverage(pts[broken], order[broken], c)["line_spacing_mm"] == pytest.approx(0.3, rel=0.05)
    # whole lines inside the region, so one line's last index runs on into the next line's first
    whole, wo = _lined_sticker(spacing=0.3, half=10.0)                      # all within 1.5 R
    assert scan_line_coverage(whole, wo, c)["line_spacing_mm"] == pytest.approx(0.3, rel=0.05)


def test_rim_check_compares_centres():
    """Rim check compares the rim centre with an independent one."""
    from cloudet.mark.stickers import (
        DETECT_DISAGREE_MM,
        DETECT_DISAGREE_WARNING,
        SPARSE_LINES_WARNING,
        rim_check,
        rim_check_warnings,
    )

    assert DETECT_DISAGREE_MM == 0.3
    pts, order = _lined_sticker(spacing=0.2)
    rim = sticker_circle(0, (0.0, 0.0, 0.0), reasons=["circular_feature", "uv_selection"], diameter_mm=2 * STICKER_RADIUS_MM)
    chk = rim_check(rim, pts, order)
    assert chk["detect_offset_mm"] < 0.05 and chk["detect"]["mismatch"] < 0.15
    assert rim_check_warnings({**rim, "rim_check": chk}) == []
    lifted = rim_check({**rim, "center": [0.0, 0.0, 0.5]}, pts, order)        # off along the normal only
    assert lifted["detect_offset_mm"] < 0.05
    off = {**rim, "center": [0.4, 0.0, 0.0]}                                  # the rim fit 0.4 mm off
    chk = rim_check(off, pts, order)
    assert chk["detect_offset_mm"] == pytest.approx(0.4, abs=0.05)
    assert rim_check_warnings({**off, "rim_check": chk}) == [DETECT_DISAGREE_WARNING.format(d=chk["detect_offset_mm"])]
    assert rim_check_warnings({**off, "rim_check": chk}, centre_warning_mm=0.5) == []
    sparse, so = _lined_sticker(spacing=1.2)
    w = rim_check_warnings({**rim, "rim_check": rim_check(rim, sparse, so)})
    assert SPARSE_LINES_WARNING.format(gap=1.2)[:30] in " ".join(w)
    assert rim_check_warnings(rim) == []                                      # not checked: nothing to say


def _rim_fit_without_an_independent_centre():
    from cloudet.mark.stickers import rim_check, with_rim_quality

    pts, order = _lined_sticker(spacing=0.2, h=0.0)                            # nothing raised
    rim = sticker_circle(0, (0.0, 0.0, 0.0), reasons=["circular_feature", "uv_selection"], diameter_mm=2 * STICKER_RADIUS_MM)
    chk = rim_check(rim, pts, order)
    return {**rim, "rim_check": chk, "feature_quality": with_rim_quality({"feature_height_mm": 0.3}, chk)}


def test_missing_second_centre_warns():
    """Detect finds no raised disc (a flat face): the rim check says so and
    the quality values are None (not 0).

    A rim fit without an independent centre is said.
    """
    from cloudet.mark.stickers import NO_DETECT_WARNING, rim_check_warnings

    c = _rim_fit_without_an_independent_centre()
    assert c["rim_check"]["detect"] is None and c["rim_check"]["detect_offset_mm"] is None
    assert rim_check_warnings(c) == [NO_DETECT_WARNING]
    assert c["feature_quality"]["mismatch"] is None


def test_missing_second_centre_is_flagged():
    """The tree text shows the missing values as —.

    A rim fit without an independent centre is shown as such.
    """
    pytest.importorskip("PySide6")
    from cloudet.gui.mark.marker_tools import feature_quality_text

    c = _rim_fit_without_an_independent_centre()
    assert "mis —" in feature_quality_text(c) and "cov —/—" in feature_quality_text(c)


def _rim_scene(rng, decoy=None):
    """A dense flat face with a sticker (raised disc + its dense edge ring) at
    the origin; ``decoy``: another, denser ring of the same radius there."""
    face = rng.uniform(-40, 40, size=(60000, 2))
    disc = np.linalg.norm(face, axis=1) < STICKER_RADIUS_MM
    z = np.where(disc, 0.3, 0.0) + rng.normal(0, 0.01, len(face))
    pts = [np.c_[face, z]]
    th = rng.uniform(0, 2 * np.pi, 2500)
    pts.append(np.c_[STICKER_RADIUS_MM * np.cos(th), STICKER_RADIUS_MM * np.sin(th), rng.normal(0, 0.01, len(th))])
    if decoy is not None:
        th = rng.uniform(0, 2 * np.pi, 6000)
        pts.append(np.c_[decoy[0] + STICKER_RADIUS_MM * np.cos(th), decoy[1] + STICKER_RADIUS_MM * np.sin(th), rng.normal(0, 0.01, len(th))])
    return np.vstack(pts)


def test_nearby_starts_find_same_centre():
    """The rim fit finish converges to one centre from any nearby start."""
    from cloudet.core.circle import rim_fit_finish
    from cloudet.core.plane import Plane

    rng = np.random.default_rng(4)
    pts = _rim_scene(rng)
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    ends = []
    for start in ((0.3, 0.0), (-0.5, 0.6), (0.0, -0.9)):
        res, sel, rounds = rim_fit_finish(pts, plane, 2 * STICKER_RADIUS_MM, np.array([*start, 0.0]), threshold=0.5)
        ends.append(np.asarray(res.circle.center)[:2])
        assert rounds >= 1 and len(sel) > 100
    ends = np.array(ends)
    assert np.linalg.norm(ends - ends.mean(axis=0), axis=1).max() < 0.02  # one centre
    assert np.linalg.norm(ends.mean(axis=0)) < 0.05                        # the sticker's
    # its result is where it stays: finishing it again moves nothing (measuring again edits nothing)
    again, _sel, rounds = rim_fit_finish(pts, plane, 2 * STICKER_RADIUS_MM, np.array([*ends[0], 0.0]), threshold=0.5)
    assert rounds == 1 and np.linalg.norm(np.asarray(again.circle.center)[:2] - ends[0]) < 1e-4
    # no random sampling in the rounds (a RANSAC each round cycled between centres on real stickers)
    import cloudet.core.circle as circle_mod

    def no_ransac(*a, **k):
        raise AssertionError("the finish sampled at random")

    real = circle_mod.ransac_circle
    circle_mod.ransac_circle = no_ransac
    try:
        rim_fit_finish(pts, plane, 2 * STICKER_RADIUS_MM, np.array([0.3, 0.0, 0.0]), threshold=0.5)
    finally:
        circle_mod.ransac_circle = real
    # a centre that has not settled when the rounds run out is not an answer
    with pytest.raises(ValueError, match="not settled"):
        rim_fit_finish(pts, plane, 2 * STICKER_RADIUS_MM, np.array([0.0, -0.9, 0.0]), threshold=0.5, max_rounds=1)


@pytest.fixture
def rim_with_nearby_decoy():
    from cloudet.core.plane import Plane

    points = _rim_scene(np.random.default_rng(5), decoy=(5.0, 0.0))
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    return points, plane, np.array([0.2, -0.1, 0.0])


def test_wider_band_can_fit_nearby_edge(rim_with_nearby_decoy):
    """Wide band can fit denser nearby edge."""
    from cloudet.core.circle import rim_fit_from_seed

    points, plane, seed = rim_with_nearby_decoy
    wide, _ = rim_fit_from_seed(points, plane, 2 * STICKER_RADIUS_MM, seed, threshold=0.5)
    assert np.linalg.norm(np.asarray(wide.circle.center)[:2] - [5.0, 0.0]) < 0.5


def test_detect_refit_stays_on_sticker(rim_with_nearby_decoy):
    from cloudet.mark.stickers import rim_fit_from_detect

    points, plane, seed = rim_with_nearby_decoy
    refit = rim_fit_from_detect(points, plane, seed, 2 * STICKER_RADIUS_MM, plane_indices=np.arange(len(points)))
    assert refit.entry is not None and refit.moved_mm < 0.5
    assert np.linalg.norm(np.asarray(refit.entry["center"])[:2]) < 0.1


@pytest.fixture(params=[np.nan, np.inf])
def invalid_rim_fit(request, monkeypatch):
    from types import SimpleNamespace

    from cloudet.mark import sticker_measurements

    invalid_center = np.array([request.param, 0.0, 0.0])
    result = SimpleNamespace(circle=SimpleNamespace(center=invalid_center))
    monkeypatch.setattr(sticker_measurements, "rim_fit_finish", lambda *args, **kwargs: (result, [], 1))


def test_detect_rejects_nonfinite_rim_fit(invalid_rim_fit, rim_with_nearby_decoy):
    from cloudet.mark.stickers import rim_fit_from_detect

    points, plane, center = rim_with_nearby_decoy
    refit = rim_fit_from_detect(points, plane, center, 2 * STICKER_RADIUS_MM, plane_indices=np.arange(len(points)))
    assert (refit.entry, refit.moved_mm, refit.failed) == (
        None, None, "the fitted rim centre displacement is not finite",
    )


def test_nonfinite_rim_is_saved_as_failed(invalid_rim_fit):
    """Saved rim records nonfinite fit as failure."""
    from types import SimpleNamespace

    from cloudet.mark.sticker_measurements import measure_scan_markers

    points = sticker_cloud(np.random.default_rng(0))
    circle = sticker_circle(0, (5.0, -3.0, 0.0), reasons=["circular_feature", "rim_click"],
                            diameter_mm=2 * STICKER_RADIUS_MM)
    entities = {"circle": [circle], "plane": [{"normal": [0, 0, 1], "d": 0}]}
    group = SimpleNamespace(id=0, name="Face", indices=np.arange(len(points)),
                            entities=entities.__getitem__, fit={"plane": entities["plane"][0]})
    edits, _ = measure_scan_markers([group], points)
    assert edits[0][2]["rim_finish"] == {
        "failed": "the fitted rim centre displacement is not finite",
        "moved_mm": None,
    }
