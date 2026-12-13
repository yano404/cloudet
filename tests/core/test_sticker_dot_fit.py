from __future__ import annotations

import numpy as np
import pytest
from cloudet.core.circle_features import MarkerDotOptions
from cloudet.core.circle import Circle
from tests.support.sticker_testbed import STICKER_RADIUS_MM, sticker_circle, dot_record


def test_marker_xyz_is_silver_dot_top():
    """face_xyz + h_dot · normal (either sign of the normal); the black-print
    height (normal_offset_mm) is not used. No dot record, no face or no dot
    height: no marker point.

    Marker point is the top of the silver dot.
    """
    from cloudet.data.marker_types import marker_point

    up = sticker_circle(0, (1.0, 2.0, 0.0), dot=dot_record((1.0, 2.0, 0.25), 0.2), normal_offset_mm=0.3)
    down = sticker_circle(0, (1.0, 2.0, 0.0), dot=dot_record((1.0, 2.0, 0.25), -0.2, normal=(0, 0, -1)))
    for c in (up, down):
        assert marker_point(c) == pytest.approx((1.0, 2.0, 0.45))
    old = {k: v for k, v in sticker_circle(0, (1.0, 2.0, 0.0)).items() if k != "dot"}     # made before the dot
    no_dot = sticker_circle(0, (1.0, 2.0, 0.0), dot=dot_record((1.0, 2.0, 0.25), None, n_dot=0))
    no_face = sticker_circle(0, (1.0, 2.0, 0.0), dot={**dot_record((0, 0, 0), None), "face_xyz": None, "normal": None})
    assert [marker_point(c) for c in (old, no_dot, no_face)] == [None, None, None]


def test_warnings_explain_dot_quality():
    """Dot warnings say why a sticker is not exported or less certain."""
    from cloudet.mark.stickers import (
        FEW_DOT_POINTS,
        dot_warnings,
        FEW_DOT_WARNING,
        NO_DOT_WARNING,
        NO_FACE_WARNING,
        NOT_MEASURED_WARNING,
        PARTIAL_RING_WARNING,
        ROUGH_FACE_WARNING,
        TILTED_FACE_WARNING,
    )

    assert dot_warnings(sticker_circle(0, (0, 0, 0))) == []
    assert dot_warnings({k: v for k, v in sticker_circle(0, (0, 0, 0)).items() if k != "dot"}) == [NOT_MEASURED_WARNING]
    no_face = {**dot_record((0, 0, 0), None), "face_xyz": None, "normal": None}
    assert dot_warnings(sticker_circle(0, (0, 0, 0), dot={**no_face, "reason": "few_ring_points"})) == [NO_FACE_WARNING]
    assert dot_warnings(sticker_circle(0, (0, 0, 0), dot={**no_face, "reason": "face_tilted"})) == [TILTED_FACE_WARNING]
    assert dot_warnings(sticker_circle(0, (0, 0, 0), dot=dot_record((0, 0, 0), None, n_dot=2, reason="few_dot_points"))) == [NO_DOT_WARNING]
    few = dot_warnings(sticker_circle(0, (0, 0, 0), dot=dot_record((0, 0, 0), 0.2, n_dot=FEW_DOT_POINTS - 1)))
    assert few == [FEW_DOT_WARNING.format(n=FEW_DOT_POINTS - 1)]
    assert dot_warnings(sticker_circle(0, (0, 0, 0), dot=dot_record((0, 0, 0), 0.2, ring_coverage=0.4))) == [PARTIAL_RING_WARNING]
    assert dot_warnings(sticker_circle(0, (0, 0, 0), dot=dot_record((0, 0, 0), 0.2, ring_rms_mm=0.3))) == [ROUGH_FACE_WARNING.format(rms=0.3)]


def _dot_cloud(rng, center=(5.0, -3.0), tilt_deg=1.0, face_z=0.25, dot_h=0.2, black_h=0.3,
               dot_r=2.5, noise=0.005):
    """A sticker on a face that, around it, is tilted ``tilt_deg`` about x and
    ``face_z`` above the group plane z=0. The silver dot (r < ``dot_r``) is
    ``dot_h`` above the local face, the black print ``black_h`` (reads high)."""
    cx, cy = center
    t = np.radians(tilt_deg)
    n = np.array([0.0, -np.sin(t), np.cos(t)])          # local face normal
    p0 = np.array([cx, cy, face_z])                      # local face point under the centre

    def on_face(xy, h):
        # points with in-plane offsets xy (in the plane's own basis) at height h
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(n, u)
        return p0 + xy[:, :1] * u + xy[:, 1:2] * v + h[:, None] * n

    face = rng.uniform(-30, 30, (20000, 2))
    face = face[np.hypot(face[:, 0], face[:, 1]) > STICKER_RADIUS_MM + 0.3]
    disc = rng.uniform(-STICKER_RADIUS_MM, STICKER_RADIUS_MM, (6000, 2))
    rr = np.hypot(disc[:, 0], disc[:, 1])
    disc = disc[rr < STICKER_RADIUS_MM - 0.3]
    rr = np.hypot(disc[:, 0], disc[:, 1])
    hd = np.where(rr < dot_r, dot_h, black_h)
    pts = np.vstack([on_face(face, np.zeros(len(face))), on_face(disc, hd)])
    return pts + rng.normal(scale=noise, size=pts.shape), p0, n


def test_dot_is_measured_above_local_face():
    """Marker dot measures the silver dot on the local face."""
    from cloudet.core.circle import marker_dot

    pts, p0, n = _dot_cloud(np.random.default_rng(0))
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * STICKER_RADIUS_MM, True)  # on the group plane
    d = marker_dot(pts, c, up=np.array([0.0, 0.0, 1.0]))
    assert np.dot(d["normal"], n) == pytest.approx(1.0, abs=1e-5)
    # the in-plane centre carried along the circle's normal onto the local face
    assert d["face_xyz"][:2] == pytest.approx([5.0, -3.0], abs=1e-9)
    assert d["face_xyz"][2] == pytest.approx(p0[2], abs=0.003)
    assert d["height_mm"] == pytest.approx(0.2, abs=0.003)   # the silver dot, not the black 0.3
    assert d["n_dot"] > 100 and 0 < d["height_sigma_mm"] < 0.002
    assert d["n_ring"] > 100 and d["ring_coverage"] == 1.0 and d["ring_rms_mm"] < 0.01
    assert d["params"] == {"ring": [1.3, 2.1], "dot_radius_mm": 3.0, "slab_mm": 2.0}

    flipped = marker_dot(pts, c, up=np.array([0.0, 0.0, -1.0]))  # either side: the same point
    np.testing.assert_allclose(np.add(flipped["face_xyz"], flipped["height_mm"] * np.asarray(flipped["normal"])),
                               np.add(d["face_xyz"], d["height_mm"] * np.asarray(d["normal"])), atol=1e-9)
    assert flipped["height_mm"] == pytest.approx(-d["height_mm"])


@pytest.fixture
def small_dot_scene():
    points, _, _ = _dot_cloud(np.random.default_rng(0), dot_r=1.5)
    circle = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * STICKER_RADIUS_MM, True)
    return points, circle


def test_narrow_dot_band_excludes_print(small_dot_scene):
    """Narrow dot settings exclude printed ring."""
    from cloudet.core.circle import marker_dot

    points, circle = small_dot_scene
    result = marker_dot(
        points,
        circle,
        options=MarkerDotOptions(dot_radius_mm=1.4, ring=(1.4, 2.4)),
        up=circle.normal,
    )
    assert result["height_mm"] == pytest.approx(0.2, abs=0.003)
    assert result["params"]["ring"] == [1.4, 2.4]
    assert result["params"]["dot_radius_mm"] == 1.4


def test_default_radius_includes_print(small_dot_scene):
    """Default dot radius includes printed ring."""
    from cloudet.core.circle import marker_dot

    points, circle = small_dot_scene
    assert marker_dot(points, circle, up=circle.normal)["height_mm"] > 0.21


def test_unmeasured_dot_explains_why():
    """Marker dot says what it could not measure."""
    from cloudet.core.circle import marker_dot

    pts, _, _ = _dot_cloud(np.random.default_rng(0))
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * STICKER_RADIUS_MM, True)
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    no_dot = marker_dot(pts[r >= 3.5], c, up=c.normal)          # the dot returned no points
    assert no_dot["face_xyz"] is not None and no_dot["height_mm"] is None and no_dot["n_dot"] == 0
    assert no_dot["height_sigma_mm"] is None and no_dot["reason"] == "few_dot_points"
    no_face = marker_dot(pts[(r < 1.2 * STICKER_RADIUS_MM) | (r > 2.2 * STICKER_RADIUS_MM)], c, up=c.normal)  # nothing in the ring
    assert no_face["face_xyz"] is None and no_face["normal"] is None and no_face["height_mm"] is None
    assert no_face["reason"] == "few_ring_points"
    assert marker_dot(pts, c, up=c.normal)["reason"] is None
    ring = (r >= 1.3 * STICKER_RADIUS_MM) & (r <= 2.1 * STICKER_RADIUS_MM)
    sparse = pts[~ring | (np.cumsum(ring) <= 19)]                  # 19 ring points: fewer than min_ring
    assert marker_dot(sparse, c, up=c.normal)["face_xyz"] is None
    assert marker_dot(pts[~ring | (np.cumsum(ring) <= 20)], c, up=c.normal)["face_xyz"] is not None
    core = r < 2.8                                    # clear of the 3 mm edge (the face is tilted)
    four, five = (pts[(r >= 3.2) | core & (np.cumsum(core) <= k)] for k in (4, 5))
    assert marker_dot(four, c, up=c.normal)["n_dot"] == 4 and marker_dot(four, c, up=c.normal)["height_mm"] is None
    assert marker_dot(five, c, up=c.normal)["n_dot"] == 5 and marker_dot(five, c, up=c.normal)["height_mm"] is not None
    half = marker_dot(pts[~((r > 1.2 * STICKER_RADIUS_MM) & (pts[:, 0] < 5.0))], c, up=c.normal)  # one side of the ring
    assert half["ring_coverage"] == pytest.approx(0.5, abs=0.09) and half["height_mm"] == pytest.approx(0.2, abs=0.005)


def test_dot_fit_discards_unrelated_points():
    """A neighbouring sticker (0.3 mm high) in part of the ring is dropped from
    the face fit (3 MAD); points more than 2 mm off the face (other structure)
    are not dot points; a ring tilted more than 60° from the circle is not
    the sticker's face.

    Marker dot drops what is not the face or the dot.
    """
    from cloudet.core.circle import marker_dot

    rng = np.random.default_rng(0)
    pts, p0, _ = _dot_cloud(rng, tilt_deg=0.0)
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * STICKER_RADIUS_MM, True)
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    neighbour = (r > 1.3 * STICKER_RADIUS_MM) & (r < 2.1 * STICKER_RADIUS_MM) & (pts[:, 0] > 5.0 + 1.6 * STICKER_RADIUS_MM)
    pts[neighbour, 2] += 0.3
    assert 0.05 < neighbour.sum() / ((r > 1.3 * STICKER_RADIUS_MM) & (r < 2.1 * STICKER_RADIUS_MM)).sum() < 0.2
    d = marker_dot(pts, c, up=c.normal)
    assert d["face_xyz"][2] == pytest.approx(p0[2], abs=0.003)
    assert d["height_mm"] == pytest.approx(0.2, abs=0.003)
    far = np.c_[rng.uniform(3.5, 6.5, (2000, 2)) - [0, 6.0], np.full(2000, p0[2] + 2.5)]  # 2.5 mm over the dot
    assert marker_dot(np.vstack([pts, far]), c, up=c.normal)["n_dot"] == d["n_dot"]

    # a steep ring: a wall 70° from the circle's plane, passing through the ring
    th = np.radians(70)
    wall_n = np.array([np.sin(th), 0.0, np.cos(th)])
    uv = rng.uniform(-30, 30, (20000, 2))
    a = np.cross(wall_n, [0.0, 1.0, 0.0]); a /= np.linalg.norm(a)
    wall = np.array([5.0, -3.0, 0.0]) + uv[:, :1] * a + uv[:, 1:2] * np.array([0.0, 1.0, 0.0])
    steep = marker_dot(wall, c, options=MarkerDotOptions(slab_mm=50.0), up=c.normal)
    assert steep["face_xyz"] is None and steep["reason"] == "face_tilted"


def test_reports_ring_outlier_share():
    """Marker dot reports the ring outlier share."""
    from cloudet.core.circle import marker_dot
    from cloudet.mark.stickers import RING_OUTLIERS_WARNING, dot_warnings

    pts, _, _ = _dot_cloud(np.random.default_rng(0), tilt_deg=0.0)
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * STICKER_RADIUS_MM, True)
    assert marker_dot(pts, c, up=c.normal)["ring_outlier_frac"] < 0.02
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    step = (r > 1.3 * STICKER_RADIUS_MM) & (r < 2.1 * STICKER_RADIUS_MM) & (pts[:, 0] > 5.0 + 1.2 * STICKER_RADIUS_MM)
    pts[step, 2] += 0.5                                                        # a step in the ring
    d = marker_dot(pts, c, up=c.normal)
    assert 0.1 < d["ring_outlier_frac"] < 0.3
    assert RING_OUTLIERS_WARNING.format(f=d["ring_outlier_frac"]) in dot_warnings(sticker_circle(0, (5, -3, 0), dot=d))
