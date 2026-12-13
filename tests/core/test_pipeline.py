"""Residual u–v map tests on synthetic planar patches."""

import numpy as np

from cloudet.core.residual_maps import ResidualMapFrame, ResidualMapOptions, residual_uv_map
from cloudet.core.plane import Plane

SIGMA = 0.03


def _clean_plane_patch(n_pts: int = 20_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = np.array([0.0, 0.0, 1.0])
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0])
    uv = rng.uniform(-50, 50, size=(n_pts, 2))
    noise = rng.normal(0, SIGMA, size=n_pts)
    pts = uv[:, :1] * u + uv[:, 1:] * v + noise[:, None] * n
    return pts, Plane(n, 0.0)


def test_residual_uv_map():
    pts, plane = _clean_plane_patch()
    uv = residual_uv_map(pts, plane, options=ResidualMapOptions(bins=50))
    assert uv["mean"].shape == (50, 50)
    filled = uv["counts"] > 0
    assert np.nanmax(np.abs(uv["mean"][filled])) < 5 * SIGMA


def test_residual_uv_map_bin_size_mm():
    """bin_size_mm chooses a grid from the face span (~100×100 mm here)."""
    pts, plane = _clean_plane_patch()
    uv = residual_uv_map(pts, plane, options=ResidualMapOptions(bin_size_mm=2.0))
    nu, nv = uv["bins_uv"]
    assert uv["mean"].shape == (nu, nv)
    # 100 mm / 2 mm → ~50 bins (allow clamp / extent jitter).
    assert 40 <= nu <= 60 and 40 <= nv <= 60
    assert uv["bin_size_mm"] == 2.0


def test_map_keeps_sampling_coordinates():
    """Map keywords preserve the grid and axes."""
    points, plane = _clean_plane_patch(n_pts=1200)
    frame = ResidualMapFrame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.zeros(3))
    by_keywords = residual_uv_map(
        points, plane, None, 24, return_points=True,
        u_axis=frame.u_axis, v_axis=frame.v_axis, center=frame.center,
    )
    by_options = residual_uv_map(points, plane, options=ResidualMapOptions(bins=24, return_points=True), frame=frame)

    for name in ("mean", "counts", "u", "v"):
        np.testing.assert_array_equal(by_keywords[name], by_options[name])


def test_uv_map_aligns_rotated_rectangle():
    """A 45°-rotated rectangle should become axis-aligned in u–v.

    Residual uv map aligns rotated rectangle.
    """
    rng = np.random.default_rng(0)
    # Axis-aligned 80 x 40 mm patch in xy, then rotate 45° about z.
    xs = rng.uniform(-40, 40, size=8000)
    ys = rng.uniform(-20, 20, size=8000)
    pts0 = np.column_stack([xs, ys, rng.normal(0.0, 0.01, size=8000)])
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pts = pts0 @ R.T
    plane = Plane.from_array([0.0, 0.0, 1.0, 0.0])
    uv = residual_uv_map(pts, plane, options=ResidualMapOptions(bins=40, return_points=True))
    u_span = float(uv["u"].max() - uv["u"].min())
    v_span = float(uv["v"].max() - uv["v"].min())
    long_s, short_s = max(u_span, v_span), min(u_span, v_span)
    assert long_s > 70.0
    assert short_s < 50.0
    assert long_s / short_s > 1.5


def test_uv_map_resists_density_bias():
    """Uneven sampling should not leave a rectangular face tilted.

    Residual uv map aligns despite density bias.
    """
    rng = np.random.default_rng(1)
    # Dense cluster on one side biases PCA away from the true edges.
    n_edge, n_bulk = 6000, 2000
    xs = np.concatenate([
        rng.uniform(-40, -25, size=n_edge),
        rng.uniform(-40, 40, size=n_bulk),
    ])
    ys = np.concatenate([
        rng.uniform(-20, 20, size=n_edge),
        rng.uniform(-20, 20, size=n_bulk),
    ])
    pts0 = np.column_stack([xs, ys, rng.normal(0.0, 0.01, size=n_edge + n_bulk)])
    ang = np.deg2rad(33.0)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pts = pts0 @ R.T
    plane = Plane.from_array([0.0, 0.0, 1.0, 0.0])
    uv = residual_uv_map(pts, plane, options=ResidualMapOptions(return_points=True))
    # Corners of the true rectangle in the aligned frame should sit near
    # the AABB corners (small empty corners ⇒ low tilt).
    u_span = float(uv["u"].max() - uv["u"].min())
    v_span = float(uv["v"].max() - uv["v"].min())
    long_s, short_s = max(u_span, v_span), min(u_span, v_span)
    assert long_s > 70.0
    assert short_s < 50.0
    # Occupancy of the AABB should be high if edges are axis-aligned.
    uu, vv = uv["u"], uv["v"]
    nu = ((uu - uu.min()) / max(u_span, 1e-9) * 19).astype(int).clip(0, 19)
    nv = ((vv - vv.min()) / max(v_span, 1e-9) * 19).astype(int).clip(0, 19)
    occ = np.zeros((20, 20), dtype=bool)
    occ[nu, nv] = True
    assert occ.mean() > 0.55


def test_locked_axes_keep_orientation():
    """A tall subset must not swap/flip u–v when the source frame is locked.

    Residual uv map locked axes keep source orientation.
    """
    rng = np.random.default_rng(2)
    xs = rng.uniform(-40, 40, size=12_000)
    ys = rng.uniform(-10, 10, size=12_000)
    pts = np.column_stack([xs, ys, rng.normal(0.0, 0.01, size=12_000)])
    plane = Plane.from_array([0.0, 0.0, 1.0, 0.0])
    full = residual_uv_map(pts, plane, options=ResidualMapOptions(return_points=True))
    # Left strip is taller than wide → unconstrained min-rect swaps u/v.
    subset = pts[pts[:, 0] < -25.0]
    swapped = residual_uv_map(subset, plane, options=ResidualMapOptions(return_points=True))
    assert abs(float(swapped["u_axis"] @ full["u_axis"])) < 0.5
    locked = residual_uv_map(
        subset,
        plane,
        options=ResidualMapOptions(return_points=True),
        frame=ResidualMapFrame(u_axis=full["u_axis"], v_axis=full["v_axis"], center=full["center"]),
    )
    assert float(locked["u_axis"] @ full["u_axis"]) > 0.99
    assert float(locked["v_axis"] @ full["v_axis"]) > 0.99
    # Same origin: subset u is the negative side of the source frame.
    assert float(locked["u"].max()) < 0.0
