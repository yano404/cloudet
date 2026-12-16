"""Synthetic-data validation of the plane fitting core.

The tests use scanner-like conditions: coordinates in mm,
point noise sigma = 0.03 mm, patch sizes of order 100 mm.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.array_backend import cupy_available, get_context
from cloudet.core.constants import GAUSSIAN_MAD_SCALE
from cloudet.core.plane import (
    PlaneFitOptions,
    Plane,
    fit_plane_lsq,
    fit_plane_lsq_device,
    mad_sigma,
    ransac_plane,
    residual_stats,
    robust_fit_plane,
)
from cloudet.core.plane_geometry import mad_sigma_about, median_and_mad_sigma

SIGMA = 0.03  # mm, simulated measurement noise


def test_threshold_keyword_matches_options():
    """Fit threshold keyword matches options."""
    points, _ = make_plane_points(np.random.default_rng(5), n=600)

    by_keyword = robust_fit_plane(points, threshold=0.12)
    by_options = robust_fit_plane(points, options=PlaneFitOptions(threshold=0.12))

    assert by_keyword.threshold == by_options.threshold == 0.12
    np.testing.assert_array_equal(by_keyword.plane.as_array(), by_options.plane.as_array())


@pytest.mark.parametrize("steps", [np.zeros(6), np.arange(6)])
@pytest.mark.parametrize("device_entry", [False, True])
def test_refuses_rank_deficient_points(steps, device_entry):
    """Points without two dimensions are refused."""
    points = np.array([8500, -2400, 3100]) + steps[:, None] * np.array([2, -3, 4])
    with pytest.raises(ValueError, match="plane is undefined"):
        if device_entry:
            fit_plane_lsq_device(points, get_context("numpy"))
        else:
            fit_plane_lsq(points, compute_backend="numpy")


def make_plane_points(
    rng,
    n=200_000,
    extent=100.0,
    sigma=SIGMA,
    normal=(0.3, -0.5, 0.8),
    offset=250.0,
):
    """Points on plane n.x + d = 0 with gaussian perpendicular noise."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    # orthonormal in-plane basis
    a = np.array([1.0, 0.0, 0.0])
    if abs(normal @ a) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, a)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    center = -offset * normal  # point on plane (d = offset)
    uv = rng.uniform(-extent / 2, extent / 2, size=(n, 2))
    noise = rng.normal(0.0, sigma, size=n)
    pts = center + uv[:, :1] * u + uv[:, 1:] * v + noise[:, None] * normal
    return pts, Plane(normal, offset)


def test_fit_exact_plane():
    rng = np.random.default_rng(1)
    pts, true_plane = make_plane_points(rng, n=1000, sigma=0.0)
    fit = fit_plane_lsq(pts)
    assert np.linalg.norm(np.cross(fit.normal, true_plane.normal)) < 1e-12
    assert abs(fit.d - true_plane.d) < 1e-9
    assert np.max(fit.distances(pts)) < 1e-9


@pytest.mark.parametrize("backend", [
    "numpy", pytest.param("cupy", marks=pytest.mark.skipif(not cupy_available(), reason="CuPy is unavailable")),
])
def test_adaptive_fit_keeps_exact_points(backend):
    grid = np.stack(np.meshgrid(np.arange(4.), np.arange(4.)), axis=-1).reshape(-1, 2)
    points = np.column_stack((grid, np.zeros(len(grid))))

    fit = robust_fit_plane(points, compute_backend=backend)

    assert fit.threshold == 0.0
    assert fit.inlier_mask.all()


def test_fit_gaussian_noise():
    rng = np.random.default_rng(2)
    pts, true_plane = make_plane_points(rng)
    fit = fit_plane_lsq(pts)
    # statistical limits: angle ~ sigma/(extent/2 * sqrt(N)) ~ 1.3e-6 rad,
    # offset ~ sigma/sqrt(N) ~ 6.7e-5 mm; allow 10x margin
    assert fit.angle_to(true_plane) < 2e-5
    assert abs(fit.d - true_plane.d) < 7e-4
    stats = residual_stats(fit.signed_distances(pts))
    assert stats["std"] == pytest.approx(SIGMA, rel=0.02)
    assert stats["mad_sigma"] == pytest.approx(SIGMA, rel=0.03)


def test_mad_sigma_truncation_robust():
    """MAD sigma stays close to true sigma even after +-2 sigma truncation,
    where plain std underestimates badly."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, SIGMA, size=500_000)
    r_trunc = r[np.abs(r) <= 2 * SIGMA]
    assert np.std(r_trunc) < 0.90 * SIGMA  # plain std is biased
    assert mad_sigma(r_trunc) == pytest.approx(SIGMA, rel=0.10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mad_preserves_the_precision_used_to_scale_deviations(dtype):
    residuals = np.array([-3., 0., .17, .72, 2.2], dtype=dtype)
    median = np.median(residuals)
    absolute_deviation = np.median(np.abs(residuals - median))
    scaled_in_array = float(GAUSSIAN_MAD_SCALE * absolute_deviation)
    scaled_in_python = GAUSSIAN_MAD_SCALE * float(absolute_deviation)
    assert median_and_mad_sigma(residuals) == (float(median), scaled_in_array)
    assert mad_sigma_about(residuals, median).hex() == scaled_in_python.hex()

    device = SimpleNamespace(name="cupy", xp=np, to_device=lambda _: pytest.fail("device array was copied"))
    positions = np.random.default_rng(1217).choice(residuals.size, size=3, replace=False)
    sampled = residuals[positions]
    expected = float(GAUSSIAN_MAD_SCALE * np.median(np.abs(sampled - np.median(sampled))))
    assert mad_sigma(residuals, max_samples=3, seed=1217, ctx=device).hex() == expected.hex()


def test_robust_fit_symmetric_outliers():
    rng = np.random.default_rng(4)
    pts, true_plane = make_plane_points(rng, n=100_000)
    # 20% uniform slab +-1 mm (like the picker's accumulate window)
    n_out = 20_000
    out_uv = rng.uniform(-50, 50, size=(n_out, 2))
    out_h = rng.uniform(-1.0, 1.0, size=n_out)
    normal = true_plane.normal
    a = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, a); u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    center = -true_plane.d * normal
    outliers = center + out_uv[:, :1] * u + out_uv[:, 1:] * v + out_h[:, None] * normal
    all_pts = np.vstack([pts, outliers])

    fit = robust_fit_plane(all_pts, options=PlaneFitOptions(threshold=0.1))
    assert fit.converged
    assert fit.plane.angle_to(true_plane) < 5e-5
    assert abs(fit.plane.d - true_plane.d) < 2e-3


def test_robust_fit_asymmetric_outliers():
    """One-sided contamination (e.g. a second surface 0.5 mm away) must
    not pull the plane: this is where plain LSQ fails."""
    rng = np.random.default_rng(5)
    pts, true_plane = make_plane_points(rng, n=100_000)
    ghost, _ = make_plane_points(rng, n=15_000, offset=250.0 + 0.5)
    all_pts = np.vstack([pts, ghost])

    naive = fit_plane_lsq(all_pts)
    assert abs(naive.d - true_plane.d) > 0.02  # visibly biased

    fit = robust_fit_plane(all_pts, options=PlaneFitOptions(threshold=0.1))
    assert abs(fit.plane.d - true_plane.d) < 3e-3
    assert fit.plane.angle_to(true_plane) < 1e-4


def test_robust_fit_adaptive_threshold():
    rng = np.random.default_rng(6)
    pts, true_plane = make_plane_points(rng, n=100_000)
    ghost, _ = make_plane_points(rng, n=15_000, offset=250.0 + 0.5)
    fit = robust_fit_plane(np.vstack([pts, ghost]), options=PlaneFitOptions(threshold=None, sigma_factor=3.0))
    assert abs(fit.plane.d - true_plane.d) < 3e-3
    # adaptive threshold should settle near 3 sigma
    assert fit.threshold == pytest.approx(3 * SIGMA, rel=0.25)


@pytest.fixture(scope="module")
def cloud_with_a_dominant_plane():
    rng = np.random.default_rng(7)
    points, true_plane = make_plane_points(rng, n=50_000)
    ghost, _ = make_plane_points(rng, n=30_000, offset=250.0 + 5.0)
    cloud = np.vstack([points, ghost])
    plane, mask = ransac_plane(cloud, threshold=0.1, n_iterations=500, seed=42)
    return cloud, true_plane, plane, mask


def test_seeded_ransac_is_reproducible(cloud_with_a_dominant_plane):
    cloud, _, plane, mask = cloud_with_a_dominant_plane
    next_plane, next_mask = ransac_plane(cloud, threshold=0.1, n_iterations=500, seed=42)
    assert np.array_equal(mask, next_mask)
    assert plane.angle_to(next_plane) == 0.0


def test_ransac_finds_the_dominant_plane(cloud_with_a_dominant_plane):
    _, _, _, mask = cloud_with_a_dominant_plane
    assert np.count_nonzero(mask[:50_000]) > 45_000
    assert np.count_nonzero(mask[50_000:]) < 1_000


def test_refit_recovers_dominant_offset(cloud_with_a_dominant_plane):
    """Refit recovers the dominant plane offset."""
    cloud, true_plane, plane, _ = cloud_with_a_dominant_plane
    fit = robust_fit_plane(cloud, options=PlaneFitOptions(threshold=0.1), init=plane)
    assert abs(fit.plane.d - true_plane.d) < 3e-3


def test_plane_sign_convention():
    p1 = Plane(np.array([0.0, 0.0, 1.0]), 5.0)
    p2 = Plane(np.array([0.0, 0.0, -1.0]), -5.0)
    assert np.allclose(p1.as_array(), p2.as_array())


def test_degenerate_inputs():
    with pytest.raises(ValueError):
        fit_plane_lsq(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        Plane(np.zeros(3), 0.0)



def test_distant_narrow_plane_keeps_normal():
    """Narrow far away plane has the expected normal."""
    normal = np.array([0.37, -0.54, 0.75])
    normal /= np.linalg.norm(normal)
    along = np.cross(normal, [0., 0., 1.])
    along /= np.linalg.norm(along)
    across = np.cross(normal, along)
    offsets = np.array([-5., -2., 0., 2., 5.])[:, None] * along
    offsets += np.array([-0.0005, 0.0005, -0.0004, 0.0004, 0.])[:, None] * across
    points = offsets + [6_000., -7_000., 8_000.]
    fitted = fit_plane_lsq(points, compute_backend="numpy")
    assert np.linalg.norm(np.cross(fitted.normal, normal)) < 2e-5
