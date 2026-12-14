"""CuPy GPU backend parity and resolution tests."""

from dataclasses import replace
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest

from cloudet.core.array_backend import (
    GPU_MIN_POINTS,
    cupy_available,
    cupy_unavailable_reason,
    get_context,
    resolve_compute_backend,
)
from cloudet.core.neighbors import display_indices, resolve_display_backend, voxel_downsample_indices
from cloudet.core.residual_maps import ResidualMapOptions, residual_uv_map
from cloudet.core.plane import PlaneFitOptions, Plane, robust_fit_plane, run_ransac

try:
    import cupy as cp

    HAS_CUPY = bool(cp.cuda.is_available())
except ImportError:
    HAS_CUPY = False


SIGMA = 0.03


def _synthetic_plane(n_pts: int = 80_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = np.array([0.0, 0.0, 1.0])
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0])
    uv = rng.uniform(-50, 50, size=(n_pts, 2))
    noise = rng.normal(0, SIGMA, size=n_pts)
    pts = uv[:, :1] * u + uv[:, 1:] * v + noise[:, None] * n
    ghost = pts[:2000] + 0.5 * n
    pts = np.vstack([pts, ghost])
    return pts, Plane(n, 0.0)


def test_resolve_compute_backend_numpy():
    assert resolve_compute_backend("numpy") == "numpy"
    assert resolve_compute_backend("numpy", n_points=1_000_000) == "numpy"


def test_missing_native_library_keeps_cpu():
    code = dedent("""
        import builtins

        import_module = builtins.__import__

        def import_without_cuda(name, *args, **kwargs):
            if name == "cupy":
                raise OSError("CUDA library could not be loaded")
            return import_module(name, *args, **kwargs)

        builtins.__import__ = import_without_cuda
        from cloudet.core.array_backend import GPU_MIN_POINTS, get_context

        assert get_context("numpy").to_device([1.0, 2.0]).tolist() == [1.0, 2.0]
        assert get_context("auto", n_points=GPU_MIN_POINTS).name == "numpy"
    """)
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_auto_skips_gpu_for_small_clouds():
    if not HAS_CUPY:
        pytest.skip("cupy not available")
    assert resolve_compute_backend("auto", n_points=GPU_MIN_POINTS - 1) == "numpy"
    assert resolve_compute_backend("auto", n_points=GPU_MIN_POINTS) == "cupy"


def test_display_offers_available_cupy():
    """Resolve display backend includes cupy when available."""
    resolved = resolve_display_backend("auto")
    if HAS_CUPY:
        assert resolved == "cupy"
    else:
        assert resolved in ("numpy", "open3d")


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_robust_fit_plane_cpu_gpu_parity():
    pts, true = _synthetic_plane()
    init = true
    cpu = robust_fit_plane(
        pts,
        options=PlaneFitOptions(threshold=0.2),
        init=init,
        compute_backend="numpy",
    )
    gpu = robust_fit_plane(
        pts,
        options=PlaneFitOptions(threshold=0.2),
        init=init,
        compute_backend="cupy",
    )
    assert cpu.plane.angle_to(gpu.plane) < 1e-4
    assert cpu.n_inliers == gpu.n_inliers
    assert cpu.converged == gpu.converged


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_residual_uv_map_cpu_gpu_parity():
    pts, plane = _synthetic_plane(n_pts=60_000)
    cpu = residual_uv_map(pts, plane, options=ResidualMapOptions(bins=50), compute_backend="numpy")
    gpu = residual_uv_map(pts, plane, options=ResidualMapOptions(bins=50), compute_backend="cupy")
    filled = cpu["counts"] > 0
    assert np.nanmax(np.abs(cpu["mean"][filled] - gpu["mean"][filled])) < 5 * SIGMA
    assert cpu["n_used"] == gpu["n_used"]


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_voxel_indices_match_cpu():
    """Voxel downsample indices cpu gpu parity."""
    rng = np.random.default_rng(2)
    pts = rng.uniform(0, 100, size=(120_000, 3))
    cpu = voxel_downsample_indices(pts, voxel_size=2.0, compute_backend="numpy")
    gpu = voxel_downsample_indices(pts, voxel_size=2.0, compute_backend="cupy")
    np.testing.assert_array_equal(cpu, gpu)


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_display_indices_cupy_backend():
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 50, size=(100_000, 3))
    idx = display_indices(
        pts, voxel_size=1.0, max_points=20_000, compute_backend="cupy"
    )
    assert 0 < len(idx) <= 20_000


def test_forced_cupy_runs_on_small_clouds():
    """Forced cupy uses gpu on small clouds."""
    if not HAS_CUPY:
        pytest.skip("cupy not available")
    assert resolve_compute_backend("cupy", n_points=1000) == "cupy"


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_robust_fit_fit_mask_matches_subset():
    """fit_mask avoids host subset copy; same plane as points[mask] refit."""
    pts, init = _synthetic_plane(n_pts=40_000)
    fit_mask = np.ones(len(pts), dtype=bool)
    fit_mask[::17] = False
    sub = robust_fit_plane(
        pts[fit_mask],
        options=PlaneFitOptions(threshold=0.2, min_inlier_fraction=0.0),
        init=init,
        compute_backend="numpy",
    )
    full = robust_fit_plane(
        pts,
        options=PlaneFitOptions(threshold=0.2, min_inlier_fraction=0.0),
        init=init,
        compute_backend="numpy",
        fit_mask=fit_mask,
    )
    assert sub.plane.angle_to(full.plane) < 1e-9
    rebased = np.zeros(len(pts), dtype=bool)
    rebased[np.flatnonzero(fit_mask)] = sub.inlier_mask
    assert np.array_equal(rebased, full.inlier_mask)


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_adaptive_plane_threshold_on_gpu():
    """Adaptive threshold calls mad_sigma on masked CuPy residuals.

    Robust fit plane adaptive threshold gpu.
    """
    pts, init = _synthetic_plane()
    gpu = robust_fit_plane(
        pts,
        options=PlaneFitOptions(threshold=None),
        init=init,
        compute_backend="cupy",
    )
    assert gpu.n_inliers >= 3
    assert np.isfinite(gpu.threshold)


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_extract_main_plane_gpu_connectivity():
    from cloudet.core.mainplane import MainPlaneParams, extract_main_plane

    pts, _ = _synthetic_plane(n_pts=50_000)
    clicked = pts[len(pts) // 2]
    res = extract_main_plane(
        pts,
        MainPlaneParams(compute_backend="cupy"),
        clicked=clicked,
    )
    assert res.n_main >= 1000
    assert res.status in ("ok", "suspect")


def test_subsample_fit_matches_full_fit():
    """Large clouds refit on a subsample then score once on the full input.

    Robust fit subsample matches full on plane.
    """
    pts, init = _synthetic_plane(n_pts=800_000)
    options = PlaneFitOptions(threshold=0.2, min_inlier_fraction=0.0, seed=3)
    full = robust_fit_plane(pts, options=replace(options, max_fit_points=None), init=init, compute_backend="numpy")
    sub = robust_fit_plane(pts, options=replace(options, max_fit_points=120_000), init=init, compute_backend="numpy")
    assert full.plane.angle_to(sub.plane) < 1e-3
    assert abs(full.n_inliers - sub.n_inliers) / full.n_inliers < 0.02


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_coarse_plane_bypasses_ransac():
    """Extract main plane skips ransac with coarse plane."""
    from cloudet.core.mainplane import MainPlaneParams, extract_main_plane

    pts, coarse = _synthetic_plane(n_pts=120_000)
    clicked = pts[len(pts) // 2]
    res = extract_main_plane(
        pts,
        MainPlaneParams(compute_backend="cupy", skip_ransac_min_points=50_000),
        clicked=clicked,
        coarse_plane=coarse.as_array(),
    )
    assert res.diagnostics.get("ransac_skipped") is True
    assert res.status in ("ok", "suspect")


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_ransac_cpu_gpu_parity():
    pts, true = _synthetic_plane(n_pts=60_000)
    kw = dict(threshold=0.2, n_iterations=200, seed=5, compute_backend="numpy")
    p_cpu, m_cpu = run_ransac(pts, **kw)
    p_gpu, m_gpu = run_ransac(pts, **kw, compute_backend="cupy")
    assert p_cpu.angle_to(p_gpu) < 1e-3
    assert m_cpu.sum() == m_gpu.sum()


def test_forced_cupy_without_install_raises():
    if cupy_available():
        pytest.skip("cupy usable")
    with pytest.raises(ImportError, match="cupy"):
        get_context("cupy", n_points=100_000)


def test_unavailable_cupy_explains_why():
    """Cupy unavailable reason when not usable."""
    if cupy_available():
        pytest.skip("cupy usable")
    reason = cupy_unavailable_reason()
    assert reason
