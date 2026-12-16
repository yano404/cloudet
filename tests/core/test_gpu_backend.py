"""CuPy GPU backend parity and resolution tests."""

from dataclasses import replace
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.array_backend import (
    DevicePoints,
    GPU_MIN_POINTS,
    cupy_available,
    cupy_unavailable_reason,
    get_context,
    resolve_compute_backend,
)
from cloudet.core.mainplane import MainPlaneParams, extract_main_plane
from cloudet.core.neighbors import display_indices, resolve_display_backend, voxel_downsample_indices
from cloudet.core import point_display
from cloudet.core.residual_maps import ResidualMapOptions, residual_uv_map
from cloudet.core.plane import PlaneFitOptions, Plane, robust_fit_plane, run_ransac

try:
    import cupy as cp

    HAS_CUPY = bool(cp.cuda.is_available())
except ImportError:
    HAS_CUPY = False


SIGMA = 0.03


def _synthetic_plane(n_pts: int = 80_000, seed: int = 0):
    random = np.random.default_rng(seed)
    n = np.array([0.0, 0.0, 1.0])
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0])
    uv = random.uniform(-50, 50, size=(n_pts, 2))
    noise = random.normal(0, SIGMA, size=n_pts)
    points = uv[:, :1] * u + uv[:, 1:] * v + noise[:, None] * n
    ghost = points[:2000] + 0.5 * n
    points = np.vstack([points, ghost])
    return points, Plane(n, 0.0)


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
    points, true = _synthetic_plane()
    init = true
    cpu = robust_fit_plane(
        points,
        options=PlaneFitOptions(threshold=0.2),
        init=init,
        compute_backend="numpy",
    )
    gpu = robust_fit_plane(
        points,
        options=PlaneFitOptions(threshold=0.2),
        init=init,
        compute_backend="cupy",
    )
    assert cpu.plane.angle_to(gpu.plane) < 1e-4
    assert cpu.n_inliers == gpu.n_inliers
    assert cpu.converged == gpu.converged


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_residual_uv_map_cpu_gpu_parity():
    points, plane = _synthetic_plane(n_pts=60_000)
    cpu = residual_uv_map(points, plane, options=ResidualMapOptions(bins=50), compute_backend="numpy")
    gpu = residual_uv_map(points, plane, options=ResidualMapOptions(bins=50), compute_backend="cupy")
    filled = cpu["counts"] > 0
    assert np.nanmax(np.abs(cpu["mean"][filled] - gpu["mean"][filled])) < 5 * SIGMA
    assert cpu["n_used"] == gpu["n_used"]


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_voxel_indices_match_cpu():
    """Voxel downsample indices cpu gpu parity."""
    random = np.random.default_rng(2)
    points = random.uniform(0, 100, size=(120_000, 3))
    cpu = voxel_downsample_indices(points, voxel_size=2.0, compute_backend="numpy")
    gpu = voxel_downsample_indices(points, voxel_size=2.0, compute_backend="cupy")
    np.testing.assert_array_equal(cpu, gpu)


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_wide_voxel_indices_match_cpu_on_cupy():
    points = np.array([[1., 0., 0.], [0., 4294967295., 4294967295.], [0., 0., 0.], [1.2, 0., 0.]])
    cpu = voxel_downsample_indices(points, 1., compute_backend="numpy")
    gpu = voxel_downsample_indices(points, 1., compute_backend="cupy")
    assert cpu.tolist() == gpu.tolist() == [0, 1, 2]


def test_display_device_transfer_keeps_integer_keys_and_first_point_order(monkeypatch):
    transferred = []

    def to_host(array):
        assert array.dtype.kind in "iu"
        transferred.append(array.ndim)
        return np.asarray(array)

    device = SimpleNamespace(name="cupy", xp=np, to_device=np.asarray, asnumpy=to_host)
    monkeypatch.setattr(point_display, "get_context", lambda *_args, **_kwargs: device)
    for far in (5., 4294967295.):
        points = np.array([[1., 0., 0.], [0., far, far], [0., 0., 0.], [1.2, 0., 0.]])
        assert voxel_downsample_indices(points, 1., compute_backend="cupy").tolist() == [0, 1, 2]
    assert transferred == [1, 2]


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_display_indices_cupy_backend():
    random = np.random.default_rng(3)
    points = random.uniform(0, 50, size=(100_000, 3))
    indices = display_indices(
        points, voxel_size=1.0, max_points=20_000, compute_backend="cupy"
    )
    assert 0 < len(indices) <= 20_000


def test_forced_cupy_runs_on_small_clouds():
    """Forced cupy uses gpu on small clouds."""
    if not HAS_CUPY:
        pytest.skip("cupy not available")
    assert resolve_compute_backend("cupy", n_points=1000) == "cupy"


def test_robust_fit_fit_mask_matches_subset():
    """A CPU mask gives the same fit and inliers as the selected points."""
    points, init = _synthetic_plane(n_pts=40_000)
    fit_mask = np.ones(len(points), dtype=bool)
    fit_mask[::17] = False
    sub = robust_fit_plane(
        points[fit_mask],
        options=PlaneFitOptions(threshold=0.2, min_inlier_fraction=0.0),
        init=init,
        compute_backend="numpy",
    )
    full = robust_fit_plane(
        points,
        options=PlaneFitOptions(threshold=0.2, min_inlier_fraction=0.0),
        init=init,
        compute_backend="numpy",
        fit_mask=fit_mask,
    )
    assert sub.plane.angle_to(full.plane) < 1e-9
    rebased = np.zeros(len(points), dtype=bool)
    rebased[np.flatnonzero(fit_mask)] = sub.inlier_mask
    assert np.array_equal(rebased, full.inlier_mask)


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_adaptive_plane_threshold_on_gpu():
    """Adaptive threshold calls mad_sigma on masked CuPy residuals.

    Robust fit plane adaptive threshold gpu.
    """
    points, init = _synthetic_plane()
    gpu = robust_fit_plane(
        points,
        options=PlaneFitOptions(threshold=None),
        init=init,
        compute_backend="cupy",
    )
    assert gpu.n_inliers >= 3
    assert np.isfinite(gpu.threshold)


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_extract_main_plane_gpu_connectivity():
    points, _ = _synthetic_plane(n_pts=50_000)
    clicked = points[len(points) // 2]
    res = extract_main_plane(
        points,
        MainPlaneParams(compute_backend="cupy"),
        clicked=clicked,
    )
    assert res.n_main >= 1000
    assert res.status in ("ok", "suspect")


def test_subsample_fit_matches_full_fit():
    """Large clouds refit on a subsample then score once on the full input.

    Robust fit subsample matches full on plane.
    """
    points, init = _synthetic_plane(n_pts=800_000)
    options = PlaneFitOptions(threshold=0.2, min_inlier_fraction=0.0, seed=3)
    full = robust_fit_plane(points, options=replace(options, max_fit_points=None), init=init, compute_backend="numpy")
    sub = robust_fit_plane(points, options=replace(options, max_fit_points=120_000), init=init, compute_backend="numpy")
    assert full.plane.angle_to(sub.plane) < 1e-3
    assert abs(full.n_inliers - sub.n_inliers) / full.n_inliers < 0.02


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_coarse_plane_bypasses_ransac():
    """Extract main plane skips ransac with coarse plane."""
    points, coarse = _synthetic_plane(n_pts=120_000)
    clicked = points[len(points) // 2]
    res = extract_main_plane(
        points,
        MainPlaneParams(compute_backend="cupy", skip_ransac_min_points=50_000),
        clicked=clicked,
        coarse_plane=coarse.as_array(),
    )
    assert res.diagnostics.get("ransac_skipped") is True
    assert res.status in ("ok", "suspect")


@pytest.mark.skipif(not HAS_CUPY, reason="cupy not available")
def test_ransac_cpu_gpu_parity():
    points, _ = _synthetic_plane(n_pts=60_000)
    options = dict(threshold=0.2, n_iterations=200, seed=5)
    device_points = DevicePoints.create(points, compute_backend="cupy")
    assert device_points is not None
    cpu_plane, cpu_inliers = run_ransac(points, **options, backend="seeded_cpu")
    gpu_plane, gpu_inliers = run_ransac(points, **options, backend="seeded", device_points=device_points)
    assert cpu_plane.angle_to(gpu_plane) < 1e-3
    assert cpu_inliers.sum() == gpu_inliers.sum()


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
