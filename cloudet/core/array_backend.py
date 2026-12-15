"""Optional CuPy-backed array operations with CPU fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

try:
    import cupy
except (ImportError, OSError) as error:
    cupy = None
    _cupy_import_error = error
else:
    _cupy_import_error = None

__all__ = [
    "COMPUTE_BACKENDS",
    "DISPLAY_BACKENDS",
    "DevicePoints",
    "GPU_MIN_POINTS",
    "ArrayContext",
    "cupy_available",
    "cupy_unavailable_reason",
    "device_name",
    "get_context",
    "resolve_compute_backend",
]

COMPUTE_BACKENDS = ("auto", "numpy", "cupy")
DISPLAY_BACKENDS = ("auto", "numpy", "open3d", "cupy")
GPU_MIN_POINTS = 10_000  # auto skips GPU below this (transfer overhead)

_cupy_probe_ok: bool | None = None
_cupy_probe_reason: str | None = None


def cupy_unavailable_reason() -> str | None:
    """Explain why the CuPy backend could not run on this machine."""
    if _cupy_probe_ok is None:
        cupy_available()
    return _cupy_probe_reason


def _probe_cupy() -> bool:
    """True only if CuPy can compile and run a tiny reduction kernel."""
    global _cupy_probe_reason
    if cupy is None:
        _cupy_probe_reason = (
            "CuPy could not load its native libraries"
            if isinstance(_cupy_import_error, OSError)
            else "cupy is not installed (pip install cupy-cuda12x[ctk])"
        )
        return False
    if not cupy.cuda.is_available():
        _cupy_probe_reason = "CUDA device not available to CuPy"
        return False
    try:
        # Runtime kernel compile needs CUDA headers on Linux/WSL unless [ctk] is installed.
        probe = cupy.asarray([1.0, 2.0, 3.0], dtype=cupy.float64)
        float(probe.min())
        _ = float((probe @ probe).sum())
    except RuntimeError as error:
        _cupy_probe_reason = str(error)
        return False
    except Exception as error:
        _cupy_probe_reason = f"{type(error).__name__}: {error}"
        return False
    _cupy_probe_reason = None
    return True


def cupy_available() -> bool:
    """Check once whether CuPy and its CUDA runtime can execute a kernel."""
    global _cupy_probe_ok
    if _cupy_probe_ok is None:
        _cupy_probe_ok = _probe_cupy()
    return _cupy_probe_ok


def device_name() -> str | None:
    """Return the name of CUDA device zero when the backend can run."""
    if not cupy_available():
        return None
    properties = _require_cupy().cuda.runtime.getDeviceProperties(0)
    name = properties["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def _require_cupy():
    if cupy is None:
        raise ImportError(str(_cupy_import_error)) from _cupy_import_error
    return cupy


def _resolve_name(name: str, *, n_points: int | None, required: str) -> str:
    name = (name or "auto").lower()
    if name == "auto":
        override = os.environ.get("CLOUDET_COMPUTE_BACKEND")
        if override:
            name = override.lower()
    if name == "numpy":
        return "numpy"
    if name == "cupy":
        if not cupy_available():
            reason = cupy_unavailable_reason() or "CuPy/CUDA not usable"
            raise ImportError(
                f"{required} backend 'cupy' requested but CuPy/CUDA is not available "
                f"({reason}). Try: pip install 'cupy-cuda12x[ctk]' or set CUDA_PATH; "
                "otherwise use backend='auto'/'numpy'."
            )
        return "cupy"
    if name == "auto":
        if n_points is not None and n_points < GPU_MIN_POINTS:
            return "numpy"
        if cupy_available():
            return "cupy"
        return "numpy"
    raise ValueError(
        f"unknown compute backend {name!r} (choose from {', '.join(COMPUTE_BACKENDS)})"
    )


def resolve_compute_backend(name: str = "auto", *, n_points: int | None = None) -> str:
    """Return ``'numpy'`` or ``'cupy'``."""
    return _resolve_name(name, n_points=n_points, required="compute")


@dataclass(frozen=True)
class ArrayContext:
    """NumPy or CuPy execution context."""

    name: str  # "numpy" | "cupy"

    @property
    def xp(self):
        """Return the array module for the selected backend."""
        if self.name == "cupy":
            return _require_cupy()
        return np

    def to_device(self, x):
        """Convert numeric input to a float64 array on this backend."""
        backend = self.xp
        if self.name == "cupy":
            if isinstance(x, backend.ndarray):
                return x if x.dtype == backend.float64 else x.astype(backend.float64)
            host_array = np.asarray(x, dtype=np.float64)
            return backend.asarray(host_array)
        return np.asarray(x, dtype=np.float64)

    def to_device_bool(self, x):
        """Convert mask input to a Boolean array on this backend."""
        backend = self.xp
        if self.name == "cupy":
            if isinstance(x, backend.ndarray):
                return x if x.dtype == bool else x.astype(bool)
            return backend.asarray(np.asarray(x, dtype=bool))
        return np.asarray(x, dtype=bool)

    def asnumpy(self, x) -> np.ndarray:
        """Transfer a CuPy array to NumPy or coerce host input to float64."""
        if self.name == "numpy":
            return np.asarray(x, dtype=np.float64)
        backend = _require_cupy()
        if isinstance(x, backend.ndarray):
            return backend.asnumpy(x)
        return np.asarray(x, dtype=np.float64)

    def asbool(self, x) -> np.ndarray:
        """Read an array as a NumPy Boolean mask."""
        return self.asnumpy(x).astype(bool, copy=False)


def get_context(backend: str = "auto", *, n_points: int | None = None) -> ArrayContext:
    """Resolve the compute backend for the job and return its array context."""
    return ArrayContext(resolve_compute_backend(backend, n_points=n_points))


@dataclass(frozen=True)
class DevicePoints:
    """Host points uploaded once; reused across multi-stage GPU fits."""

    ctx: ArrayContext
    pts: object  # numpy.ndarray | cupy.ndarray

    @classmethod
    def create(
        cls, points: np.ndarray, compute_backend: str = "auto"
    ) -> "DevicePoints | None":
        """Return a GPU buffer, or ``None`` when compute resolves to numpy."""
        points = np.asarray(points, dtype=np.float64)
        context = get_context(compute_backend, n_points=len(points))
        if context.name == "numpy":
            return None
        return cls(ctx=context, pts=context.to_device(points))
