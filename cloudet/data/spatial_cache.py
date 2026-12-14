"""On-disk caches for the picker's VoxelHashGrid and display downsample.

Derived acceleration only — not part of the project reproducibility
contract. A miss or a corrupt file just rebuilds.

Large arrays are stored as individual ``.npy`` files (optionally memmap'd).
Do not use ``np.savez`` here: it zip-buffers every array in RAM and can
OOM a 60 M-point survey on save or load.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import re
from uuid import uuid4

import numpy as np

from cloudet.data.cache_paths import cache_dir
from cloudet.core.neighbors import VoxelHashGrid
from cloudet.data.cloud_identity import CloudSource, capture_cloud_source, cloud_identity, legacy_record_matches
from cloudet.data.files import FileLock, write_npy_atomic
from cloudet.data.formats import load_cache, store_cache
from cloudet.data.osfiles import glob_files

__all__ = [
    "CACHE_VERSION",
    "display_cache_path",
    "grid_cache_path",
    "load_display_xyz",
    "load_voxel_grid",
    "save_display_xyz",
    "save_voxel_grid",
    "source_fingerprint",
]

CACHE_VERSION = 3
_GRID_FIELDS = ("origin", "dims", "cell_keys", "cell_starts", "order")
_DISPLAY_FIELDS = ("xyz",)
_GENERATION = re.compile(r"[0-9a-f]{32}")


def grid_cache_path(project_dir: str | Path, cell_size: float) -> Path:
    tag = f"{float(cell_size):.6g}"
    return cache_dir(project_dir) / f"voxel_grid_c{tag}"


def display_cache_path(
    project_dir: str | Path,
    *,
    voxel_size: float,
    max_points: int,
    backend: str,
    seed: int = 0,
) -> Path:
    vtag = f"{float(voxel_size):.6g}"
    name = f"display_v{vtag}_n{int(max_points)}_{str(backend).lower()}"
    if int(seed):
        name += f"_s{int(seed)}"
    return cache_dir(project_dir) / name


def source_fingerprint(
    source_path: str | Path | CloudSource,
    n_points: int,
    cell_size: float | None = None,
    *,
    memo_dir: str | Path | None = None,
    write_memo: bool = False,
    should_stop=None,
    **extras,
) -> dict:
    source = capture_cloud_source(source_path)
    source.require_same_cloud()
    identity = cloud_identity(source.path, memo_dir=memo_dir, write_memo=write_memo, should_stop=should_stop)
    source.require_same_cloud()
    out = {"version": CACHE_VERSION, "n_points": int(n_points), **identity}
    if cell_size is not None:
        out["cell_size"] = float(cell_size)
    out.update(_canonical_fingerprint(extras))
    return out


def _memo_dir(project_dir: str | Path) -> Path:
    """Where the clouds' content hashes are remembered: the caches' directory."""
    return cache_dir(project_dir)


def _canonical_fingerprint(doc: dict) -> dict:
    out = {}
    for key, value in doc.items():
        if isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            out[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            out[key] = float(value)
        else:
            out[key] = str(value)
    return out


def _fingerprint_equal(a: dict, b: dict) -> bool:
    return _canonical_fingerprint(a) == _canonical_fingerprint(b)


def _fingerprint_matches(got: dict, want: dict, source_path) -> bool:
    """``got`` (a cache's meta) was made from the cloud ``want`` describes. A meta written before the
    identity was by content (absolute path + mtime) matches while that file has not moved or changed."""
    if "source_path" not in got or "mtime_ns" not in got:
        return _fingerprint_equal(got, want)
    rest = {k: v for k, v in got.items() if k not in ("source_path", "mtime_ns")}
    return (_fingerprint_equal(rest, {k: v for k, v in want.items() if k != "content_sha1"})
            and legacy_record_matches(got, source_path, path_key="source_path", size_key="size_bytes"))


def _atomic_write_json(path: Path, doc: dict) -> None:
    store_cache(path, _kind(path.parent), CACHE_VERSION, doc, indent=None, sort_keys=True)


def _kind(directory: Path) -> str:
    return "display_points" if directory.name.startswith("display_") else "spatial_grid"


def _read_meta(directory: Path) -> dict | None:
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        return None
    return load_cache(meta_path, _kind(directory), CACHE_VERSION)


def _array_files(directory, fields, generation=None):
    """Locate the complete array set named by one cache header."""
    if generation is not None and (not isinstance(generation, str) or not _GENERATION.fullmatch(generation)):
        raise ValueError("Invalid cache generation")
    suffix = ".npy" if generation is None else f".{generation}.npy"
    return {field: directory / f"{field}{suffix}" for field in fields}


def _load_cached_arrays(directory, source, fields, fingerprint, *, mmap_mode=None):
    saved = _read_meta(directory)
    if saved is None:
        return None
    files = _array_files(directory, fields, saved.pop("generation", None))
    if not _fingerprint_matches(saved, fingerprint(), source.selected):
        return None
    arrays = {field: np.load(path, mmap_mode=mmap_mode, allow_pickle=False) for field, path in files.items()}
    source.require_same_cloud()
    return arrays


def _discard_old_arrays(directory, fields, current):
    """Remove older files made by this cache, leaving unrelated files alone."""
    for path in glob_files(directory, "*.npy"):
        field, *generation = path.stem.split(".")
        if path not in current and field in fields and (not generation or
                len(generation) == 1 and _GENERATION.fullmatch(generation[0])):
            try:
                path.unlink()
            except OSError:
                pass


def _save_cached_arrays(directory, source, fingerprint, arrays, should_stop):
    if should_stop is not None and should_stop():
        return None
    directory.mkdir(parents=True, exist_ok=True)
    lock = FileLock(directory / ".publish.lock")
    if not lock.acquire(wait=False):
        return None
    generation = uuid4().hex
    files = _array_files(directory, arrays, generation)
    try:
        for field, path in files.items():
            write_npy_atomic(path, arrays[field])
            if should_stop is not None and should_stop():
                raise InterruptedError("Cache publication was stopped")
        source.require_same_cloud()
        _atomic_write_json(directory / "meta.json", {**fingerprint, "generation": generation})
    except (OSError, ValueError, TypeError, KeyError):
        for path in files.values():
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    else:
        _discard_old_arrays(directory, arrays, set(files.values()))
        return directory
    finally:
        lock.release()


def _display_fingerprint(
    source_path: str | Path | CloudSource,
    n_points: int,
    *,
    voxel_size: float,
    max_points: int,
    backend: str,
    seed: int,
    memo_dir: str | Path | None = None,
    write_memo: bool = False,
    should_stop=None,
) -> dict:
    return source_fingerprint(
        source_path,
        n_points,
        memo_dir=memo_dir,
        write_memo=write_memo,
        should_stop=should_stop,
        voxel_size=float(voxel_size),
        max_points=int(max_points),
        backend=str(backend).lower(),
        seed=int(seed),
    )


def voxel_grid_cache_fresh(
    project_dir: str | Path,
    source_path: str | Path | CloudSource,
    n_points: int,
    cell_size: float,
) -> bool:
    """Whether the grid matches the source and its mapped arrays are usable."""
    try:
        return _load_grid_arrays(project_dir, source_path, n_points, cell_size) is not None
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _load_grid_arrays(project_dir, source_path, n_points, cell_size, should_stop=None):
    source = capture_cloud_source(source_path)
    fingerprint = partial(source_fingerprint, source, n_points, cell_size, memo_dir=_memo_dir(project_dir),
                          should_stop=should_stop)
    arrays = _load_cached_arrays(grid_cache_path(project_dir, cell_size), source, _GRID_FIELDS,
                                 fingerprint, mmap_mode="r")
    if arrays is None:
        return None
    origin, dims, keys, starts, order = (arrays[field] for field in _GRID_FIELDS)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or dims.shape != (3,) or np.any(dims < 1)
            or dims.dtype.kind not in "iu" or keys.ndim != 1 or starts.shape != keys.shape
            or keys.dtype.kind not in "iu" or starts.dtype.kind not in "iu"
            or order.shape != (n_points,) or order.dtype.kind not in "iu"
            or (starts.size and not (starts[0] == 0 and 0 <= starts[-1] < n_points))
            or bool(starts.size) != bool(n_points)):
        return None
    return arrays


def load_voxel_grid(
    project_dir: str | Path,
    points: np.ndarray,
    source_path: str | Path | CloudSource,
    cell_size: float,
    *,
    should_stop=None,
) -> VoxelHashGrid | None:
    """Return a cached grid if the fingerprint matches; otherwise ``None``."""
    try:
        arrays = _load_grid_arrays(project_dir, source_path, len(points), cell_size, should_stop)
        return None if arrays is None else VoxelHashGrid.from_arrays(
            points, cell_size=cell_size, validate_range=False, **arrays)
    except InterruptedError:
        if should_stop is not None and should_stop():
            raise
        return None
    except Exception:
        return None


def save_voxel_grid(
    project_dir: str | Path,
    grid: VoxelHashGrid,
    source_path: str | Path | CloudSource,
    *,
    should_stop=None,
) -> Path | None:
    """Write ``grid`` next to the project. Returns the directory, or ``None`` on failure."""
    try:
        source = capture_cloud_source(source_path)
        fp = source_fingerprint(source, len(grid.points), grid.cell_size, memo_dir=_memo_dir(project_dir),
                                write_memo=True, should_stop=should_stop)
        directory = grid_cache_path(project_dir, grid.cell_size)
        arrays = grid.index_arrays()
        return _save_cached_arrays(directory, source, fp, {field: arrays[field] for field in _GRID_FIELDS}, should_stop)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def load_display_xyz(
    project_dir: str | Path,
    n_points: int,
    source_path: str | Path | CloudSource,
    *,
    voxel_size: float,
    max_points: int,
    backend: str,
    seed: int = 0,
    should_stop=None,
) -> np.ndarray | None:
    """Return cached display XYZ if the fingerprint matches; otherwise ``None``."""
    try:
        directory = display_cache_path(
            project_dir,
            voxel_size=voxel_size,
            max_points=max_points,
            backend=backend,
            seed=seed,
        )
        source = capture_cloud_source(source_path)
        fingerprint = partial(_display_fingerprint, source, n_points, voxel_size=voxel_size,
                              max_points=max_points, backend=backend, seed=seed, memo_dir=_memo_dir(project_dir),
                              should_stop=should_stop)
        arrays = _load_cached_arrays(directory, source, _DISPLAY_FIELDS, fingerprint)
        if arrays is None:
            return None
        xyz = np.asarray(arrays["xyz"], dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            return None
        return xyz
    except InterruptedError:
        if should_stop is not None and should_stop():
            raise
        return None
    except Exception:
        return None


def save_display_xyz(
    project_dir: str | Path,
    xyz: np.ndarray,
    source_path: str | Path | CloudSource,
    n_points: int,
    *,
    voxel_size: float,
    max_points: int,
    backend: str,
    seed: int = 0,
    should_stop=None,
) -> Path | None:
    """Write display XYZ next to the project. Returns the directory, or ``None`` on failure."""
    try:
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("xyz must have shape (M, 3)")
        source = capture_cloud_source(source_path)
        fp = _display_fingerprint(
            source,
            n_points,
            voxel_size=voxel_size,
            max_points=max_points,
            backend=backend,
            seed=seed,
            memo_dir=_memo_dir(project_dir),
            write_memo=True,
            should_stop=should_stop,
        )
        directory = display_cache_path(
            project_dir,
            voxel_size=voxel_size,
            max_points=max_points,
            backend=backend,
            seed=seed,
        )
        return _save_cached_arrays(directory, source, fp, {"xyz": xyz}, should_stop)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def display_key(view) -> tuple:
    """What the display points of a cloud depend on in the view settings."""
    return (float(view.display_voxel_size_mm), int(view.display_max_points), str(view.display_downsample_backend))
