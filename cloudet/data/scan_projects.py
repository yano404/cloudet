"""Identify scan projects, import scans, and build their display and picking caches."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from cloudet.data.cache_paths import cache_dir
from cloudet.data.files import project_write_lock_path, project_writer
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import check_ply, read_ply_count, read_ply_xyz
from cloudet.data.layout import scan_dir
from cloudet.data.osfiles import copy_tree, glob_files, list_dir
from cloudet.data.scans import (
    Scan,
    ScanSet,
    load_scans,
    natural_key,
    resolve_cloud_path,
    save_scans,
    scan_set_from_files,
    scans_path,
)
from cloudet.data.display_points import prepare_display_points
from cloudet.data.spatial_cache import display_key
from cloudet.data.manifest import load_manifest


def is_multiscan(root: str | Path) -> bool:
    return scans_path(root).is_file()


def _require_empty_folder(root, *, writer_held=False):
    allowed = {project_write_lock_path(root)} if writer_held else set()
    if any(entry not in allowed for entry in list_dir(root)):
        raise ValueError("Choose an empty folder for the new project.")


def project_folder(folder: str | Path, *, create: bool) -> Path:
    """Validate a selected directory for creation or opening."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Choose a folder.")
    if create:
        _require_empty_folder(root)
    elif not is_multiscan(root):
        raise ValueError("Choose a Cloudet project folder containing scans.json.")
    return root


def create_empty_project(root: str | Path) -> None:
    """Initialize a new scan catalog after checking the folder under the writer lock."""
    root = project_folder(root, create=True)
    with project_writer(root, wait=False):
        _require_empty_folder(root, writer_held=True)
        save_scans(root, ScanSet())


def is_new_project(root: str | Path) -> bool:
    """No ``scans.json``, ``manifest.json`` or saved groups (settings may exist)."""
    root = Path(root)
    return not (
        scans_path(root).is_file()
        or (root / "manifest.json").is_file()
        or any(glob_files(root / "planes", "plane_*.json"))
    )


def ply_files_in(folder: str | Path) -> list[Path]:
    """The ``*.ply`` files directly in ``folder``, in natural order."""
    files = [p for p in list_dir(folder) if p.is_file() and p.suffix.lower() == ".ply"]
    return sorted(files, key=natural_key)


def propose_scans(
    root: str | Path, files: Iterable[str | Path], existing: ScanSet | None = None
) -> list[Scan]:
    """Scans for ``files`` to add to ``existing`` (not written).

    Ids come from the file names (see ``scan_set_from_files``), made unique
    against ``existing``; files already in ``existing`` are skipped. The
    first scan of an empty project is the fixed one. ``n_points`` is read
    from the PLY headers and checked against the payload.
    """
    root = Path(root)
    existing = existing or ScanSet()
    seen = {resolve_cloud_path(root, s).resolve() for s in existing}
    new: list[Path] = []
    for f in map(Path, files):
        if f.resolve() not in seen:
            seen.add(f.resolve())
            new.append(f)
    if not new:
        return []
    used = set(existing.ids())
    out = []
    for s in scan_set_from_files(root, new, fixed_first=len(existing) == 0):
        sid, k = s.id, 2
        while sid in used:
            sid, k = f"{s.id}_{k}", k + 1
        used.add(sid)
        path = resolve_cloud_path(root, s)
        try:
            n = check_ply(path)
        except (OSError, ValueError, KeyError) as error:
            raise CalculationRefused(f"{path.name}: not a readable PLY ({error})") from error
        out.append(replace(s, id=sid, n_points=n))
    return out


def scan_display_xyz(
    root: str | Path,
    scan: Scan,
    *,
    voxel_size: float,
    max_points: int,
    backend: str,
    on_decimate=None,
    cache: bool = True,
    should_stop=None,
) -> np.ndarray:
    """Display points of ``scan`` (the cache its own folder uses when it is open).

    On a cache miss the full cloud is read once, decimated and cached;
    ``on_decimate(n_points)`` is called before that.
    """
    cloud = resolve_cloud_path(root, scan)
    d = scan_dir(root, scan.id)
    n = scan.n_points if scan.n_points is not None else read_ply_count(cloud)
    result = prepare_display_points(d, cloud, n, lambda: read_ply_xyz(cloud),
                                    (voxel_size, max_points, backend), cache=cache, on_decimate=on_decimate,
                                    should_stop=should_stop)
    return result.points


@dataclass(frozen=True)
class DisplayClouds:
    """Display points and per-scan reasons for geometry that could not be read."""

    points: dict[str, np.ndarray]
    failures: dict[str, str]


def placed_display_key(view) -> tuple[float, int, str, int]:
    """Return the display settings that change the placed scan arrays."""
    return (*display_key(view), int(view.overlay_max_points))


def read_display_clouds(root, scans, configuration, *, cache, cancelled=None) -> DisplayClouds:
    """Read display points scan by scan, keeping the scans loaded before cancellation."""
    voxel, max_points, backend, limit = configuration
    clouds, failures = {}, {}
    for scan in scans:
        if cancelled is not None and cancelled():
            break
        try:
            # Keep the read-only scan that was already in flight on a workspace change.
            points = scan_display_xyz(root, scan, voxel_size=voxel, max_points=max_points, backend=backend,
                                      cache=cache, should_stop=cancelled if cache else None)
        except (OSError, CalculationRefused, MemoryError) as error:
            if isinstance(error, InterruptedError) and cancelled is not None and cancelled():
                break
            failures[scan.id] = str(error)
            continue
        if len(points) > limit:
            indices = np.random.default_rng(0).choice(len(points), size=limit, replace=False)
            points = points[np.sort(indices)]
        clouds[scan.id] = points
    return DisplayClouds(clouds, failures)

def build_scan_caches(root: str | Path, scan: Scan, *, settings=None, force: bool = False) -> dict:
    """Write the display points and pick index of ``scan`` where the GUI looks for them.

    The first switch to a scan then only loads them (``cloudet cache``). The
    cloud is read only if something is missing (or ``force``). Returns
    ``{"display": "cached" | "built", "grid": "cached" | "built", "n_points": n}``.
    """
    from cloudet.core.neighbors import VoxelHashGrid
    from cloudet.data.spatial_cache import save_voxel_grid, voxel_grid_cache_fresh
    from cloudet.data.settings import ViewSettings, load_settings

    settings = settings if settings is not None else load_settings(root, warn=lambda *_: None)
    cell = VoxelHashGrid.cell_size_for_radius(settings.detection.local_radius_mm)
    cloud = resolve_cloud_path(root, scan)
    d = scan_dir(root, scan.id)
    n = scan.n_points if scan.n_points is not None else read_ply_count(cloud)
    out = {"display": "cached", "grid": "cached", "n_points": int(n)}
    full = None

    def load_full():
        nonlocal full
        if full is None:
            full = read_ply_xyz(cloud)
        return full

    display = prepare_display_points(d, cloud, n, load_full, display_key(ViewSettings()), force=force)
    if not display.cached:
        if display.saved is None:
            raise OSError(f"{scan.id}: could not write the display points under {d}")
        out["display"] = "built"
    if force or not voxel_grid_cache_fresh(d, cloud, n, cell):
        if save_voxel_grid(d, VoxelHashGrid(load_full(), cell_size=cell), cloud) is None:
            raise OSError(f"{scan.id}: could not write the pick index under {d}")
        out["grid"] = "built"
    if full is not None:
        out["n_points"] = int(len(full))
    return out


def add_scans(root: str | Path, new: Sequence[Scan]) -> ScanSet:
    """Append ``new`` to ``<root>/scans.json`` (created if missing) and make their folders."""
    existing = load_scans(root)
    if existing is None:
        existing = ScanSet()
    from cloudet.data.scans import DevicePosition

    positions = list(existing.positions)
    added = []
    for scan in new:
        if not scan.position_key:
            number = re.search(r"_(\d+)[a-z]*$", scan.id)
            name = f"位置 {number[1]}" if number else scan.id
            pos = DevicePosition.create(name, f"scan added ({scan.id})")
            positions.append(pos)
            scan = replace(scan, position_id=pos.id)
        added.append(scan)
    scans = ScanSet([*existing, *added], tuple(positions))
    save_scans(root, scans)
    for s in new:
        scan_dir(root, s.id).mkdir(parents=True, exist_ok=True)
    return scans


def import_single_project(
    root: str | Path,
    scan_id: str,
    source: str | Path,
    *,
    expected_n_points: int | None = None,
) -> Path:
    """Copy a single-scan project (manifest, planes, recipe, cache) to ``scans/<scan_id>``.

    Refuses when the target already has planes, and when the project was
    made on a cloud of a different size than ``expected_n_points`` (plane
    point indices would not match the scan).
    """
    src = Path(source)
    if not any(glob_files(src / "planes", "plane_*.json")):
        raise ValueError(f"{src}: no saved planes. Run cloudet convert-project on older projects before importing.")
    manifest = load_manifest(src) or {}
    n_src = (manifest.get("source") or {}).get("n_points")
    if expected_n_points is not None and n_src is not None and int(n_src) != int(expected_n_points):
        raise ValueError(
            f"{src}: made on a cloud of {int(n_src):,} points, scan {scan_id} has {int(expected_n_points):,}"
        )
    dest = scan_dir(root, scan_id)
    if any(glob_files(dest / "planes", "plane_*.json")):
        raise FileExistsError(f"scan {scan_id} already has planes in {dest}")
    if dest.resolve() == src.resolve():
        raise ValueError("source and target are the same folder")
    dest.mkdir(parents=True, exist_ok=True)
    copy_tree(src / "planes", dest / "planes", dirs_exist_ok=True)
    for name in ("manifest.json", "recipe.json"):
        if (src / name).is_file():
            shutil.copy2(src / name, dest / name)
    if cache_dir(src).is_dir():
        copy_tree(cache_dir(src), cache_dir(dest), dirs_exist_ok=True)
    return dest
