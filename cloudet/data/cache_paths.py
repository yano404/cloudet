"""Locations of derived files in a project or a scan folder."""

from pathlib import Path

from cloudet.data.layout import scan_dir
from cloudet.data.osfiles import glob_files


def cache_dir(project: str | Path) -> Path:
    """Return the cache folder associated with a project or scan directory."""
    return Path(project) / "cache"


def scan_cache_dir(project: str | Path, scan: str) -> Path:
    """Return the cache folder for a scan in a multi-scan project."""
    return cache_dir(scan_dir(project, scan))


def registration_points_paths(project: str | Path, scan: str, voxel_mm: float) -> tuple[Path, Path]:
    """Return the thinned points and their input metadata, respectively."""
    directory = scan_cache_dir(project, scan)
    name = f"register_v{voxel_mm:g}"
    return directory / f"{name}.npy", directory / f"{name}.json"


def registration_points_files(project: str | Path, scan: str) -> list[Path]:
    """List cached point sets of a scan ordered by name."""
    directory = scan_cache_dir(project, scan)
    return sorted(path for path in glob_files(directory, "register_v*.npy") if not path.name.endswith(".tmp.npy"))
