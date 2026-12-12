"""Reuse matching display points or build them from the source cloud."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.core.neighbors import display_xyz
from cloudet.data.spatial_cache import load_display_xyz, save_display_xyz


@dataclass(frozen=True)
class DisplayPoints:
    """The display points and whether a new cache was needed and saved."""

    points: np.ndarray
    cached: bool
    saved: Path | None = None


def prepare_display_points(cache_dir, source, count, read_points, configuration, *, cache=True, force=False,
                           on_decimate=None, on_computed=None, should_stop=None) -> DisplayPoints:
    """Read matching cached points without opening the source, or decimate and cache a cloud."""
    voxel, limit, backend = configuration
    options = dict(voxel_size=voxel, max_points=limit, backend=backend)
    if source and not force:
        existing = load_display_xyz(cache_dir, count, source, should_stop=should_stop, **options)
        if existing is not None:
            return DisplayPoints(existing, cached=True)
    if should_stop is not None and should_stop():
        raise InterruptedError("reading display points was stopped")
    if on_decimate is not None:
        on_decimate(count)
    full = read_points()
    if should_stop is not None and should_stop():
        raise InterruptedError("decimating display points was stopped")
    displayed = display_xyz(full, voxel, limit, backend=backend)
    if should_stop is not None and should_stop():
        return DisplayPoints(displayed, cached=False)
    if on_computed is not None:
        on_computed(displayed)
    saved = (
        save_display_xyz(cache_dir, displayed, source, len(full), should_stop=should_stop, **options)
        if source and cache else None
    )
    return DisplayPoints(displayed, cached=False, saved=saved)
