"""Overlap uncertainty."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from cloudet.data.cache_paths import registration_points_paths
from cloudet.core.se3 import transform_rows
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.formats import load_cache


def _accepted_edge_pairs(root: Path, params) -> set[frozenset]:
    """The scan pairs whose ICP edge the adjustment in use used."""
    from cloudet.register.run import edge_pairs_in_use

    return edge_pairs_in_use(root, params)


def _fresh_thinned_cloud(root: Path, scan: str, voxel_mm: float) -> np.ndarray | None:
    """A scan's thinned cloud from its cache when it is of the scan's cloud as it is now (its
    record matches), else None (no cache, an older cloud's, unreadable: the check is skipped)."""

    from cloudet.register.overlap_cache import same_cloud, scan_cloud_identity
    from cloudet.data.scans import load_scans

    npy, meta = registration_points_paths(root, scan, voxel_mm)
    try:
        s = next(x for x in load_scans(root).scans if x.id == scan)
        if not same_cloud(load_cache(meta, "register_points", 1), scan_cloud_identity(root, s, write_memo=False), root, s):
            return None
        return np.load(npy)
    except (OSError, ValueError, StopIteration, AttributeError):
        return None


def _icp_overlap_warnings(root: Path, params, resolved: dict, pose: PoseCovariance) -> list[str]:
    """Faces whose surface error is also in an accepted ICP edge (the model counts it twice, so their
    1σ may be optimistic; how to treat it is decided once detector faces are measured): a face merged
    over two scans with an accepted edge, or a face where the other scan's thinned cloud of an
    accepted edge lies (from its cache, when there is one: a fifth of the face's points within the
    edges' overlap radius)."""
    from cloudet.register.run import estimate_overlap

    pairs = _accepted_edge_pairs(root, params)
    if not pairs:
        return []
    out = []
    thinned: dict[str, np.ndarray | None] = {}

    def cloud_of(scan: str) -> np.ndarray | None:
        if scan not in thinned:
            pts = _fresh_thinned_cloud(root, scan, params.voxel_mm)
            T = pose.transforms.get(scan)
            thinned[scan] = None if pts is None or T is None else transform_rows(T, pts)
        return thinned[scan]

    for alias, rs in resolved.items():
        scans = sorted({r.face.scan for r in rs})
        merged = [f"{a} and {b}" for i, a in enumerate(scans) for b in scans[i + 1:] if frozenset((a, b)) in pairs]
        if merged:
            out.append(f"faces.{alias}: merged over {', '.join(merged)}, whose ICP edge is accepted: the face's "
                       "surface error is in that edge too (the 1σ may be optimistic)")
        for r in rs:
            T = pose.transforms.get(r.face.scan)
            if T is None:
                continue
            pts = transform_rows(T, r.points[:: max(1, len(r.points) // 500)])
            for pair in sorted(pairs, key=sorted):
                if r.face.scan not in pair:
                    continue
                other = next(iter(pair - {r.face.scan}))
                if other in scans:
                    continue  # said above
                cloud = cloud_of(other)
                if cloud is not None and estimate_overlap(pts, cloud, params.overlap_mm) >= 0.2 * len(pts):
                    out.append(f"faces.{alias}: {r.face.label} lies in the overlap of the accepted ICP edge "
                               f"{r.face.scan}–{other}: its surface error is in that edge too (the 1σ may be optimistic)")
    return out
