"""Compare each scan's motion after aligning two solutions. The scans'
points as a whole as close as possible — so that only how the scans sit against each other is compared, whatever
the frames (a scan fixed, the photogrammetry's).

Each scan is represented by the same 9 points: the 8 corners and the centre of the box around its cloud (its
exported frame; the ICP's thinned cloud as cached, else the scan's centre only). Placed by both solutions' poses,
the pairs give one rigid motion G (least squares: Kabsch / Horn) taking the second solution onto the first
("all scans"), or G is the fixed scan's own pose difference ("the fixed scan"). After G, each scan's difference at
its centre: Δx, Δy, Δz (µm) and its rotation about x, y, z (µrad), in the first solution's axes. G is reported as
the common shift (removed). No Qt here; nothing written."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from cloudet.core.calculation_errors import DegenerateGeometry
from cloudet.core.se3 import rotate_vector, transform_point, transform_rows
from cloudet.data.cache_paths import registration_points_voxels
from cloudet.data.scans import load_scans
from cloudet.register.overlap_cache import read_overlap_points

__all__ = ["ALIGN_ALL", "ALIGN_FIXED", "Aligned", "AlignmentLimit", "aligned_moves", "alignment_reference", "kabsch", "scan_box_points"]

ALIGN_ALL = "all scans"
ALIGN_FIXED = "the fixed scan"


class AlignmentLimit(Enum):
    """Why the selected alignment did not determine a rigid motion."""

    TOO_FEW_CENTRES = "too_few_centres"
    RANK_DEFICIENT = "rank_deficient"
    NO_COMMON_SCAN = "no_common_scan"


def scan_box_points(root: str | Path, scan_ids, centres: dict | None = None, *, cancelled=None) -> dict:
    """{scan: 9×3 points}: the corners and centre of the box around the scan's cloud (exported frame), from the
    ICP's thinned cloud verified against the current point file; a scan without a verified box uses its recorded
    centre (1×3, from ``centres``) when available."""
    root = Path(root)
    scans = {scan.id: scan for scan in load_scans(root) or ()}
    out = {}
    for sid in scan_ids:
        if cancelled is not None and cancelled():
            break
        scan = scans.get(sid)
        points = None if scan is None else _verified_box_source(root, scan, cancelled)
        if points is not None:
            lo, hi = np.asarray(points.min(axis=0), float), np.asarray(points.max(axis=0), float)
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            out[sid] = np.vstack([corners, (lo + hi) / 2])
        elif centres and centres.get(sid) is not None:
            out[sid] = np.asarray(centres[sid], float).reshape(1, 3)
    return out


def _verified_box_source(root, scan, cancelled):
    voxels = registration_points_voxels(root, scan.id)
    voxels.sort(key=lambda voxel: voxel != 2.)
    for voxel in voxels:
        available = read_overlap_points(root, scan, voxel, should_stop=cancelled)
        if cancelled is not None and cancelled():
            break
        if available.points is not None:
            return available.points
    return None


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The rigid motion G (4×4) minimising Σ |G p − q|² over the pairs (rows of P and Q)."""
    source, target = np.asarray(P, float), np.asarray(Q, float)
    source_centre, target_centre = source.mean(axis=0), target.mean(axis=0)
    covariance = (source - source_centre).T @ (target - target_centre)
    left, singular_values, right_t = np.linalg.svd(covariance)
    tolerance = singular_values[0] * max(covariance.shape) * np.finfo(covariance.dtype).eps
    if singular_values[1] <= tolerance:
        raise DegenerateGeometry("the alignment does not determine rotation about a line")
    handedness = np.diag([1.0, 1.0, np.sign(np.linalg.det(right_t.T @ left.T))])
    rotation = right_t.T @ handedness @ left.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_centre - rotation @ source_centre
    return transform


@dataclass
class Aligned:
    mode: str
    G: np.ndarray  # second solution's frame → first's
    moves: list  # [(scan, Δ (3,) µm, rotation (3,) µrad)] largest first; Δ None for a scan only one has
    centre: np.ndarray  # where G's translation is told (the points' centroid, first solution's frame)
    shift_um: float  # G's motion at ``centre``
    turn_urad: float
    anchor: str | None = None
    limit: AlignmentLimit | None = None

    def common_text(self) -> str:
        """Format the translation and rotation removed during alignment."""
        um, ur = self.shift_um, self.turn_urad
        shift = f"{um:.0f} µm" if um < 10_000 else (f"{um / 1e3:.1f} mm" if um < 1e6 else f"{um / 1e6:.3f} m")
        turn = f"{ur:.0f} µrad" if ur < 10_000 else f"{np.degrees(ur * 1e-6):.2f}°"
        return f"common shift: {shift}, {turn}"


def _rotvec(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_rotvec()


def alignment_reference(common_scans, fixed):
    """Pick the shared fixed scan or the first shared scan by name."""
    return fixed if fixed in common_scans else min(common_scans, default=None)


def aligned_moves(Ta: dict, Tb: dict, points: dict, centres: dict, *, mode: str = ALIGN_ALL,
                  fixed: str | None = None) -> Aligned:
    """Each scan's difference from solution a to b (poses ``Ta``, ``Tb``: exported → each solution's frame) after b
    is put on a by G. ``points``: the scans' box points; ``centres``: each scan's centre (exported frame), where
    its difference is told. ``fixed``: the scan "the fixed scan" aligns by."""
    common = [s for s in Ta if s in Tb]
    fallback_points = {scan: np.asarray(centres[scan], float).reshape(1, 3)
                       for scan in common if scan not in points and centres.get(scan) is not None}
    alignment_points = {**fallback_points, **points}
    first_points = _posed_points(Ta, alignment_points, common)
    second_points = _posed_points(Tb, alignment_points, common)
    anchor = None
    limit = None
    if mode == ALIGN_ALL:
        limit = _centre_alignment_limit(common, centres, points, Ta, Tb)
        if limit is None:
            try:
                alignment = kabsch(second_points, first_points)
            except DegenerateGeometry:
                limit = AlignmentLimit.RANK_DEFICIENT
        if limit is not None:
            mode = ALIGN_FIXED
    if mode == ALIGN_FIXED:
        anchor = alignment_reference(common, fixed)
        if anchor is None:
            alignment = np.eye(4)
            limit = AlignmentLimit.NO_COMMON_SCAN
        else:
            alignment = np.asarray(Ta[anchor], float) @ np.linalg.inv(np.asarray(Tb[anchor], float))
    moves = []
    for s in Ta:
        if s not in Tb:
            moves.append((s, None, None))
            continue
        A, B = np.asarray(Ta[s], float), alignment @ np.asarray(Tb[s], float)
        c = np.asarray(centres.get(s) if centres.get(s) is not None else np.zeros(3), float)
        d = (transform_point(B, c)) - (transform_point(A, c))
        r = _rotvec(rotate_vector(B, A[:3, :3].T))
        moves.append((s, d * 1e3, r * 1e6))
    moves += [(s, None, None) for s in Tb if s not in Ta]  # in the second solution only
    moves.sort(key=lambda m: -(float(np.linalg.norm(m[1])) if m[1] is not None else -1.0))
    centre = second_points.mean(axis=0) if len(second_points) else np.zeros(3)
    shift = float(np.linalg.norm(transform_point(alignment, centre) - centre)) * 1e3
    turn = float(np.linalg.norm(_rotvec(alignment[:3, :3]))) * 1e6
    return Aligned(mode, alignment, moves, centre, shift, turn, anchor, limit)


def _posed_points(transforms, points, common):
    placed = [transform_rows(np.asarray(transforms[scan], float), points[scan])
              for scan in common if scan in points]
    return np.vstack(placed) if placed else np.empty((0, 3))


def _centre_alignment_limit(common, centres, points, first, second):
    known = {}
    for scan in common:
        centre = centres.get(scan)
        if centre is None and scan in points and len(points[scan]):
            centre = np.asarray(points[scan]).mean(axis=0)
        if centre is not None:
            known[scan] = np.asarray(centre, float).reshape(1, 3)
    if len(known) < 3:
        return AlignmentLimit.TOO_FEW_CENTRES
    for transforms in (first, second):
        placed = _posed_points(transforms, known, common)
        if np.linalg.matrix_rank(placed - placed.mean(axis=0)) < 2:
            return AlignmentLimit.RANK_DEFICIENT
    return None
