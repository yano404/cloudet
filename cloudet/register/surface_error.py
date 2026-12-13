"""Estimate surface error from overlapping faces and from single-scan regions.

Load the adjustment inputs only when estimating error from selected observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
import numpy as np
from cloudet.data.settings import load_settings
from cloudet.core.plane_uncertainty import delta_from_gaps, region_offsets
from cloudet.core.se3 import rotate_vector, transform_point, transform_rows
from cloudet.core.pose_uncertainty import PlaneObservation, PoseCovariance, plane_pair_gap
from cloudet.data.pose_files import load_pose_covariance
from cloudet.register.fitted_face_inputs import face_planes


@dataclass(frozen=True)
class DeltaPair:
    a: str
    b: str
    gap_um: float
    v0_um: float  # sqrt of the pose + point-noise variance (no surface error)
    cos2: float


@dataclass(frozen=True)
class DeltaRegions:
    face: str
    n_regions: int
    scatter_um: float   # sqrt of Σ offset² / (K − 3)
    noise_um: float     # sqrt of the mean σ²/N_r
    delta_um: float     # sqrt(max(scatter² − noise², 0))
    single_scan: bool


@dataclass
class DeltaEstimate:
    pairs: list[DeltaPair]
    regions: list[DeltaRegions]
    multi_delta_um: float | None
    multi_sigma_um: float | None      # 1σ of the surface error estimate (from that of σ_surface²)
    single_delta_um: float | None     # pooled over the faces seen by one scan
    all_regions_delta_um: float | None  # pooled over every face (a cross-check of the two ways)
    notes: list[str] = field(default_factory=list)

    def surface_error_payload(self) -> dict:
        """Encode the surface uncertainty estimates and their inputs."""
        return {"multi_delta_um": self.multi_delta_um, "multi_sigma_um": self.multi_sigma_um,
                "single_delta_um": self.single_delta_um, "all_regions_delta_um": self.all_regions_delta_um,
                "notes": self.notes,
                "pairs": [vars(p) for p in self.pairs], "regions": [vars(r) for r in self.regions]}


def pose_without_overlap(root: Path, params, pair: frozenset) -> PoseCovariance:
    """The registration's pose covariance with the accepted edge between the two scans of ``pair``
    left out, everything else as the adjustment in use has it (its kinds of observation, its scans
    left out: :func:`cloudet.register.adjustment_inputs.in_use`)."""
    from cloudet.register.adjustment_inputs import inputs_in_use

    used, inp = inputs_in_use(root, params)
    inp.edges = [e for e in inp.edges if frozenset((e.source, e.target)) != pair]
    a = inp.adjust(used)
    return PoseCovariance(a.covariance, a.origin, a.scan_columns, a.transforms)


def accepted_overlap_pairs(root: Path, params) -> set[frozenset]:
    """The scan pairs whose ICP edge the adjustment in use used."""
    from cloudet.register.adjustment_inputs import edge_pairs_in_use

    return edge_pairs_in_use(root, params)


def estimate_delta(
    root: str | Path,
    *,
    params=None,
    max_angle_deg: float = 1.0,
    max_gap_mm: float = 2.0,
    grid: int = 3,
    min_points: int = 50,
) -> DeltaEstimate:
    """surface error measured from the project's faces (see above): the same face in two
    scans (normals within ``max_angle_deg``, ``max_gap_mm`` apart along the
    normal, each one's centre within the other's extent), and the regions of
    faces seen by one scan. Read only.

    The faces where two scans overlap are what their ICP edge aligned, so
    the registration has already made their gaps small: each pair's gap and
    pose variance come from the adjustment without the edge between its two
    scans (redone here; a pair whose scans that would leave unlinked is left
    out, said). Normals are fitted with either sign, so a plate's two sides
    closer than ``max_gap_mm`` would pass as one face: keep it below the
    thickness of such plates."""

    root = Path(root)
    params = params or load_settings(root).registration
    faces = face_planes(root)
    pose = load_pose_covariance(root)
    notes: list[str] = []
    placed, found = _surface_pairs(faces, pose, max_angle_deg, max_gap_mm, notes)
    pairs, matched = _pair_measurements(root, params, faces, found, pose, notes)
    multi, sigma = _pooled_pair_error(pairs, notes)
    regions = _region_measurements(faces, placed, matched, grid, min_points, notes)
    return DeltaEstimate(pairs, regions, multi, sigma, _pooled_regions([r for r in regions if r.single_scan]),
                         _pooled_regions(regions), notes)


def _surface_pairs(faces, pose, max_angle_deg, max_gap_mm, notes):
    """Find placed faces from different scans that cover the same area."""
    placed = {}
    for index, (plane, _points, _known) in enumerate(faces):
        if plane.scan not in pose.transforms:
            notes.append(f"{plane.label}: its scan has no registration (not compared, not counted as seen by one scan)")
            continue
        transform = pose.transforms[plane.scan]
        placed[index] = (rotate_vector(transform, plane.normal), transform_point(transform, plane.center),
                         transform_rows(transform, plane.corners))

    def inside(c, corners):
        e1, e2 = corners[1] - corners[0], corners[3] - corners[0]
        q = c - corners[0]
        u, v = float(q @ e1) / float(e1 @ e1), float(q @ e2) / float(e2 @ e2)
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0

    cos_min = float(np.cos(np.radians(max_angle_deg)))
    found: list[tuple[int, int, float]] = []
    for (ia, (na, ca, ka)), (ib, (nb, cb, kb)) in combinations(placed.items(), 2):
        pa, pb = faces[ia][0], faces[ib][0]
        if pa.scan == pb.scan or abs(float(na @ nb)) < cos_min or abs(float(nb @ (ca - cb))) > max_gap_mm:
            continue
        if inside(ca, kb) and inside(cb, ka):
            found.append((ia, ib, float(na @ nb) ** 2))
    return placed, found


def _pair_measurements(root, params, faces, found, pose, notes):
    with_edge = accepted_overlap_pairs(root, params) if found else set()
    poses: dict[frozenset, PoseCovariance | None] = {}
    pairs, matched = [], set()
    for ia, ib, cos2 in found:
        pa, pb = faces[ia][0], faces[ib][0]
        key = frozenset((pa.scan, pb.scan))
        if key not in poses:
            try:
                poses[key] = pose_without_overlap(root, params, key) if key in with_edge else pose
            except ValueError as e:
                poses[key] = None
                notes.append(f"{pa.scan}–{pb.scan}: without their edge the scans are not linked ({e}); "
                             "their faces are not compared")
        matched |= {ia, ib}  # seen by 2+ scans, compared or not
        pk = poses[key]
        if pk is None:
            continue
        oa = PlaneObservation(pa.scan, pa.normal, pa.center, n_points=pa.n_points, face_sigma_mm=0.0,
                              sigma_point_mm=pa.sigma_point_mm)
        ob = PlaneObservation(pb.scan, pb.normal, pb.center, n_points=pb.n_points, face_sigma_mm=0.0,
                              sigma_point_mm=pb.sigma_point_mm)
        g = plane_pair_gap(oa, ob, pk)
        pairs.append(DeltaPair(pa.label, pb.label, g.gap_mm * 1e3, float(np.sqrt(g.var_mm2)) * 1e3, cos2))
    return pairs, matched


def _pooled_pair_error(pairs, notes):
    multi = sigma = None
    if pairs:
        d2, se = delta_from_gaps([p.gap_um / 1e3 for p in pairs], [(p.v0_um / 1e3) ** 2 for p in pairs],
                                 [p.cos2 for p in pairs])
        multi = float(np.sqrt(d2)) * 1e3
        # Convert the variance uncertainty to a standard deviation by taking the difference of square roots.
        sigma = float(np.sqrt(d2 + se) - np.sqrt(d2)) * 1e3
        if np.median([p.v0_um for p in pairs]) > 2.0 * max(multi, 1e-9):
            notes.append("faces in 2+ scans: the pose and noise terms are more than twice the surface error; "
                         "surface error is poorly determined there (see its 1σ)")
    return multi, sigma


def _region_measurements(faces, placed, matched, grid, min_points, notes):
    regions = []
    for index, (plane, points, known) in enumerate(faces):
        if not known:
            notes.append(f"{plane.label}: its inlier indices are missing (the group's points would mix other "
                         "faces into the regions): not used for the regions")
            continue
        offsets, counts = region_offsets(points, plane, grid=grid, min_points=min_points)
        if len(offsets) < 4:
            notes.append(f"{plane.label}: {len(offsets)} regions with {min_points}+ points; 4 are needed")
            continue
        scatter2 = float(np.sum(offsets ** 2) / (len(offsets) - 3))
        noise2 = float(np.mean(plane.sigma_point_mm ** 2 / counts))
        regions.append(DeltaRegions(plane.label, len(offsets), float(np.sqrt(scatter2)) * 1e3, float(np.sqrt(noise2)) * 1e3,
                                    float(np.sqrt(max(scatter2 - noise2, 0.0))) * 1e3,
                                    index in placed and index not in matched))

    return regions


def _pooled_regions(regions):
    dof = np.array([region.n_regions - 3 for region in regions], dtype=np.float64)
    if not len(regions) or dof.sum() <= 0:
        return None
    variances = np.array([(region.scatter_um ** 2 - region.noise_um ** 2) for region in regions])
    return float(np.sqrt(max(float(np.sum(dof * variances) / dof.sum()), 0.0)))
