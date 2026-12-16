"""Circular fitting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from cloudet.core.circle import Circle
from cloudet.core.constants import ANNULUS_RADIAL_CELLS, ANNULUS_SECTORS
from cloudet.core.covariance_numerics import largest_covariance_sigma
from cloudet.core.plane_geometry import mad_sigma_about


SIGMA_FLOOR_MM = 0.01


@dataclass(frozen=True)
class CircleFeatureParams:
    """Shape and classification settings (radii are ratios of R = Φ/2)."""

    height_mm: float = 0.15
    inside_ratio: float = 0.7
    ring_inner_ratio: float = 1.3
    ring_outer_ratio: float = 2.1
    band_inner_ratio: float = 0.6
    band_outer_ratio: float = 1.4
    slab_mm: float = 2.0
    n_splits: int = 10
    max_band_points: int = 60000
    seed: int = 0


@dataclass(frozen=True)
class FeatureFrame:
    """Face frame: ``origin`` on the face, orthonormal ``u``, ``v``, ``normal``."""

    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray

    @classmethod
    def from_axes(cls, origin, u, v, normal) -> "FeatureFrame":
        """Orthonormalize the supplied axes while keeping the direction of v."""
        unit_normal = np.asarray(normal, dtype=np.float64).reshape(3)
        unit_normal = unit_normal / np.linalg.norm(unit_normal)
        u = np.asarray(u, dtype=np.float64).reshape(3)
        u = u - (u @ unit_normal) * unit_normal
        u = u / np.linalg.norm(u)
        vertical_axis = np.cross(unit_normal, u)
        if np.dot(vertical_axis, np.asarray(v, dtype=np.float64).reshape(3)) < 0:
            vertical_axis = -vertical_axis
        face_origin = np.asarray(origin, dtype=np.float64).reshape(3)
        return cls(origin=face_origin, u=u, v=vertical_axis, normal=unit_normal)

    def to_local(self, points: np.ndarray) -> np.ndarray:
        """Project points onto u, v and the signed normal of the face."""
        offsets = np.asarray(points, dtype=np.float64).reshape(-1, 3) - self.origin
        return np.column_stack([offsets @ self.u, offsets @ self.v, offsets @ self.normal])

    def to_world(self, u: float, v: float, h: float) -> np.ndarray:
        """Locate a point from its two in-plane coordinates and normal offset."""
        return self.origin + u * self.u + v * self.v + h * self.normal


@dataclass
class CircleFeatureFit:
    """Result of :func:`fit_circle_feature`.

    ``circle.center`` lies on the local datum plane (the surrounding face);
    ``feature_height_mm`` is the signed height of the disc along
    ``up_normal`` (the datum normal on the frame's normal side;
    ``circle.normal`` is sign-canonical and may point the other way).
    ``center_sigma_mm`` is the in-plane max-axis scatter from ``n_splits``
    random half splits of the rim band (an outlier indicator, not a weight;
    values below :data:`SIGMA_FLOOR_MM` are not resolved).
    """

    circle: Circle
    center_uv: np.ndarray
    up_normal: np.ndarray
    feature_height_mm: float | None
    center_sigma_mm: float | None
    mismatch: float
    feature_coverage: float
    ring_coverage: float
    ring_mad_mm: float
    ring_outlier_frac: float
    n_band: int
    n_feature: int
    n_ring: int
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Tell whether the fit passed the feature diagnostics."""
        return not self.warnings

    def metrics(self) -> dict:
        """Return the measured scatter, coverage, counts and warnings."""
        return {
            "feature_height_mm": self.feature_height_mm,
            "center_sigma_mm": self.center_sigma_mm,
            "mismatch": self.mismatch,
            "feature_coverage": self.feature_coverage,
            "ring_coverage": self.ring_coverage,
            "ring_mad_mm": self.ring_mad_mm,
            "ring_outlier_frac": self.ring_outlier_frac,
            "n_band": self.n_band,
            "n_feature": self.n_feature,
            "n_ring": self.n_ring,
            "warnings": list(self.warnings),
        }


class FaceCloud:
    """Face points in a :class:`FeatureFrame` (within ``slab_mm``), lazy u–v KD-tree.

    Build once per face and pass to the fit / detect functions to reuse the tree.
    """

    def __init__(self, points: np.ndarray, frame: FeatureFrame, slab_mm: float):
        local_points = frame.to_local(points)
        keep = np.abs(local_points[:, 2]) <= slab_mm
        self.uvh = local_points[keep]
        self.frame = frame
        self._tree = None

    def near(self, center_uv, radius: float) -> np.ndarray:
        """Return face-frame points within the specified in-plane radius."""
        if self._tree is None:
            self._tree = cKDTree(self.uvh[:, :2])
        indices = self._tree.query_ball_point(np.asarray(center_uv, float), radius)
        return self.uvh[np.asarray(indices, dtype=np.int64)]


def occupied_annulus_cells(distance, angle, inner, outer):
    """Return the occupied angular and radial cells in the annulus [inner, outer)."""
    keep = (distance >= inner) & (distance < outer)
    sectors = np.floor((angle[keep] + np.pi) / (2 * np.pi / ANNULUS_SECTORS)).astype(np.int64) % ANNULUS_SECTORS
    radii = np.clip(((distance[keep] - inner) / (outer - inner) * ANNULUS_RADIAL_CELLS).astype(np.int64),
                    0, ANNULUS_RADIAL_CELLS - 1)
    cells = np.zeros((ANNULUS_SECTORS, ANNULUS_RADIAL_CELLS), dtype=bool)
    cells[sectors, radii] = True
    return cells


def _occupancy(distance, angle, inner, outer) -> float:
    cells = occupied_annulus_cells(distance, angle, inner, outer)
    return float(np.count_nonzero(cells)) / cells.size


def fit_ring_plane(uvh: np.ndarray, center, r_in: float, r_out: float):
    """Fit the surrounding datum plane, discarding points with large vertical residuals."""
    distance = np.hypot(uvh[:, 0] - center[0], uvh[:, 1] - center[1])
    ring = uvh[(distance >= r_in) & (distance <= r_out)]
    if len(ring) < 20:
        return None
    keep = np.ones(len(ring), dtype=bool)
    coefficients = np.zeros(3)
    for _ in range(4):
        design = np.c_[ring[keep, 0], ring[keep, 1], np.ones(int(keep.sum()))]
        coefficients, *_ = np.linalg.lstsq(design, ring[keep, 2], rcond=None)
        residuals = ring[:, 2] - (coefficients[0] * ring[:, 0] + coefficients[1] * ring[:, 1] + coefficients[2])
        kept_residuals = residuals[keep]
        mad = mad_sigma_about(kept_residuals, np.median(kept_residuals))
        within_threshold = np.abs(residuals) <= max(4.0 * mad, 0.02)
        if within_threshold.sum() < 20 or np.array_equal(within_threshold, keep):
            break
        keep = within_threshold
    residuals = ring[:, 2] - (coefficients[0] * ring[:, 0] + coefficients[1] * ring[:, 1] + coefficients[2])
    kept_residuals = residuals[keep]
    mad = mad_sigma_about(kept_residuals, np.median(kept_residuals))
    return coefficients, ring, residuals, keep, mad


def _score_grid(u, v, feature, candidates_u, candidates_v, radius: float) -> np.ndarray:
    """Count points whose feature label agrees with each candidate disc."""
    scores = np.empty((len(candidates_u), len(candidates_v)), dtype=np.int64)
    radius_squared = radius * radius
    feature_row = feature[None, :]
    for i, center_u in enumerate(candidates_u):
        horizontal_squared = (u - center_u) ** 2
        distance_squared = horizontal_squared[None, :] + (v[None, :] - candidates_v[:, None]) ** 2
        scores[i] = np.count_nonzero((distance_squared < radius_squared) == feature_row, axis=1)
    return scores


def _lattice(center: float, half: float, step: float) -> np.ndarray:
    first = np.floor((center - half) / step)
    last = np.ceil((center + half) / step)
    return np.arange(first, last + 1) * step


def _plateau_search(u, v, feature, initial_center, radius, half, step):
    candidates_u = _lattice(initial_center[0], half, step)
    candidates_v = _lattice(initial_center[1], half, step)
    # Points farther than the search box from the rim classify the same way
    # for every candidate; count them once.
    initial_distance = np.hypot(u - initial_center[0], v - initial_center[1])
    near = np.abs(initial_distance - radius) <= 1.5 * half + 2.0 * step
    fixed_score = int(np.count_nonzero((initial_distance[~near] < radius) == feature[~near]))
    scores = fixed_score + _score_grid(u[near], v[near], feature[near], candidates_u, candidates_v, radius)
    best = int(scores.max())
    best_u, best_v = np.nonzero(scores == best)
    center = np.array([candidates_u[best_u].mean(), candidates_v[best_v].mean()])
    on_edge = bool(
        best_u.min() == 0 or best_v.min() == 0
        or best_u.max() == len(candidates_u) - 1 or best_v.max() == len(candidates_v) - 1
    )
    return center, best, on_edge


def _classify(local_points, center_uv, radius, params: CircleFeatureParams):
    datum_fit = fit_ring_plane(
        local_points, center_uv, params.ring_inner_ratio * radius, params.ring_outer_ratio * radius,
    )
    if datum_fit is None:
        return None
    coefficients = datum_fit[0]
    heights = local_points[:, 2] - (
        coefficients[0] * local_points[:, 0] + coefficients[1] * local_points[:, 1] + coefficients[2]
    )
    height_sign = 1.0 if params.height_mm >= 0 else -1.0
    feature_mask = height_sign * heights > abs(params.height_mm)
    return datum_fit, heights, feature_mask


def _point_key(uvh: np.ndarray) -> np.ndarray:
    """Pseudo-random value in [0, 1) fixed by each point's coordinates."""
    hashed_coordinate = np.sin(uvh[:, 0] * 12.9898 + uvh[:, 1] * 78.233 + uvh[:, 2] * 37.719) * 43758.5453
    return hashed_coordinate - np.floor(hashed_coordinate)


def _thin(local_points: np.ndarray, pool_radius: float, radius: float, params: CircleFeatureParams) -> np.ndarray:
    """Thin the pool so the rim band holds at most ~``max_band_points``.

    The kept fraction is a power of two and the choice is fixed by point
    coordinates, so nearby seeds keep the same subset.
    """
    band_area = np.pi * ((params.band_outer_ratio * radius) ** 2 - (params.band_inner_ratio * radius) ** 2)
    expected_points = len(local_points) / (np.pi * pool_radius**2) * band_area
    if expected_points <= params.max_band_points:
        return local_points
    halvings = int(np.ceil(np.log2(expected_points / params.max_band_points)))
    return local_points[_point_key(local_points) < 2.0**-halvings]


def _band(local_points, features, center_uv, radius, params):
    distance = np.hypot(local_points[:, 0] - center_uv[0], local_points[:, 1] - center_uv[1])
    in_band = (distance > params.band_inner_ratio * radius) & (distance < params.band_outer_ratio * radius)
    return local_points[in_band, 0], local_points[in_band, 1], features[in_band]


def _seed_from_click(local_points, click, radius, params: CircleFeatureParams):
    """Coarse centre: centroid of feature points near the click."""
    distance = np.hypot(local_points[:, 0] - click[0], local_points[:, 1] - click[1])
    nearby = local_points[distance <= params.ring_outer_ratio * radius]
    if len(nearby) < 50:
        return None
    design = np.c_[nearby[:, 0], nearby[:, 1], np.ones(len(nearby))]
    coefficients, *_ = np.linalg.lstsq(design, nearby[:, 2], rcond=None)
    for _ in range(3):
        residuals = nearby[:, 2] - design @ coefficients
        datum_mask = np.abs(residuals) < 0.5 * abs(params.height_mm)
        if datum_mask.sum() < 20:
            break
        coefficients, *_ = np.linalg.lstsq(design[datum_mask], nearby[datum_mask, 2], rcond=None)
    residuals = nearby[:, 2] - design @ coefficients
    height_sign = 1.0 if params.height_mm >= 0 else -1.0
    feature_mask = (height_sign * residuals > abs(params.height_mm)) & (
        np.hypot(nearby[:, 0] - click[0], nearby[:, 1] - click[1]) <= 1.5 * radius
    )
    if feature_mask.sum() < 20:
        return None
    return np.array([nearby[feature_mask, 0].mean(), nearby[feature_mask, 1].mean()])


@dataclass(frozen=True, eq=False)
class _FeatureLocation:
    """The fitted center and the classified points used to describe it."""

    center: np.ndarray
    ring_fit: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
    heights: np.ndarray
    feature_mask: np.ndarray
    band_u: np.ndarray
    band_v: np.ndarray
    band_feature_mask: np.ndarray
    agreement: int


def fit_circle_feature(
    points: np.ndarray | FaceCloud,
    frame: FeatureFrame | None,
    seed_uv,
    diameter_mm: float,
    params: CircleFeatureParams | None = None,
    *,
    from_click: bool = True,
) -> CircleFeatureFit | None:
    """Fit one circular feature near ``seed_uv`` (u–v mm in ``frame``).

    ``from_click`` allows the seed to be several mm off (it is first moved to
    the centroid of nearby feature points). Returns ``None`` when there is no
    feature of the requested sign near the seed or not enough datum points.
    """
    configuration = params or CircleFeatureParams()
    radius = 0.5 * float(diameter_mm)
    if radius <= 0:
        raise ValueError("diameter_mm must be > 0")
    cloud = points if isinstance(points, FaceCloud) else FaceCloud(points, frame, configuration.slab_mm)
    seed = np.asarray(seed_uv, dtype=np.float64).reshape(2)
    pool_radius = configuration.ring_outer_ratio * radius + 3.0 * radius
    local_points = cloud.near(seed, pool_radius)
    if len(local_points) < 100:
        return None
    local_points = _thin(local_points, pool_radius, radius, configuration)
    if from_click:
        refined_seed = _seed_from_click(local_points, seed, radius, configuration)
        if refined_seed is None:
            return None
        seed = refined_seed
    random = np.random.default_rng(configuration.seed)

    location = _locate_feature(local_points, seed, radius, configuration)
    if location is None:
        return None
    center_sigma = _split_center_sigma(location, radius, configuration.n_splits, random)
    return _describe_feature(cloud.frame, local_points, radius, configuration, location, center_sigma)


def _locate_feature(local_points, center_uv, radius, params) -> _FeatureLocation | None:
    """Find the best disc center on the coarse and fine search grids."""
    coarse_half = max(0.1 * radius, 0.5)
    for _ in range(6):
        classified = _classify(local_points, center_uv, radius, params)
        if classified is None:
            return None
        _, _, feature_mask = classified
        band_u, band_v, band_features = _band(local_points, feature_mask, center_uv, radius, params)
        if band_features.sum() < 20 or (~band_features).sum() < 20:
            return None
        candidate, _, on_edge = _plateau_search(band_u, band_v, band_features, center_uv, radius, coarse_half, 0.04)
        shift = float(np.hypot(*(candidate - center_uv)))
        center_uv = candidate
        if not on_edge and shift < 0.05:
            break
    for _ in range(3):
        classified = _classify(local_points, center_uv, radius, params)
        if classified is None:
            return None
        datum_fit, heights, feature_mask = classified
        band_u, band_v, band_features = _band(local_points, feature_mask, center_uv, radius, params)
        candidate, agreement, _ = _plateau_search(
            band_u, band_v, band_features, center_uv, radius, 0.08, SIGMA_FLOOR_MM,
        )
        shift = float(np.hypot(*(candidate - center_uv)))
        center_uv = candidate
        if shift < 0.005:
            break
    return _FeatureLocation(
        center=center_uv,
        ring_fit=datum_fit,
        heights=heights,
        feature_mask=feature_mask,
        band_u=band_u,
        band_v=band_v,
        band_feature_mask=band_features,
        agreement=agreement,
    )


def _split_center_sigma(location: _FeatureLocation, radius, split_count, random):
    # Split-half scatter: the bootstrap of this argmax estimator collapses onto
    # one lattice point when the step is sharp, so compare disjoint halves.
    center_differences = []
    for _ in range(int(split_count)):
        first_half = random.random(len(location.band_u)) < 0.5
        centers = []
        for mask in (first_half, ~first_half):
            u = location.band_u[mask]
            v = location.band_v[mask]
            features = location.band_feature_mask[mask]
            center, _, _ = _plateau_search(u, v, features, location.center, radius, 0.3, 0.03)
            center, _, _ = _plateau_search(u, v, features, center, radius, 0.03, SIGMA_FLOOR_MM)
            centers.append(center)
        center_differences.append(centers[0] - centers[1])
    sigma = None
    if len(center_differences) >= 3:
        differences = np.asarray(center_differences)
        # Var(half_a - half_b) = 4 Var(full) per axis for an n^-1/2 estimator.
        second_moment = differences.T @ differences / len(differences)
        sigma = 0.5 * largest_covariance_sigma(second_moment)
    return sigma


def _describe_feature(frame, local_points, radius, params, location: _FeatureLocation, sigma):
    """Measure the fit's height and coverage and describe weak evidence."""
    center = location.center
    coefficients, ring, ring_residuals, ring_inliers, ring_mad_mm = location.ring_fit
    distance = np.hypot(local_points[:, 0] - center[0], local_points[:, 1] - center[1])
    angle = np.arctan2(local_points[:, 1] - center[1], local_points[:, 0] - center[0])
    inside = distance < params.inside_ratio * radius
    ring_distance = np.hypot(ring[:, 0] - center[0], ring[:, 1] - center[1])
    ring_mask = (ring_distance >= params.ring_inner_ratio * radius) & (
        ring_distance <= params.ring_outer_ratio * radius
    )
    height = None
    if inside.sum() >= 5 and ring_mask.sum() >= 5:
        height = float(np.median(location.heights[inside]) - np.median(ring_residuals[ring_mask]))
    feature_mask = location.feature_mask
    feature_coverage = _occupancy(
        distance[feature_mask], angle[feature_mask], params.band_inner_ratio * radius, radius,
    )
    ring_angle = np.arctan2(ring[:, 1] - center[1], ring[:, 0] - center[0])
    ring_coverage = _occupancy(
        ring_distance, ring_angle, params.ring_inner_ratio * radius, params.ring_outer_ratio * radius,
    )
    ring_outlier_fraction = float(1.0 - ring_inliers.mean()) if len(ring_inliers) else 1.0
    band_features = location.band_feature_mask
    mismatch = float(1.0 - location.agreement / max(len(band_features), 1))

    warnings: list[str] = []
    if ring_coverage < 0.85:
        warnings.append("datum ring incomplete (near face edge or hole)")
    if ring_outlier_fraction > 0.1:
        warnings.append("other structure in datum ring")
    if feature_coverage < 0.85:
        warnings.append("feature only partly covered")
    if mismatch > 0.15:
        warnings.append("high classification mismatch")
    if height is None or np.sign(height) != np.sign(params.height_mm) or abs(height) < 0.5 * abs(params.height_mm):
        warnings.append("feature height below threshold")

    center_height = float(coefficients[0] * center[0] + coefficients[1] * center[1] + coefficients[2])
    world_center = frame.to_world(float(center[0]), float(center[1]), center_height)
    normal = frame.normal - coefficients[0] * frame.u - coefficients[1] * frame.v
    normal = normal / np.linalg.norm(normal)
    circle = Circle(center=world_center, normal=normal, diameter_mm=2.0 * radius, diameter_fixed=True)
    return CircleFeatureFit(
        circle=circle,
        center_uv=center,
        up_normal=normal,
        feature_height_mm=height,
        center_sigma_mm=sigma,
        mismatch=mismatch,
        feature_coverage=float(feature_coverage),
        ring_coverage=float(ring_coverage),
        ring_mad_mm=float(ring_mad_mm),
        ring_outlier_frac=ring_outlier_fraction,
        n_band=int(len(band_features)),
        n_feature=int(band_features.sum()),
        n_ring=int(ring_mask.sum()),
        warnings=warnings,
    )
