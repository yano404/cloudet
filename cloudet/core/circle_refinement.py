"""Circle refinement."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from cloudet.core.circle_geometry import circle_from_three_points
from cloudet.core.plane_geometry import plane_uv_basis, project_plane_coordinates
from cloudet.core.plane import PlaneFitOptions, Plane, fit_plane_lsq, mad_sigma, residual_stats, robust_fit_plane
from cloudet.core.sampling import sample_indices


def fit_circle_2d_lsq(
    xy: np.ndarray,
    *,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
) -> tuple[np.ndarray, float]:
    """Algebraic 2D circle fit. Returns ``(center_xy, radius)``."""
    samples = np.asarray(xy, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("xy must have shape (N, 2)")
    if len(samples) < 3:
        raise ValueError("need at least 3 points")

    if diameter_fixed:
        if diameter_mm is None or float(diameter_mm) <= 0:
            raise ValueError("diameter_fixed requires diameter_mm > 0")
        radius = 0.5 * float(diameter_mm)
        # The centroid gives a starting point for the fixed-radius updates.
        center = samples.mean(axis=0)
        for _ in range(20):
            offsets = samples - center
            distances = np.linalg.norm(offsets, axis=1)
            # A point at the centre must not divide by zero.
            distances = np.maximum(distances, 1e-12)
            # Move center so mean radial error is zero.
            center = center + np.mean(((distances - radius) / distances)[:, None] * offsets, axis=0)
        return center, radius

    # Kåsa / algebraic fit: x^2+y^2 + D x + E y + F = 0
    x = samples[:, 0]
    y = samples[:, 1]
    design = np.column_stack([x, y, np.ones(len(samples))])
    negative_squared_distance = -(x * x + y * y)
    try:
        coefficients, *_ = np.linalg.lstsq(design, negative_squared_distance, rcond=None)
    except np.linalg.LinAlgError as error:
        raise ValueError("degenerate circle fit") from error
    first_coefficient, second_coefficient, constant = coefficients
    center_x = -0.5 * first_coefficient
    center_y = -0.5 * second_coefficient
    radius_squared = center_x * center_x + center_y * center_y - constant
    if not np.isfinite(radius_squared) or radius_squared <= 0:
        raise ValueError("degenerate circle fit")
    return np.array([center_x, center_y], dtype=np.float64), float(np.sqrt(radius_squared))


@dataclass(frozen=True)
class Circle:
    """Circle in 3D: center, plane normal, diameter (mm)."""

    center: np.ndarray
    normal: np.ndarray
    diameter_mm: float
    diameter_fixed: bool = False

    def __post_init__(self):
        center = np.asarray(self.center, dtype=np.float64).reshape(3)
        normal = np.asarray(self.normal, dtype=np.float64).reshape(3)
        normal_length = np.linalg.norm(normal)
        if not np.isfinite(normal_length) or normal_length == 0.0:
            raise ValueError("circle normal must be finite and non-zero")
        normal = normal / normal_length
        dominant_axis = int(np.argmax(np.abs(normal)))
        if normal[dominant_axis] < 0:
            normal = -normal
        diameter = float(self.diameter_mm)
        if not np.isfinite(diameter) or diameter <= 0.0:
            raise ValueError("diameter_mm must be finite and > 0")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "diameter_mm", diameter)
        object.__setattr__(self, "diameter_fixed", bool(self.diameter_fixed))

    @property
    def radius_mm(self) -> float:
        """Return the circle's radius in millimetres."""
        return 0.5 * self.diameter_mm

    @property
    def plane(self) -> Plane:
        """Return the supporting plane through the circle centre."""
        return Plane(self.normal, float(-self.normal @ self.center))

    def residuals(self, points: np.ndarray) -> np.ndarray:
        """In-plane radial residual (ignores out-of-plane for the signed value)."""
        samples = np.asarray(points, dtype=np.float64)
        u, v = plane_uv_basis(self.normal)
        xy = project_plane_coordinates(samples, self.center, u, v)
        return np.linalg.norm(xy, axis=1) - self.radius_mm

    def distances(self, points: np.ndarray) -> np.ndarray:
        """Return the absolute errors from the rim after projection onto its plane."""
        return np.abs(self.residuals(points))


@dataclass
class CircleFitResult:
    """A fitted circle and the inliers and distances that describe its quality."""

    circle: Circle
    inlier_mask: np.ndarray
    n_iterations: int
    converged: bool
    threshold: float
    stats_inliers: dict
    stats_all: dict
    status: str = "ok"
    reasons: list[str] | None = None

    def __post_init__(self):
        if self.reasons is None:
            self.reasons = []

    @property
    def n_inliers(self) -> int:
        """Count the points that meet the fit's inlier limit."""
        return int(np.count_nonzero(self.inlier_mask))


def marker_circle_stats(
    points: np.ndarray,
    circle: Circle,
    inlier_mask: np.ndarray,
    *,
    n_bootstrap: int = 50,
    seed: int = 0,
    inside_frac: float = 0.7,
    ring: tuple[float, float] = (1.1, 1.5),
    min_points: int = 5,
    height_points: np.ndarray | None = None,
    slab_mm: float = 2.0,
) -> dict:
    """Center scatter and sticker height of a fitted marker circle.

    ``points`` are the points the circle was fitted on (the selection),
    ``inlier_mask`` its rim inliers. The height uses ``height_points``
    (e.g. the whole plane group: a rim selection usually holds neither the
    inside nor the outer ring) or ``points`` when omitted; only points within
    ``slab_mm`` of the circle's plane count, so other structure nearby does not.

    * ``center_sigma_mm``: bootstrap of the rim inliers (refit on the same
      plane, same diameter mode); largest in-plane std of the center. Only
      the statistical scatter of this fit — use it to spot bad fits, not as
      a measurement weight (surface errors shared by nearby points are not
      in it).
    * ``normal_offset_mm``: median height of the points inside
      ``inside_frac × R`` minus that of the ring ``ring × R`` outside the
      rim, along ``circle.normal`` (a sticker on a face is positive when the
      normal points out of the face). ``None`` with fewer than ``min_points``
      on either side. Mostly the black print, which reads high: a quality
      value; the marker point uses the silver dot (:func:`marker_dot`).
    """
    samples = np.asarray(points, dtype=np.float64)
    mask = np.asarray(inlier_mask, dtype=bool)
    u, v = plane_uv_basis(circle.normal)
    xy = project_plane_coordinates(samples, circle.center, u, v)
    rim = xy[mask]
    centers = []
    if len(rim) >= 3:
        random = np.random.default_rng(int(seed))
        for _ in range(int(n_bootstrap)):
            resampled_rim = rim[random.integers(0, len(rim), len(rim))]
            try:
                center, _ = fit_circle_2d_lsq(
                    resampled_rim, diameter_mm=circle.diameter_mm, diameter_fixed=circle.diameter_fixed
                )
            except ValueError:
                continue
            centers.append(center)
    sigma = None
    if len(centers) >= 3:
        covariance = np.cov(np.asarray(centers).T)
        sigma = float(np.sqrt(max(float(np.linalg.eigvalsh(covariance)[-1]), 0.0)))

    height_samples = samples if height_points is None else height_points
    height = sticker_height(
        height_samples, circle, inside_frac=inside_frac, ring=ring, min_points=min_points, slab_mm=slab_mm,
    )
    return {"center_sigma_mm": sigma, "n_bootstrap": len(centers), **height}


def sticker_height(
    points: np.ndarray,
    circle: Circle,
    *,
    inside_frac: float = 0.7,
    ring: tuple[float, float] = (1.1, 1.5),
    min_points: int = 5,
    slab_mm: float = 2.0,
) -> dict:
    """Height of a sticker's print (mostly the black part) above the ring around it.

    ``normal_offset_mm``, ``n_inside``, ``n_ring`` as in
    :func:`marker_circle_stats` (which calls this with its ``height_points``).
    A quality value: the marker point uses the silver dot (:func:`marker_dot`).
    """
    samples = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    u, v = plane_uv_basis(circle.normal)
    marker_radius = circle.radius_mm
    heights = (samples - circle.center) @ circle.normal
    near = np.abs(heights) <= slab_mm
    samples, heights = samples[near], heights[near]
    radial_distance = np.linalg.norm(project_plane_coordinates(samples, circle.center, u, v), axis=1)
    inside = heights[radial_distance < inside_frac * marker_radius]
    outside = heights[(radial_distance > ring[0] * marker_radius) & (radial_distance < ring[1] * marker_radius)]
    offset = None
    if len(outside) >= min_points and len(inside) >= min_points:
        offset = float(np.median(inside)) - float(np.median(outside))
    return {"normal_offset_mm": offset, "n_inside": int(len(inside)), "n_ring": int(len(outside))}


def ransac_circle(
    points: np.ndarray,
    threshold: float,
    n_iterations: int = 800,
    seed: int = 0,
    *,
    plane: Plane | None = None,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
    diameter_tol_mm: float | None = None,
) -> tuple[Circle, np.ndarray]:
    """RANSAC circle in a supporting plane (fitted if ``plane`` is None)."""
    samples, fixed = _circle_input(points, diameter_mm, diameter_fixed)

    if plane is None:
        plane = fit_plane_lsq(samples)
    u, v = plane_uv_basis(plane.normal)
    origin = -plane.d * plane.normal
    xy = project_plane_coordinates(samples, origin, u, v)

    inlier_limit = float(threshold)
    diameter_tolerance = float(2.0 * inlier_limit if diameter_tol_mm is None else diameter_tol_mm)
    fixed_diameter = None if diameter_mm is None else float(diameter_mm)
    random = np.random.default_rng(int(seed))
    best_count = -1
    best: Circle | None = None
    best_mask = np.zeros(len(samples), dtype=bool)

    for _ in range(max(1, int(n_iterations))):
        sample_rows = sample_indices(len(samples), 3, random)
        candidate = _circle_hypothesis(samples[sample_rows], plane, fixed, fixed_diameter, diameter_tolerance)
        if candidate is None:
            continue
        # Combined residual: radial + out-of-plane
        radial = candidate.distances(samples)
        plane_distances = plane.distances(samples)
        mask = (radial <= inlier_limit) & (plane_distances <= inlier_limit)
        count = int(np.count_nonzero(mask))
        if count > best_count:
            best_count = count
            best = candidate
            best_mask = mask

    if best is None:
        center_xy, radius = fit_circle_2d_lsq(
            xy, diameter_mm=diameter_mm, diameter_fixed=fixed
        )
        center = origin + center_xy[0] * u + center_xy[1] * v
        best = Circle(
            center=center,
            normal=plane.normal,
            diameter_mm=2.0 * radius if not fixed else float(fixed_diameter),
            diameter_fixed=fixed,
        )
        radial = best.distances(samples)
        plane_distances = plane.distances(samples)
        best_mask = (radial <= inlier_limit) & (plane_distances <= inlier_limit)

    return best, best_mask


@dataclass(frozen=True)
class _CircleFitOptions:
    """Hold the plane, diameter constraint and limits for a single refinement."""

    plane: Plane
    diameter_mm: float | None
    diameter_fixed: bool
    threshold: float | None
    sigma_factor: float
    max_iterations: int
    seed: int


def robust_fit_circle(
    points: np.ndarray,
    threshold: float | None = None,
    sigma_factor: float = 3.0,
    max_iterations: int = 40,
    *,
    init: Circle | None = None,
    plane: Plane | None = None,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
    ransac_iterations: int = 600,
    seed: int = 0,
    min_inlier_fraction: float = 0.05,
) -> CircleFitResult:
    """Fit a circle on a locked supporting plane (2D center ± free diameter).

    ``plane`` (or ``init.plane`` / a one-shot robust plane fit) is fixed for
    the whole refine; the center is always ``origin + u·c_u + v·c_v`` on that
    plane.
    """
    samples, fixed = _circle_input(points, diameter_mm, diameter_fixed)

    if plane is None:
        if init is not None:
            plane = init.plane
        else:
            plane_fit = robust_fit_plane(samples, options=PlaneFitOptions(threshold=threshold, seed=seed))
            plane = plane_fit.plane

    options = _CircleFitOptions(plane, diameter_mm, fixed, threshold, sigma_factor, max_iterations, seed)
    if init is None:
        starting_circle, starting_inliers = ransac_circle(
            samples, 1.0 if options.threshold is None else float(options.threshold),
            n_iterations=ransac_iterations, seed=options.seed, plane=options.plane,
            diameter_mm=options.diameter_mm, diameter_fixed=options.diameter_fixed,
        )
        starting_iterations = ransac_iterations
    else:
        starting_circle = _project_circle_seed(init, options)
        starting_inliers = np.ones(len(samples), dtype=bool)
        starting_iterations = 0
    circle, mask, fit_limit, converged, status, reasons = _refine_circle_on_plane(
        samples, starting_circle, starting_inliers, options,
    )
    inlier_fraction = float(np.count_nonzero(mask)) / float(len(samples))
    if inlier_fraction < float(min_inlier_fraction):
        reasons.append("low_inlier_fraction")
        status = "suspect" if status == "ok" else status

    residuals = circle.residuals(samples)
    inlier_residuals = residuals[mask] if np.any(mask) else residuals[:0]
    return CircleFitResult(
        circle=circle,
        inlier_mask=mask,
        n_iterations=starting_iterations + int(max_iterations),
        converged=converged,
        threshold=float(fit_limit),
        stats_inliers=residual_stats(inlier_residuals),
        stats_all=residual_stats(residuals),
        status=status,
        reasons=reasons,
    )


def _project_circle_seed(initial: Circle, options: _CircleFitOptions) -> Circle:
    """Place the supplied centre and diameter on the supporting plane."""
    plane = options.plane
    center = np.asarray(initial.center, dtype=np.float64).reshape(3)
    center = center - plane.signed_distances(center.reshape(1, 3))[0] * plane.normal
    diameter = options.diameter_mm if options.diameter_fixed and options.diameter_mm is not None else initial.diameter_mm
    return Circle(center=center, normal=plane.normal, diameter_mm=float(diameter), diameter_fixed=options.diameter_fixed)


def _circle_input(points, diameter_mm, diameter_fixed):
    """Validate the points and the optional fixed diameter before fitting."""
    samples = np.asarray(points, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(samples) < 3:
        raise ValueError("need at least 3 points")
    fixed = bool(diameter_fixed)
    if fixed and (diameter_mm is None or float(diameter_mm) <= 0):
        raise ValueError("diameter_fixed requires diameter_mm > 0")
    return samples, fixed


def _circle_hypothesis(sample, plane, fixed, fixed_diameter, diameter_tolerance):
    """Project a three-point hypothesis onto the supporting plane if it fits."""
    circle = circle_from_three_points(*sample)
    if circle is None:
        return None
    center, normal, radius = circle
    if abs(float(normal @ plane.normal)) < 0.85:
        return None
    diameter = 2.0 * radius
    if fixed:
        assert fixed_diameter is not None
        if abs(diameter - fixed_diameter) > diameter_tolerance:
            return None
        diameter = fixed_diameter
    center = center - plane.signed_distances(center.reshape(1, 3))[0] * plane.normal
    return Circle(center=center, normal=plane.normal, diameter_mm=diameter, diameter_fixed=fixed)


def _refine_circle_on_plane(samples, circle, mask, options: _CircleFitOptions):
    """Improve the circle and tighten the seed's inlier set."""
    reasons = []
    status = "ok"
    fit_limit = float(options.threshold) if options.threshold is not None else None
    converged = False
    plane = options.plane
    u, v = plane_uv_basis(plane.normal)
    origin = -plane.d * plane.normal

    for iteration in range(int(options.max_iterations)):
        if int(np.count_nonzero(mask)) < 3:
            reasons.append("too_few_inliers")
            status = "fail"
            break
        inliers = samples[mask]
        xy = project_plane_coordinates(inliers, origin, u, v)
        try:
            center_xy, radius = fit_circle_2d_lsq(
                xy, diameter_mm=options.diameter_mm, diameter_fixed=options.diameter_fixed
            )
        except ValueError:
            reasons.append("circle_fit_failed")
            status = "fail"
            break
        center = origin + center_xy[0] * u + center_xy[1] * v
        circle = Circle(
            center=center,
            normal=plane.normal,
            diameter_mm=2.0 * radius,
            diameter_fixed=options.diameter_fixed,
        )
        radial = circle.residuals(samples)
        plane_distances = plane.signed_distances(samples)
        # Use radial residual for adaptive threshold; gate with plane distance.
        if fit_limit is None:
            mad = mad_sigma(radial[mask] if np.any(mask) else radial, seed=options.seed + iteration)
            if not np.isfinite(mad) or mad <= 0:
                mad = float(np.median(np.abs(radial))) + 1e-9
            inlier_limit = float(options.sigma_factor * mad)
        else:
            inlier_limit = float(fit_limit)
        new_mask = (np.abs(radial) <= inlier_limit) & (np.abs(plane_distances) <= inlier_limit)
        if np.array_equal(new_mask, mask):
            converged = True
            mask = new_mask
            fit_limit = inlier_limit
            break
        mask = new_mask
        fit_limit = inlier_limit
    else:
        fit_limit = float(fit_limit if fit_limit is not None else 1.0)

    if fit_limit is None:
        fit_limit = 1.0
    return circle, mask, fit_limit, converged, status, reasons


RIM_SEED_BANDS_MM = (6.0, 3.0, 1.5)


RIM_FINISH_BAND_MM = 1.5
