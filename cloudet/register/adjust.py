"""Joint adjustment of scan poses from marker observations and ICP edges.

Unknowns: a rigid correction per enabled, non-fixed scan (6) and the position
of every used marker (3). Fixed scans define the frame and get the identity.

Observations:

* **markers** — scan ``s`` measured marker ``m`` at ``x`` (scan's exported
  frame): ``T_s @ x - X_m = 0`` with weight ``1 / sigma**2`` per coordinate.
  A sticker with a ``normal`` and ``sigma_n_mm`` / ``sigma_t_mm`` is weighted
  by the covariance ``sigma_n² n nᵀ + sigma_t² (I − n nᵀ)`` (``n`` turned
  with its scan): good along its face normal, poorer in the face. Its two
  parts are variance classes of their own, ``markers:<kind>:normal`` and
  ``markers:<kind>:tangent``.
* **photogrammetry** — point ``p`` (photogrammetry frame) is sticker ``m``:
  ``s R p + t - X_m = 0``. The similarity ``(R, t, s)`` from the
  photogrammetry frame to the common one is unknown too (7, or 6 with the
  scale held at 1). The points are weighted together by the inverse of one
  covariance matrix over all of them (block-diagonal for independent points; correlated
  photogrammetry errors fit the same form). Variance class ``photogrammetry``.
* **edges** — ICP between ``source`` and ``target`` gave ``T_ij`` with
  ``T_ij @ x_source ≈ x_target`` (exported frames) and a 6×6 information
  matrix on a correction of the source relative to the target. Residual
  ``log(T_i @ inv(T_ij) @ inv(T_j))``.

Everything is solved about a common ``origin`` (default: centroid of the
inputs) so coordinates of a few thousand mm do not mix rotation and
translation badly. Results are returned in the exported frame:
``x_registered = transforms[s] @ x_exported``.

Diagnostics report per-class normalized residuals and variance
factors (optionally re-weighted by variance component estimation), with one
class per marker class (cones ``markers``, stickers ``markers:sticker``, …)
and one for the edges; per-scan
posterior uncertainty at the scan's center (weak directions) and the number of
links from a fixed scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from cloudet.data.markers import MarkerSet
from cloudet.data.scans import ScanSet
from cloudet.register.adjustment_observations import marker_class_key
from cloudet.register.adjustment_problem import prepare_adjustment
from cloudet.register.adjustment_projection import report_adjustment
from cloudet.register.adjustment_diagnostics import (
    Adjustment,
    ClassStats,
    EdgeResidual,
    ObservationResidual,
    OutlierTest,
    PhotoResidual,
    PhotoResult,
    ScanDiagnostics,
)
from cloudet.register.adjustment_solver import solve_adjustment
from cloudet.register.adjustment_types import (
    AdjustmentCancelled,
    PairEdge,
    PhotoObservations,
    UndeterminedScans,
)


__all__ = [
    "Adjustment",
    "AdjustOptions",
    "ClassStats",
    "EdgeResidual",
    "ObservationResidual",
    "OutlierTest",
    "PairEdge",
    "PhotoObservations",
    "PhotoResidual",
    "PhotoResult",
    "ScanDiagnostics",
    "UndeterminedScans",
    "adjust",
    "marker_class_key",
    "point_to_plane_information",
]


def point_to_plane_information(
    points,
    normals,
    sigma_mm: float,
    origin=(0.0, 0.0, 0.0),
) -> np.ndarray:
    """6×6 information of point-to-plane correspondences about ``origin``.

    Row per correspondence ``[((p - o) × n)^T, n^T] / sigma``: only the normal
    direction is constrained. ``points`` are the (aligned) source points,
    ``normals`` the target normals. Correlated neighbours make this
    over-confident; thin the points (e.g. voxel) before calling.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(origin, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    if P.shape != N.shape:
        raise ValueError("points and normals must have the same shape")
    if not (np.isfinite(sigma_mm) and sigma_mm > 0):
        raise ValueError("sigma_mm must be a positive number")
    J = np.hstack([np.cross(P, N), N])
    return (J.T @ J) / float(sigma_mm) ** 2


@dataclass(frozen=True)
class AdjustOptions:
    """Choose the datum, starting values, and weights for the adjustment.

    ``fixed_variance`` keeps the weights of the specified classes and their
    subclasses unchanged during variance component estimation. The
    ``initial_weights`` and ``initial_transforms`` can warm-start a solve.
    A photogrammetry datum requires fixed scale and uses the survey frame
    in place of a fixed scan. It solves near the exported scan frames and
    projects poses, markers and covariance back into the survey frame.
    """

    default_sigma_mm: float | None = None
    centers: Mapping[str, Sequence[float]] | None = None
    origin: Sequence[float] | None = None
    variance_components: bool = False
    fixed_variance: Sequence[str] = ()
    photogrammetry_datum: bool = False
    initial_weights: Mapping[str, float] | None = None
    initial_transforms: Mapping[str, np.ndarray] | None = None
    cone_position_shifts: bool = False
    shift_positions: Sequence[str] | None = None
    max_iterations: int = 50
    tol: float = 1e-9


def adjust(
    scans: ScanSet,
    markers: MarkerSet | None = None,
    edges: Sequence[PairEdge] = (),
    *,
    photogrammetry: PhotoObservations | None = None,
    options: AdjustOptions = AdjustOptions(),
    cancelled=None,
) -> Adjustment:
    """Solve poses and marker positions and report covariance and residual tests.

    Use enabled scans and the observations that link them. Report unmatched
    survey points in ``PhotoResult.unused`` and refuse an undetermined network.
    """
    if cancelled is not None and cancelled():
        raise AdjustmentCancelled
    problem = prepare_adjustment(
        scans, markers, edges, default_sigma_mm=options.default_sigma_mm, centers=options.centers, origin=options.origin,
        variance_components=options.variance_components, fixed_variance=options.fixed_variance,
        photogrammetry=photogrammetry, photogrammetry_datum=options.photogrammetry_datum,
        initial_weights=options.initial_weights, initial_transforms=options.initial_transforms,
        cone_position_shifts=options.cone_position_shifts, shift_positions=options.shift_positions,
    )
    cone_shifts = problem.solution.cone_shift_columns
    try:
        fit = solve_adjustment(
            problem.observations, problem.solution, problem.class_keys, problem.held_classes,
            variance_components=options.variance_components, max_iterations=options.max_iterations, tol=options.tol,
            names=problem.unknown_names, vce_rounds=60 if cone_shifts else 20,
            vce_tol=1e-6 if cone_shifts else 1e-3, cancelled=cancelled,
        )
    except UndeterminedScans as error:
        position_of = problem.solution.position_of
        unlinked = [scan for scan in problem.scans if position_of[scan] in error.scans]
        raise UndeterminedScans(str(error), unlinked) from error
    if cancelled is not None and cancelled():
        raise AdjustmentCancelled
    return report_adjustment(problem, scans, fit)
