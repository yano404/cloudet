"""Adjustment solver."""

from __future__ import annotations

import numpy as np

from cloudet.core.se3 import twist_retract
from cloudet.register.adjustment_diagnostics import ClassStats
from cloudet.register.adjustment_problem import AdjustmentProblem
from cloudet.register.adjustment_types import AdjustOptions, AdjustmentCancelled, UndeterminedScans


_SINGULAR_REL = 1e-12


# Additional VCE rounds and tighter tolerance when cone shifts are estimated.
_CONE_SHIFT_VCE_ROUNDS = 60
_CONE_SHIFT_VCE_TOL = 1e-6
# VCE rounds and tolerance for a solve with fixed cone positions.
_VCE_ROUNDS = 20
_VCE_TOL = 1e-3


def solve_adjustment(problem: AdjustmentProblem, options: AdjustOptions, *, cancelled=None):
    """Refine the prepared poses, then report convergence, weights and covariance."""
    solution = problem.solution
    observations = problem.observations
    class_keys = problem.class_keys
    unknown_names = problem.unknown_names
    held_classes = problem.held_classes
    estimates_cone_shifts = bool(solution.cone_shift_columns)
    vce_rounds = _CONE_SHIFT_VCE_ROUNDS if estimates_cone_shifts else _VCE_ROUNDS
    vce_tolerance = _CONE_SHIFT_VCE_TOL if estimates_cone_shifts else _VCE_TOL
    unknown_count = solution.n
    counts = {observation_class: 0 for observation_class in class_keys}
    degrees_of_freedom = {observation_class: 0 for observation_class in class_keys}
    for observation in observations:
        for observation_class, count, dof in observation.classes():
            counts[observation_class] += count
            degrees_of_freedom[observation_class] += dof
    iterations, converged = 0, False
    stats: dict[str, ClassStats] = {}
    normal_inverse = np.zeros((unknown_count, unknown_count))
    pose_columns = {scan: solution.scan_col[scan] for scan in unknown_names[0]}
    shared_positions = {scan: position for scan, position in solution.position_of.items() if scan != position}
    rounds = vce_rounds if options.variance_components else 1
    vce_status = "not requested"
    for round_index in range(rounds):
        converged = unknown_count == 0
        for _ in range(options.max_iterations if unknown_count else 0):
            if cancelled is not None and cancelled():
                raise AdjustmentCancelled
            iterations += 1
            normal_matrix, normal_rhs, _, _ = _normal_equations(unknown_count, observations, solution)
            if iterations == 1:  # Rescaling observation classes preserves structural rank.
                _check_singular(normal_matrix, *unknown_names)
            increment = np.linalg.solve(normal_matrix, -normal_rhs)
            _apply_adjustment_step(solution, pose_columns, shared_positions, observations, increment)
            if float(np.max(np.abs(increment))) < options.tol:
                converged = True
                break

        if cancelled is not None and cancelled():
            raise AdjustmentCancelled
        normal_matrix, _, class_normal_matrices, class_chi2 = _normal_equations(
            unknown_count, observations, solution,
        )
        normal_inverse = np.linalg.inv(normal_matrix) if unknown_count else np.zeros((0, 0))
        variance_factors = {}
        for observation_class in class_keys:
            class_dof = degrees_of_freedom[observation_class]
            redundancy = class_dof - float(np.trace(
                normal_inverse @ class_normal_matrices[observation_class],
            )) if unknown_count else float(class_dof)
            chi2 = class_chi2[observation_class]
            weight_scale = solution.scale[observation_class]
            factor = chi2 / redundancy if redundancy > 1e-9 else None
            variance_factors[observation_class] = factor
            stats[observation_class] = ClassStats(
                count=counts[observation_class], dof=class_dof, chi2=chi2, redundancy=redundancy,
                variance_factor=None if factor is None else factor / weight_scale, weight_scale=weight_scale,
            )
        if not options.variance_components:
            break
        if not converged:
            vce_status = "pose did not converge"
            break
        update = {key: factor for key, factor in variance_factors.items()
                  if key not in held_classes and factor is not None and np.isfinite(factor) and factor > 0
                  and stats[key].redundancy > 0.5}
        if all(abs(factor - 1.0) <= vce_tolerance for factor in update.values()):
            vce_status = "converged"
            break
        if round_index == rounds - 1:
            vce_status = "iteration limit"
            break
        for key, factor in update.items():
            solution.scale[key] /= factor
    return iterations, converged, stats, normal_inverse, vce_status


def _apply_adjustment_step(solution, pose_columns, shared_positions, observations, increment):
    """Update free poses and propagate each position pose to its member scans."""
    poses = solution.T
    markers = solution.X
    for scan, column in pose_columns.items():
        poses[scan] = twist_retract(increment[column:column + 6]) @ poses[scan]
    poses.update({scan: poses[position] for scan, position in shared_positions.items()})
    for position, column in solution.cone_shift_columns.items():
        solution.cone_shifts[position] += increment[column:column + 3]
    for marker, column in solution.marker_col.items():
        markers[marker] = markers[marker] + increment[column:column + 3]
    for observation in observations:
        observation.update(increment)


def _normal_equations(unknown_count, observations, solution):
    """Assemble the normal equations and each observation class's contributions and χ²."""
    normal_matrix = np.zeros((unknown_count, unknown_count))
    normal_rhs = np.zeros(unknown_count)
    class_normal_matrices = {key: np.zeros((unknown_count, unknown_count)) for key in solution.scale}
    class_chi2 = {observation_class: 0.0 for observation_class in solution.scale}
    for observation in observations:
        if not observation.classes():
            continue
        linearization = observation.linearize(solution)
        if not linearization.cols:
            for observation_class, weights in linearization.weights:
                class_chi2[observation_class] += float(linearization.r @ weights @ linearization.r)
            continue
        column_block = np.ix_(linearization.cols, linearization.cols)
        for observation_class, weights in linearization.weights:
            weighted_transpose = linearization.J.T @ weights
            normal_block = weighted_transpose @ linearization.J
            normal_matrix[column_block] += normal_block
            class_normal_matrices[observation_class][column_block] += normal_block
            normal_rhs[linearization.cols] += weighted_transpose @ linearization.r
            class_chi2[observation_class] += float(linearization.r @ weights @ linearization.r)
    return normal_matrix, normal_rhs, class_normal_matrices, class_chi2


def _check_singular(normal_matrix, free_scans, marker_names, extra_names=()):
    """Identify unobserved columns and check the weakest normalized direction."""
    if normal_matrix.size == 0:
        return
    diagonal = np.diag(normal_matrix)
    names = [f"{scan}[{axis}]" for scan in free_scans for axis in ("rx", "ry", "rz", "tx", "ty", "tz")]
    names += [f"marker {marker}[{axis}]" for marker in marker_names for axis in "xyz"]
    names += list(extra_names)
    unobserved_columns = np.flatnonzero(diagonal <= 0)
    if unobserved_columns.size:
        message = f"unknowns with no observation: {', '.join(names[i] for i in unobserved_columns)}"
        weak = list(dict.fromkeys(free_scans[i // 6] for i in unobserved_columns if i < 6 * len(free_scans)))
        if weak:
            raise UndeterminedScans(message, weak)
        raise ValueError(message)
    scales = 1.0 / np.sqrt(diagonal)
    scaled_normal = normal_matrix * scales[:, None] * scales[None, :]
    eigenvalues, directions = np.linalg.eigh(scaled_normal)
    if eigenvalues[0] < _SINGULAR_REL * eigenvalues[-1]:
        null = np.abs(directions[:, 0])
        weak_columns = np.flatnonzero(null > 0.3 * null.max())
        message = ("the data leave some unknowns undetermined (e.g. a scan linked only by "
                   "collinear markers or by parallel planes): " + ", ".join(names[i] for i in weak_columns))
        weak = list(dict.fromkeys(free_scans[i // 6] for i in weak_columns if i < 6 * len(free_scans)))
        if weak:
            raise UndeterminedScans(message, weak)
        raise ValueError(message)
