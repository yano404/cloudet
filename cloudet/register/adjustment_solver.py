"""Adjustment solver."""

from __future__ import annotations

import numpy as np
from cloudet.core.se3 import twist_retract
from cloudet.register.adjustment_diagnostics import (ClassStats)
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
    sol = problem.solution
    observations = problem.observations
    class_keys = problem.class_keys
    names = problem.unknown_names
    held = problem.held_classes
    shifts = bool(sol.cone_shift_columns)
    vce_rounds = _CONE_SHIFT_VCE_ROUNDS if shifts else _VCE_ROUNDS
    vce_tol = _CONE_SHIFT_VCE_TOL if shifts else _VCE_TOL
    n = sol.n
    counts = {c: 0 for c in class_keys}
    dofs = {c: 0 for c in class_keys}
    for ob in observations:
        for c, count, dof in ob.classes():
            counts[c] += count
            dofs[c] += dof
    iterations, converged = 0, False
    stats: dict[str, ClassStats] = {}
    Ninv = np.zeros((n, n))
    poses = {s: sol.scan_col[s] for s in names[0]}
    aliases = {s: p for s, p in sol.position_of.items() if s != p}
    rounds = vce_rounds if options.variance_components else 1
    vce_status = "not requested"
    for round_index in range(rounds):
        converged = n == 0
        for _ in range(options.max_iterations if n else 0):
            if cancelled is not None and cancelled():
                raise AdjustmentCancelled
            iterations += 1
            N, b, _, _ = _normal_equations(n, observations, sol)
            if iterations == 1:  # the structure, not the weights, decides it: scaling the classes keeps it
                _check_singular(N, *names)
            delta = np.linalg.solve(N, -b)
            _apply_adjustment_step(sol, poses, aliases, observations, delta)
            if float(np.max(np.abs(delta))) < options.tol:
                converged = True
                break

        if cancelled is not None and cancelled():
            raise AdjustmentCancelled
        N, b, Nc, chi = _normal_equations(n, observations, sol)
        Ninv = np.linalg.inv(N) if n else np.zeros((0, 0))
        factors = {}
        for c in class_keys:
            red = dofs[c] - float(np.trace(Ninv @ Nc[c])) if n else float(dofs[c])
            factor = chi[c] / red if red > 1e-9 else None
            factors[c] = factor
            stats[c] = ClassStats(count=counts[c], dof=dofs[c], chi2=chi[c], redundancy=red,
                                  variance_factor=None if factor is None else factor / sol.scale[c],
                                  weight_scale=sol.scale[c])
        if not options.variance_components:
            break
        if not converged:
            vce_status = "pose did not converge"
            break
        update = {key: factor for key, factor in factors.items()
                  if key not in held and factor is not None and np.isfinite(factor) and factor > 0
                  and stats[key].redundancy > 0.5}
        if all(abs(factor - 1.0) <= vce_tol for factor in update.values()):
            vce_status = "converged"
            break
        if round_index == rounds - 1:
            vce_status = "iteration limit"
            break
        for key, factor in update.items():
            sol.scale[key] /= factor
    return iterations, converged, stats, Ninv, vce_status


def _apply_adjustment_step(solution, pose_columns, shared_positions, observations, delta):
    """Update free poses and propagate each position pose to its member scans."""
    poses = solution.T
    markers = solution.X
    for scan, column in pose_columns.items():
        poses[scan] = twist_retract(delta[column:column + 6]) @ poses[scan]
    poses.update({scan: poses[position] for scan, position in shared_positions.items()})
    for position, column in solution.cone_shift_columns.items():
        solution.cone_shifts[position] += delta[column:column + 3]
    for marker, column in solution.marker_col.items():
        markers[marker] = markers[marker] + delta[column:column + 3]
    for observation in observations:
        observation.update(delta)


def _normal_equations(n, observations, sol):
    """N, b, N per class and χ² per class at the solution ``sol``, from every observation's
    :meth:`~cloudet.register.adjustment_observations.MarkerObservation.linearize`."""
    N = np.zeros((n, n))
    b = np.zeros(n)
    Nc = {c: np.zeros((n, n)) for c in sol.scale}
    chi = {c: 0.0 for c in sol.scale}
    for ob in observations:
        if not ob.classes():
            continue
        lin = ob.linearize(sol)
        if not lin.cols:
            for cls, W in lin.weights:
                chi[cls] += float(lin.r @ W @ lin.r)
            continue
        ix = np.ix_(lin.cols, lin.cols)
        for cls, W in lin.weights:
            JW = lin.J.T @ W
            blk = JW @ lin.J
            N[ix] += blk
            Nc[cls][ix] += blk
            b[lin.cols] += JW @ lin.r
            chi[cls] += float(lin.r @ W @ lin.r)
    return N, b, Nc, chi


def _check_singular(N, free, marker_names, extra_names=()):
    if N.size == 0:
        return
    d = np.diag(N)
    names = [f"{s}[{k}]" for s in free for k in ("rx", "ry", "rz", "tx", "ty", "tz")]
    names += [f"marker {m}[{k}]" for m in marker_names for k in "xyz"]
    names += list(extra_names)
    zero = np.flatnonzero(d <= 0)
    if zero.size:
        message = f"unknowns with no observation: {', '.join(names[i] for i in zero)}"
        weak = list(dict.fromkeys(free[i // 6] for i in zero if i < 6 * len(free)))
        if weak:
            raise UndeterminedScans(message, weak)
        raise ValueError(message)
    D = 1.0 / np.sqrt(d)
    Ns = N * D[:, None] * D[None, :]
    w, v = np.linalg.eigh(Ns)
    if w[0] < _SINGULAR_REL * w[-1]:
        null = np.abs(v[:, 0])
        idx = np.flatnonzero(null > 0.3 * null.max())
        message = ("the data leave some unknowns undetermined (e.g. a scan linked only by "
                   "collinear markers or by parallel planes): " + ", ".join(names[i] for i in idx))
        weak = list(dict.fromkeys(free[i // 6] for i in idx if i < 6 * len(free)))
        if weak:
            raise UndeterminedScans(message, weak)
        raise ValueError(message)
