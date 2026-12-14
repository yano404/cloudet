"""Project a solved adjustment to its output frame and report its uncertainty."""

from dataclasses import replace

import numpy as np

from cloudet.core.pose_uncertainty import largest_point_sigma
from cloudet.core.se3 import inverse_transform, pose_from_shifted_frames, so3_log, transform_point
from cloudet.register.adjustment_diagnostics import Adjustment, ScanDiagnostics
from cloudet.register.adjustment_problem import AdjustmentProblem
from cloudet.register.observation_linearization import PHOTO, quick_tests
from cloudet.register.photogrammetry_model import PhotogrammetryObservations


def report_adjustment(problem: AdjustmentProblem, scans, fit) -> Adjustment:
    """Return poses, residuals and covariance in the stated reference frame."""
    iterations, pose_converged, stats, Ninv, vce_status = fit
    sol = problem.solution
    sol.Ninv = Ninv
    observations = problem.observations
    _free, marker_names, _extra_names = problem.unknown_names
    scan_col, marker_col = sol.scan_col, sol.marker_col
    origin = sol.o
    n = problem.size_without_cone_shifts
    total_chi = sum(s.chi2 for s in stats.values())
    total_red = sum(s.redundancy for s in stats.values())
    sigma0_sq = total_chi / total_red if total_red > 1e-9 else None
    transforms, scan_diag = _reported_poses(problem, Ninv)
    marker_xyz = {m: sol.X[m] + origin for m in marker_names}

    datum = _datum_motion(observations, origin)
    rotation = np.eye(3) if datum is None else datum[:3, :3]
    to_result_frame = np.eye(4) if datum is None else inverse_transform(datum)
    reports = _observation_reports(observations, sol, Ninv, rotation)
    photo_cross, photo_names, photo_cov = _photo_cross(observations, sol, Ninv)
    shifts = _cone_shift_statistics(sol, scans)
    # The leading block of the joint inverse is the covariance after marginalising b.
    Ninv = Ninv[:n, :n]
    photo_cross = photo_cross[:n]
    if datum is not None:
        if photo_cross.size:
            photo_cross = _turned_rows(photo_cross, rotation, scan_col, marker_col)
        transforms = {s: to_result_frame @ Ts for s, Ts in transforms.items()}
        marker_xyz = {m: transform_point(to_result_frame, xm) for m, xm in marker_xyz.items()}
        scan_diag = {s: replace(d, translation_weak_direction=rotation.T @ d.translation_weak_direction)
                     for s, d in scan_diag.items()}
        Ninv = _turned_covariance(Ninv, rotation, scan_col, marker_col)

    return Adjustment(
        transforms=transforms,
        markers=marker_xyz,
        origin=transform_point(to_result_frame, origin),
        iterations=iterations,
        converged=pose_converged and vce_status != "iteration limit",
        pose_converged=pose_converged,
        vce_status=vce_status,
        sigma0_sq=sigma0_sq,
        classes={c: st for c, st in stats.items() if st.count > 0},  # only the kinds observed
        scans=scan_diag,
        edges=reports["edges"],
        observations=reports["observations"],
        photogrammetry=reports["photogrammetry"],
        covariance=Ninv,
        scan_columns=dict(scan_col),
        marker_columns=dict(marker_col),
        solution=sol,
        kinds=observations,
        photo_cross=photo_cross,
        photo_names=photo_names,
        photo_covariance=photo_cov,
        cone_shifts=shifts,
        device_positions=scans.position_bindings(),
    )


def _reported_poses(problem, covariance):
    """Move the solved poses out of the shifted frame before reporting their uncertainty."""
    solution = problem.solution
    transforms = {scan: pose_from_shifted_frames(solution.T[scan], solution.o) for scan in problem.scans}
    diagnostics = {
        scan: _scan_diagnostics(
            scan, pose, problem.centers.get(scan), solution.o, solution.scan_col, covariance,
            solution.position_of[scan] in problem.fixed_poses, problem.hops[scan],
        )
        for scan, pose in transforms.items()
    }
    return transforms, diagnostics


def _datum_motion(observations, origin):
    """Return the datum transform from its frame into the solving frame."""
    for observation in observations:
        datum_motion = getattr(observation, "datum_motion", None)
        if datum_motion is not None and (motion := datum_motion(origin)) is not None:
            return motion
    return None


def _observation_reports(observations, solution, covariance, rotation):
    """Evaluate residuals and tests in the frame of the reported solution."""
    reports = {
        "observations": [], "edges": [], "photogrammetry": None,
        "normals": [normal for observation in observations for normal in observation.normals(solution)],
    }
    for observation in observations:
        linearization = observation.linearize(solution) if observation.classes() else None
        tests = quick_tests(linearization, covariance) if linearization is not None else []
        observation.report(solution, tests, rotation, reports)
    return reports


def _cone_shift_statistics(sol, scans):
    if not sol.cone_shift_columns:
        return {}
    # Load the statistical distribution only when testing the fitted cone shifts.
    from scipy.stats import chi2

    result = {}
    for p, col in sol.cone_shift_columns.items():
        b = sol.cone_shifts[p]
        cov = sol.Ninv[col:col + 3, col:col + 3].copy()
        magnitude = float(np.linalg.norm(b))
        sigma = float(np.sqrt(max(0.0, b @ cov @ b)) / magnitude) if magnitude else None
        result[p] = {"position": scans.position_name(scans.get(p).position_key) or p, "scans": [s for s, rep in sol.position_of.items() if rep == p],
                     "b_mm": b.tolist(), "covariance_mm2": cov.tolist(), "magnitude_mm": magnitude,
                     "direction_sigma_mm": sigma, "p": float(chi2.sf(b @ np.linalg.solve(cov, b), 3))}
    return result


def _photo_cross(observations, sol, Ninv):
    """Cov(unknowns, the photogrammetry points as given): the solution moves with a point y as
    dx/dy = −N⁻¹ Jᵀ W ∂r/∂y, ∂r/∂y = s R per point; with W = scale (s² R C Rᵀ)⁻¹ and the points'
    covariance C / scale (as weighted), dx/dy · C/scale = −N⁻¹ Jᵀ blockdiag(R / s). Returns (n × 3k, the
    points' names, their covariance as weighted)."""
    ob = next((o for o in observations if isinstance(o, PhotogrammetryObservations) and o.k), None)
    if ob is None or not Ninv.size:
        return np.zeros((0, 0)), (), np.zeros((0, 0))
    lin = ob.linearize(sol)
    M = np.kron(np.eye(ob.k), ob.R / ob.s)
    cross = -Ninv[:, lin.cols] @ lin.J.T @ M
    return cross, tuple(ob.names), ob.C / sol.scale[PHOTO]


def _turned_rows(X, Rg, scan_col, marker_col):
    """``X``'s rows of each scan's twist and each marker's correction turned by Rgᵀ (as the covariance)."""
    A = np.zeros((X.shape[0], X.shape[0]))
    for c in scan_col.values():
        A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
    for c in marker_col.values():
        A[c : c + 3, c : c + 3] = Rg.T
    return A @ X


def _scan_diagnostics(scan, transform, centre, origin, scan_columns, covariance, fixed: bool, hops: int) -> ScanDiagnostics:
    """Summarize how far the scan moved and its weakest directions at the centre."""
    centre = np.asarray(origin if centre is None else centre, dtype=np.float64)
    placed_centre = transform_point(transform, centre)
    rotation = float(np.linalg.norm(so3_log(transform[:3, :3])))
    translation_sigma, direction, rotation_sigma = 0.0, np.zeros(3), 0.0
    if scan in scan_columns:
        column = scan_columns[scan]
        block = covariance[column : column + 6, column : column + 6]
        translation_sigma, direction = largest_point_sigma(block, placed_centre, origin)
        rotation_variances = np.linalg.eigvalsh(block[:3, :3])
        rotation_sigma = float(np.sqrt(max(rotation_variances[-1], 0.0)))
    return ScanDiagnostics(scan=scan, fixed=fixed, hops=hops, center=centre,
                           displacement=placed_centre - centre, rotation_rad=rotation,
                           translation_std_max_mm=translation_sigma, translation_weak_direction=direction,
                           rotation_std_max_rad=rotation_sigma)


def _turned_covariance(Ninv, Rg, scan_col, marker_col):
    """The covariance with each scan's twist and each marker's correction turned by Rgᵀ."""
    A = np.zeros(Ninv.shape)
    for c in scan_col.values():
        A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
    for c in marker_col.values():
        A[c : c + 3, c : c + 3] = Rg.T
    return A @ Ninv @ A.T
