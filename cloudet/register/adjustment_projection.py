"""Project a solved adjustment to its output frame and report its uncertainty."""

from dataclasses import replace

import numpy as np

from cloudet.core.se3 import inverse_transform, pose_from_shifted_frames, skew, so3_log, transform_point
from cloudet.register import adjustment_observations as obs_mod
from cloudet.register.adjustment_diagnostics import Adjustment, ScanDiagnostics
from cloudet.register.adjustment_problem import AdjustmentProblem


def report_adjustment(problem: AdjustmentProblem, scans, fit) -> Adjustment:
    """Return poses, residuals and covariance in the stated reference frame."""
    iterations, pose_converged, stats, Ninv, vce_status = fit
    sol = problem.solution
    sol.Ninv = Ninv
    enabled, fixed_poses = problem.scans, problem.fixed_poses
    observations = problem.observations
    _free, marker_names, _extra_names = problem.unknown_names
    centers_xyz, hops = problem.centers, problem.hops
    position_of = sol.position_of
    scan_col, marker_col = sol.scan_col, sol.marker_col
    origin = sol.o
    n = problem.size_without_cone_shifts
    total_chi = sum(s.chi2 for s in stats.values())
    total_red = sum(s.redundancy for s in stats.values())
    sigma0_sq = total_chi / total_red if total_red > 1e-9 else float("nan")
    transforms = {s: pose_from_shifted_frames(sol.T[s], origin) for s in enabled}
    marker_xyz = {m: sol.X[m] + origin for m in marker_names}
    scan_diag = {s: _scan_diagnostics(s, transforms[s], centers_xyz.get(s), origin, scan_col, Ninv,
                                     position_of[s] in fixed_poses, hops[s])
                 for s in enabled}

    # the photogrammetry frame: solved with the similarity held at G (photogrammetry → solving frame);
    # every result is moved by G⁻¹ (a rotation of the covariance about the moved origin)
    G = next((g for g in (getattr(ob, "datum_motion", lambda _origin: None)(origin) for ob in observations) if g is not None),
             None)
    Rg = np.eye(3) if G is None else G[:3, :3]
    G_inv = np.eye(4) if G is None else inverse_transform(G)
    ctx = {"observations": [], "edges": [], "photogrammetry": None,
           "normals": [nm for ob in observations for nm in ob.normals(sol)]}
    for ob in observations:
        lin = ob.linearize(sol) if ob.classes() else None
        tests = obs_mod.quick_tests(lin, Ninv) if lin is not None else []
        ob.report(sol, tests, Rg, ctx)
    photo_cross, photo_names, photo_cov = _photo_cross(observations, sol, Ninv)
    shifts = _cone_shift_statistics(sol, scans)
    # The leading block of the joint inverse is the covariance after marginalising b.
    Ninv = Ninv[:n, :n]
    photo_cross = photo_cross[:n]
    if G is not None:
        if photo_cross.size:
            photo_cross = _turned_rows(photo_cross, Rg, scan_col, marker_col)
        transforms = {s: G_inv @ Ts for s, Ts in transforms.items()}
        marker_xyz = {m: transform_point(G_inv, xm) for m, xm in marker_xyz.items()}
        scan_diag = {s: replace(d, translation_weak_direction=Rg.T @ d.translation_weak_direction)
                     for s, d in scan_diag.items()}
        Ninv = _turned_covariance(Ninv, Rg, scan_col, marker_col)

    return Adjustment(
        transforms=transforms,
        markers=marker_xyz,
        origin=transform_point(G_inv, origin),
        iterations=iterations,
        converged=pose_converged and vce_status != "iteration limit",
        pose_converged=pose_converged,
        vce_status=vce_status,
        sigma0_sq=sigma0_sq,
        classes={c: st for c, st in stats.items() if st.count > 0},  # only the kinds observed
        scans=scan_diag,
        edges=ctx["edges"],
        observations=ctx["observations"],
        photogrammetry=ctx["photogrammetry"],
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


def _cone_shift_statistics(sol, scans):
    if not sol.cone_shift_columns:
        return {}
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
    ob = next((o for o in observations if isinstance(o, obs_mod.PhotogrammetryObservations) and o.k), None)
    if ob is None or not Ninv.size:
        return np.zeros((0, 0)), (), np.zeros((0, 0))
    lin = ob.linearize(sol)
    M = np.kron(np.eye(ob.k), ob.R / ob.s)
    cross = -Ninv[:, lin.cols] @ lin.J.T @ M
    return cross, tuple(ob.names), ob.C / sol.scale[obs_mod.PHOTO]


def _turned_rows(X, Rg, scan_col, marker_col):
    """``X``'s rows of each scan's twist and each marker's correction turned by Rgᵀ (as the covariance)."""
    A = np.zeros((X.shape[0], X.shape[0]))
    for c in scan_col.values():
        A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
    for c in marker_col.values():
        A[c : c + 3, c : c + 3] = Rg.T
    return A @ X


def _scan_diagnostics(s, Ts, centre, o, scan_col, Ninv, fixed: bool, hops: int) -> ScanDiagnostics:
    """How far scan ``s`` moved at its centre, and its weakest translation and rotation (1σ)."""
    c = o if centre is None else centre
    disp = transform_point(Ts, c) - c  # the photogrammetry frame: in the solving frame (without the move)
    rot = float(np.linalg.norm(so3_log(Ts[:3, :3])))
    t_std, t_dir, r_std = 0.0, np.zeros(3), 0.0
    if s in scan_col:
        k = scan_col[s]
        A = np.eye(6)
        A[3:, :3] = -skew(c - o)
        Qc = A @ Ninv[k : k + 6, k : k + 6] @ A.T  # the twist about the scan's centre
        wt, vt = np.linalg.eigh(Qc[3:, 3:])
        wr = np.linalg.eigvalsh(Qc[:3, :3])
        t_std, t_dir, r_std = float(np.sqrt(max(wt[-1], 0.0))), vt[:, -1], float(np.sqrt(max(wr[-1], 0.0)))
    return ScanDiagnostics(scan=s, fixed=fixed, hops=hops, center=np.asarray(c, dtype=np.float64),
                           displacement=disp, rotation_rad=rot, translation_std_max_mm=t_std,
                           translation_weak_direction=t_dir, rotation_std_max_rad=r_std)


def _turned_covariance(Ninv, Rg, scan_col, marker_col):
    """The covariance with each scan's twist and each marker's correction turned by Rgᵀ."""
    A = np.zeros(Ninv.shape)
    for c in scan_col.values():
        A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
    for c in marker_col.values():
        A[c : c + 3, c : c + 3] = Rg.T
    return A @ Ninv @ A.T
