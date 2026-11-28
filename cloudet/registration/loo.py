"""The exact leave-one-out check of the adjustment in use (Check): each observation left out,
adjusted again, judged against that prediction; saved in ``leave_one_out.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from cloudet.project.store import RegistrationParams
from cloudet.registration._jsonio import read_json, write_json_atomic
from cloudet.registration.adjust import Adjustment, edge_prediction_test
from cloudet.registration.stickers import STICKER_CLASS

from cloudet.registration.files import load_registration, registration_dir
from cloudet.registration.inputs import adjustment_inputs, in_use
from cloudet.registration.results import saved_test

__all__ = [
    "LEAVE_ONE_OUT_FILE",
    "LEAVE_ONE_OUT_VERSION",
    "leave_one_out_path",
    "leave_one_out",
    "load_leave_one_out",
]


# ---------------------------------------------------------------- the leave-one-out check (exact)
#
# Adjust saves each observation's test from the update formula (the observation left out with every
# weight kept: instant). The check adjusts again without each observation, variance components
# estimated again (an outlier inflates its kind's variance factor and so hides itself: without it, the
# factor is the others'), and compares the observation with that prediction. Saved in
# leave_one_out.json with the adjustment's id: it belongs to that adjustment only.

LEAVE_ONE_OUT_FILE = "leave_one_out.json"
LEAVE_ONE_OUT_VERSION = 1


def leave_one_out_path(root: str | Path) -> Path:
    return registration_dir(root) / LEAVE_ONE_OUT_FILE


def _prediction_test(b: Adjustment, gap: np.ndarray, J_cols: dict, C_obs: np.ndarray):
    """``gap`` (observation − prediction of adjustment ``b``, made without it) over its predicted
    covariance: ``C_obs`` plus J Q Jᵀ (``J_cols``: {first column: 3×k block})."""
    from scipy.stats import chi2 as chi2_dist

    from cloudet.registration.adjust import OutlierTest

    n = b.covariance.shape[0]
    J = np.zeros((3, n))
    for c, blk in J_cols.items():
        J[:, c : c + blk.shape[1]] += blk
    C = C_obs + J @ b.covariance @ J.T
    x2 = float(gap @ np.linalg.solve(C, gap))
    return OutlierTest(x2, 3, float(chi2_dist.sf(x2, 3)))


def _same_as_saved(a: Adjustment, doc: dict, tol_mm: float = 1e-5) -> None:
    """Raise unless adjusting the inputs on the disk now gives the saved adjustment ``doc``: markers,
    matches or edges changed since (a pair excluded, a marker moved, Match) would be judged under its id."""
    saved = {s: np.asarray(T, dtype=np.float64) for s, T in (doc.get("transforms") or {}).items()}
    why = ""
    if set(saved) != set(a.transforms):
        why = "other scans"
    else:
        for s, T in saved.items():
            c = np.asarray((doc.get("scans") or {}).get(s, {}).get("center") or a.scans[s].center, dtype=np.float64)
            moved = float(np.linalg.norm((a.transforms[s] - T)[:3, :3] @ c + (a.transforms[s] - T)[:3, 3]))
            if moved > tol_mm:
                why = f"{s} moves by {moved * 1e3:.3g} µm"
                break
    if why:
        raise ValueError(f"adjusting again does not give this adjustment ({why}): the markers, photogrammetry "
                         "matches or edges changed since, or an earlier cloudet made it. Adjust again, then Check")


def _photo_block(photo, j: int, S) -> np.ndarray:
    """Point j's covariance in the common frame of an adjustment whose similarity is S (s R C Rᵀ s)."""
    R = np.asarray(S.rotation, dtype=np.float64)
    return S.scale ** 2 * R @ photo.covariance[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] @ R.T


def _block_diagonal(C: np.ndarray) -> bool:
    """Whether a 3N×3N covariance has no correlation between points."""
    off = np.array(C, dtype=np.float64)
    for i in range(off.shape[0] // 3):
        off[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = 0.0
    return not np.any(off)


def _similarity_columns(b: Adjustment) -> int:
    """How many columns the photogrammetry similarity has in ``b`` (0: held, the photogrammetry frame)."""
    return b.covariance.shape[0] - 6 * len(b.scan_columns) - 3 * len(b.marker_columns)


def leave_one_out(root: str | Path, params: RegistrationParams, *,
                  kinds=("photogrammetry", "cones", "stickers", "edges"),
                  progress: Callable[[str, float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None, save: bool = True) -> dict | None:
    """The exact leave-one-out test of every observation of the adjustment in use (its settings and
    scans left out, :func:`in_use`): adjusted again without it, variance components estimated again.
    Returns {"adjustment_id", "photogrammetry": {point: test}, "observations": {"scan/marker": test},
    "edges": {"source/target": test}} (tests as saved: chi2, dof, p, level, "exact": true) and saves it;
    None when cancelled."""
    from dataclasses import replace as dc_replace

    from cloudet.registration.se3 import skew

    root = Path(root)
    doc = load_registration(root)
    if doc is None:
        raise ValueError("no registration to check (Adjust first)")
    used, excluded = in_use(root, params)
    inp = adjustment_inputs(root, used, exclude=excluded)
    full = inp.adjust(used)
    _same_as_saved(full, doc)
    w0 = {k: c.weight_scale for k, c in full.classes.items()}
    start = dict(initial_weights=w0, initial_transforms=full.transforms)  # the same answer, sooner
    testable = {(o.scan, o.marker) for o in full.observations if o.test is not None}
    photo = inp.photogrammetry
    jobs = []
    # with correlated points, leaving one out is not the group test: those keep Adjust's (Baarda's) test
    if ("photogrammetry" in kinds and photo is not None and full.photogrammetry is not None
            and _block_diagonal(photo.covariance)):
        jobs += [("photogrammetry", i) for i, r in enumerate(full.photogrammetry.residuals)]
    if inp.markers is not None:
        for i, o in enumerate(inp.markers.observations):
            if not o.use or o.scan not in full.transforms:
                continue
            k = "stickers" if o.kind == STICKER_CLASS else "cones"
            if k in kinds and (o.scan, o.marker) in testable:  # nothing else checks the others
                jobs.append((k, i))
    if "edges" in kinds:
        tested_edges = {(e.source, e.target) for e in full.edges if e.test is not None}
        jobs += [("edges", i) for i, e in enumerate(inp.edges) if (e.source, e.target) in tested_edges]
    out = {"version": LEAVE_ONE_OUT_VERSION, "adjustment_id": doc.get("adjustment_id"),
           "adjustment_created": doc.get("created"), "photogrammetry": {}, "observations": {}, "edges": {}}
    for step, (kind, i) in enumerate(jobs):
        if cancelled is not None and cancelled():
            return None
        if kind == "edges":
            e = inp.edges[i]
            if progress is not None:
                progress(f"edge {e.source}–{e.target} left out", step / len(jobs))
            try:
                b = dc_replace(inp, edges=inp.edges[:i] + inp.edges[i + 1:]).adjust(used, **start)
            except ValueError:
                continue  # without it a scan is undetermined: not tested
            ws = b.classes["edges"].weight_scale if "edges" in b.classes else 1.0
            t = edge_prediction_test(b, e, ws)
            if t is not None:
                out["edges"][f"{e.source}/{e.target}"] = {**saved_test(t), "exact": True}
            continue
        if kind == "photogrammetry":
            r = full.photogrammetry.residuals[i]
            j = photo.names.index(r.name)
            keep = [q for q in range(len(photo.names)) if q != j]
            rows = [3 * q + c for q in keep for c in range(3)]
            sub = dc_replace(photo, names=tuple(photo.names[q] for q in keep),
                             markers=tuple(photo.markers[q] for q in keep), xyz=photo.xyz[keep],
                             covariance=photo.covariance[np.ix_(rows, rows)])
            if progress is not None:
                progress(f"photogrammetry {r.name} left out", step / len(jobs))
            try:
                b = dc_replace(inp, photogrammetry=sub).adjust(used, **start)
            except ValueError:
                continue  # without it something is undetermined: not tested
            if r.marker not in b.markers or b.photogrammetry is None:
                continue
            S, ph = b.photogrammetry.similarity, b.photogrammetry
            p = photo.xyz[j]
            Y = S.scale * S.rotation @ (p - ph.centroid)
            cols = {b.marker_columns[r.marker]: -np.eye(3)}
            w = _similarity_columns(b)
            if w:
                c0 = b.covariance.shape[0] - w
                blk = np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if w == 7 else []))
                cols[c0] = blk
            scale = b.classes["photogrammetry"].weight_scale if "photogrammetry" in b.classes else 1.0
            t = _prediction_test(b, S.apply(p) - b.markers[r.marker], cols,
                                 _photo_block(photo, j, S) / scale)
            out["photogrammetry"][r.name] = {**saved_test(t), "exact": True}
        else:
            o = inp.markers.observations[i]
            if progress is not None:
                progress(f"{o.scan}/{o.marker} left out", step / len(jobs))
            rest = dc_replace(inp.markers, observations=inp.markers.observations[:i] + inp.markers.observations[i + 1:])
            try:
                b = dc_replace(inp, markers=rest).adjust(used, **start)
            except ValueError:
                continue
            if o.scan not in b.transforms:
                continue
            T = b.transforms[o.scan]
            x = np.asarray(o.xyz, dtype=np.float64)
            y = T[:3, :3] @ x + T[:3, 3]
            cols = {}
            if o.scan in b.scan_columns:
                cols[b.scan_columns[o.scan]] = np.hstack([-skew(y - b.origin), np.eye(3)])
            C_pred = np.zeros((3, 3))
            if o.marker in b.markers:
                pred = b.markers[o.marker]
                cols[b.marker_columns[o.marker]] = -np.eye(3)
            elif photo is not None and o.marker in photo.markers and b.photogrammetry is not None:
                # no other scan sees the sticker: its photogrammetry point, moved by the similarity, predicts it
                j = photo.markers.index(o.marker)
                S, ph = b.photogrammetry.similarity, b.photogrammetry
                p = photo.xyz[j]
                pred = S.apply(p)
                ws = b.classes["photogrammetry"].weight_scale if "photogrammetry" in b.classes else 1.0
                C_pred = _photo_block(photo, j, S) / ws
                w = _similarity_columns(b)
                if w:
                    Y = S.scale * S.rotation @ (p - ph.centroid)
                    cols[b.covariance.shape[0] - w] = -np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if w == 7 else []))
            else:
                continue  # nothing else observes it: not tested
            from cloudet.registration.adjust import marker_class_key

            key = marker_class_key(o.kind)
            if o.normal is not None and o.sigma_n_mm is not None:
                nr = T[:3, :3] @ np.asarray(o.normal, dtype=np.float64)
                P = np.outer(nr, nr)
                sn = b.classes.get(f"{key}:normal")
                st = b.classes.get(f"{key}:tangent")
                C = (o.sigma_n_mm ** 2 / (sn.weight_scale if sn else 1.0)) * P + (
                    o.sigma_t_mm ** 2 / (st.weight_scale if st else 1.0)) * (np.eye(3) - P)
            else:
                sig = inp.markers.sigma_of(o)
                c = b.classes.get(key)
                C = (sig ** 2 / (c.weight_scale if c else 1.0)) * np.eye(3)
            t = _prediction_test(b, y - pred, cols, C + C_pred)
            out["observations"][f"{o.scan}/{o.marker}"] = {**saved_test(t), "exact": True}
    if progress is not None:
        progress("done", 1.0)
    if save:
        if (load_registration(root) or {}).get("adjustment_id") != out["adjustment_id"]:
            raise ValueError("the registration changed during the check: its result is not saved")
        write_json_atomic(leave_one_out_path(root), out)
    return out


def load_leave_one_out(root: str | Path, doc: dict | None, *, old: bool = False) -> dict | None:
    """The saved exact check of the adjustment ``doc`` (None when there is none, or it is another's).
    With ``old``, also another adjustment's check, marked ``"stale": True`` (shown as old, never as
    the adjustment's own: v2.3 E)."""
    path = leave_one_out_path(root)
    if doc is None or not path.is_file():
        return None
    try:
        res = read_json(path)
    except (OSError, ValueError):
        return None
    if not isinstance(res, dict) or res.get("version") != LEAVE_ONE_OUT_VERSION:
        return None
    if res.get("adjustment_id") == doc.get("adjustment_id"):
        return res
    return {**res, "stale": True} if old else None
