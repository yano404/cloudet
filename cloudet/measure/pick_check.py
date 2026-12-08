"""A warning for a scan's pick of a named face that holds points of something else (an edge row, a band of
another surface): the result is not changed, the face is flagged (D85).

* With a photogrammetry plane: the share of the pick's points more than ``OFF_MM`` from the photogrammetry
  face plane (the stickers' plane less their thickness).
* Without: the pick's points in ``CELL_MM`` cells; a plane fitted robustly to the cells' median heights
  (the bulk of the face); the share of points in cells whose median is more than ``CELL_OFF_MM`` off it —
  a row along an edge or a band stands out even when it tilts the plane fitted to all the points.

A share above ``WARN_SHARE`` warns. GUI-independent.
"""

from __future__ import annotations

import numpy as np
from cloudet.measure.constants import (
    PICK_CELL_MM as CELL_MM,
    PICK_CELL_OFF_MM as CELL_OFF_MM,
    PICK_OFF_MM as OFF_MM,
)

__all__ = ["CELL_MM", "CELL_OFF_MM", "OFF_MM", "WARN_SHARE", "pick_check"]

WARN_SHARE = 0.05


def _axes(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def pick_check(points: np.ndarray, *, plane: tuple | None = None) -> dict:
    """``points``: a scan's pick (registered frame). ``plane``: (n, point) of the photogrammetry face plane, or
    None. Returns {"method", "share", "warn", "why"}."""
    X = np.asarray(points, dtype=np.float64)
    if len(X) < 10:
        return {"method": "none", "share": 0.0, "warn": False, "why": ""}
    if plane is not None:
        n, p0 = (np.asarray(v, dtype=np.float64) for v in plane)
        n = n / np.linalg.norm(n)
        share = float(np.mean(np.abs((X - p0) @ n) > OFF_MM))
        warn = share > WARN_SHARE
        why = (f"{share * 100:.1f} % of the pick's points are more than {OFF_MM:g} mm from the photogrammetry face "
               "plane (another surface or an edge picked?)") if warn else ""
        return {"method": "photogrammetry", "share": share, "warn": warn, "why": why}
    c = X.mean(axis=0)
    n = np.linalg.eigh((X - c).T @ (X - c))[1][:, 0]
    u, v = _axes(n)
    r = X - c
    pu, pv, h = r @ u, r @ v, r @ n
    key = np.floor(pu / CELL_MM).astype(np.int64) * 1_000_003 + np.floor(pv / CELL_MM).astype(np.int64)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(cnt)]
    med = np.array([np.median(h[order[bounds[i]:bounds[i + 1]]]) for i in range(len(uk))])
    cu = np.array([np.median(pu[order[bounds[i]:bounds[i + 1]]]) for i in range(len(uk))])
    cv = np.array([np.median(pv[order[bounds[i]:bounds[i + 1]]]) for i in range(len(uk))])
    w = cnt.astype(np.float64)
    A = np.c_[np.ones(len(uk)), cu, cv]
    for _ in range(20):  # the bulk of the face: reweighted (Tukey) plane through the cells' medians
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(A * sw[:, None], med * sw, rcond=None)[0]
        e = med - A @ coef
        s = max(1.4826 * float(np.median(np.abs(e))), 0.02)
        t = np.clip(np.abs(e) / (4.685 * s), 0, 1)
        w = cnt * (1 - t ** 2) ** 2
        if not np.any(w > 0):
            break
    off = np.abs(med - A @ coef) > CELL_OFF_MM
    share = float(cnt[off].sum() / cnt.sum())
    warn = share > WARN_SHARE
    why = (f"{share * 100:.1f} % of the pick's points lie in {CELL_MM:g} mm cells more than {CELL_OFF_MM:g} mm off the "
           "face's bulk (an edge row or a band of another surface?)") if warn else ""
    return {"method": "own plane", "share": share, "warn": warn, "why": why}
