"""Overlap residuals.

Load the wider overlap analysis only when its points or face differences are requested.
"""

from __future__ import annotations

import hashlib
import numpy as np
from cloudet.data.scans import load_scans
from cloudet.core.se3 import transform_rows
from cloudet.register.constants import OVERLAP_CELL_MM as CELL_MM
from cloudet.register.overlap_cache import read_overlap_points


def _normal_at(f, x):
    """A face's normal at x (target frame): a plane's; a cylinder's radial direction there; curved: its mean."""
    if f.kind == "cylinder":
        a = np.asarray(f.axis, float)
        d = np.asarray(x, float) - np.asarray(f.axis_point, float)
        q = d - (d @ a) * a
        nq = np.linalg.norm(q)
        return q / nq if nq > 0 else np.asarray(f.normal, float)
    return np.asarray(f.normal, float)


class FaceD:
    """A face's d from the ICP's thinned (2 mm) points, for any placement: per 10 mm cell of the face (its ICP
    points' cells) the target's local plane (its points there, RMS ≤ 0.3 mm); the source's points near those planes
    (chosen once under the ICP's placement, ±3 mm); per placement M (source → target exported frame): the placed
    source points' signed distances to their cell's plane, those within ±2 mm, their median (µm). The sign: along
    the face's normal as found (a cylinder: + outside) — the source's side, as the Review's d of the source."""

    def __init__(self, src, tgt, icp, found, k_all):
        from cloudet.core.local_planes import voxel_key

        f = found.faces[k_all]
        on = found.points[found.labels == k_all]
        cells = np.unique(np.floor(on / CELL_MM).astype(np.int64), axis=0)
        ckeys = np.sort(voxel_key(cells))
        lo, hi = cells.min(axis=0) * CELL_MM - 5, (cells.max(axis=0) + 1) * CELL_MM + 5
        idx = np.flatnonzero(np.all((tgt >= lo) & (tgt <= hi), axis=1))
        kt = voxel_key(np.floor(tgt[idx] / CELL_MM).astype(np.int64))
        m_in = np.isin(kt, ckeys)
        T, kT = tgt[idx[m_in]], kt[m_in]
        pos = np.searchsorted(ckeys, kT)
        n = len(ckeys)
        cent, nrm, ok = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, bool)
        order = np.argsort(pos, kind="stable")
        bounds = np.searchsorted(pos[order], np.arange(n + 1))
        for i in range(n):
            Q = T[order[bounds[i]:bounds[i + 1]]]
            if len(Q) < 5:
                continue
            m = Q.mean(axis=0)
            w, V = np.linalg.eigh((Q - m).T @ (Q - m))
            nn = V[:, 0]
            if nn @ _normal_at(f, m) < 0:
                nn = -nn
            cent[i], nrm[i], ok[i] = m, nn, np.sqrt(max(w[0], 0.0) / len(Q)) <= 0.3
        M = np.asarray(icp, float)
        S = transform_rows(M, src)
        sidx = np.flatnonzero(np.all((S >= lo) & (S <= hi), axis=1))
        ks = voxel_key(np.floor(S[sidx] / CELL_MM).astype(np.int64))
        ci = np.clip(np.searchsorted(ckeys, ks), 0, max(n - 1, 0))
        good = (ckeys[ci] == ks) & ok[ci] if n else np.zeros(len(sidx), bool)
        sidx, ci = sidx[good], ci[good]
        dist = np.einsum("ij,ij->i", S[sidx] - cent[ci], nrm[ci])
        near = np.abs(dist) <= 3.0
        self.src = src[sidx[near]]
        self.ci = ci[near]
        self.cent, self.nrm = cent, nrm

    def d_um(self, M) -> float | None:
        if not len(self.src):
            return None
        M = np.asarray(M, float)
        S = transform_rows(M, self.src)
        dist = np.einsum("ij,ij->i", S - self.cent[self.ci], self.nrm[self.ci])
        keep = np.abs(dist) <= 2.0
        return float(np.median(dist[keep]) * 1e3) if keep.sum() >= 20 else None


def _digest(M) -> str:
    return hashlib.sha256(np.round(np.asarray(M, float), 9).tobytes()).hexdigest()[:16]


def face_d_key(look, k_all: int, placement_M, voxel_mm: float) -> tuple:
    """What a face's 2 mm d depends on: the overlap's ICP result, the face itself (its points: how it was found,
    whatever its number), the clouds' thinning, the placement."""
    f = look.found.faces[k_all]
    on = look.found.points[look.found.labels == k_all]
    face = hashlib.sha256(np.round(on, 4).tobytes() + np.asarray(f.normal, float).tobytes()).hexdigest()[:16]
    return (look.source, look.target, _digest(look.icp), face, float(voxel_mm), _digest(placement_M))


def faces_d(root, look, T_reg: dict, voxel_mm: float, cache: dict, clouds: dict, cancelled=None, only=None):
    """Every face shown's d with both placements ({named index: (d Solution, d ICP only)}), from the ICP's
    thinned clouds (read once into ``clouds``); ``cache`` keeps each (face, placement)'s d (:func:`face_d_key`)."""
    from cloudet.register.overlap_faces import named_faces

    found = look.found
    shown = named_faces(found)
    joint = None
    if look.source in T_reg and look.target in T_reg:
        joint = np.linalg.inv(np.asarray(T_reg[look.target], float)) @ np.asarray(T_reg[look.source], float)
    out = {}
    for k, f in enumerate(shown):
        if cancelled is not None and cancelled():
            break
        if only is not None and k not in only:
            continue
        ka = found.faces.index(f)
        keys = {"joint": face_d_key(look, ka, joint, voxel_mm) if joint is not None else None,
                "alone": face_d_key(look, ka, look.icp, voxel_mm)}
        if all(kk is None or kk in cache for kk in keys.values()):
            out[k] = tuple(cache.get(keys[p]) if keys[p] else None for p in ("joint", "alone"))
            continue
        for sid in (look.source, look.target):
            if (sid, voxel_mm) not in clouds:
                sc = {x.id: x for x in load_scans(root).scans}[sid]
                available = read_overlap_points(root, sc, voxel_mm)
                if available.points is None:
                    raise ValueError(available.problem)
                clouds[(sid, voxel_mm)] = available.points
        try:
            fd = FaceD(clouds[(look.source, voxel_mm)], clouds[(look.target, voxel_mm)], look.icp, found, ka)
        except (ValueError, IndexError):  # this face only: said "—", the others go on
            out[k] = (None, None)
            continue
        for p, M in (("joint", joint), ("alone", look.icp)):
            if keys[p] is not None and keys[p] not in cache:
                cache[keys[p]] = fd.d_um(M)
        out[k] = tuple(cache.get(keys[p]) if keys[p] else None for p in ("joint", "alone"))
    return out
