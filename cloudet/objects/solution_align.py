"""How far each scan moved between two solutions (R8, 12-02 noon): the two are first put on each other — the scans'
points as a whole as close as possible — so that only how the scans sit against each other is compared, whatever
the frames (a scan fixed, the photogrammetry's).

Each scan is represented by the same 9 points: the 8 corners and the centre of the box around its cloud (its
exported frame; the ICP's thinned cloud as cached, else the scan's centre only). Placed by both solutions' poses,
the pairs give one rigid motion G (least squares: Kabsch / Horn) taking the second solution onto the first
("all scans"), or G is the fixed scan's own pose difference ("the fixed scan"). After G, each scan's difference at
its centre: Δx, Δy, Δz (µm) and its rotation about x, y, z (µrad), in the first solution's axes. G is reported as
the common shift (removed). No Qt here; nothing written."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["ALIGN_ALL", "ALIGN_FIXED", "Aligned", "aligned_moves", "direction_words", "kabsch", "scan_box_points"]

ALIGN_ALL = "all scans"
ALIGN_FIXED = "the fixed scan"


def scan_box_points(root: str | Path, scan_ids, centres: dict | None = None) -> dict:
    """{scan: 9×3 points}: the corners and centre of the box around the scan's cloud (exported frame), from the
    ICP's thinned cloud as cached (scans/<id>/cache/register_v*.npy); a scan without one: its centre only (1×3,
    from ``centres``), or left out."""
    root = Path(root)
    out = {}
    for sid in scan_ids:
        cache = root / "scans" / sid / "cache"
        from cloudet.project.osfiles import glob_files

        files = sorted(glob_files(cache, "register_v*.npy")) if cache.is_dir() else []
        files = [f for f in files if not f.name.endswith(".tmp.npy")]
        files.sort(key=lambda f: f.name != "register_v2.npy")  # the ICP's (2 mm) first; a box only: any will do
        P = None
        for f in files:
            try:
                P = np.load(f, mmap_mode="r")
                break
            except (OSError, ValueError):
                P = None
        if P is not None and len(P):
            lo, hi = np.asarray(P.min(axis=0), float), np.asarray(P.max(axis=0), float)
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            out[sid] = np.vstack([corners, (lo + hi) / 2])
        elif centres and centres.get(sid) is not None:
            out[sid] = np.asarray(centres[sid], float).reshape(1, 3)
    return out


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The rigid motion G (4×4) minimising Σ |G p − q|² over the pairs (rows of P and Q)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    H = (P - cp).T @ (Q - cq)
    U, _S, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    G = np.eye(4)
    G[:3, :3] = R
    G[:3, 3] = cq - R @ cp
    return G


@dataclass
class Aligned:
    mode: str
    G: np.ndarray  # second solution's frame → first's
    moves: list  # [(scan, Δ (3,) µm, rotation (3,) µrad)] largest first; Δ None for a scan only one has
    centre: np.ndarray  # where G's translation is told (the points' centroid, first solution's frame)
    shift_um: float  # G's motion at ``centre``
    turn_urad: float
    note: str = ""

    def common_text(self) -> str:
        um, ur = self.shift_um, self.turn_urad
        shift = f"{um:.0f} µm" if um < 10_000 else (f"{um / 1e3:.1f} mm" if um < 1e6 else f"{um / 1e6:.3f} m")
        turn = f"{ur:.0f} µrad" if ur < 10_000 else f"{np.degrees(ur * 1e-6):.2f}°"
        return f"common shift (removed): {shift}, {turn} · aligned by {self.mode}" + (f" ({self.note})" if self.note else "")


def _rotvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


def aligned_moves(Ta: dict, Tb: dict, points: dict, centres: dict, *, mode: str = ALIGN_ALL,
                  fixed: str | None = None) -> Aligned:
    """Each scan's difference from solution a to b (poses ``Ta``, ``Tb``: exported → each solution's frame) after b
    is put on a by G. ``points``: the scans' box points; ``centres``: each scan's centre (exported frame), where
    its difference is told. ``fixed``: the scan "the fixed scan" aligns by."""
    common = [s for s in Ta if s in Tb]
    note = ""
    if mode == ALIGN_FIXED and fixed in common:
        G = np.asarray(Ta[fixed], float) @ np.linalg.inv(np.asarray(Tb[fixed], float))
        pts = [points[s] @ np.asarray(Tb[s], float)[:3, :3].T + np.asarray(Tb[s], float)[:3, 3]
               for s in common if s in points] or [np.zeros((1, 3))]
    else:
        if mode == ALIGN_FIXED:
            note = "no scan fixed in both: by all scans"
        mode = ALIGN_ALL
        P, Q = [], []
        for s in common:
            X = points.get(s)
            if X is None:
                continue
            A, B = np.asarray(Ta[s], float), np.asarray(Tb[s], float)
            Q.append(X @ A[:3, :3].T + A[:3, 3])
            P.append(X @ B[:3, :3].T + B[:3, 3])
        if sum(len(x) for x in P) < 3:
            G = np.eye(4)
            note = "too few points to align"
        else:
            G = kabsch(np.vstack(P), np.vstack(Q))
        pts = P or [np.zeros((1, 3))]
    moves = []
    for s in Ta:
        if s not in Tb:
            moves.append((s, None, None))
            continue
        A, B = np.asarray(Ta[s], float), G @ np.asarray(Tb[s], float)
        c = np.asarray(centres.get(s) if centres.get(s) is not None else np.zeros(3), float)
        d = (B[:3, :3] @ c + B[:3, 3]) - (A[:3, :3] @ c + A[:3, 3])
        r = _rotvec(B[:3, :3] @ A[:3, :3].T)
        moves.append((s, d * 1e3, r * 1e6))
    moves += [(s, None, None) for s in Tb if s not in Ta]  # in the second solution only
    moves.sort(key=lambda m: -(float(np.linalg.norm(m[1])) if m[1] is not None else -1.0))
    allp = np.vstack([np.asarray(x, float) for x in pts])
    ctr = allp.mean(axis=0)  # in b's frame (the points as b places them) — G's motion there
    shift = float(np.linalg.norm(G[:3, :3] @ ctr + G[:3, 3] - ctr)) * 1e3
    turn = float(np.linalg.norm(_rotvec(G[:3, :3]))) * 1e6
    return Aligned(mode, G, moves, ctr, shift, turn, note)


def direction_words(v, tiny: float = 0.5) -> str:
    """A vector's direction in words by its largest components (Compare's direction and axis columns): the largest
    one's axis with its sign; the second added in brackets when its size is over half the first's, joined with
    "and" when over 0.8 of it ("+y", "−x (and +z)", "+x and +z"); "—" for a size under ``tiny`` (it rounds to 0
    µm / µrad: no direction to tell)."""
    v = np.asarray(v, float)
    order = np.argsort(-np.abs(v))
    if float(np.linalg.norm(v)) < tiny:
        return "—"

    def word(i):
        return ("+" if v[i] >= 0 else "\u2212") + "xyz"[i]

    first, second = order[0], order[1]
    ratio = abs(v[second]) / abs(v[first])
    if ratio > 0.8:
        return f"{word(first)} and {word(second)}"
    if ratio > 0.5:
        return f"{word(first)} (and {word(second)})"
    return word(first)
