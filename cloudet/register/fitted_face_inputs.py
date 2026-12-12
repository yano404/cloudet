"""Fitted face inputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from cloudet.core.plyio import read_ply_xyz
from cloudet.data.group.files import scan_group_files, warn_unreadable
from cloudet.data.layout import scan_dir


@dataclass(frozen=True)
class FacePlane:
    """A fitted plane of a group, in its scan's exported frame: inlier
    centroid, normal, the four corners of its inlier extent (in-plane
    principal axes), point count and per-point noise."""

    scan: str
    group: str
    plane_index: int
    normal: np.ndarray
    center: np.ndarray
    corners: np.ndarray
    n_points: int
    sigma_point_mm: float
    group_id: int | None = None

    @property
    def label(self) -> str:
        return f"{self.scan}/{self.group}/p{self.plane_index}"


def load_face_planes(root: str | Path) -> list[FacePlane]:
    """Every fitted plane of the Mark groups of every enabled scan (read
    only: group JSON, the group's point file and the plane's inlier indices)."""
    return [p for p, _pts, _known in face_planes(root)]


def face_planes(root: str | Path) -> list[tuple[FacePlane, np.ndarray, bool]]:
    """:func:`load_face_planes` with each plane's inlier points (scan frame)
    and whether they are its inliers (otherwise the points are the whole group's)."""
    from cloudet.data.scans import load_scans

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    out = []
    for s in scans.enabled():
        gdir = scan_dir(root, s.id) / "groups"
        found, bad = scan_group_files(gdir.parent)
        warn_unreadable(gdir.parent, bad)
        for g in found:
            doc = g.doc
            planes = (doc.get("fit") or {}).get("planes") or []
            if not planes or g.ply is None:
                continue
            pts = read_ply_xyz(g.ply)
            gidx = np.load(g.indices) if g.indices is not None else None
            for k, p in enumerate(planes):
                ifile = g.inliers.get(("planes", int(p.get("plane_index", k))))
                mask = np.isin(gidx, np.load(ifile)) if gidx is not None and ifile is not None else None
                face, inl, known = entry_face_plane(s.id, str(doc.get("name", f"G{doc.get('group_id')}")), p, pts, mask)
                out.append((replace(face, group_id=g.gid), inl, known))
    return out


def entry_face_plane(scan: str, group: str, p: dict, pts: np.ndarray, mask: np.ndarray | None
                     ) -> tuple[FacePlane, np.ndarray, bool]:
    """A group's plane entry ``p`` (normal, d, plane_index, n_points, mad_sigma_mm) as a :class:`FacePlane`, with
    its inlier points (``pts``, the group's points in the scan frame, where ``mask``) and whether they are its
    inliers (False: no mask, or an empty one — the points are the whole group's). Also for planes not saved yet
    (Measure's Fit before Save All)."""
    n = np.asarray(p["normal"], dtype=np.float64)
    n /= np.linalg.norm(n)
    inl, known = pts, False
    if mask is not None and mask.any():
        inl, known = pts[mask], True
    c = inl.mean(axis=0)
    c = c - (n @ c + float(p.get("d", -(n @ c)))) * n  # onto the fitted plane
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    q = (inl - c) @ np.c_[u, w]
    _, _, vt = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)
    a1 = vt[0, 0] * u + vt[0, 1] * w
    a2 = np.cross(n, a1)
    e1, e2 = (inl - c) @ a1, (inl - c) @ a2
    corners = np.array([c + s1 * a1 + s2 * a2 for s1, s2 in
                        ((e1.min(), e2.min()), (e1.max(), e2.min()), (e1.max(), e2.max()), (e1.min(), e2.max()))])
    return FacePlane(
        scan=scan, group=group, plane_index=int(p.get("plane_index", 0)),
        normal=n, center=c, corners=corners, n_points=int(p.get("n_points") or len(inl)),
        sigma_point_mm=float(p.get("mad_sigma_mm") or 0.05),
    ), inl, known
