"""Fitted face inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from cloudet.core.plyio import read_ply_xyz
from cloudet.data.mark_planes.files import scan_plane_files, warn_unreadable
from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.availability import require_mark_planes
from cloudet.data.scans import load_scans


@dataclass(frozen=True)
class FacePlane:
    """A fitted Mark plane, in its scan's exported frame: inlier
    centroid, normal, the four corners of its inlier extent (in-plane
    principal axes), point count and per-point noise."""

    scan: str
    plane: str
    plane_id: int
    normal: np.ndarray
    center: np.ndarray
    corners: np.ndarray
    n_points: int
    sigma_point_mm: float

    @property
    def plane_key(self):
        """Identify the saved Mark plane independently of its name."""
        return self.scan, self.plane_id

    @property
    def label(self) -> str:
        return f"{self.scan}/{self.plane}"


def load_face_planes(root: str | Path) -> list[FacePlane]:
    """Read the fitted Mark planes of enabled scans."""
    return [p for p, _pts, _known in face_planes(root)]


def face_planes(root: str | Path) -> list[tuple[FacePlane, np.ndarray, bool]]:
    """:func:`load_face_planes` with each plane's inlier points (scan frame)
    and whether they are its inliers (otherwise the points are the whole picked region's)."""
    root = Path(root)
    require_mark_planes(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    out = []
    for scan in scans.enabled():
        directory = scan_dir(root, scan.id)
        planes, unreadable = scan_plane_files(directory)
        warn_unreadable(directory, unreadable)
        for saved in planes:
            geometry = (saved.doc.get("fit") or {}).get("plane")
            if geometry is None or saved.ply is None:
                continue
            points = read_ply_xyz(saved.ply)
            inliers = saved.inliers.get(("plane", None))
            mask = (
                np.isin(np.load(saved.indices), np.load(inliers))
                if saved.indices is not None and inliers is not None else None
            )
            name = str(saved.doc.get("name", f"p{saved.plane_id}"))
            out.append(entry_face_plane(scan.id, name, saved.plane_id, geometry, points, mask))
    return out


def entry_face_plane(scan: str, name: str, plane_id: int, p: dict, pts: np.ndarray, mask: np.ndarray | None
                     ) -> tuple[FacePlane, np.ndarray, bool]:
    """Summarize a fitted plane and return its inliers, or all points without a mask."""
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
        scan=scan, plane=name, plane_id=plane_id,
        normal=n, center=c, corners=corners, n_points=int(p.get("n_points") or len(inl)),
        sigma_point_mm=float(p.get("mad_sigma_mm") or 0.05),
    ), inl, known
