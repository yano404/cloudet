"""Fitted face inputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from cloudet.core.plyio import read_ply_xyz
from cloudet.data.group_files import scan_group_files, warn_unreadable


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


def scan_groups_dir(root: Path, scan: str, phase: str) -> Path:
    from cloudet.data.layout import phase_dir

    return phase_dir(root, scan, phase) / "groups"


def load_face_planes(root: str | Path, phase: str = "measure") -> list[FacePlane]:
    """Every fitted plane of the ``phase`` groups of every enabled scan (read
    only: group JSON, the group's point file and the plane's inlier indices)."""
    return [p for p, _pts, _known in face_planes(root, phase)]


def face_planes(root: str | Path, phase: str, scans_only=None) -> list[tuple[FacePlane, np.ndarray, bool]]:
    """:func:`load_face_planes` with each plane's inlier points (scan frame)
    and whether they are its inliers (False: its inlier indices are missing,
    the points are the whole group's). ``scans_only``: only these scan ids."""
    from cloudet.data.scans import load_scans

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    out = []
    only = None if scans_only is None else set(scans_only)
    for s in scans.enabled():
        if only is not None and s.id not in only:
            continue
        gdir = scan_groups_dir(root, s.id, phase)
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


def face_planes_shown(root: str | Path, phase: str, keys, thin: int = 20_000, *, read_only: bool = False
                      ) -> list[tuple[FacePlane, np.ndarray, bool, int]]:
    """The planes ``keys`` ((scan, group, plane_index)) of ``phase`` to show, each with at most about ``thin`` of
    its inlier points (scan frame; every k-th of its inlier list, read from the group's files memory-mapped, not
    the whole group), whether they are its inliers (as :func:`face_planes`) and its inlier count (the length of its
    inlier list; the group's point count when not known). For the view and the tree only: the plane's centre and
    corners are of those points, not all of them — the computations read :func:`face_planes`. ``read_only``: the
    groups' folders are read as they are (a save that stopped half way is not recovered: nothing is written)."""
    from cloudet.core.plyio import read_ply_count, read_ply_xyz_rows
    from cloudet.data.scans import load_scans

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    want: dict = {}
    for sid, group, k in keys:
        want.setdefault(sid, {}).setdefault(str(group), set()).add(int(k))
    out = []
    for s in scans.enabled():
        if s.id not in want:
            continue
        gdir = scan_groups_dir(root, s.id, phase)
        if read_only:
            from cloudet.data.group_files import scan_groups_folder

            found, bad = scan_groups_folder(gdir)
        else:
            found, bad = scan_group_files(gdir.parent)
        warn_unreadable(gdir.parent, bad)
        for g in found:
            doc = g.doc
            name = str(doc.get("name", f"G{doc.get('group_id')}"))
            ks = want[s.id].get(name)
            planes = (doc.get("fit") or {}).get("planes") or []
            if not ks or not planes or g.ply is None:
                continue
            n_vertex = read_ply_count(g.ply)
            inv = None  # the group's row of each source index (read once per group, when a plane needs it)
            for k, p in enumerate(planes):
                kk = int(p.get("plane_index", k))
                if kk not in ks:
                    continue
                ifile = g.inliers.get(("planes", kk))
                rows, known = None, False
                if g.indices is not None and ifile is not None:
                    inl = np.load(ifile, mmap_mode="r")
                    if len(inl):
                        if inv is None:
                            gidx = np.load(g.indices)
                            inv = np.full(int(gidx.max()) + 1 if len(gidx) else 0, -1, dtype=np.int64)
                            inv[gidx[::-1]] = np.arange(len(gidx) - 1, -1, -1)  # the first row of each index
                        sel = np.asarray(inl[::max(1, -(-len(inl) // thin))], dtype=np.int64)
                        sel = sel[(sel >= 0) & (sel < len(inv))]
                        r = inv[sel]
                        r = np.unique(r[r >= 0])
                        if len(r):
                            rows, known, n_in = r, True, len(inl)
                if rows is None:  # inliers not known: the group's points (as face_planes)
                    rows, n_in = np.arange(0, n_vertex, max(1, -(-n_vertex // thin))), n_vertex
                pts = read_ply_xyz_rows(g.ply, rows)
                face, shown, _ = entry_face_plane(s.id, name, p, pts, np.ones(len(pts), dtype=bool) if known else None)
                out.append((face, shown, known, n_in))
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
