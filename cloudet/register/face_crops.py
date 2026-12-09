"""Read and cache scan points around a selected face."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from cloudet.register.constants import (
    GAP_CUBE_MM as CUBE_MM,
    MAX_BLOCK_CROP_POINTS,
    MAX_CACHED_POINTS,
    PICK_SLAB_MM,
)
from cloudet.data.constants import REVIEW_BAND_MM as BAND_MM
from cloudet.data.scans import scan_cloud_path
from cloudet.core.se3 import untransform_rows


@dataclass(frozen=True)
class Crop:
    scan: str
    centre: np.ndarray  # registered frame
    cube_mm: float
    points: np.ndarray  # float32, the cloud's own (exported) frame, relative to ``offset``
    index: np.ndarray  # their vertex numbers in the source cloud (the acquisition order)
    source: tuple = ()  # (path, mtime_ns, size) of the file read
    T: np.ndarray | None = None  # the transform the cube was placed with
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))  # mm, exported frame
    via: str = "file"  # "blocks": read from the block cache; "file": through the source cloud

    def exported(self) -> np.ndarray:
        """The points in the cloud's own frame (float64)."""
        P = self.points.astype(np.float64)
        P += self.offset
        return P

    def registered(self, T: np.ndarray) -> np.ndarray:
        P = self.exported() @ T[:3, :3].T
        P += T[:3, 3]
        return P

    def holds(self, x) -> bool:
        """Whether a pick at x keeps its face well inside: within the cube's central half."""
        return bool(np.all(np.abs(np.asarray(x, dtype=np.float64) - self.centre) <= self.cube_mm / 4.0))

    def covers(self, lo, hi) -> bool:
        """Whether the box [lo, hi] (registered frame) lies inside the cube."""
        half = self.cube_mm / 2.0
        return bool(np.all(np.asarray(lo) >= self.centre - half) and np.all(np.asarray(hi) <= self.centre + half))


def _identity(path: Path) -> tuple:
    st = path.stat()
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))


def read_crop(path: str | Path, scan: str, T: np.ndarray, centre, cube_mm: float = CUBE_MM, *, blocks=None) -> Crop:
    """A scan's source points in the cube about ``centre`` (registered frame): from the scan's block
    cache (``blocks``: only the blocks meeting the cube) or through the whole file in chunks. Kept as
    float32 relative to the cube's centre in the cloud's frame (0.06 µm at 1 m)."""
    from cloudet.core.plyio import read_ply_xyz_in_box

    path = Path(path)
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    c = np.asarray(centre, dtype=np.float64)
    half = cube_mm / 2.0
    c_e = R.T @ (c - t)
    offset = np.round(c_e)
    r_e = half * np.sqrt(3.0)

    def inside(xyz):  # xyz in the cloud's frame (float64)
        m = np.all(np.abs(xyz - c_e) <= r_e, axis=1)  # cheap prefilter in the file's frame
        if m.any():
            q = xyz[m] @ R.T + t
            m[m] = np.all(np.abs(q - c) <= half, axis=1)
        return m

    if blocks is not None:
        ext = np.abs(R).T @ np.full(3, half)  # the turned cube's box in the cloud's frame
        rel, idx = blocks.read(c_e - ext, c_e + ext, offset)
        # the cube test in float32 about the cube's centre (it only decides in or out: 0.1 µm does not matter)
        Rt = R.T.astype(np.float32)
        d0 = (c_e - offset).astype(np.float32)
        keep = np.zeros(len(rel), dtype=bool)
        for a in range(0, len(rel), 4_000_000):
            q = (rel[a:a + 4_000_000] - d0) @ Rt
            np.abs(q, out=q)
            keep[a:a + 4_000_000] = q.max(axis=1) <= half
        pts, idx, via = rel[keep], idx[keep], "blocks"
    else:
        xyz, idx = read_ply_xyz_in_box(path, inside)
        pts, via = (xyz - offset).astype(np.float32), "file"
    idx = np.asarray(idx)
    return Crop(scan, c, float(cube_mm), pts, idx.astype(np.int32 if len(idx) and idx.max() < 2**31 else np.int64),
                _identity(path), T.copy(), offset, via)


def read_slab(path: str | Path, scan: str, T: np.ndarray, origin, n, u, v, us, vs, band_mm: float, blocks=None) -> Crop:
    """A scan's points within ±``band_mm`` of the plane (``origin``, normal ``n``) over u in ``us`` and v
    in ``vs`` (registered frame, mm): from its block cache, only the blocks the plane passes through;
    without one, through the whole file in chunks (only the slab's points are kept)."""
    from cloudet.core.plyio import read_ply_xyz_in_box

    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    origin, n, u, v = (np.asarray(a, dtype=np.float64) for a in (origin, n, u, v))
    corners = np.array([origin + a * u + b * v + h * n for a in us for b in vs for h in (-band_mm, band_mm)])
    n_e, o_e = R.T @ n, R.T @ (origin - t)
    u_e, v_e = R.T @ u, R.T @ v
    offset = np.round(o_e)
    d0 = (o_e - offset).astype(np.float32)
    A = np.c_[u_e, v_e, n_e].astype(np.float32)

    def inside(rel):  # points relative to ``offset`` in the cloud's frame (float32 is enough to decide)
        q = (np.asarray(rel, dtype=np.float32) - d0) @ A  # u, v, h
        return ((np.abs(q[:, 2]) <= band_mm) & (q[:, 0] >= us[0]) & (q[:, 0] <= us[1])
                & (q[:, 1] >= vs[0]) & (q[:, 1] <= vs[1]))

    if blocks is not None:
        ce = untransform_rows(T, corners)  # the cloud's frame
        pos = blocks.positions(ce.min(axis=0), ce.max(axis=0))
        if len(pos):  # only the blocks the plane passes through
            half = blocks.block_mm / 2.0
            centre = np.array([blocks.corner(q) for q in pos]) + half
            pos = pos[np.abs((centre - o_e) @ n_e) <= half * np.abs(n_e).sum() + band_mm]
        rel, idx = blocks.read_positions(pos, offset)
        keep = np.zeros(len(rel), dtype=bool)
        for k in range(0, len(rel), 4_000_000):
            keep[k:k + 4_000_000] = inside(rel[k:k + 4_000_000])
        pts, idx, via = rel[keep], np.asarray(idx[keep]), "blocks"
    else:
        xyz, idx = read_ply_xyz_in_box(path, lambda xyz: inside(xyz - offset))
        pts, idx, via = (xyz - offset).astype(np.float32), np.asarray(idx), "file"
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    return Crop(scan, (lo + hi) / 2.0, float(np.max(hi - lo)), pts, idx.astype(np.int64), _identity(Path(path)),
                T.copy(), offset, via)


def read_face_slab(path: str | Path, scan: str, T: np.ndarray, face, blocks, *, band_mm: float = BAND_MM) -> Crop:
    """From a scan's block cache, only its points that may be on the face: in the blocks the face's plane
    passes through, within ±(band + 0.5 mm) of P and over the range's box (widened by a bin). What
    :func:`band_points` takes from them is what it takes from a whole crop."""
    b = face.bin_mm
    us = (face.bins_i.min() * b - b, (face.bins_i.max() + 1) * b + b)
    vs = (face.bins_j.min() * b - b, (face.bins_j.max() + 1) * b + b)
    return read_slab(path, scan, T, face.origin, face.n, face.u, face.v, us, vs, band_mm + 0.5, blocks)


def read_pick_slab(root: str | Path, scan: str, T: np.ndarray, face, x, *, cube_mm: float = CUBE_MM,
                   band_mm: float = PICK_SLAB_MM, use_blocks: bool = True, read_only: bool = False) -> Crop:
    """Another scan's points for its own pick of the face: within ±``band_mm`` of P over the cube's width
    about the pick (u, v), from its block cache when it has one. Not held by any cache."""
    from cloudet.data.block_cache import load_blocks

    path = scan_cloud_path(Path(root), scan)
    blocks = load_blocks(root, scan, path) if use_blocks else None
    r = np.asarray(x, dtype=np.float64) - face.origin
    cu, cv, half = float(r @ face.u), float(r @ face.v), cube_mm / 2.0
    return read_slab(path, scan, T, face.origin, face.n, face.u, face.v, (cu - half, cu + half), (cv - half, cv + half),
                     band_mm, blocks)


class CropCache:
    """Crops of the scans' source clouds around picks. A crop is reused only when it was read from the
    same file (path, mtime, size) with the same transform, and its cube holds what is asked: a pick's
    central half (S) or a face's whole box (another scan). The crops the current computation uses
    (since :meth:`begin`) are never dropped; others go oldest first when all together hold more than
    ``max_points``. Not thread-safe: one reader (the window's one worker) at a time."""

    def __init__(self, max_points: int = MAX_CACHED_POINTS, *, use_blocks: bool = True, read_only: bool = False,
                 max_block_points: int = MAX_BLOCK_CROP_POINTS):
        self.max_points = int(max_points)
        self.max_block_points = int(max_block_points)
        self.use_blocks = bool(use_blocks)  # read through each scan's block cache when it has a valid one
        self.read_only = bool(read_only)  # write nothing (not even a cloud's hash memo) while reading
        self._crops: OrderedDict = OrderedDict()
        self._in_use: set = set()

    def begin(self) -> None:
        """A new computation: nothing is in use yet."""
        self._in_use = set()

    def get(self, root: str | Path, scan: str, T: np.ndarray, x=None, cube_mm: float = CUBE_MM, *, need=None) -> Crop:
        """The crop of ``scan`` holding a pick at ``x`` (central half) or the box ``need`` = (lo, hi)."""

        path = scan_cloud_path(Path(root), scan)
        ident = _identity(path)
        T = np.asarray(T, dtype=np.float64)
        for key, c in self._crops.items():
            if (c.scan == scan and c.source == ident and c.T is not None and np.allclose(c.T, T, atol=1e-12, rtol=0)
                    and (c.covers(*need) if need is not None else (c.cube_mm >= cube_mm and c.holds(x)))):
                self._crops.move_to_end(key)
                self._in_use.add(key)
                return c
        from cloudet.data.block_cache import load_blocks

        blocks = load_blocks(root, scan, path) if self.use_blocks else None
        if need is not None:  # the box (with blocks: only it, they are cheap to read again; else a cube to reuse)
            lo, hi = (np.asarray(v, dtype=np.float64) for v in need)
            span = float(np.max(hi - lo)) + 10.0
            centre, size = (lo + hi) / 2.0, (span if blocks is not None else max(cube_mm, span))
        else:
            centre, size = np.asarray(x, dtype=np.float64), cube_mm
        crop = read_crop(path, scan, T, centre, size, blocks=blocks)
        key = (scan, ident, tuple(np.round(crop.centre, 3)), size, T.tobytes())
        self._crops[key] = crop
        self._in_use.add(key)
        self._evict()
        return crop

    def _evict(self) -> None:
        """Oldest first, never one in use: crops read from block caches beyond ``max_block_points`` (they
        are cheap to read again, and held memory is taken from the system's file cache), then any beyond
        ``max_points``."""
        def total(via=None):
            return sum(len(c.points) for c in self._crops.values() if via is None or c.via == via)

        for old in [k for k, c in self._crops.items() if k not in self._in_use and c.via == "blocks"]:
            if total("blocks") <= self.max_block_points:
                break
            del self._crops[old]
        for old in [k for k in self._crops if k not in self._in_use]:
            if total() <= self.max_points:
                break
            del self._crops[old]

    def get_face(self, root: str | Path, scan: str, T: np.ndarray, face, cube_mm: float = CUBE_MM, *,
                 band_mm: float = BAND_MM) -> Crop:
        """Another scan's points for a face: from its block cache, the face's slab only (read each
        time: cheap, and not held); without one, the crop holding the face's whole box (:meth:`get`)."""
        from cloudet.data.block_cache import load_blocks

        path = scan_cloud_path(Path(root), scan)
        blocks = load_blocks(root, scan, path) if self.use_blocks else None
        if blocks is None:
            return self.get(root, scan, T, cube_mm=cube_mm, need=face.box(band_mm))
        return read_face_slab(path, scan, T, face, blocks, band_mm=band_mm)

    def sizes(self) -> dict:
        return {f"{c.scan}@{np.round(c.centre).astype(int).tolist()}": int(len(c.points)) for c in self._crops.values()}

    def points(self) -> int:
        return int(sum(len(c.points) for c in self._crops.values()))

    def nbytes(self) -> int:
        return int(sum(c.points.nbytes + c.index.nbytes for c in self._crops.values()))

    def clear(self) -> None:
        self._crops.clear()
        self._in_use = set()
