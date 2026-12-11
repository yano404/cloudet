"""Minimal PLY point reader/writer (numpy only, no Open3D dependency).

Reads x, y, z from ascii or binary_little_endian PLY files, preserving
double precision. Extra per-vertex properties are skipped. Open3D-written
group files (binary, double x/y/z) are the primary target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused

__all__ = ["read_ply_count", "read_ply_xyz", "read_ply_xyz_in_box", "read_ply_xyz_rows", "write_ply_xyz"]

class InvalidPointCloud(CalculationRefused):
    """A point file is malformed or has no usable coordinates."""


_PLY_TYPES = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}

# Prefer mmap over loading full vertex records when N is large.
_MMAP_MIN_VERTICES = 50_000


def _parse_header(f) -> tuple[str, int, list[tuple[str, str]], int]:
    """Return (format, n_vertex, [(name, dtype), ...], header_end_offset)."""
    magic = f.readline().strip()
    if magic != b"ply":
        raise InvalidPointCloud("not a PLY file")

    fmt = None
    n_vertex = None
    props: list[tuple[str, str]] = []
    in_vertex = False
    first_element = None

    while True:
        line = f.readline()
        if not line:
            raise InvalidPointCloud("unexpected end of PLY header")
        tokens = line.decode("ascii", errors="replace").strip().split()
        if not tokens:
            continue
        kw = tokens[0]
        if kw in ("format", "element", "property") and len(tokens) < 3:
            raise InvalidPointCloud(f"incomplete PLY {kw} declaration")
        if kw == "format":
            fmt = tokens[1]
        elif kw == "comment":
            continue
        elif kw == "element":
            if first_element is None:
                first_element = tokens[1]
            in_vertex = tokens[1] == "vertex"
            if in_vertex and (first_element != "vertex" or n_vertex is not None):
                raise InvalidPointCloud("PLY must have one vertex element, before any other elements")
            if in_vertex:
                try:
                    n_vertex = int(tokens[2])
                except ValueError as error:
                    raise InvalidPointCloud("PLY vertex count must be an integer") from error
            elif n_vertex is not None:
                # elements after vertex don't affect vertex reading
                in_vertex = False
        elif kw == "property" and in_vertex:
            if tokens[1] == "list":
                raise InvalidPointCloud("list properties on vertex element are not supported")
            dtype = _PLY_TYPES.get(tokens[1])
            if dtype is None or any(name == tokens[-1] for name, _ in props):
                raise InvalidPointCloud(f"invalid PLY vertex property {tokens[-1]!r}")
            props.append((tokens[-1], dtype))
        elif kw == "end_header":
            break

    if fmt is None or n_vertex is None:
        raise InvalidPointCloud("invalid PLY header (missing format or vertex element)")
    if fmt == "binary_big_endian":
        raise InvalidPointCloud("big-endian PLY is not supported")
    if fmt not in ("ascii", "binary_little_endian"):
        raise InvalidPointCloud(f"unsupported PLY format {fmt!r}")
    if n_vertex <= 0:
        raise InvalidPointCloud("point cloud has no vertices")
    for name in ("x", "y", "z"):
        if name not in [p[0] for p in props]:
            raise InvalidPointCloud(f"vertex property '{name}' not found")
    return fmt, n_vertex, props, f.tell()


def _vertex_dtype(props: list[tuple[str, str]]) -> np.dtype:
    return np.dtype([(name, "<" + t) for name, t in props])


def _check_binary_payload(path: Path, offset: int, n_vertex: int, itemsize: int) -> None:
    need = offset + n_vertex * itemsize
    if path.stat().st_size < need:
        raise InvalidPointCloud(
            f"binary PLY truncated: file has {path.stat().st_size} bytes, "
            f"need {need} for {n_vertex} vertices"
        )


def _read_binary_xyz_only(
    f, n_vertex: int, *, itemsize: int, count: int, out_dtype: np.dtype
) -> np.ndarray:
    buf = np.fromfile(f, dtype=out_dtype, count=count)
    if buf.size != count:
        raise InvalidPointCloud(
            f"binary PLY truncated: got {buf.size} values, expected {count}"
        )
    out = buf.reshape(n_vertex, 3)
    if out_dtype != np.float64:
        return out.astype(np.float64, copy=False)
    return out


def _read_binary_xyz(
    path: Path, offset: int, n_vertex: int, props: list[tuple[str, str]]
) -> np.ndarray:
    """Load x/y/z from a binary_little_endian vertex block."""
    dtype = _vertex_dtype(props)

    # Fast path: contiguous xyz-only clouds (common for cloudet groups / Open3D).
    if props == [("x", "f8"), ("y", "f8"), ("z", "f8")]:
        _check_binary_payload(path, offset, n_vertex, 24)
        with open(path, "rb") as f:
            f.seek(offset)
            return _read_binary_xyz_only(
                f, n_vertex, itemsize=24, count=n_vertex * 3, out_dtype=np.float64
            )

    if props == [("x", "f4"), ("y", "f4"), ("z", "f4")]:
        _check_binary_payload(path, offset, n_vertex, 12)
        with open(path, "rb") as f:
            f.seek(offset)
            return _read_binary_xyz_only(
                f, n_vertex, itemsize=12, count=n_vertex * 3, out_dtype=np.float32
            )

    # Fast path: double x/y/z first, extra vertex properties after.
    if (
        len(props) >= 3
        and props[0] == ("x", "f8")
        and props[1] == ("y", "f8")
        and props[2] == ("z", "f8")
    ):
        vertex_size = dtype.itemsize
        _check_binary_payload(path, offset, n_vertex, vertex_size)
        if n_vertex >= _MMAP_MIN_VERTICES:
            mm = np.memmap(
                path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,)
            )
            out = np.empty((n_vertex, 3), dtype=np.float64)
            out[:, 0] = mm["x"]
            out[:, 1] = mm["y"]
            out[:, 2] = mm["z"]
            return out
        with open(path, "rb") as f:
            f.seek(offset)
            raw = np.fromfile(f, dtype=np.uint8, count=n_vertex * vertex_size)
        if raw.size != n_vertex * vertex_size:
            raise InvalidPointCloud(
                f"binary PLY truncated: got {raw.size} bytes, "
                f"expected {n_vertex * vertex_size}"
            )
        return (
            raw.reshape(n_vertex, vertex_size)[:, :24]
            .reshape(n_vertex, 3, 8)
            .view(np.float64)
            .reshape(n_vertex, 3)
            .copy()
        )

    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    if n_vertex >= _MMAP_MIN_VERTICES:
        mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
        out = np.empty((n_vertex, 3), dtype=np.float64)
        out[:, 0] = mm["x"]
        out[:, 1] = mm["y"]
        out[:, 2] = mm["z"]
        return out

    with open(path, "rb") as f:
        f.seek(offset)
        data = np.fromfile(f, dtype=dtype, count=n_vertex)
    if len(data) != n_vertex:
        raise InvalidPointCloud(
            f"binary PLY truncated: got {len(data)} of {n_vertex} vertices"
        )
    out = np.empty((n_vertex, 3), dtype=np.float64)
    out[:, 0] = data["x"]
    out[:, 1] = data["y"]
    out[:, 2] = data["z"]
    return out


def validate_xyz(points: np.ndarray, source: str | Path, *, allow_empty: bool = False) -> np.ndarray:
    """Require a finite numeric array of XYZ coordinates."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "fiu":
        raise InvalidPointCloud(f"{source}: expected point coordinates with shape (N, 3)")
    if not allow_empty and not len(points):
        raise InvalidPointCloud(f"{source}: point cloud has no points")
    if not np.all(np.isfinite(points)):
        raise InvalidPointCloud(f"{source}: point cloud contains a non-finite coordinate")
    return points


def read_ply_xyz(path: str | Path) -> np.ndarray:
    """Read vertex x, y, z from a PLY file as float64, shape (N, 3)."""
    path = Path(path)
    with open(path, "rb") as f:
        fmt, n_vertex, props, offset = _parse_header(f)

        if fmt == "ascii":
            names = [p[0] for p in props]
            cols = [names.index(c) for c in ("x", "y", "z")]
            try:
                data = np.loadtxt(f, dtype=np.float64, max_rows=n_vertex, ndmin=2, usecols=cols)
            except ValueError as error:
                raise InvalidPointCloud(f"{path.name}: {error}") from error
            if data.shape != (n_vertex, 3):
                raise InvalidPointCloud(
                    f"ascii PLY shape mismatch: got {data.shape}, "
                    f"expected ({n_vertex}, 3)"
                )
            return validate_xyz(np.ascontiguousarray(data), path)

        return validate_xyz(_read_binary_xyz(path, offset, n_vertex, props), path)


def read_ply_xyz_in_box(path: str | Path, keep, *, chunk: int = 4_000_000) -> tuple[np.ndarray, np.ndarray]:
    """The vertices for which ``keep(xyz) -> bool mask`` holds, read in chunks (a binary file is
    memory-mapped: only a chunk and the kept points are held at once). Returns (xyz float64, their
    vertex indices)."""
    path = Path(path)
    with open(path, "rb") as f:
        fmt, n_vertex, props, offset = _parse_header(f)
    if fmt == "ascii":
        xyz = read_ply_xyz(path)
        m = np.asarray(keep(validate_xyz(xyz, path)), dtype=bool)
        return xyz[m], np.flatnonzero(m)
    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    pts, idx = [], []
    for s0 in range(0, n_vertex, chunk):
        rec = mm[s0:s0 + chunk]
        xyz = np.empty((len(rec), 3), dtype=np.float64)
        xyz[:, 0], xyz[:, 1], xyz[:, 2] = rec["x"], rec["y"], rec["z"]
        m = np.asarray(keep(validate_xyz(xyz, path)), dtype=bool)
        if m.any():
            pts.append(xyz[m])
            idx.append(np.flatnonzero(m) + s0)
    del mm
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    return np.concatenate(pts), np.concatenate(idx).astype(np.int64)


def read_ply_xyz_rows(path: str | Path, rows) -> np.ndarray:
    """The vertices ``rows`` (increasing vertex numbers) as float64 (len(rows), 3): a binary file is
    memory-mapped and only those rows are read; an ASCII file is read whole."""
    path = Path(path)
    rows = np.asarray(rows, dtype=np.int64)
    with open(path, "rb") as f:
        fmt, n_vertex, props, offset = _parse_header(f)
    if fmt == "ascii":
        return read_ply_xyz(path)[rows]
    if len(rows) and (rows.min() < 0 or rows.max() >= n_vertex):
        raise IndexError(f"{path.name}: vertex rows outside 0..{n_vertex - 1}")
    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    try:
        rec = mm[rows]
        out = np.empty((len(rows), 3), dtype=np.float64)
        out[:, 0], out[:, 1], out[:, 2] = rec["x"], rec["y"], rec["z"]
    finally:
        del mm
    return validate_xyz(out, path, allow_empty=True)


def iter_ply_xyz(path: str | Path, *, chunk: int = 4_000_000):
    """The vertices in chunks: yields (first vertex number, xyz float64 of the chunk). A binary file is
    memory-mapped (only a chunk is held at once); an ASCII file is read whole (one chunk)."""
    path = Path(path)
    with open(path, "rb") as f:
        fmt, n_vertex, props, offset = _parse_header(f)
    if fmt == "ascii":
        yield 0, read_ply_xyz(path)
        return
    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    try:
        for s0 in range(0, n_vertex, chunk):
            rec = mm[s0:s0 + chunk]
            xyz = np.empty((len(rec), 3), dtype=np.float64)
            xyz[:, 0], xyz[:, 1], xyz[:, 2] = rec["x"], rec["y"], rec["z"]
            yield s0, validate_xyz(xyz, path)
    finally:
        del mm


def read_ply_count(path: str | Path) -> int:
    """Number of vertices of a PLY file, from its header only."""
    with open(path, "rb") as f:
        return _parse_header(f)[1]


def _check_ascii_payload(stream, n_vertex, columns):
    read = 0
    for line in stream:
        fields = line.partition(b"#")[0].split()
        if not fields:
            continue
        if len(fields) < columns:
            raise InvalidPointCloud(f"ascii PLY truncated at vertex {read + 1}")
        read += 1
        if read == n_vertex:
            return
    raise InvalidPointCloud(f"ascii PLY truncated: got {read} vertices, expected {n_vertex}")


def check_ply(path: str | Path) -> int:
    """Read the vertex count and verify that the file contains the declared vertex records."""
    path = Path(path)
    with path.open("rb") as stream:
        fmt, n_vertex, props, offset = _parse_header(stream)
        if fmt == "ascii":
            _check_ascii_payload(stream, n_vertex, len(props))
        else:
            _check_binary_payload(path, offset, n_vertex, _vertex_dtype(props).itemsize)
    return n_vertex


def write_ply_xyz(path: str | Path, points: np.ndarray, binary: bool = True) -> None:
    """Write an (N, 3) array as a double-precision PLY point cloud."""
    points = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")

    fmt = "binary_little_endian" if binary else "ascii"
    header = (
        "ply\n"
        f"format {fmt} 1.0\n"
        "comment Created by cloudet\n"
        f"element vertex {len(points)}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        if binary:
            points.astype("<f8").tofile(f)
        else:
            np.savetxt(f, points, fmt="%.12g")
