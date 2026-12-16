"""Minimal PLY point reader/writer (numpy only, no Open3D dependency).

Reads x, y, z from ascii or binary_little_endian PLY files, preserving
double precision. Extra per-vertex properties are skipped. Open3D-written
group files (binary, double x/y/z) are the primary target.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused

__all__ = ["read_ply_count", "read_ply_xyz", "read_ply_xyz_in_box", "read_ply_xyz_rows", "vertex_row_indices",
           "write_ply_xyz"]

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


def _parse_header(stream: BinaryIO) -> tuple[str, int, list[tuple[str, str]], int]:
    """Return (format, n_vertex, [(name, dtype), ...], header_end_offset)."""
    magic = stream.readline().strip()
    if magic != b"ply":
        raise InvalidPointCloud("not a PLY file")

    fmt = None
    n_vertex = None
    props: list[tuple[str, str]] = []
    in_vertex = False
    first_element = None

    while True:
        line = stream.readline()
        if not line:
            raise InvalidPointCloud("unexpected end of PLY header")
        tokens = line.decode("ascii", errors="replace").strip().split()
        if not tokens:
            continue
        keyword = tokens[0]
        if keyword in ("format", "element", "property") and len(tokens) < 3:
            raise InvalidPointCloud(f"incomplete PLY {keyword} declaration")
        if keyword == "format":
            fmt = tokens[1]
        elif keyword == "comment":
            continue
        elif keyword == "element":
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
        elif keyword == "property" and in_vertex:
            if tokens[1] == "list":
                raise InvalidPointCloud("list properties on vertex element are not supported")
            dtype = _PLY_TYPES.get(tokens[1])
            if dtype is None or any(name == tokens[-1] for name, _ in props):
                raise InvalidPointCloud(f"invalid PLY vertex property {tokens[-1]!r}")
            props.append((tokens[-1], dtype))
        elif keyword == "end_header":
            break

    _check_ply_header(fmt, n_vertex, props)
    return fmt, n_vertex, props, stream.tell()


def _check_ply_header(fmt, n_vertex, props):
    """Require a supported vertex layout before reading coordinate values."""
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
    path: Path, offset: int, n_vertex: int, dtype: np.dtype
) -> np.ndarray:
    count = n_vertex * 3
    _check_binary_payload(path, offset, n_vertex, 3 * dtype.itemsize)
    with path.open("rb") as stream:
        stream.seek(offset)
        values = np.fromfile(stream, dtype=dtype, count=count)
    if values.size != count:
        raise InvalidPointCloud(
            f"binary PLY truncated: got {values.size} values, expected {count}"
        )
    return values.reshape(n_vertex, 3).astype(np.float64, copy=False)


def _read_double_xyz_prefix(
    path: Path, offset: int, n_vertex: int, vertex_size: int
) -> np.ndarray:
    """Read the three contiguous doubles at the start of each vertex."""
    byte_count = n_vertex * vertex_size
    double_size = np.dtype(np.float64).itemsize
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = np.fromfile(stream, dtype=np.uint8, count=byte_count)
    if raw.size != byte_count:
        raise InvalidPointCloud(
            f"binary PLY truncated: got {raw.size} bytes, expected {byte_count}"
        )
    return (
        raw.reshape(n_vertex, vertex_size)[:, :3 * double_size]
        .reshape(n_vertex, 3, double_size)
        .view(np.float64)
        .reshape(n_vertex, 3)
        .copy()
    )


def _read_binary_xyz(
    path: Path, offset: int, n_vertex: int, props: list[tuple[str, str]]
) -> np.ndarray:
    """Load x/y/z from a binary_little_endian vertex block."""
    double_xyz = [("x", "f8"), ("y", "f8"), ("z", "f8")]
    if props == double_xyz:
        return _read_binary_xyz_only(path, offset, n_vertex, np.dtype(np.float64))
    if props == [("x", "f4"), ("y", "f4"), ("z", "f4")]:
        return _read_binary_xyz_only(path, offset, n_vertex, np.dtype(np.float32))

    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    if n_vertex >= _MMAP_MIN_VERTICES:
        data = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    elif props[:3] == double_xyz:
        return _read_double_xyz_prefix(path, offset, n_vertex, dtype.itemsize)
    else:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = np.fromfile(stream, dtype=dtype, count=n_vertex)
        if len(data) != n_vertex:
            raise InvalidPointCloud(
                f"binary PLY truncated: got {len(data)} of {n_vertex} vertices"
            )
    return _vertex_coordinates(data)


def _vertex_coordinates(records: np.ndarray) -> np.ndarray:
    """Copy the coordinate fields of structured vertex records into XYZ order."""
    points = np.empty((len(records), 3), dtype=np.float64)
    for axis, name in enumerate(("x", "y", "z")):
        points[:, axis] = records[name]
    return points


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
    with open(path, "rb") as stream:
        fmt, n_vertex, props, offset = _parse_header(stream)

        if fmt == "ascii":
            names = [p[0] for p in props]
            columns = [names.index(axis) for axis in ("x", "y", "z")]
            try:
                data = np.loadtxt(stream, dtype=np.float64, max_rows=n_vertex, ndmin=2, usecols=columns)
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
    with open(path, "rb") as stream:
        fmt, n_vertex, props, offset = _parse_header(stream)
    if fmt == "ascii":
        xyz = read_ply_xyz(path)
        mask = np.asarray(keep(validate_xyz(xyz, path)), dtype=bool)
        return xyz[mask], np.flatnonzero(mask)
    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    mapped_vertices = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    kept_points, kept_indices = [], []
    for start in range(0, n_vertex, chunk):
        xyz = _vertex_coordinates(mapped_vertices[start:start + chunk])
        mask = np.asarray(keep(validate_xyz(xyz, path)), dtype=bool)
        if mask.any():
            kept_points.append(xyz[mask])
            kept_indices.append(np.flatnonzero(mask) + start)
    del mapped_vertices
    if not kept_points:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    if len(kept_points) == 1:
        return kept_points[0], kept_indices[0].astype(np.int64, copy=False)
    return np.concatenate(kept_points), np.concatenate(kept_indices).astype(np.int64, copy=False)


def vertex_row_indices(rows, vertex_count: int | None = None, *, label="vertex rows") -> np.ndarray:
    """Require one-dimensional nonnegative integer indices within any known vertex count."""
    indices = np.asarray(rows)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError(f"{label}: expected a sequence of integer vertex numbers")
    if indices.size:
        last = np.iinfo(np.int64).max if vertex_count is None else vertex_count - 1
        if int(indices.min()) < 0 or int(indices.max()) > last:
            valid = "nonnegative int64" if vertex_count is None else f"0..{last}"
            raise IndexError(f"{label}: vertex rows outside {valid}")
    return indices.astype(np.int64, copy=False)


def read_ply_xyz_rows(path: str | Path, rows) -> np.ndarray:
    """The vertices ``rows`` (increasing vertex numbers) as float64 (len(rows), 3): a binary file is
    memory-mapped and only those rows are read; an ASCII file is read whole."""
    path = Path(path)
    with open(path, "rb") as stream:
        fmt, n_vertex, props, offset = _parse_header(stream)
    rows = vertex_row_indices(rows, n_vertex, label=path.name)
    if fmt == "ascii":
        return read_ply_xyz(path)[rows]
    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    mapped_vertices = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    try:
        points = _vertex_coordinates(mapped_vertices[rows])
    finally:
        del mapped_vertices
    return validate_xyz(points, path, allow_empty=True)


def iter_ply_xyz(path: str | Path, *, chunk: int = 4_000_000):
    """The vertices in chunks: yields (first vertex number, xyz float64 of the chunk). A binary file is
    memory-mapped (only a chunk is held at once); an ASCII file is read whole (one chunk)."""
    path = Path(path)
    with open(path, "rb") as stream:
        fmt, n_vertex, props, offset = _parse_header(stream)
    if fmt == "ascii":
        yield 0, read_ply_xyz(path)
        return
    dtype = _vertex_dtype(props)
    _check_binary_payload(path, offset, n_vertex, dtype.itemsize)
    mapped_vertices = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n_vertex,))
    try:
        for start in range(0, n_vertex, chunk):
            xyz = _vertex_coordinates(mapped_vertices[start:start + chunk])
            yield start, validate_xyz(xyz, path)
    finally:
        del mapped_vertices


def read_ply_count(path: str | Path) -> int:
    """Number of vertices of a PLY file, from its header only."""
    with open(path, "rb") as stream:
        return _parse_header(stream)[1]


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


def write_ply_xyz(target: str | Path | BinaryIO, points: np.ndarray, binary: bool = True) -> None:
    """Write a double-precision PLY point cloud to a path or an open binary stream."""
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
    destination = open(target, "wb") if isinstance(target, (str, Path)) else nullcontext(target)
    with destination as stream:
        stream.write(header.encode("ascii"))
        if binary:
            points.astype("<f8").tofile(stream)
        else:
            np.savetxt(stream, points, fmt="%.12g")
