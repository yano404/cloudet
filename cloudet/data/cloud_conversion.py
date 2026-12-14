"""Convert delimited-text point clouds (``x,y,z`` per line) to PLY.

numpy only. The output is double-precision ``binary_little_endian`` with
``property double x/y/z`` (the same layout as :func:`cloudet.core.plyio.write_ply_xyz`
and Open3D-written files), so coordinates survive the conversion bit for bit
(float32 would only resolve ~0.1 mm at ~2 m from the origin).

Input is streamed in chunks, so memory use is independent of file size.
The output is published only after the vertex count is finalised, so an
interrupted run leaves the destination untouched.
"""

from __future__ import annotations

import itertools
import shutil
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from os.path import lexists
from pathlib import Path
from typing import Callable

import numpy as np

from cloudet.data.files import write_atomic

__all__ = ["ConvertResult", "text_xyz_to_ply"]

# Header reserves a fixed-width vertex count so it can be patched in place
# once the number of parsed rows is known (single pass, no pre-count).
_COUNT_WIDTH = 20
_BYTES_PER_POINT = 24
_DELIMITERS = {
    "auto": "auto",
    "comma": ",",
    "semicolon": ";",
    "tab": "\t",
    "space": None,  # numpy: any whitespace
}


@dataclass(frozen=True)
class ConvertResult:
    """Outcome of one conversion."""

    src: Path
    dst: Path
    n_points: int
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]


def _sniff(path: Path, max_lines: int = 1000) -> tuple[str | None, float]:
    """Return (delimiter or None for whitespace, mean bytes per data line)."""
    sizes: list[int] = []
    delim: str | None = None
    found = False
    with open(path, "rb") as f:
        for raw in itertools.islice(f, max_lines * 4):
            s = raw.strip()
            if not s or s.startswith(b"#"):
                continue
            if not found:
                for cand, d in ((b",", ","), (b";", ";"), (b"\t", "\t")):
                    if cand in s:
                        delim = d
                        break
                found = True
            sizes.append(len(raw))
            if len(sizes) >= max_lines:
                break
    if not found:
        raise ValueError(f"no data lines found in {path}")
    return delim, float(np.mean(sizes))


def text_xyz_to_ply(
    src: str | Path,
    dst: str | Path | None = None,
    *,
    delimiter: str = "auto",
    chunk_rows: int = 4_000_000,
    overwrite: bool = False,
    free_margin_bytes: int = 1 << 30,
    progress: Callable[[int], None] | None = None,
) -> ConvertResult:
    """Convert the first three numeric columns to an atomic binary PLY.

    Read in bounded chunks and check the free-space margin before writing.
    If no destination is given, replace the source suffix with ``.ply``.
    """
    src = Path(src)
    dst = src.with_suffix(".ply") if dst is None else Path(dst)
    if delimiter not in _DELIMITERS:
        raise ValueError(f"delimiter must be one of {sorted(_DELIMITERS)}")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be >= 1")
    if src.resolve() == dst.resolve():
        raise ValueError("source and destination are the same file")

    result: ConvertResult

    def write(output):
        nonlocal result
        with src.open("r", encoding="utf-8-sig", newline=None) as source:
            count, lower, upper = _write_vertices(source, output, src, delimiter, delim, chunk_rows, progress)
        result = ConvertResult(src, dst, count, tuple(float(value) for value in lower),
                               tuple(float(value) for value in upper))

    with _reserve_output(dst, overwrite):
        sniffed, bytes_per_line = _sniff(src)
        delim = sniffed if _DELIMITERS[delimiter] == "auto" else _DELIMITERS[delimiter]
        _check_conversion_space(src, dst.parent, bytes_per_line, free_margin_bytes)
        write_atomic(dst, write, mkdir=False)
    return result


@contextmanager
def _reserve_output(destination, overwrite):
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f".{destination.name}.cloudet-convert.lock")
    try:
        lock.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(f"Conversion lock already exists: {lock}") from None
    try:
        if not overwrite and lexists(destination):
            raise FileExistsError(str(destination))
        yield
    finally:
        lock.unlink()


def _check_conversion_space(source, directory, bytes_per_line, free_margin):
    """Require space for the estimated point count before streaming the file."""
    estimated_points = int(source.stat().st_size / bytes_per_line) + 1
    needed = estimated_points * _BYTES_PER_POINT + free_margin
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise OSError(
            f"not enough free space on {directory}: about {needed / 1e9:.2f} GB "
            f"needed (estimated {estimated_points} points), {free / 1e9:.2f} GB free"
        )


def _write_header(output):
    output.write(
        b"ply\n"
        b"format binary_little_endian 1.0\n"
        b"comment Created by cloudet convert\n"
        b"element vertex "
    )
    count_position = output.tell()
    output.write(
        b" " * _COUNT_WIDTH + b"\n"
        b"property double x\n"
        b"property double y\n"
        b"property double z\n"
        b"end_header\n"
    )
    return count_position


def _coordinate_rows(lines, src, mode, delimiter, count):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # an all-blank chunk
        try:
            points = np.loadtxt(
                lines, dtype=np.float64, delimiter=delimiter, comments="#", usecols=(0, 1, 2), ndmin=2,
            )
        except IndexError as error:
            raise ValueError(
                f"{src}: expected at least 3 columns (delimiter {mode!r}; around row {count + 1})"
            ) from error
        except ValueError as error:
            raise ValueError(f"{src}: could not parse numbers around row {count + 1}: {error}") from error
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        first_bad = int(np.argmax(~finite))
        raise ValueError(f"{src}: non-finite coordinate near data row {count + first_bad + 1}")
    return points


def _write_vertices(source, output, src, mode, delimiter, chunk_rows, progress):
    count_position = _write_header(output)
    count = 0
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    while lines := list(itertools.islice(source, chunk_rows)):
        points = _coordinate_rows(lines, src, mode, delimiter, count)
        if points.size == 0:
            continue
        points = np.ascontiguousarray(points, dtype="<f8")
        points.tofile(output)
        lower = np.minimum(lower, points.min(axis=0))
        upper = np.maximum(upper, points.max(axis=0))
        count += len(points)
        if progress is not None:
            progress(count)
    if count == 0:
        raise ValueError(f"{src}: no points parsed")
    output.seek(count_position)
    output.write(f"{count:<{_COUNT_WIDTH}d}".encode("ascii"))
    return count, lower, upper


def conversion_output_paths(inputs: list[Path], output: str | None) -> list[Path]:
    """Plan all conversion destinations and reject collisions before writing."""
    directory = Path(output) if output is not None else None
    if directory is not None and directory.suffix.lower() == ".ply":
        if len(inputs) != 1:
            raise ValueError("-o must be a directory when converting several inputs")
        return [directory]

    destinations = [source.with_suffix(".ply") if directory is None else directory / source.with_suffix(".ply").name
                    for source in inputs]
    seen = set()
    for destination in destinations:
        target = destination.resolve()
        if target in seen:
            raise ValueError(f"Multiple inputs map to the same output: {destination}")
        seen.add(target)
    return destinations
