"""Read one committed Mark plane and validate its point attachments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np

from cloudet.core.plyio import check_ply, vertex_row_indices
from cloudet.data.files import FileVersion, read_bytes
from cloudet.data.formats import MARK_PLANE, load_payload
from cloudet.data.records import UnsupportedRecord
from cloudet.data.schema import circle_from_json, plane_from_json

from .paths import parse_name, plane_record_name


FILES_VERSION = 2


class UnreadablePlaneInliers(ValueError):
    """A declared fitted-plane inlier attachment could not be opened."""


@dataclass(frozen=True)
class PlaneFileVersion:
    """The record and point attachments that belonged to one saved plane."""

    source: FileVersion
    ply: FileVersion | None
    indices: FileVersion | None

    @classmethod
    def capture_plane_files(cls, source, ply, indices):
        """Identify the files without reading their points."""
        return cls(FileVersion.from_stat(source.stat()),
                   None if ply is None else FileVersion.from_stat(ply.stat()),
                   None if indices is None else FileVersion.from_stat(indices.stat()))


@dataclass(frozen=True)
class PlaneFiles:
    """A readable plane, its record and the attached point files."""

    plane_id: int
    doc: dict
    source: Path
    gen: int
    ply: Path | None
    indices: Path | None
    version: PlaneFileVersion
    inliers: Mapping[tuple[str, int | None], Path] = field(default_factory=dict)
    index_count: int | None = None

    def outline_files_match(self) -> bool:
        """Whether the saved outline still has the same record and point files."""
        try:
            return self.version == PlaneFileVersion.capture_plane_files(self.source, self.ply, self.indices)
        except FileNotFoundError:
            return False

    @property
    def names(self) -> set[str]:
        """The live record and all files belonging to its generation."""
        paths = (*self.inliers.values(), self.ply, self.indices)
        return {plane_record_name(self.plane_id), *(path.name for path in paths if path is not None)}


def read_plane_record(folder: Path, plane_id: int, source: Path | None = None, *,
                      editable=False, document: dict | None = None) -> PlaneFiles:
    """Validate the record and the point files, reporting damaged input as unreadable."""
    folder = Path(folder)
    source = Path(source) if source is not None else folder / plane_record_name(plane_id)
    try:
        source_version = FileVersion.from_stat(source.stat())
        document, entries, generation = _plane_record_details(source, plane_id, document)
        ply = _named(folder, plane_id, generation, document.get("ply_file"), "ply")
        indices = _named(folder, plane_id, generation, document.get("indices_file"), "indices")
        version = PlaneFileVersion.capture_plane_files(source, ply, indices)
        if version.source != source_version:
            raise ValueError("plane record changed while reading its attachments")
        index_count = _check_points(ply, indices, document.get("num_points"), editable)
        inliers = _read_inliers(folder, plane_id, generation, entries, document.get("name", f"p{plane_id}"))
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError(f"cannot read plane record ({type(error).__name__}: {error})") from error
    return PlaneFiles(plane_id, document, source, generation, ply, indices, version, inliers, index_count=index_count)


def read_plane_generation(source: Path, plane_id: int) -> int | None:
    """Identify the committed generation from the record without opening attachments."""
    document, entries, generation = _plane_record_details(source, plane_id)
    if not generation:
        return None
    for role, index, value in _attachment_names(document, entries):
        _attachment_name(plane_id, generation, value, role, index)
    return generation


def _plane_record_details(source, plane_id, document=None):
    if document is None:
        document = load_payload(source, MARK_PLANE)
    if document["plane_id"] != plane_id or document.get("files") != FILES_VERSION:
        raise ValueError("invalid plane number or storage generation")
    entries = _geometry_entries(document)
    return document, entries, _generation(document, entries, source)


def _geometry_entries(document):
    fit = document.get("fit")
    if fit is None:
        return []
    if not isinstance(fit, dict) or set(fit) - {"plane", "circles"}:
        raise ValueError("fit must hold one plane and its circles")
    entries = []
    plane = fit.get("plane")
    if plane is not None:
        if isinstance(plane, dict) and "abcd" in plane:
            raise UnsupportedRecord("This plane uses an unsupported coefficient format.")
        plane_from_json(plane)
        entries.append(("plane", None, plane))
    circles = fit.get("circles", [])
    if not isinstance(circles, list):
        raise ValueError("fit.circles must be an array")
    indices = set()
    for fallback, circle in enumerate(circles):
        circle_from_json(circle)
        index = int(circle.get("circle_index", fallback))
        if index in indices:
            raise ValueError(f"two circles have index {index}")
        indices.add(index)
        entries.append(("cir", index, circle))
    return entries


def _attachment_names(document, entries):
    yield "ply", None, document.get("ply_file")
    yield "indices", None, document.get("indices_file")
    for role, index, entry in entries:
        yield role, index, entry.get("inlier_indices_file")


def _generation(document, entries, source):
    generations = {parts.gen for _, _, name in _attachment_names(document, entries) if isinstance(name, str)
                   and (parts := parse_name(name)) is not None}
    if len(generations) > 1:
        raise ValueError("names attachments of different generations")
    generation = generations.pop() if generations else 0
    unfinished = parse_name(source.name)
    if unfinished is not None and unfinished.role == "tmp":
        if generation and unfinished.gen != generation:
            raise ValueError("an unfinished save of another generation")
        return unfinished.gen
    return generation


def _attachment_name(plane_id, generation, value, role, index):
    if value is None:
        return None
    name = parse_name(value) if isinstance(value, str) else None
    if name is None or (name.plane_id, name.gen, name.role, name.index) != (plane_id, generation, role, index):
        raise ValueError(f"names {value!r}, not its own {role} attachment")
    return value


def _named(folder, plane_id, generation, value, role, index=None):
    name = _attachment_name(plane_id, generation, value, role, index)
    if name is None:
        return None
    path = folder / name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{value} is missing or points outside the plane")
    return path


def _read_inliers(folder, plane_id, generation, entries, plane_name):
    inliers = {}
    for role, index, record in entries:
        reported = record.pop("inlier_indices_file", None)
        try:
            path = _named(folder, plane_id, generation, reported, role, index)
            if path is not None:
                _npy_length(path)
                inliers[(role, index)] = path
        except (OSError, ValueError, EOFError) as error:
            if role == "plane":
                reason = str(error)
                if isinstance(reported, str) and reported not in reason:
                    reason = f"{reported}: {reason}"
                raise UnreadablePlaneInliers(f"{plane_name}: {reason}") from error
            raise
    return inliers


def read_vertex_attachment(path: Path, *, capture=True, label=None) -> np.ndarray:
    """Read and validate vertex numbers, capturing the input bytes when requested."""
    source = BytesIO(read_bytes(path)) if capture else path
    return vertex_row_indices(np.load(source, allow_pickle=False), label=path.name if label is None else label)


def read_plane_inlier_region(plane: PlaneFiles) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the picked region's scan rows and the fitted plane's validated inlier mask."""
    path = plane.inliers.get(("plane", None))
    if path is None:
        return None
    if plane.indices is None:
        raise ValueError(f"{path.name}: the plane has no saved region vertex numbers")
    indices = read_vertex_attachment(plane.indices)
    inliers = read_vertex_attachment(path)
    mask = np.isin(indices, inliers)
    if not np.array_equal(np.sort(indices[mask]), np.sort(inliers)):
        raise ValueError(f"{path.name}: inliers do not belong to the saved plane region")
    geometry = plane.doc["fit"]["plane"]
    for field in ("inlier_n", "n_points"):
        count = geometry.get(field)
        if count is not None and (type(count) is not int or count != len(inliers)):
            raise ValueError(f"{path.name}: {field} does not match the saved inlier count")
    if not len(inliers):
        raise ValueError(f"{path.name}: the fitted plane has no inliers")
    return indices, mask


def _npy_length(path: Path) -> int:
    """Length of a 1-D integer npy after checking the header and payload size."""
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        shape, _fortran, dtype = np.lib.format._read_array_header(stream, version)
        offset = stream.tell()
    if len(shape) != 1 or dtype.kind not in "iu":
        raise ValueError(f"{path.name} holds {dtype} {shape}, not integers")
    if path.stat().st_size < offset + shape[0] * dtype.itemsize:
        raise ValueError(f"{path.name} is truncated")
    return int(shape[0])


def _check_points(ply, indices, point_count, editable):
    if indices is None and editable:
        raise ValueError("point indices file is missing; the plane cannot be edited")
    index_count = None
    for path, count_points in ((indices, _npy_length), (ply, check_ply)):
        if path is not None:
            count = count_points(path)
            if isinstance(point_count, int) and count != point_count:
                raise ValueError(f"{path.name} holds {count} points, the plane {point_count}")
            if path == indices:
                index_count = count
    return index_count
