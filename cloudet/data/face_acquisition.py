"""Store the scan regions and Mark planes found for one adjustment."""

from dataclasses import dataclass, field, replace
from pathlib import Path
import re

from cloudet.data.survey.paths import SURVEY_RESULTS
from cloudet.data.files import (
    capture_reads, content_digest, file_digest_if_readable, is_sha256_digest, json_digest, project_reader,
    project_writer, remove_file, track_publications, write_atomic, write_npy_atomic,
)
from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.object_faces import Source
from cloudet.data.project_updates import project_update, register_restore_check, retain_project_evidence
from cloudet.data.records import InvalidRecord, RecordFormat, read_record, write_record


FACE_ACQUISITION = RecordFormat("cloudet.face_acquisition", 2)
CONFIRMED_ACQUISITION = RecordFormat("cloudet.confirmed_face_acquisition", 1)
ADJUSTMENT_ID = re.compile(r"[A-Za-z0-9_-]+")
_CONFIRMED_PREFIX = "acquisition-confirmed-"


@dataclass(frozen=True)
class FaceCandidates:
    """Extracted original vertices before allocating them to a face."""

    key: str
    sources: tuple[Source, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class AcquiredFace:
    """Sources found automatically, or the reason no scan region was found."""

    sources: tuple[Source, ...] = ()
    reason: str = ""
    sticker_names: tuple[str, ...] = ()
    photo_names: tuple[str, ...] = ()
    inputs: dict = field(default_factory=dict)
    stale: bool = False
    limited_by_assignments: bool = False
    candidates: FaceCandidates | None = None

    @property
    def scans(self):
        """List the contributing scans in the same order as the sources."""
        return tuple(dict.fromkeys(source.scan for source in self.sources))


@dataclass(frozen=True)
class FaceAcquisition:
    """An adjustment's automatic regions, independently of manual object edits."""

    solution: str
    faces: dict[str, AcquiredFace] = field(default_factory=dict)
    notices: tuple[str, ...] = ()
    ownership_version: str | None = None
    result_key: str | None = None
    scan_input_version: str | None = None
    mark_claims: dict = field(default_factory=dict)
    derived_find_version: str | None = None


def face_acquisition_path(root, solution):
    """Locate the automatic result for an adjustment ID."""
    if not isinstance(solution, str) or ADJUSTMENT_ID.fullmatch(solution) is None:
        raise ValueError(f"invalid adjustment ID {solution!r}")
    return Path(root) / SURVEY_RESULTS / solution / "face_acquisition.json"


def cached_face_acquisition_path(root, solution, result_key):
    """Locate a retained result by its calculation key within an adjustment."""
    if not is_sha256_digest(result_key):
        raise ValueError("invalid face acquisition result key")
    return face_acquisition_path(root, solution).with_name(f"acquisition-{result_key}.json")


def confirmed_acquisition_path(root, solution, result_key):
    """Locate the confirmed contents shared by indexes for one search."""
    return cached_face_acquisition_path(root, solution, result_key).with_name(f"{_CONFIRMED_PREFIX}{result_key}.json")


def is_face_acquisition_input(relative_path, solution):
    """Recognize this adjustment's current Find index and confirmed record paths."""
    path = Path(relative_path)
    active = face_acquisition_path("", solution)
    if path == active:
        return True
    if path.parent != active.parent:
        return False
    key = path.stem.removeprefix(_CONFIRMED_PREFIX)
    return is_sha256_digest(key) and path == confirmed_acquisition_path("", solution, key)


@dataclass(frozen=True)
class AcquisitionIndex:
    """An acquisition's metadata and face entries, with attachments still unopened."""

    folder: Path
    acquisition: FaceAcquisition
    entries: dict
    candidates: dict

    def load_face(self, identity, *, listing):
        """Decode one saved face, loading vertex attachments only if requested."""
        entry = self.entries[identity]
        inputs = entry.get("inputs")
        sources = tuple(source_from_record(row, self.folder, f"face {identity}", listing=listing)
                        for row in entry["sources"])
        return AcquiredFace(sources, entry["reason"], tuple(entry["stickers"]), tuple(entry["photogrammetry"]),
                            inputs if isinstance(inputs, dict) else {},
                            limited_by_assignments=entry.get("limited_by_assignments", False))


def read_acquisition_index(root, solution, *, result_key=None, contents=None):
    """Read a saved Find index and check that it identifies the requested search."""
    active = face_acquisition_path(root, solution)
    path = active if result_key is None else cached_face_acquisition_path(root, solution, result_key)
    with project_reader(root):
        index = _read_index_body(path, solution, result_key, contents=contents)
        if index is None:
            return None
        key = index["result_key"]
        if key is None:
            confirmed = index["confirmed"]
        else:
            with capture_reads(isolated=True):
                other = (_read_index_body(cached_face_acquisition_path(root, solution, key), solution, key)
                         if result_key is None else _read_index_body(active, solution, compare_to=key))
            _require_confirmed_digest(index["confirmed_sha256"], other)
            confirmed_path = confirmed_acquisition_path(root, solution, key)
            confirmed = _referenced_confirmed(index, confirmed_path)
        return _acquisition_index(path, index, confirmed)


def _read_index_body(path, solution, result_key=None, *, compare_to=None, contents=None):
    try:
        body = read_record(path, FACE_ACQUISITION, contents=contents)["body"]
    except FileNotFoundError:
        return None
    if body.get("solution") != solution:
        raise InvalidRecord("face acquisition belongs to another adjustment")
    saved_key = body.get("result_key")
    if "result_key" not in body or (saved_key is not None and not is_sha256_digest(saved_key)):
        raise InvalidRecord("invalid Find result key")
    if result_key is not None and saved_key != result_key:
        raise InvalidRecord("face acquisition belongs to another search")
    if compare_to is not None and saved_key is not None and saved_key != compare_to:
        return None
    if saved_key is None:
        if body.keys() != {"solution", "result_key", "confirmed", "candidates"}:
            raise InvalidRecord("a Find result without a search key must contain its confirmed contents")
        _require_confirmed_identity(body["confirmed"], solution, None)
        if compare_to is not None:
            return None
    elif (body.keys() != {"solution", "result_key", "confirmed_sha256", "candidates"}
          or not is_sha256_digest(body["confirmed_sha256"])):
        raise InvalidRecord("invalid reference to the confirmed Find result")
    return body


def _read_confirmed(path, solution, key):
    try:
        body = read_record(path, CONFIRMED_ACQUISITION)["body"]
    except FileNotFoundError:
        return None
    _require_confirmed_identity(body, solution, key)
    return body


def _require_confirmed_identity(body, solution, key):
    if not isinstance(body, dict) or body.get("solution") != solution:
        raise InvalidRecord("confirmed Find result belongs to another adjustment")
    if "result_key" not in body or body["result_key"] != key:
        raise InvalidRecord("confirmed Find result belongs to another search")


def _acquisition_index(path, index, confirmed):
    faces = confirmed.get("faces")
    if (not isinstance(faces, dict) or any(not isinstance(entry, dict) for entry in faces.values())
            or not isinstance(confirmed.get("notices"), (list, tuple))):
        raise InvalidRecord("face acquisition must list its faces and notices")
    candidates = index["candidates"]
    if (not isinstance(candidates, dict) or not candidates.keys() <= faces.keys()
            or any(not isinstance(entry, dict) for entry in candidates.values())):
        raise InvalidRecord("Find candidates must refer to its confirmed faces")
    selection_version = confirmed.get("derived_find_version")
    if selection_version is not None and not is_sha256_digest(selection_version):
        raise InvalidRecord("invalid Find selection version")
    acquisition = FaceAcquisition(confirmed["solution"], notices=tuple(confirmed["notices"]),
                                  ownership_version=confirmed.get("ownership_version"),
                                  result_key=confirmed["result_key"], scan_input_version=confirmed.get("scan_input_version"),
                                  mark_claims=confirmed.get("mark_claims", {}),
                                  derived_find_version=selection_version)
    return AcquisitionIndex(path.parent, acquisition, faces, candidates)


def _confirmed_digest(body):
    return json_digest(body, separators=(",", ":"), ensure_ascii=False)


def _referenced_confirmed(index, path):
    body = _read_confirmed(path, index["solution"], index["result_key"])
    if body is None:
        raise InvalidRecord("The confirmed contents of the saved Find result are missing.")
    if _confirmed_digest(body) != index["confirmed_sha256"]:
        raise InvalidRecord("The saved Find index does not match its confirmed contents.")
    return body


def _require_confirmed_digest(expected, index):
    if index is not None and index["confirmed_sha256"] != expected:
        raise InvalidRecord("Saved Find results for the same key have different confirmed contents.")


def load_face_acquisition(root, solution, *, listing=False, only=None, result_key=None):
    """Read a result and its requested regions, independently of current inputs."""
    index = read_acquisition_index(root, solution, result_key=result_key)
    if index is None:
        return None
    faces = {identity: index.load_face(identity, listing=listing) for identity in index.entries
             if only is None or identity == only}
    return replace(index.acquisition, faces=faces)


def load_face_candidates(root, solution, keys, *, result_key=None):
    """Read the extracted regions whose inputs still match the requested search keys."""
    index = read_acquisition_index(root, solution, result_key=result_key)
    if index is None:
        return {}
    candidates = {}
    for identity, previous in index.candidates.items():
        if keys.get(identity) == previous["key"]:
            sources = tuple(source_from_record(row, index.folder, f"face {identity}") for row in previous["sources"])
            candidates[identity] = FaceCandidates(previous["key"], sources, previous["reason"])
    return candidates


def _acquired_face_record(face, regions):
    return {"sources": [source_to_record(source, regions) for source in face.sources],
            "reason": face.reason, "stickers": face.sticker_names, "photogrammetry": face.photo_names,
            "inputs": face.inputs, "limited_by_assignments": face.limited_by_assignments}


def _candidate_record(candidate, regions):
    return {"key": candidate.key, "reason": candidate.reason,
            "sources": [source_to_record(source, regions) for source in candidate.sources]}


def _verify_region_attachments(folder, *groups):
    checked = {}
    for group in groups:
        for identity, entry in group.items():
            for source in entry["sources"]:
                region = source.get("region")
                if region is not None:
                    evidence = region["file"], region["n"], region["sha256"]
                    if evidence not in checked:
                        source_from_record(source, folder, f"face {identity}")
                        checked[evidence] = folder / region["file"]
    return tuple(checked.values())


def _register_active_restore(root, path):
    def check(contents):
        with capture_reads(isolated=True) as records:
            index = read_acquisition_index(root, path.parent.name, contents=contents)
        _verify_region_attachments(index.folder, index.entries)
        return records

    register_restore_check(root, path, check)


@dataclass(frozen=True)
class AcquisitionWrite:
    """The index and immutable region files of one acquisition publication."""

    path: Path
    cached: Path | None
    confirmed_path: Path | None
    index: dict
    confirmed: dict
    regions: dict
    active: bool

    def publication_paths(self):
        """List files that will change, for rollback together with the operation."""
        self._require_confirmed_result()
        targets = [self.path] if self.active else []
        return (*targets, *self._retained_paths())

    def _retained_paths(self):
        indexes = (self.confirmed_path, self.cached)
        return (*(target for target in indexes if target is not None and not target.is_file()),
                *(target for name in self.regions if not (target := self.path.parent / "picks" / name).is_file()))

    def _require_confirmed_result(self):
        if self.cached is None:
            return
        solution, key = self.index["solution"], self.index["result_key"]
        digest = self.index["confirmed_sha256"]
        with capture_reads(isolated=True):
            retained = _read_index_body(self.cached, solution, key)
            active = _read_index_body(self.path, solution, compare_to=key)
            _require_confirmed_digest(digest, retained)
            _require_confirmed_digest(digest, active)
            saved = _read_confirmed(self.confirmed_path, solution, key)
            if saved is None:
                if retained is not None or active is not None:
                    raise InvalidRecord("The confirmed contents of the saved Find result are missing.")
            elif _confirmed_digest(saved) != digest:
                raise InvalidRecord("Saved Find results for the same key have different confirmed contents.")

    def store(self, root, *, inputs):
        """Complete the retained result before publishing the requested selection."""
        with project_writer(root):
            self._require_confirmed_result()
            targets = self._retained_paths()
            if targets:
                with project_update(root, targets):
                    points = self._store_retained(root, inputs)
                    self._retain_evidence(root, points)
            else:
                self._retain_evidence(root, self._verify_regions())
            if self.active:
                target = self._write_index(root, self.path, inputs)
                _register_active_restore(root, target)
                return target
        return self.cached

    def _verify_regions(self):
        return _verify_region_attachments(self.path.parent, self.confirmed["faces"], self.index["candidates"])

    def _retain_evidence(self, root, points):
        indexes = () if self.cached is None else (self.cached, self.confirmed_path)
        retain_project_evidence(root, (*indexes, *points))

    def _store_retained(self, root, inputs):
        for name, region in self.regions.items():
            target = self.path.parent / "picks" / name
            if not target.is_file():
                write_npy_atomic(target, region)
        points = self._verify_regions()
        if self.confirmed_path is not None and not self.confirmed_path.is_file():
            with capture_reads(isolated=True):
                write_record(self.confirmed_path, CONFIRMED_ACQUISITION, self.confirmed, root=root)
        if self.cached is not None and not self.cached.is_file():
            self._write_index(root, self.cached, inputs)
        return points

    def _write_index(self, root, path, inputs):
        def verify_reference(_source, target):
            if target == path and self.confirmed_path is not None:
                with capture_reads(isolated=True):
                    _referenced_confirmed(self.index, self.confirmed_path)

        with track_publications(verify_reference):
            return write_record(path, FACE_ACQUISITION, self.index, root=root, inputs=inputs)


def prepare_acquisition_write(root, acquisition, *, active=True):
    """Prepare the complete index and point attachments without writing files."""
    path = face_acquisition_path(root, acquisition.solution)
    regions = {}
    confirmed = {
        "solution": acquisition.solution,
        "faces": {identity: _acquired_face_record(face, regions) for identity, face in acquisition.faces.items()},
        "notices": acquisition.notices,
        "ownership_version": acquisition.ownership_version,
        "result_key": acquisition.result_key,
    }
    if acquisition.scan_input_version is not None:
        confirmed["scan_input_version"] = acquisition.scan_input_version
    if acquisition.mark_claims:
        confirmed["mark_claims"] = acquisition.mark_claims
    if acquisition.derived_find_version is not None:
        confirmed["derived_find_version"] = acquisition.derived_find_version
    key = acquisition.result_key
    cached = None if key is None else cached_face_acquisition_path(root, acquisition.solution, key)
    if not active and cached is None:
        raise ValueError("A historical Find result needs a search key.")
    shared = None if key is None else confirmed_acquisition_path(root, acquisition.solution, key)
    index = {
        "solution": acquisition.solution,
        "result_key": key,
        "candidates": {identity: _candidate_record(face.candidates, regions)
                       for identity, face in acquisition.faces.items() if face.candidates is not None},
    }
    if shared is None:
        index["confirmed"] = confirmed
    else:
        index["confirmed_sha256"] = _confirmed_digest(confirmed)
    _acquisition_index(path, index, confirmed)
    return AcquisitionWrite(path, cached, shared, index, confirmed, regions, active)


def save_face_acquisition(root, acquisition, *, inputs=()):
    """Publish the attachments first, and expose the whole result at once."""
    return prepare_acquisition_write(root, acquisition).store(root, inputs=inputs)


def clear_face_acquisition(root, solution):
    """Remove the current selection while preserving its reusable evidence."""
    path = face_acquisition_path(root, solution)
    with project_writer(root):
        remove_file(path)
        _register_active_restore(root, path)


def adopt_cached_face_acquisition(root, solution, result_key):
    """Restore an already validated acquisition and keep its original provenance."""
    cached = cached_face_acquisition_path(root, solution, result_key)
    with project_writer(root), capture_reads(isolated=True) as records:
        selected = read_acquisition_index(root, solution, result_key=result_key)
        if selected is None:
            raise FileNotFoundError(cached)
        points = _verify_region_attachments(selected.folder, selected.entries)

        def verify_sources(_source, _target):
            for path, contents in records.items():
                if file_digest_if_readable(path) != content_digest(contents):
                    raise InvalidRecord(f"{path.name} changed before the saved Find result could be selected.")

        contents = records[cached.resolve()]
        retain_project_evidence(root, (*records, *points))
        with track_publications(verify_sources):
            target = write_atomic(face_acquisition_path(root, solution), lambda handle: handle.write(contents), sync=True)
        _register_active_restore(root, target)
        return target
