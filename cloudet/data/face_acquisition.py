"""Store the scan regions and Mark planes found for one adjustment."""

from dataclasses import dataclass, field, replace
from pathlib import Path
import re

from cloudet.data.survey.paths import SURVEY_RESULTS
from cloudet.data.files import capture_reads, copy_atomic, json_digest, project_reader, project_writer, write_npy_atomic
from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.object_faces import Source
from cloudet.data.records import InvalidRecord, RecordFormat, read_record, write_record


FACE_ACQUISITION = RecordFormat("cloudet.face_acquisition", 1)
ADJUSTMENT_ID = re.compile(r"[A-Za-z0-9_-]+")
RESULT_KEY = re.compile(r"[0-9a-f]{64}")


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
    if not isinstance(result_key, str) or RESULT_KEY.fullmatch(result_key) is None:
        raise ValueError("invalid face acquisition result key")
    return face_acquisition_path(root, solution).with_name(f"acquisition-{result_key}.json")


@dataclass(frozen=True)
class AcquisitionIndex:
    """An acquisition's metadata and face entries, with attachments still unopened."""

    folder: Path
    acquisition: FaceAcquisition
    entries: dict

    def load_face(self, identity, *, listing):
        """Decode one saved face, loading vertex attachments only if requested."""
        entry = self.entries[identity]
        inputs = entry.get("inputs")
        sources = tuple(source_from_record(row, self.folder, f"face {identity}", listing=listing)
                        for row in entry["sources"])
        return AcquiredFace(sources, entry["reason"], tuple(entry["stickers"]), tuple(entry["photogrammetry"]),
                            inputs if isinstance(inputs, dict) else {},
                            limited_by_assignments=entry.get("limited_by_assignments", False))


def read_acquisition_index(root, solution, *, result_key=None):
    """Read a saved Find index and check that it identifies the requested search."""
    active = face_acquisition_path(root, solution)
    path = active if result_key is None else cached_face_acquisition_path(root, solution, result_key)
    with project_reader(root):
        index = _read_index(path, solution, result_key)
        if index is not None and (key := index.acquisition.result_key) is not None:
            with capture_reads(isolated=True):
                other = (_read_index(cached_face_acquisition_path(root, solution, key), solution, key)
                         if result_key is None else _read_index(active, solution, compare_to=key))
            _require_same_confirmed_find(index, other)
    return index


def _read_index(path, solution, result_key=None, *, compare_to=None):
    try:
        body = read_record(path, FACE_ACQUISITION)["body"]
    except FileNotFoundError:
        return None
    return _acquisition_index(path, body, solution, result_key, compare_to=compare_to)


def _acquisition_index(path, body, solution, result_key=None, *, compare_to=None):
    if body.get("solution") != solution:
        raise InvalidRecord("face acquisition belongs to another adjustment")
    saved_key = body.get("result_key")
    if saved_key is not None and (not isinstance(saved_key, str) or not RESULT_KEY.fullmatch(saved_key)):
        raise InvalidRecord("invalid Find result key")
    if result_key is not None and saved_key != result_key:
        raise InvalidRecord("face acquisition belongs to another search")
    if compare_to is not None and saved_key is not None and saved_key != compare_to:
        return None
    faces = body.get("faces")
    if (not isinstance(faces, dict) or any(not isinstance(entry, dict) for entry in faces.values())
            or not isinstance(body.get("notices"), (list, tuple))):
        raise InvalidRecord("face acquisition must list its faces and notices")
    selection_version = body.get("derived_find_version")
    if selection_version is not None and (not isinstance(selection_version, str) or not RESULT_KEY.fullmatch(selection_version)):
        raise InvalidRecord("invalid Find selection version")
    acquisition = FaceAcquisition(solution, notices=tuple(body["notices"]), ownership_version=body.get("ownership_version"),
                                  result_key=saved_key, scan_input_version=body.get("scan_input_version"),
                                  mark_claims=body.get("mark_claims", {}),
                                  derived_find_version=selection_version)
    return AcquisitionIndex(path.parent, acquisition, faces)


def _confirmed_values(index):
    acquisition = index.acquisition
    faces = {identity: {"limited_by_assignments": False,
                        **{name: value for name, value in entry.items() if name != "candidates"}}
             for identity, entry in index.entries.items()}
    return (acquisition.notices, acquisition.ownership_version, acquisition.scan_input_version,
            acquisition.mark_claims, acquisition.derived_find_version, faces)


def _require_same_confirmed_find(first, second):
    if (second is not None and first.acquisition.result_key == second.acquisition.result_key
            and json_digest(_confirmed_values(first)) != json_digest(_confirmed_values(second))):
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
    for identity, face in index.entries.items():
        previous = face.get("candidates")
        if previous is not None and keys.get(identity) == previous["key"]:
            sources = tuple(source_from_record(row, index.folder, f"face {identity}") for row in previous["sources"])
            candidates[identity] = FaceCandidates(previous["key"], sources, previous["reason"])
    return candidates


def _acquired_face_record(face, regions):
    record = {"sources": [source_to_record(source, regions) for source in face.sources],
              "reason": face.reason, "stickers": face.sticker_names, "photogrammetry": face.photo_names,
              "inputs": face.inputs, "limited_by_assignments": face.limited_by_assignments}
    if face.candidates is not None:
        candidate = face.candidates
        record["candidates"] = {"key": candidate.key, "reason": candidate.reason,
                                "sources": [source_to_record(source, regions) for source in candidate.sources]}
    return record


@dataclass(frozen=True)
class AcquisitionWrite:
    """The index and immutable region files of one acquisition publication."""

    path: Path
    cached: Path | None
    body: dict
    regions: dict
    active: bool

    def publication_paths(self):
        """List files that will change, for rollback together with the operation."""
        self._require_confirmed_result()
        targets = [self.path] if self.active else []
        if self.cached is not None and not self.cached.is_file():
            targets.append(self.cached)
        targets.extend(target for name in self.regions if not (target := self.path.parent / "picks" / name).is_file())
        return tuple(targets)

    def _require_confirmed_result(self):
        if self.cached is None:
            return
        solution, key = self.body["solution"], self.body["result_key"]
        proposed = _acquisition_index(self.path, self.body, solution, key)
        with capture_reads(isolated=True):
            for existing in (_read_index(self.cached, solution, key), _read_index(self.path, solution, compare_to=key)):
                _require_same_confirmed_find(proposed, existing)

    def store(self, root, *, inputs):
        """Write only the requested index and any missing point attachments."""
        with project_writer(root):
            self._require_confirmed_result()
            for name, region in self.regions.items():
                target = self.path.parent / "picks" / name
                if not target.is_file():
                    write_npy_atomic(target, region)
            if self.cached is not None and not self.cached.is_file():
                write_record(self.cached, FACE_ACQUISITION, self.body, root=root, inputs=inputs)
            if self.active:
                return write_record(self.path, FACE_ACQUISITION, self.body, root=root, inputs=inputs)
        return self.cached


def prepare_acquisition_write(root, acquisition, *, active=True):
    """Prepare the complete index and point attachments without writing files."""
    path = face_acquisition_path(root, acquisition.solution)
    regions = {}
    body = {
        "solution": acquisition.solution,
        "faces": {identity: _acquired_face_record(face, regions) for identity, face in acquisition.faces.items()},
        "notices": acquisition.notices,
        "ownership_version": acquisition.ownership_version,
        "result_key": acquisition.result_key,
    }
    if acquisition.scan_input_version is not None:
        body["scan_input_version"] = acquisition.scan_input_version
    if acquisition.mark_claims:
        body["mark_claims"] = acquisition.mark_claims
    if acquisition.derived_find_version is not None:
        body["derived_find_version"] = acquisition.derived_find_version
    key = acquisition.result_key
    cached = None if key is None else cached_face_acquisition_path(root, acquisition.solution, key)
    if not active and cached is None:
        raise ValueError("A historical Find result needs a search key.")
    return AcquisitionWrite(path, cached, body, regions, active)


def save_face_acquisition(root, acquisition, *, inputs=()):
    """Publish the attachments first, and expose the whole result at once."""
    return prepare_acquisition_write(root, acquisition).store(root, inputs=inputs)


def adopt_cached_face_acquisition(root, solution, result_key):
    """Restore an already validated acquisition and keep its original provenance."""
    cached = cached_face_acquisition_path(root, solution, result_key)
    with project_writer(root):
        if read_acquisition_index(root, solution, result_key=result_key) is None:
            raise FileNotFoundError(cached)
        return copy_atomic(cached, face_acquisition_path(root, solution))
