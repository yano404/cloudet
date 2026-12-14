"""Store the scan regions and Mark planes found for one adjustment."""

from dataclasses import dataclass, field
from pathlib import Path
import re

from cloudet.data.survey.paths import SURVEY_RESULTS
from cloudet.data.files import copy_atomic, json_digest, project_writer, write_npy_atomic
from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.object_faces import Source
from cloudet.data.records import RecordFormat, read_record, write_record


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


@dataclass(frozen=True)
class AcquisitionVersions:
    """The current per-face inputs and the version of competing assignments."""

    faces: dict[str, str]
    ownership: str
    scan_inputs: str | None = None
    mark_claims: dict = field(default_factory=dict)
    stat_scan_inputs: str | None = None
    unreadable_mark_scans: frozenset[str] = frozenset()
    recorded_ownership: str | None = None
    recorded_mark_claims: dict = field(default_factory=dict)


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


def load_face_acquisition(root, solution, *, listing=False, only=None, versions=None, result_key=None):
    """Read a result and all referenced regions from one saved index."""
    path = (face_acquisition_path(root, solution) if result_key is None
            else cached_face_acquisition_path(root, solution, result_key))
    try:
        body = read_record(path, FACE_ACQUISITION)["body"]
    except FileNotFoundError:
        return None
    if body["solution"] != solution:
        raise ValueError("face acquisition belongs to another adjustment")
    if result_key is not None and body.get("result_key") != result_key:
        raise ValueError("face acquisition belongs to another search")
    saved_ownership = body.get("ownership_version")
    saved_scans = body.get("scan_input_version")
    stale_scans = (versions is not None and versions.scan_inputs != saved_scans
                   and (saved_scans is None or versions.stat_scan_inputs != saved_scans))
    saved_claims = body.get("mark_claims", {})
    changed_claims = _changed_mark_claims(versions, saved_claims)
    blocked = versions.unreadable_mark_scans if versions is not None else frozenset()
    partial_claims = bool(changed_claims) and changed_claims <= blocked
    ownership_matches = (versions is None or saved_ownership == versions.ownership
                         or (saved_ownership is not None and saved_ownership == versions.recorded_ownership))
    faces = {}
    for identity, value in body["faces"].items():
        if only is not None and identity != only:
            continue
        inputs = value.get("inputs")
        limited = value.get("limited_by_assignments", False)
        sources = (*value["sources"], *(value.get("candidates") or {}).get("sources", ()))
        stale_claims = any(row["scan"] in changed_claims for row in sources) and not partial_claims
        if versions is not None and (stale_scans or stale_claims
                                     or (limited and not ownership_matches and not partial_claims)
                                     or not isinstance(inputs, dict) or versions.faces.get(identity) != json_digest(inputs)):
            if identity in versions.faces and (listing or value["sources"]):
                reason = _stale_reason(stale_scans, saved_scans, stale_claims)
                faces[identity] = AcquiredFace(reason=reason, stale=True)
            continue
        faces[identity] = AcquiredFace(
            tuple(source_from_record(row, path.parent, f"face {identity}", listing=listing) for row in value["sources"]),
            value["reason"], tuple(value["stickers"]), tuple(value["photogrammetry"]),
            inputs if isinstance(inputs, dict) else {}, limited_by_assignments=limited,
        )
    return FaceAcquisition(solution, faces, tuple(body["notices"]), saved_ownership, body.get("result_key"),
                           saved_scans, saved_claims)


def _changed_mark_claims(versions, saved):
    if versions is None:
        return set()
    current, recorded = versions.mark_claims, versions.recorded_mark_claims
    return {scan for scan in saved.keys() | current.keys()
            if saved.get(scan) != current.get(scan)
            and (scan not in recorded or saved.get(scan) != recorded[scan])}


def _stale_reason(stale_scans, saved_scans, stale_claims):
    if stale_scans:
        return "source cloud versions were not recorded" if saved_scans is None else "source clouds changed since Find"
    if stale_claims:
        return "Mark plane assignments changed since Find"
    return "not found · find again after inputs changed"


def load_face_candidates(root, solution, keys, *, result_key=None):
    """Read extracted candidates from the current or an explicitly saved search."""
    path = (face_acquisition_path(root, solution) if result_key is None
            else cached_face_acquisition_path(root, solution, result_key))
    try:
        body = read_record(path, FACE_ACQUISITION)["body"]
    except FileNotFoundError:
        return {}
    if body["solution"] != solution:
        raise ValueError("face acquisition belongs to another adjustment")
    if result_key is not None and body.get("result_key") != result_key:
        raise ValueError("face acquisition belongs to another search")
    candidates = {}
    for identity, face in body["faces"].items():
        previous = face.get("candidates")
        if previous is not None and keys.get(identity) == previous["key"]:
            sources = tuple(source_from_record(row, path.parent, f"face {identity}") for row in previous["sources"])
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

    @property
    def paths(self):
        """List files that will change, for rollback together with the operation."""
        targets = [self.path] if self.active else []
        if self.cached is not None and not self.cached.is_file():
            targets.append(self.cached)
        targets.extend(target for name in self.regions if not (target := self.path.parent / "picks" / name).is_file())
        return tuple(targets)

    def store(self, root, *, inputs):
        """Write only the requested index and any missing point attachments."""
        with project_writer(root):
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
        return copy_atomic(cached, face_acquisition_path(root, solution))
