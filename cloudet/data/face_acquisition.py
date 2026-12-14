"""Store the scan regions and Mark planes found for one adjustment."""

from dataclasses import dataclass, field
from pathlib import Path
import re

from cloudet.data.files import json_digest, project_writer, write_npy_atomic
from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.object_faces import Source
from cloudet.data.records import RecordFormat, read_record, write_record


FACE_ACQUISITION = RecordFormat("cloudet.face_acquisition", 1)
ADJUSTMENT_ID = re.compile(r"[A-Za-z0-9_-]+")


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


def face_acquisition_path(root, solution):
    """Locate the automatic result for an adjustment ID."""
    if not isinstance(solution, str) or ADJUSTMENT_ID.fullmatch(solution) is None:
        raise ValueError(f"invalid adjustment ID {solution!r}")
    return Path(root) / "objects" / "measure_results" / solution / "face_acquisition.json"


def load_face_acquisition(root, solution, *, listing=False, only=None, versions=None, ownership_version=None):
    """Read a result and all referenced regions from one saved index."""
    path = face_acquisition_path(root, solution)
    try:
        body = read_record(path, FACE_ACQUISITION)["body"]
    except FileNotFoundError:
        return None
    if body["solution"] != solution:
        raise ValueError("face acquisition belongs to another adjustment")
    saved_ownership = body.get("ownership_version")
    faces = {}
    for identity, value in body["faces"].items():
        if only is not None and identity != only:
            continue
        inputs = value.get("inputs")
        limited = value.get("limited_by_assignments", False)
        changed_ownership = limited and ownership_version is not None and saved_ownership != ownership_version
        if versions is not None and (changed_ownership or not isinstance(inputs, dict)
                                     or versions.get(identity) != json_digest(inputs)):
            if listing and identity in versions:
                faces[identity] = AcquiredFace(reason="not found · find again after inputs changed", stale=True)
            continue
        faces[identity] = AcquiredFace(
            tuple(source_from_record(row, path.parent, f"face {identity}", listing=listing) for row in value["sources"]),
            value["reason"], tuple(value["stickers"]), tuple(value["photogrammetry"]),
            inputs if isinstance(inputs, dict) else {}, limited_by_assignments=limited,
        )
    return FaceAcquisition(solution, faces, tuple(body["notices"]), saved_ownership)


def save_face_acquisition(root, acquisition):
    """Publish the attachments first, and expose the whole result at once."""
    path = face_acquisition_path(root, acquisition.solution)
    regions = {}
    body = {
        "solution": acquisition.solution,
        "faces": {
            identity: {"sources": [source_to_record(source, regions) for source in face.sources],
                       "reason": face.reason, "stickers": face.sticker_names, "photogrammetry": face.photo_names,
                       "inputs": face.inputs, "limited_by_assignments": face.limited_by_assignments}
            for identity, face in acquisition.faces.items()
        },
        "notices": acquisition.notices,
        "ownership_version": acquisition.ownership_version,
    }
    with project_writer(root):
        for name, region in regions.items():
            target = path.parent / "picks" / name
            if not target.is_file():
                write_npy_atomic(target, region)
        return write_record(path, FACE_ACQUISITION, body, root=root)
