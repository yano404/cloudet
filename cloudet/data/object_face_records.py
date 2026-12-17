"""Encode face records and verify their Pick regions against the saved identity."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.data.face_decision_records import decision_attachments, decision_records, read_decisions
from cloudet.data.files import content_digest
from cloudet.data.object_faces import Face, PickAttachment, Source, unique_photo_names


def _region_name(region: np.ndarray) -> tuple[str, str]:
    data = memoryview(np.ascontiguousarray(region, dtype="<i8"))
    digest = content_digest(data)
    return f"{digest}.npy", digest


def source_to_record(source: Source, regions: dict | None = None, *, preserve_attachment=False) -> dict:
    """Encode a source and collect any Pick attachment to publish with it."""
    record = {"kind": source.kind, "scan": source.scan}
    if source.kind == "mark":
        record["plane_id"] = source.plane_id
        if source.plane:
            record["plane"] = source.plane
        if source.fingerprint:
            record["fingerprint"] = source.fingerprint
        if source.excluded_stickers:
            record["excluded_stickers"] = list(source.excluded_stickers)
    if source.refs:
        record["refs"] = [{"phase": phase, "plane": plane, **({"fingerprint": digest} if digest else {})}
                          for phase, plane, digest in source.refs]
    if (regions is None or preserve_attachment) and source.attachment is not None:
        record["region"] = asdict(source.attachment)
    elif source.region is not None:
        name, digest = _region_name(source.region)
        if regions is not None:
            regions[name] = source.region
        record["region"] = {"file": f"picks/{name}", "n": int(len(source.region)), "sha256": digest}
    elif source.attachment is not None:
        raise ValueError(f"{source.scan}: read the Pick points before saving them")
    return record


def face_to_record(face: Face, regions: dict | None, *, preserve_attachments=False) -> dict:
    """Encode the face and keep its attachments next to the source records."""
    record = {"id": face.id, "name": face.name}
    if face.direction:
        record["direction"] = face.direction
    record["photo"] = list(unique_photo_names(face.photo))
    write_source = partial(source_to_record, regions=regions, preserve_attachment=preserve_attachments)
    record["sources"] = list(map(write_source, face.sources))
    if face.made:
        record["made"] = dict(face.made)
    if face.assumed_error_mm is not None:
        record["assumed_error_mm"] = face.assumed_error_mm
    if face.excluded_photo:
        record["excluded_photo"] = list(face.excluded_photo)
    decisions = decision_records(face.decisions, write_source)
    if decisions:
        record["decisions"] = decisions
    return record


def saved_face_decision_values(decisions):
    """Describe decisions with the same attachment identities used on disk."""
    return decision_records(decisions, source_to_record)



def measured_object_values(document):
    """Describe only objects that contribute faces and the values used to fit them."""
    face_keys = ("id", "name", "direction", "photo", "excluded_photo", "sources", "assumed_error_mm")

    def projected_faces(faces):
        out = []
        for face in faces:
            values = {key: face[key] for key in face_keys if key in face}
            if "photo" in values:
                values["photo"] = list(unique_photo_names(values["photo"] or ()))
            scopes = {key: value for key, value in face.get("decisions", {}).items()
                      if key in ("excluded_scans", "excluded_regions", "scope", "scope_photo", "excluded_marks")}
            if scopes:
                values["decisions"] = scopes
            out.append(values)
        return out

    return {
        "objects": [{"id": owner["id"], "name": owner["name"], "faces": projected_faces(owner["faces"])}
                    for owner in document.get("objects", ()) if owner.get("faces")],
        "unassigned": projected_faces(document.get("unassigned", ())),
    }


def _attachment(record):
    return PickAttachment(record["file"], int(record["n"]), record.get("sha256"))


def _attachment_path(base, attachment, where):
    path = None if base is None else base / attachment.file
    if path is None or not path.is_file():
        raise ValueError(f"{where}: the pick's region {attachment.file} is missing")
    return path


def _verify_region(region, attachment, where):
    name, digest = _region_name(region)
    if len(region) != attachment.n or digest != attachment.sha256 or Path(attachment.file).name != name:
        raise ValueError(f"{where}: the pick's region {attachment.file} is not the one objects.json was written with")


def _read_region(path, where):
    try:
        with path.open("rb") as handle:
            points = np.lib.format.read_array(handle, allow_pickle=False)
            if handle.read(1):
                raise ValueError("expected exactly one NumPy array")
    except (OSError, EOFError, ValueError) as error:
        raise ValueError(f"{where}: could not read the Pick region as a single NumPy array.") from error
    return points


def source_from_record(record, base, where, regions=None, *, listing=False):
    """Read a saved face source with its original point numbers when requested."""
    scan = str(record["scan"])
    kind = record.get("kind")
    if kind not in ("mark", "pick"):
        raise ValueError(f"{where}: a source is a Mark plane or a pick, not {record.get('kind')!r}")
    refs = tuple((str(ref["phase"]), str(ref["plane"]), str(ref.get("fingerprint", "")))
                 for ref in record.get("refs") or ())
    attachment = points = None
    if record.get("region") is not None:
        attachment = _attachment(record["region"])
        points = None if regions is None else regions.get(Path(attachment.file).name)
        if points is None:
            path = _attachment_path(base, attachment, where)
            if not listing:
                points = _read_region(path, where)
    plane_id = int(record["plane_id"]) if kind == "mark" else None
    excluded = record.get("excluded_stickers", [])
    if not isinstance(excluded, list) or any(not isinstance(name, str) for name in excluded):
        raise ValueError(f"{where}: excluded_stickers must be a list of names")
    source = Source(kind, scan, plane_id, region=points, refs=refs, attachment=attachment,
                    plane=record.get("plane"), fingerprint=str(record.get("fingerprint", "")),
                    excluded_stickers=tuple(excluded))
    if points is not None:
        _verify_region(points, attachment, where)
    return source


def materialize_source_region(source, base, where, regions):
    """Open the saved vertex array only when the source still holds its attachment alone."""
    if source.region is None and source.attachment is not None:
        return source_from_record(source_to_record(source), base, where, regions)
    return source


def face_from_record(record: dict, base: Path | None, *, regions=None, listing=False) -> Face:
    """Read a face's Pick arrays, or read its source descriptions for a listing."""
    face_id = str(record["id"])
    excluded = record.get("excluded_photo", [])
    if not isinstance(excluded, list):
        raise ValueError(f"face {face_id}: excluded_photo must be an array")
    def source_reader(source):
        return source_from_record(source, base, f"face {face_id}", regions, listing=listing)

    sources = [source_reader(source) for source in record.get("sources") or ()]
    decisions = read_decisions(record.get("decisions", {}), source_reader)
    return Face(face_id, str(record["name"]), record.get("direction"), tuple(record.get("photo") or ()),
                sources, dict(record.get("made") or {}), record.get("assumed_error_mm"), tuple(excluded),
                decisions)


def stored_object_faces(document):
    """Yield all assigned and unassigned faces from an Objects record."""
    for owner in document.get("objects", ()):
        yield from owner.get("faces", ())
    yield from document.get("unassigned", ())


def face_source_records(record):
    """Yield both assigned sources and attachments used by saved decisions."""
    yield from record.get("sources") or ()
    yield from decision_attachments(record.get("decisions", {}))
