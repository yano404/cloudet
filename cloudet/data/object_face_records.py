"""Encode face records and verify their Pick regions against the saved identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.data.files import content_digest
from cloudet.data.object_faces import Face, Source


def _region_name(region: np.ndarray) -> tuple[str, str]:
    data = np.ascontiguousarray(region, dtype="<i8").tobytes()
    digest = content_digest(data)
    return f"{digest}.npy", digest


def source_to_record(source: Source, regions: dict) -> dict:
    """Encode a source and collect any Pick attachment to publish with it."""
    record = {"kind": source.kind, "scan": source.scan}
    if source.kind == "mark":
        record.update(group_id=source.group_id, plane_index=source.plane_index, **({"group": source.group} if source.group else {}),
                 **({"fingerprint": source.fingerprint} if source.fingerprint else {}))
        return record
    if source.refs:
        record["refs"] = [{"phase": a, "group": b, "plane_index": c, **({"fingerprint": fp} if fp else {})}
                     for a, b, c, fp in source.refs]
    if source.region is not None:
        name, digest = _region_name(source.region)
        regions[name] = source.region
        record["region"] = {"file": f"picks/{name}", "n": int(len(source.region)), "sha256": digest}
    return record


def face_to_record(face: Face, regions: dict) -> dict:
    """Encode the face and keep its attachments next to the source records."""
    record = {"id": face.id, "name": face.name}
    if face.direction:
        record["direction"] = face.direction
    record["photo"] = list(face.photo)
    record["sources"] = [source_to_record(source, regions) for source in face.sources]
    if face.made:
        record["made"] = dict(face.made)
    if face.assumed_error_mm is not None:
        record["assumed_error_mm"] = face.assumed_error_mm
    if face.excluded_photo:
        record["excluded_photo"] = list(face.excluded_photo)
    return record


def _source_from(d: dict, base: Path | None, where: str, regions=None) -> Source:
    if d.get("kind") == "mark":
        return Source("mark", str(d["scan"]), int(d["group_id"]), int(d.get("plane_index", 0)), group=d.get("group"),
                      fingerprint=str(d.get("fingerprint", "")))
    if d.get("kind") != "pick":
        raise ValueError(f"{where}: a source is a Mark face or a pick, not {d.get('kind')!r}")
    refs = tuple((str(r["phase"]), str(r["group"]), int(r.get("plane_index", 0)), str(r.get("fingerprint", "")))
                 for r in d.get("refs") or ())
    region = None
    if d.get("region") is not None:
        rec = d["region"]
        name = Path(rec["file"]).name
        path = base / rec["file"] if base is not None else None
        if regions is not None:
            region = regions.get(name)
        elif path is not None and path.is_file():
            region = np.load(path)
        if region is None:
            raise ValueError(f"{where}: the pick's region {rec['file']} is missing")
        expected, digest = _region_name(region)
        if len(region) != int(rec["n"]) or digest != rec.get("sha256") or name != expected:
            raise ValueError(f"{where}: the pick's region {rec['file']} is not the one objects.json was written with")
    return Source("pick", str(d["scan"]), region=region, refs=refs)


def face_from_record(d: dict, base: Path | None, *, regions=None) -> Face:
    """Read the face with attachments on disk or from the saved edit snapshot."""
    excluded = d.get("excluded_photo", [])
    if not isinstance(excluded, list):
        raise ValueError(f"face {d['id']}: excluded_photo must be an array")
    return Face(str(d["id"]), str(d["name"]), d.get("direction"), tuple(d.get("photo") or ()),
                [_source_from(s, base, f"face {d['id']}", regions) for s in d.get("sources") or ()],
                dict(d.get("made") or {}),
                d.get("assumed_error_mm"), tuple(excluded))


def split_face_records(edits):
    """Yield original faces retained for undoing a split."""
    for edit in edits:
        original = (edit.get("before") or {}).get("original") if edit.get("op") == "split face" else None
        if original is not None:
            yield original["face"]
