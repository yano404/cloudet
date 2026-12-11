"""Load and publish object assignments with their content-addressed Pick regions."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from cloudet.data.files import project_writer, write_atomic
from cloudet.data.formats import OBJECTS, load_payload, store_payload
from cloudet.data.object_face_records import face_from_record, face_to_record, split_face_records
from cloudet.data.object_faces import Obj
from cloudet.data.objects import Objects
from cloudet.data.osfiles import glob_files
from cloudet.data.records import preserve_legacy_record

_PICK_FILE = re.compile(r"^[0-9a-f]{64}\.npy$")


def objects_path(root: str | Path) -> Path:
    return Path(root) / "objects" / "objects.json"


def to_json(objs: Objects, regions: dict | None = None) -> dict:
    """Encode assignments and collect the live and historical Pick regions."""
    regions = {} if regions is None else regions
    regions.update(objs.split_regions)
    return {
        "version": OBJECTS.version, "units": "mm",
        **({"origin": dict(objs.origin)} if objs.origin else {}),
        "objects": [{"id": o.id, "name": o.name, **({"symbol": o.symbol} if o.symbol else {}),
                     "faces": [face_to_record(f, regions) for f in o.faces]} for o in objs.objects],
        "unassigned": [face_to_record(f, regions) for f in objs.unassigned],
        "proposals": [dict(p) for p in objs.proposals],
        "edits": [dict(e) for e in objs.edits],
    }


def _pick_attachments(path: Path):
    document = load_payload(path, OBJECTS)
    faces = [*document.get("unassigned", ())]
    for obj in document.get("objects", ()):
        faces.extend(obj.get("faces", ()))
    faces.extend(split_face_records(document.get("edits", ())))
    return sorted({path.parent / source["region"]["file"] for face in faces
                   for source in face.get("sources", ()) if source.get("region")})


def save_objects(root: str | Path, objs: Objects) -> Path:
    """Write ``objects/objects.json``: the regions not there yet first (named by content, never overwritten),
    then the JSON (temporary file, synced, renamed), then the regions no longer pointed to are removed. Refused
    while :meth:`Objects.problems` finds any."""
    bad = objs.problems()
    if bad:
        raise ValueError("objects not saved: " + "; ".join(bad))
    path = objects_path(root)
    picks = path.parent / "picks"
    regions: dict = {}
    doc = to_json(objs, regions)
    with project_writer(root):
        preserve_legacy_record(path, OBJECTS, attachments=lambda: _pick_attachments(path))
        picks.mkdir(parents=True, exist_ok=True)
        for name, region in regions.items():
            if not (picks / name).is_file():
                write_atomic(picks / name,
                             lambda file, rows=region: np.save(file, np.ascontiguousarray(rows, dtype="<i8")),
                             sync=True)
        store_payload(path, OBJECTS, doc, root=root)
        for f in list(glob_files(picks, "*.npy")):  # after the rename: the old JSON's regions are not needed now
            if _PICK_FILE.match(f.name) and f.name not in regions:
                try:
                    f.unlink()
                except OSError as error:
                    warnings.warn(f"could not remove unused Pick region: {error}", stacklevel=2)
    return path


def from_json(doc: dict, base: Path) -> Objects:
    """The objects of ``doc`` (regions read from ``base``); refused when what must hold across faces does not."""
    if int(doc.get("version", 1)) > OBJECTS.version:
        raise ValueError(f"objects.json version {doc.get('version')} is newer than this cloudet reads")
    objs = Objects(
        [Obj(str(o["id"]), str(o["name"]), o.get("symbol"), [face_from_record(f, base) for f in o.get("faces") or ()])
         for o in doc.get("objects") or ()],
        [face_from_record(f, base) for f in doc.get("unassigned") or ()],
        [dict(p) for p in doc.get("proposals") or ()], [dict(e) for e in doc.get("edits") or ()],
        dict(doc.get("origin") or {}))
    for face in split_face_records(objs.edits):
        face_to_record(face_from_record(face, base), objs.split_regions)
    bad = objs.problems()
    if bad:
        raise ValueError("objects.json: " + "; ".join(bad))
    return objs


def load_objects(root: str | Path) -> Objects | None:
    """``objects/objects.json``, or None when the project has none yet."""
    path = objects_path(root)
    if not path.is_file():
        return None
    return from_json(load_payload(path, OBJECTS), path.parent)
