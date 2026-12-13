"""Load and publish object assignments with their content-addressed Pick regions."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from cloudet.data.files import FileVersion, project_reader, project_writer, read_bytes, write_atomic
from cloudet.data.formats import OBJECTS, load_payload, store_payload
from cloudet.data.object_face_records import (
    face_from_record, face_source_records, face_to_record, measured_object_values, split_face_records,
    validate_face_attachments,
)
from cloudet.data.object_faces import Obj
from cloudet.data.objects import Objects
from cloudet.data.osfiles import glob_files
from cloudet.data.records import preserve_legacy_record, previous_record_path

_PICK_FILE = re.compile(r"^[0-9a-f]{64}\.npy$")
ANY_OBJECTS_VERSION = object()  # Edits that load their inputs afresh have no prior listing to check.


def objects_path(root: str | Path) -> Path:
    return Path(root) / "objects" / "objects.json"


def objects_version(root: str | Path) -> FileVersion | None:
    """Identify the saved assignments, including their absence in a new project."""
    try:
        return FileVersion.from_stat(objects_path(root).stat())
    except FileNotFoundError:
        return None


def object_catalogue_payload(objs: Objects, regions: dict | None = None) -> dict:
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


def _face_records(document):
    for owner in document.get("objects") or ():
        yield from owner.get("faces") or ()
    yield from document.get("unassigned") or ()


def _all_face_records(document):
    yield from _face_records(document)
    yield from split_face_records(document.get("edits") or ())


def _pick_attachments(path: Path):
    document = load_payload(path, OBJECTS)
    return sorted({path.parent / source["region"]["file"] for face in _all_face_records(document)
                   for source in face_source_records(face) if source.get("region")})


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
    doc = object_catalogue_payload(objs, regions)
    with project_writer(root):
        preserve_legacy_record(path, OBJECTS, attachments=lambda: _pick_attachments(path))
        _preserve_equivalent_measurement_input(path, doc)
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



def _preserve_equivalent_measurement_input(path, document):
    # A saved measurement may record the bytes from before a non-measurement edit.
    try:
        previous = read_bytes(path)
    except FileNotFoundError:
        return
    previous_values = measured_object_values(load_payload(path, OBJECTS, contents=previous))
    if previous_values != measured_object_values(document):
        return
    backup = previous_record_path(path)
    try:
        saved = measured_object_values(load_payload(backup, OBJECTS))
    except FileNotFoundError:
        saved = None
    if saved != previous_values:
        write_atomic(backup, lambda file: file.write(previous), sync=True)


def objects_from_payload(doc: dict, base: Path, *, listing=False) -> Objects:
    """The objects of ``doc`` (regions read from ``base``); refused when what must hold across faces does not."""
    if int(doc.get("version", 1)) > OBJECTS.version:
        raise ValueError(f"objects.json version {doc.get('version')} is newer than this cloudet reads")
    objects = [
        Obj(
            str(owner["id"]), str(owner["name"]), owner.get("symbol"),
            [face_from_record(face, base, listing=listing) for face in owner.get("faces") or ()],
        )
        for owner in doc.get("objects") or ()
    ]
    objs = Objects(
        objects,
        [face_from_record(face, base, listing=listing) for face in doc.get("unassigned") or ()],
        [dict(proposal) for proposal in doc.get("proposals") or ()],
        [] if listing else [dict(edit) for edit in doc.get("edits") or ()],
        dict(doc.get("origin") or {}),
    )
    for face in split_face_records(objs.edits):
        face_to_record(face_from_record(face, base), objs.split_regions)
    bad = objs.problems()
    if bad:
        raise ValueError("objects.json: " + "; ".join(bad))
    return objs


def load_objects(root: str | Path, *, expected_version=ANY_OBJECTS_VERSION) -> Objects | None:
    """Read assignments, optionally checking the version inside the caller's writer lock."""
    if expected_version is not ANY_OBJECTS_VERSION and objects_version(root) != expected_version:
        raise ValueError("The object list changed. Read it again before editing.")
    path = objects_path(root)
    if not path.is_file():
        return None
    return objects_from_payload(load_payload(path, OBJECTS), path.parent)



def load_object_listing(root: str | Path) -> Objects | None:
    """Read object assignments and counts without opening Pick arrays or loading edit history."""
    path = objects_path(root)
    with project_reader(root):
        if not path.is_file():
            return None
        return objects_from_payload(load_payload(path, OBJECTS), path.parent, listing=True)


def validate_object_attachments(root: str | Path, *, cancelled=None):
    """Check current and historical Pick files in the background after listing them."""
    path = objects_path(root)
    with project_reader(root):
        if not path.is_file():
            return
        document = load_payload(path, OBJECTS)
        seen = set()
        for face in _all_face_records(document):
            if cancelled is not None and cancelled():
                return
            validate_face_attachments(face, path.parent, seen)
