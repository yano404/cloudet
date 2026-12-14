"""Encode and validate the saved projection of an object catalogue."""

from functools import partial
from pathlib import Path

from cloudet.data.formats import OBJECTS, validate_payload
from cloudet.data.object_face_records import (
    face_from_record, face_source_records, face_to_record, split_face_records, stored_object_faces,
)
from cloudet.data.object_faces import Obj
from cloudet.data.objects import Objects
from cloudet.data.records import read_record


def objects_path(root: str | Path) -> Path:
    """Locate the saved object catalogue in its project."""
    return Path(root) / "objects" / "objects.json"


def object_catalogue_payload(objects: Objects, regions: dict | None = None, *, preserve_attachments=False) -> dict:
    """Encode assignments and collect the live and historical Pick regions."""
    if not preserve_attachments:
        regions = {} if regions is None else regions
        regions.update(objects.split_regions)
    write_face = partial(face_to_record, regions=regions, preserve_attachments=preserve_attachments)
    return {
        "version": OBJECTS.version, "units": "mm",
        **({"origin": dict(objects.origin)} if objects.origin else {}),
        "objects": [{"id": owner.id, "name": owner.name, **({"symbol": owner.symbol} if owner.symbol else {}),
                     "faces": list(map(write_face, owner.faces))} for owner in objects.objects],
        "unassigned": list(map(write_face, objects.unassigned)),
        "proposals": [dict(proposal) for proposal in objects.proposals],
        "edits": [dict(edit) for edit in objects.edits],
    }


def object_region_attachments(path: Path, document: dict) -> list[Path]:
    """List the saved point index files referenced by a catalogue document."""
    return sorted({path.parent / source["region"]["file"] for face in stored_object_faces(document)
                   for source in face_source_records(face) if source.get("region")})


def projected_catalogue_regions(path, document, available):
    """Collect only the prepared point arrays named by the projected record."""
    return {file.name: available[file.name] for file in object_region_attachments(path, document)
            if file.name in available}


def objects_from_payload(document: dict, base: Path, *, listing=False, regions=None) -> Objects:
    """Read the saved objects and validate their faces and source assignments."""
    if int(document.get("version", 1)) > OBJECTS.version:
        raise ValueError(f"objects.json version {document.get('version')} is newer than this cloudet reads")
    objects = Objects(
        [Obj(str(owner["id"]), str(owner["name"]), owner.get("symbol"),
             [face_from_record(face, base, listing=listing, regions=regions) for face in owner.get("faces") or ()])
         for owner in document.get("objects") or ()],
        [face_from_record(face, base, listing=listing, regions=regions) for face in document.get("unassigned") or ()],
        [dict(proposal) for proposal in document.get("proposals") or ()],
        [] if listing else [dict(edit) for edit in document.get("edits") or ()],
        dict(document.get("origin") or {}),
    )
    for face in split_face_records(objects.edits):
        face_to_record(face_from_record(face, base, regions=regions), objects.split_regions)
    problems = objects.problems()
    if problems:
        raise ValueError("objects.json: " + "; ".join(problems))
    return objects


def read_catalogue_projection(path):
    """Read the projected assignments and the operation they were published with."""
    try:
        envelope = read_record(path, OBJECTS)
    except FileNotFoundError:
        return None, None
    projected = validate_payload(path, OBJECTS, envelope["body"], units=envelope["units"], version=envelope["version"])
    inputs = next((item for item in envelope["inputs"] if item["role"] == "operations"), None)
    return projected, inputs
