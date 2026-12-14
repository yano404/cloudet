"""Load and publish object assignments with their content-addressed Pick regions."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from cloudet.data.files import (
    FileVersion, capture_reads, json_digest, project_reader, project_writer, read_bytes, write_atomic,
)
from cloudet.data.formats import OBJECTS, load_payload, store_payload, validate_payload
from cloudet.data.object_face_records import (
    face_from_record, face_source_records, face_to_record, measured_object_values, split_face_records, stored_object_faces,
)
from cloudet.data.object_faces import Obj
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import (
    CatalogueAction, is_catalogue_edit, prepare_catalogue_operation, replay_catalogue_operations,
    retained_catalogue_regions,
)
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import publish_operations, record_operation_undo
from cloudet.data.osfiles import glob_files
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import previous_record_path, read_record
from cloudet.data.registration_files import load_registration
from cloudet.data.survey.result_format import recorded_point_inputs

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


def require_saved_object_version(root, expected):
    """Reject an edit based on another version of the persisted catalogue."""
    if objects_version(root) != expected:
        raise ValueError("The object list changed. Read it again before editing.")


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


def object_region_attachments(path: Path, document: dict) -> list[Path]:
    """List the saved point index files referenced by a catalogue document."""
    return sorted({path.parent / source["region"]["file"] for face in stored_object_faces(document)
                   for source in face_source_records(face) if source.get("region")})


def save_objects(root: str | Path, objs: Objects, *, action: str | CatalogueAction | None = None) -> Path:
    """Write ``objects/objects.json``: the regions not there yet first (named by content, never overwritten),
    then the JSON, then remove regions no longer referenced. An authored action
    publishes the catalogue and its history together."""
    bad = objs.problems()
    if bad:
        raise ValueError("objects not saved: " + "; ".join(bad))
    path = objects_path(root)
    picks = path.parent / "picks"
    regions: dict = {}
    doc = object_catalogue_payload(objs, regions)
    with project_writer(root):
        with capture_reads(isolated=True):
            history = read_operation_history(root)
        operations = ()
        if action is not None:
            operations = _record_objects(root, path, doc, regions, action, history)
        else:
            _store_objects(root, path, doc, regions)
        objs.saved_version = objects_version(root)
        retained = set(regions) | retained_catalogue_regions(history, operations)
        _discard_unused_regions(picks, retained)
    return path


def _record_objects(root, path, document, regions, action, history):
    previous = _catalogue_payload(root, path) or object_catalogue_payload(Objects())
    if json_digest(previous) == json_digest(document) and path.is_file():
        return ()
    try:
        adjustment = active_adjustment_id(root, load_registration(root))
    except (OSError, ValueError):
        adjustment = None  # Catalogue edits can repair inputs even without a readable adjustment.
    versions = {"adjustment": adjustment} if adjustment is not None else {}
    if point_inputs := recorded_point_inputs(root, adjustment):
        versions["survey_inputs"] = point_inputs
    projected, operations = prepare_catalogue_operation(history, previous, document, action, versions=versions)
    _publish_catalogue(root, path, projected, regions, history, operations)
    return operations


def _publish_catalogue(root, path, document, regions, history, operations):
    picks = path.parent / "picks"
    attachments = tuple(picks / name for name in regions if not (picks / name).is_file())
    targets = (path, previous_record_path(path), *attachments)
    with publish_operations(root, history, operations, targets) as provenance:
        _store_objects(root, path, document, regions, inputs=(provenance,))


def undo_catalogue_action(root, identity):
    """Replay the catalogue without a saved action and publish the two records together."""
    path = objects_path(root)
    with project_writer(root):
        history = read_operation_history(root) or OperationHistory()
        operation = record_operation_undo(history, identity, is_catalogue_edit)
        before = replay_catalogue_operations(history)
        if not any(result.identity == identity and result.status is OperationStatus.APPLIED for result in before.outcomes):
            raise ValueError("The catalogue action is not applied.")
        if json_digest(_catalogue_payload(root, path)) != json_digest(before.state):
            raise ValueError("The catalogue has changes outside the saved actions. Undo would replace them.")
        after = replay_catalogue_operations(OperationHistory((*history.operations, operation)))
        objects = objects_from_payload(after.state, path.parent)
        _publish_catalogue(root, path, after.state, {}, history, (operation,))
        objects.saved_version = objects_version(root)
        return objects


def _store_objects(root, path, document, regions, *, inputs=()):
    _preserve_equivalent_measurement_input(path, document)
    picks = path.parent / "picks"
    picks.mkdir(parents=True, exist_ok=True)
    for name, region in regions.items():
        if not (picks / name).is_file():
            write_atomic(picks / name,
                         lambda file, rows=region: np.save(file, np.ascontiguousarray(rows, dtype="<i8")),
                         sync=True)
    store_payload(path, OBJECTS, document, root=root, inputs=inputs)


def store_catalogue_projection(root, document, *, inputs):
    """Publish replayed assignments whose immutable Pick regions are already saved."""
    path = objects_path(root)
    objects_from_payload(document, path.parent)
    _store_objects(root, path, document, {}, inputs=inputs)


def _discard_unused_regions(picks, retained):
    for path in list(glob_files(picks, "*.npy")):
        if _PICK_FILE.match(path.name) and path.name not in retained:
            try:
                path.unlink()
            except OSError as error:
                warnings.warn(f"could not remove unused Pick region: {error}", stacklevel=2)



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
        saved = measured_object_values(load_payload(backup, OBJECTS, contents=backup_contents(backup, OBJECTS)))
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


def _catalogue_payload(root, path):
    try:
        envelope = read_record(path, OBJECTS)
    except FileNotFoundError:
        envelope = None
    if envelope is not None:
        projected = validate_payload(path, OBJECTS, envelope["body"], units=envelope["units"],
                                     version=envelope["version"])
        provenance = next((row for row in envelope["inputs"] if row["role"] == "operations"), None)
        if provenance is None:
            return projected
    with capture_reads(isolated=True):
        history = read_operation_history(root)
    if envelope is None:
        if history is None:
            return None
        first = history.operations[0] if history.operations else None
        if (first is not None and first.kind == PROJECT_SEED and not first.values["catalogue_saved"]
                and not any(is_catalogue_edit(operation) for operation in history.operations)):
            return None
        return replay_catalogue_operations(history).state or None
    if history is None:
        raise ValueError("The catalogue's operation history is missing.")
    recorded = history.through(provenance["operation"])
    if recorded.history_version != provenance["history_version"]:
        raise ValueError("The catalogue belongs to a different operation history.")
    rebuilt = replay_catalogue_operations(recorded).state
    if json_digest(rebuilt) != json_digest(projected):
        raise ValueError("The saved catalogue does not match its operations.")
    return rebuilt


def load_objects(root: str | Path, *, expected_version=ANY_OBJECTS_VERSION) -> Objects | None:
    """Read assignments, optionally checking the version inside the caller's writer lock."""
    with project_reader(root):
        version = objects_version(root)
        if expected_version is not ANY_OBJECTS_VERSION and version != expected_version:
            raise ValueError("The object list changed. Read it again before editing.")
        path = objects_path(root)
        document = _catalogue_payload(root, path)
        if document is None:
            return None
        objects = objects_from_payload(document, path.parent)
        objects.saved_version = version
        return objects



def load_object_listing(root: str | Path) -> Objects | None:
    """Read object assignments and counts without opening Pick arrays or loading edit history."""
    path = objects_path(root)
    with project_reader(root):
        document = _catalogue_payload(root, path)
        return None if document is None else objects_from_payload(document, path.parent, listing=True)
