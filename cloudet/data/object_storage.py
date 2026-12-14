"""Load and publish object assignments with their content-addressed Pick regions."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from cloudet.data.files import (
    FileVersion, capture_reads, json_digest, project_reader, project_writer, read_bytes, write_atomic,
)
from cloudet.data.formats import OBJECTS, load_payload, store_payload
from cloudet.data.object_face_records import measured_object_values
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import (
    CatalogueAction, CatalogueWriteInputs, catalogue_operation_history, is_catalogue_edit, prepare_catalogue_operation,
    replay_catalogue_operations,
    retained_catalogue_regions,
)
from cloudet.data.operations.catalogue_photos import photo_assignment_methods
from cloudet.data.operations.catalogue_records import (
    object_catalogue_payload, objects_from_payload, objects_path, projected_catalogue_regions, read_catalogue_projection,
)
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import publish_operations, record_operation_undo
from cloudet.data.operations.project_seed import starting_operations
from cloudet.data.osfiles import glob_files
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import previous_record_path
from cloudet.data.survey.point_inputs import placed_point_inputs

_PICK_FILE = re.compile(r"^[0-9a-f]{64}\.npy$")
ANY_OBJECTS_VERSION = object()  # Edits that load their inputs afresh have no prior listing to check.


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


def save_objects(root: str | Path, objs: Objects, *, action: str | CatalogueAction | Operation | None = None,
                 additional_regions=None) -> Path:
    """Write ``objects/objects.json``: the regions not there yet first (named by content, never overwritten),
    then the JSON, then remove regions no longer referenced. An authored action
    publishes the catalogue and its history together."""
    bad = objs.problems()
    if bad:
        raise ValueError("objects not saved: " + "; ".join(bad))
    path = objects_path(root)
    picks = path.parent / "picks"
    regions = {} if additional_regions is None else dict(additional_regions)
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
        versions = placed_point_inputs(root)
    except (OSError, ValueError):
        versions = {}  # Catalogue edits can repair inputs even without a readable adjustment.
    starting = starting_operations(root, history)
    base = history if not starting else OperationHistory(starting)
    inputs = CatalogueWriteInputs(path.parent, versions, regions)
    projected, actions = prepare_catalogue_operation(base, previous, document, action, inputs=inputs)
    operations = (*starting, *actions)
    _publish_catalogue(root, path, projected, regions, history, operations)
    return operations


def _publish_catalogue(root, path, document, regions, history, operations):
    targets = (path, previous_record_path(path), *catalogue_region_paths(root, regions))
    with publish_operations(root, history, operations, targets) as provenance:
        _store_objects(root, path, document, regions, inputs=(provenance,))


def undo_catalogue_action(root, identity):
    """Replay the catalogue without a saved action and publish the two records together."""
    path = objects_path(root)
    with project_writer(root):
        history = read_operation_history(root) or OperationHistory()
        operation = record_operation_undo(history, identity, is_catalogue_edit)
        before = replay_catalogue_operations(history, base=path.parent)
        if not any(result.identity == identity and result.status is OperationStatus.APPLIED for result in before.outcomes):
            raise ValueError("The catalogue action is not applied.")
        if json_digest(_catalogue_payload(root, path)) != json_digest(before.state):
            raise ValueError("The catalogue has changes outside the saved actions. Undo would replace them.")
        revised = OperationHistory((*history.operations, operation))
        available = {}
        after = replay_catalogue_operations(revised, base=path.parent, regions=available)
        regions = projected_catalogue_regions(path, after.state, available)
        objects = objects_from_payload(after.state, path.parent, regions=regions)
        objects.photo_assignment_methods = photo_assignment_methods(revised, after.outcomes)
        _publish_catalogue(root, path, after.state, regions, history, (operation,))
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


def catalogue_region_paths(root, regions):
    """List missing immutable Pick regions for a recoverable catalogue update."""
    picks = objects_path(root).parent / "picks"
    return tuple(picks / name for name in regions if not (picks / name).is_file())


def store_catalogue_projection(root, document, *, inputs, regions=None):
    """Publish replayed assignments together with newly combined Pick regions."""
    path = objects_path(root)
    regions = {} if regions is None else regions
    objects_from_payload(document, path.parent, regions=regions)
    _store_objects(root, path, document, regions, inputs=inputs)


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


def _catalogue_payload(root, path, *, assignment_methods=None, regions=None):
    projected, provenance = read_catalogue_projection(path)
    if projected is not None and provenance is None:
        return projected
    with capture_reads(isolated=True):
        history = read_operation_history(root)
    if projected is None:
        if history is None:
            return None
        first = history.operations[0] if history.operations else None
        if (first is not None and first.kind == PROJECT_SEED and not first.values["catalogue_saved"]
                and not any(is_catalogue_edit(operation) for operation in history.operations)):
            return None
        return _replay_saved_catalogue(path, history, assignment_methods, regions=regions).state or None
    if history is None:
        raise ValueError("The catalogue's operation history is missing.")
    recorded = history.through(provenance["operation"])
    if recorded.history_version != provenance["history_version"]:
        raise ValueError("The catalogue belongs to a different operation history.")
    rebuilt = _replay_saved_catalogue(path, recorded, assignment_methods, current=history, regions=regions).state
    if json_digest(rebuilt) != json_digest(projected):
        raise ValueError("The saved catalogue does not match its operations.")
    return rebuilt


def _replay_saved_catalogue(path, history, assignment_methods, *, current=None, regions=None):
    replay = replay_catalogue_operations(history, base=path.parent, regions=regions)
    if assignment_methods is not None:
        candidate = None if current is None else catalogue_operation_history(current)
        if candidate is not None and len(candidate.operations) > len(replay.outcomes):
            latest = replay_catalogue_operations(current, base=path.parent, regions=regions)
            if json_digest(latest.state) == json_digest(replay.state):
                assignment_methods.update(photo_assignment_methods(candidate, latest.outcomes))
                return replay
        assignment_methods.update(photo_assignment_methods(history, replay.outcomes))
    return replay


def load_objects(root: str | Path, *, expected_version=ANY_OBJECTS_VERSION) -> Objects | None:
    """Read assignments, optionally checking the version inside the caller's writer lock."""
    with project_reader(root):
        version = objects_version(root)
        if expected_version is not ANY_OBJECTS_VERSION and version != expected_version:
            raise ValueError("The object list changed. Read it again before editing.")
        path = objects_path(root)
        methods = {}
        regions = {}
        document = _catalogue_payload(root, path, assignment_methods=methods, regions=regions)
        if document is None:
            return None
        objects = objects_from_payload(document, path.parent, regions=regions)
        objects.photo_assignment_methods = methods
        objects.saved_version = version
        return objects



def load_object_listing(root: str | Path) -> Objects | None:
    """Read object assignments and counts without opening Pick arrays or loading edit history."""
    path = objects_path(root)
    with project_reader(root):
        regions = {}
        document = _catalogue_payload(root, path, regions=regions)
        return None if document is None else objects_from_payload(document, path.parent, listing=True, regions=regions)
