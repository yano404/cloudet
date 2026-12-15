"""Convert recorded input changes without moving or replacing their action identities."""

from dataclasses import dataclass, replace
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from cloudet.data.files import json_digest, read_bytes
from cloudet.data.formats import MATCHES, OBJECTS, PHOTOGRAMMETRY, RECIPE, validate_payload
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import has_catalogue_actions, replay_catalogue_operations, retained_catalogue_regions
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_path
from cloudet.data.operations.operation_history import (
    CATALOGUE_START_RECORD, CATALOGUE_UPDATE_RECORD, OPERATION_HISTORY, PROJECT_INPUT, PROJECT_SEED,
    RECIPE_START_RECORD, RECIPE_UPDATE_RECORD, Operation, OperationHistory, history_from_values, history_needs_conversion,
    operation_history_path,
)
from cloudet.data.operations.project_seed import register_baseline
from cloudet.data.project_updates import project_update
from cloudet.data.records import RecordFormat, read_record, record_input
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.build_receipts import survey_recipe_publications
from cloudet.migrate.catalogue_undos import convert_catalogue_undos
from cloudet.migrate.record_conversion import preview_conversion, publish_conversion
from cloudet.migrate.build_history import convert_build_history
from cloudet.migrate.find_results import convert_find_results
from cloudet.migrate.register_history import convert_register_history


@dataclass(frozen=True)
class _Publication:
    path: Path
    kind: RecordFormat
    document: dict
    attachments: tuple[Path, ...] = ()


def history_conversion_path(root):
    """Identify a saved operation history that requires explicit conversion."""
    path = operation_history_path(root)
    try:
        record = read_record(path, OPERATION_HISTORY)
    except FileNotFoundError:
        return None
    body = record["body"]
    if not history_needs_conversion(body):
        return None
    history_from_values(body)
    return path


def migrate_operation_history(root, *, dry_run, preview=None):
    """Convert input records and the projections that refer to them as one publication."""
    path = operation_history_path(root)
    if not path.resolve().is_relative_to(root):
        raise ValueError("The operation history points outside the project.")
    try:
        original = read_bytes(path)
    except FileNotFoundError:
        return ()
    document = read_record(path, OPERATION_HISTORY, contents=original)
    if not history_needs_conversion(document["body"]):
        return ()
    previous = history_from_values(document["body"])
    catalogue_path = objects_path(root)
    catalogue = _source_projection(root, catalogue_path, OBJECTS, preview)
    projected = None if catalogue is None else validate_payload(catalogue_path, OBJECTS, catalogue["body"])
    known = _known_register_inputs(previous)
    converted_inputs = {path: record.converted for path, record in (preview or {}).items()}
    register = register_baseline(root, include=known, converted=converted_inputs)
    imported = convert_catalogue_undos(_converted_history(previous, projected, register), base=catalogue_path.parent)
    with_find_results = convert_find_results(root, imported)
    revised = convert_register_history(convert_build_history(root, with_find_results))
    converted = {**document, "body": revised.record_values()}
    proof = record_input("operations", path.name, preview_conversion(path, OPERATION_HISTORY, converted, None, original).converted)
    attachments = _history_attachments(root, revised)
    changes = [_Publication(path, OPERATION_HISTORY, converted, attachments)]
    if catalogue is not None:
        changes.extend(_catalogue_publication(catalogue_path, catalogue, projected, previous, revised, proof))
    recipe_path = root / SURVEY_RECIPE
    recipe = _source_projection(root, recipe_path, RECIPE, preview)
    if recipe is not None:
        recipe_changes = _updated_projection(recipe_path, RECIPE, recipe, previous, revised, proof)
        changes.extend(recipe_changes)
        if recipe_changes:
            old_bytes = _projection_bytes(recipe_path, preview)
            new_bytes = preview_conversion(recipe_path, RECIPE, recipe_changes[0].document, None, old_bytes).converted
            surveys = survey_recipe_publications(root, recipe_path, old_bytes, new_bytes, preview=preview)
            changes.extend(_Publication(path, MEASURE_RESULTS, document) for path, document in surveys)
    targets = tuple(change.path for change in changes)
    if not dry_run:
        with project_update(root, targets):
            for change in changes:
                publish_conversion(change.path, change.kind, change.document, None, attachments=change.attachments)
    return targets


def _known_register_inputs(history):
    """Use the current photo inputs only if no earlier recorded action wrote them."""
    kinds = {operation.kind for operation in history.operations}
    known = set()
    if not any(kind.startswith("register.photo.") for kind in kinds):
        known.add(PHOTOGRAMMETRY)
    if "register.photo.exclude" not in kinds and not any(kind.startswith("register.match.") for kind in kinds):
        known.add(MATCHES)
    return known


def _converted_history(history, catalogue, register):
    original = history.operations
    first = original[0]
    seed_positions = [index for index, operation in enumerate(original) if operation.kind == PROJECT_SEED]
    if seed_positions not in ([], [0]):
        raise ValueError("The saved history has conflicting starting states.")
    fold_first = not seed_positions and first.kind == CATALOGUE_START_RECORD
    operations = []
    if not seed_positions and not fold_first:
        no_catalogue_start = all(operation.kind != CATALOGUE_START_RECORD for operation in original)
        published = catalogue if no_catalogue_start else None
        identity = uuid5(NAMESPACE_URL, f"cloudet:project-seed:{first.identity}").hex
        operations.append(Operation(identity, PROJECT_SEED, first.created, values=_initial_values(published, register)))
    for index, operation in enumerate(original):
        if operation.kind == PROJECT_SEED and "register" not in operation.values and register:
            operation = replace(operation, values={**operation.values, "register": register})
        if operation.kind == CATALOGUE_START_RECORD:
            snapshot = operation.values["document"]
            if index == 0 and fold_first:
                operation = replace(operation, kind=PROJECT_SEED, values=_initial_values(snapshot, register))
            else:
                operation = replace(operation, kind=PROJECT_INPUT, values={"catalogue": snapshot})
        elif operation.kind == CATALOGUE_UPDATE_RECORD:
            operation = replace(operation, kind=PROJECT_INPUT, values={"catalogue_changes": operation.values})
        elif operation.kind == RECIPE_START_RECORD:
            operation = replace(operation, kind=PROJECT_INPUT)
        elif operation.kind == RECIPE_UPDATE_RECORD:
            values = dict(operation.values)
            changes = {field: values.pop(field) for field in ("fields", "sections")}
            operation = replace(operation, kind=PROJECT_INPUT, values={**values, "recipe_changes": changes})
        operations.append(operation)
    return OperationHistory(tuple(operations))


def _initial_values(catalogue, register):
    return {
        "catalogue": object_catalogue_payload(Objects()) if catalogue is None else catalogue,
        "catalogue_saved": catalogue is not None,
        "recipe": {},
        "register": register,
        "acquisitions": {},
    }


def _source_projection(root, path, kind, preview):
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"{path.name} points outside the project.")
    planned = (preview or {}).get(path)
    try:
        return read_record(path, kind, contents=planned.converted if planned is not None else None)
    except FileNotFoundError:
        return None


def _projection_bytes(path, preview):
    planned = (preview or {}).get(path)
    return read_bytes(path) if planned is None else planned.converted


def _require_matching_receipts(path, document, history):
    for entry in document["inputs"]:
        if entry["role"] != "operations":
            continue
        identity = entry.get("operation")
        if not isinstance(identity, str) or not identity:
            raise ValueError(f"{path.name} does not identify its recorded operation.")
        prefix = history.through(identity)
        if prefix.history_version != entry.get("history_version"):
            raise ValueError(f"{path.name} belongs to a different operation history.")
        if "body_digest" in entry and entry["body_digest"] != json_digest(document["body"]):
            raise ValueError(f"{path.name} has changed outside its operation history.")


def _updated_projection(path, kind, document, previous, revised, proof):
    receipts = [entry for entry in document["inputs"] if entry["role"] == "operations"]
    if not receipts:
        return ()
    _require_matching_receipts(path, document, previous)
    if kind is RECIPE and any("body_digest" not in entry for entry in receipts):
        raise ValueError("The saved recipe has no record of the values it read from the operation history.")
    inputs = [
        {**entry, **proof, "history_version": revised.through(entry["operation"]).history_version}
        if entry["role"] == "operations" else entry for entry in document["inputs"]
    ]
    return (_Publication(path, kind, {**document, "inputs": inputs}),)


def _catalogue_publication(path, document, projected, previous, revised, proof):
    changes = _updated_projection(path, OBJECTS, document, previous, revised, proof)
    if changes:
        for entry in document["inputs"]:
            if entry["role"] == "operations":
                _verify_catalogue(path, projected, revised.through(entry["operation"]))
        return changes
    if not has_catalogue_actions(revised):
        return ()
    _verify_catalogue(path, projected, revised)
    evidence = {**proof, "operation": revised.operations[-1].identity, "history_version": revised.history_version}
    return (_Publication(path, OBJECTS, {**document, "inputs": [*document["inputs"], evidence]}),)


def _verify_catalogue(path, projected, history):
    replayed = replay_catalogue_operations(history, base=path.parent)
    if json_digest(projected) != json_digest(replayed.state):
        raise ValueError("The catalogue does not match its recorded operation after conversion.")


def _history_attachments(root, history):
    picks = objects_path(root).parent / "picks"
    paths = tuple(picks / name for name in sorted(retained_catalogue_regions(history)))
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"The Pick attachment {path.name} could not be preserved.")
    return paths
