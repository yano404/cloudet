"""Convert recorded input changes without moving or replacing their action identities."""

from dataclasses import dataclass, replace
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from cloudet.data.files import json_digest, read_bytes
from cloudet.data.formats import MATCHES, OBJECTS, PHOTOGRAMMETRY, RECIPE, validate_payload
from cloudet.data.objects import Objects
from cloudet.data.photo_matches import match_document
from cloudet.data.operations.catalogue_operations import (
    catalogue_attachment_names, has_catalogue_actions, replay_catalogue_operations, retained_catalogue_regions,
)
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_path
from cloudet.data.operations.operation_history import (
    CATALOGUE_START_RECORD, CATALOGUE_UPDATE_RECORD, OPERATION_HISTORY, PROJECT_INPUT, PROJECT_SEED,
    RECIPE_START_RECORD, RECIPE_UPDATE_RECORD, Operation, OperationHistory, operation_has_earlier_inputs,
    operation_history_path, operation_rows,
)
from cloudet.data.operations.project_seed import register_baseline
from cloudet.data.project_updates import project_update
from cloudet.data.records import RecordFormat, read_record, record_input
from cloudet.data.object_face_records import stored_object_faces
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.data.survey.recipe_operations import recipe_projection_differs, replay_recipe
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.build_receipts import survey_input_publications
from cloudet.migrate.catalogue_undos import convert_catalogue_undos
from cloudet.migrate.record_conversion import preview_conversion, publish_conversion
from cloudet.migrate.build_history import convert_build_history
from cloudet.migrate.find_results import convert_find_results
from cloudet.migrate.operation_controls import EDIT_OPERATION, apply_saved_controls, validate_saved_controls
from cloudet.migrate.operation_steps import current_steps, has_trial_steps
from cloudet.migrate.point_receipts import PointReceiptConversion
from cloudet.migrate.register_history import convert_register_history
from cloudet.register.photo_history import replay_photo_registration


@dataclass(frozen=True)
class _Publication:
    path: Path
    kind: RecordFormat
    document: dict
    attachments: tuple[Path, ...] = ()


@dataclass(frozen=True)
class _ChangedHistory:
    previous: OperationHistory
    revised: OperationHistory
    proof: dict
    compacted: bool


def history_conversion_path(root):
    """Identify a saved operation history that requires explicit conversion."""
    path = operation_history_path(root)
    try:
        record = read_record(path, OPERATION_HISTORY)
    except FileNotFoundError:
        return None
    history = OperationHistory(operation_rows(record["body"]))
    if _has_earlier_inputs(history) or has_trial_steps(history):
        return path
    return None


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
    previous = OperationHistory(operation_rows(document["body"]))
    convert_inputs = _has_earlier_inputs(previous)
    remove_trials = has_trial_steps(previous)
    points = PointReceiptConversion(root)
    with_point_receipts = points.upgrade_history_receipts(previous)
    if not convert_inputs and not remove_trials and with_point_receipts is previous:
        return ()
    validate_saved_controls(previous)
    catalogue_path = objects_path(root)
    catalogue = _source_projection(root, catalogue_path, OBJECTS, preview)
    projected = None if catalogue is None else validate_payload(catalogue_path, OBJECTS, catalogue["body"])
    revised = (_convert_input_steps(root, with_point_receipts, projected, preview)
               if convert_inputs else with_point_receipts)
    remove_trials = remove_trials or has_trial_steps(revised)
    if remove_trials:
        resumed = current_steps(revised)
        _verify_photo_steps(apply_saved_controls(revised), resumed)
        revised = resumed
    converted = {**document, "body": revised.record_values()}
    history_bytes = preview_conversion(path, OPERATION_HISTORY, converted, None, original).converted
    proof = record_input("operations", path.name, history_bytes)
    versions = _ChangedHistory(previous, revised, proof, remove_trials)
    attachments = _history_attachments(root, previous, revised)
    changes = [_Publication(path, OPERATION_HISTORY, converted, attachments)]
    if catalogue is not None:
        changes.extend(_catalogue_publication(catalogue_path, catalogue, projected, versions))
    preserved_inputs = {}
    if with_point_receipts is not previous and not convert_inputs and not remove_trials:
        preserved_inputs[path] = original, history_bytes
    recipe_path = root / SURVEY_RECIPE
    recipe = _source_projection(root, recipe_path, RECIPE, preview)
    if recipe is not None:
        recipe_changes = _updated_projection(recipe_path, RECIPE, recipe, versions)
        if recipe_changes and remove_trials:
            _verify_recipe(recipe_path, recipe, projected, revised)
        changes.extend(recipe_changes)
        if recipe_changes:
            old_bytes = _projection_bytes(recipe_path, preview)
            new_bytes = preview_conversion(recipe_path, RECIPE, recipe_changes[0].document, None, old_bytes).converted
            preserved_inputs[recipe_path] = old_bytes, new_bytes
    if preserved_inputs:
        surveys = survey_input_publications(root, preserved_inputs, preview=preview)
        changes.extend(_Publication(path, MEASURE_RESULTS, document) for path, document in surveys)
    targets = tuple(change.path for change in changes)
    if not dry_run:
        with project_update(root, targets):
            for change in changes:
                points.verify_converted_sources()
                publish_conversion(change.path, change.kind, change.document, None, attachments=change.attachments)
    return targets


def _has_earlier_inputs(history):
    return any(operation_has_earlier_inputs(operation) or (
        operation.kind == EDIT_OPERATION and isinstance(operation.values.get("values"), dict)
        and "outcome" in operation.values["values"]
    ) for operation in history.operations)


def _convert_input_steps(root, history, projected, preview):
    known = _known_register_inputs(history)
    converted_inputs = {path: record.converted for path, record in (preview or {}).items()}
    register = register_baseline(root, include=known, converted=converted_inputs)
    imported = convert_catalogue_undos(_converted_history(history, projected, register), base=objects_path(root).parent)
    with_find_results = convert_find_results(root, imported)
    return convert_register_history(convert_build_history(root, with_find_results))


def _verify_photo_steps(before, after):
    def values(history):
        state = replay_photo_registration(history).state
        return state.table, None if state.matches is None else match_document(state.matches)

    if json_digest(values(before)) != json_digest(values(after)):
        raise ValueError("Photogrammetry or its sticker pairs changed when replay controls were removed.")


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


def _updated_projection(path, kind, document, versions):
    receipts = [entry for entry in document["inputs"] if entry["role"] == "operations"]
    if not receipts:
        return ()
    _require_matching_receipts(path, document, versions.previous)
    if kind is RECIPE and any("body_digest" not in entry for entry in receipts):
        raise ValueError("The saved recipe has no record of the values it read from the operation history.")
    inputs = [_rebase_receipt(entry, versions) if entry["role"] == "operations" else entry
              for entry in document["inputs"]]
    return (_Publication(path, kind, {**document, "inputs": inputs}),)


def _rebase_receipt(entry, versions):
    revised = versions.revised
    if versions.compacted:
        if not revised.operations:
            raise ValueError("The saved projection has no surviving operation.")
        return {**entry, **versions.proof, "operation": revised.operations[-1].identity,
                "history_version": revised.history_version}
    return {**entry, **versions.proof, "history_version": revised.through(entry["operation"]).history_version}


def _catalogue_publication(path, document, projected, versions):
    changes = _updated_projection(path, OBJECTS, document, versions)
    revised = versions.revised
    if changes:
        if versions.compacted:
            _verify_catalogue(path, projected, revised)
        else:
            for entry in document["inputs"]:
                if entry["role"] == "operations":
                    _verify_catalogue(path, projected, revised.through(entry["operation"]))
        return changes
    if not has_catalogue_actions(revised):
        return ()
    _verify_catalogue(path, projected, revised)
    evidence = {**versions.proof, "operation": revised.operations[-1].identity, "history_version": revised.history_version}
    return (_Publication(path, OBJECTS, {**document, "inputs": [*document["inputs"], evidence]}),)


def _verify_catalogue(path, projected, history):
    replayed = replay_catalogue_operations(history, base=path.parent)
    if json_digest(projected) != json_digest(replayed.state):
        raise ValueError("The catalogue does not match its recorded operation after conversion.")


def _verify_recipe(path, document, catalogue, history):
    projected = validate_payload(path, RECIPE, document["body"], units=document["units"], version=document["version"])
    faces = set() if catalogue is None else {face["id"] for face in stored_object_faces(catalogue)}
    replayed = replay_recipe(history, faces)
    if recipe_projection_differs(projected, replayed.state):
        raise ValueError("The saved recipe does not match its operations after conversion.")


def _history_attachments(root, *histories):
    picks = objects_path(root).parent / "picks"
    names = set().union(*(retained_catalogue_regions(history) for history in histories))
    for history in histories:
        for operation in history.operations:
            if operation.kind == EDIT_OPERATION:
                names.update(catalogue_attachment_names(operation.values["values"]))
    paths = tuple(picks / name for name in sorted(names))
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"The Pick attachment {path.name} could not be preserved.")
    return paths
