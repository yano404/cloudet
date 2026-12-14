"""Replay scoped catalogue changes and retain the Pick regions they reference."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PurePosixPath

from cloudet.data.operations.catalogue_changes import apply_catalogue_changes, catalogue_changes
from cloudet.data.face_decision_records import decision_attachments
from cloudet.data.operations.catalogue_inspection import INSPECTION_COMMANDS, apply_inspection_decision
from cloudet.data.operations.catalogue_marks import MARK_COMMANDS, apply_mark_command, mark_link_from_values
from cloudet.data.operations.catalogue_photos import APPLY_NAME_RULES, FACE_FROM_PHOTO, MOVE_PHOTO, apply_photo_move
from cloudet.data.operations.catalogue_picks import PICK_COMMANDS, apply_measured_pick
from cloudet.data.operations.catalogue_rule_assignments import apply_rule_assignments
from cloudet.data.operations.catalogue_scan_moves import (
    MOVE_MEASURED_POINTS, SCAN_MOVE_COMMANDS, apply_measured_point_move, apply_scan_source_move,
)
from cloudet.data.operations.catalogue_splits import SPLIT_COMMANDS, apply_split_command, split_receipt_faces, track_replayed_split
from cloudet.data.operations.inspection_evidence import inspection_replay_evidence, verify_inspection_vertices
from cloudet.data.operations.operation_controls import EDIT_OPERATION
from cloudet.data.files import json_digest
from cloudet.data.object_face_records import face_source_records, split_face_records, stored_object_faces
from cloudet.data.object_faces import Face
from cloudet.data.objects import Objects, assumed_face_error
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, OperationHistory
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import edit_timestamp


_CATALOGUE_ACTION = "catalogue."
_CATALOGUE_SEED = "catalogue.seed"
_CATALOGUE_INPUT = "catalogue.input"
_COMMANDS = {
    "catalogue.rename_face": ("face", ("name",), Objects.rename_face),
    "catalogue.rename_object": ("object", ("name",), Objects.rename_object),
    "catalogue.delete_face": ("face", (), Objects.delete_face),
    "catalogue.move_face": ("face", ("owner",), Objects.move_face),
    "catalogue.assume_face_error": ("face", ("sigma_mm",), Objects.assume_face_error),
    "catalogue.use_photo_point_in_face": ("face", ("point", "use"), Objects.set_face_photo_use),
}
_CREATIONS = {"catalogue.create_object": "object", "catalogue.create_face": "face", FACE_FROM_PHOTO: "face"}
_MEASUREMENT_LABELS = {
    "catalogue.pick": "Pick points", "catalogue.replace_pick": "Replace picked points", "catalogue.approval": "Looks right",
    "catalogue.fit_scope": "Fit in region", "catalogue.scan_exclusion": "Exclude scan",
    "catalogue.mark_exclusion": "Exclude Mark plane", "catalogue.region_exclusion": "Exclude region",
    "catalogue.split": "Split face", "catalogue.move_measured_points": "Move points to",
    "catalogue.move_scan_sources": "Move scan sources",
}


@dataclass(frozen=True)
class CatalogueAction:
    """Name a catalogue change and retain the settings used to make it."""

    name: str
    settings: dict | None = None
    workspace: str | None = None


@dataclass(frozen=True)
class CatalogueWriteInputs:
    """Input versions and point attachments held while publishing a command."""

    base: Path
    versions: dict
    regions: dict


def _command_kind(name):
    if name in ("new object", "new face"):
        name = name.replace("new ", "create ", 1)
    return f"{_CATALOGUE_ACTION}{name.replace(' ', '_')}"


def has_catalogue_command(name):
    """Tell whether a catalogue edit is recorded by its intended action."""
    kind = _command_kind(name)
    return kind in _COMMANDS or kind in _CREATIONS


def is_catalogue_command(operation):
    """Recognize an action that is applied by the catalogue model."""
    kind = operation.kind
    return "faces" not in operation.values and (kind in _COMMANDS or kind in _CREATIONS or kind in INSPECTION_COMMANDS
                                                or kind in (*MARK_COMMANDS, *PICK_COMMANDS, *SCAN_MOVE_COMMANDS,
                                                            *SPLIT_COMMANDS, MOVE_PHOTO, APPLY_NAME_RULES))


def record_catalogue_command(objects, name, identity, value, *, workspace=None, at=None):
    """Apply and record a catalogue command without appending a second edit."""
    kind = _command_kind(name)
    if kind in _CREATIONS:
        operation = _record_creation(objects, kind, identity, value, workspace, at)
    else:
        operation = _record_face_or_object_change(kind, identity, value, workspace)
    _apply_catalogue_command(objects, operation)
    return operation


def _record_creation(objects, kind, identity, name, workspace, at):
    entity = _CREATIONS[kind]
    values = {"name": str(name).strip()}
    if workspace is not None:
        values["workspace"] = workspace
    targets = ()
    if entity == "object":
        created = identity or objects.allocate_object_id()
    else:
        created = objects.allocate_face_id()
        targets = () if identity is None else (f"object:{identity}",)
        values["made"] = {"by": "hand", "at": at or edit_timestamp()}
    return record_operation(kind, targets=targets, values=values, creates=(f"{entity}:{created}",))


def _record_face_or_object_change(kind, identity, value, workspace):
    entity, fields, _ = _COMMANDS[kind]
    arguments = () if not fields else (value,) if len(fields) == 1 else value
    values = dict(zip(fields, arguments, strict=True))
    if "name" in values:
        values["name"] = str(values["name"]).strip()
    if "sigma_mm" in values:
        values["sigma_mm"] = assumed_face_error(values["sigma_mm"])
    if workspace is not None:
        values["workspace"] = workspace
    targets = (f"{entity}:{identity}",)
    if "point" in values:
        targets += (f"photo:{values['point']}",)
    if values.get("owner") is not None:
        targets += (f"object:{values['owner']}",)
    return record_operation(kind, targets=targets, values=values)


def _create_catalogue_entity(objects, operation):
    created, = operation.creates
    entity, _, identity = created.partition(":")
    if entity != _CREATIONS[operation.kind] or not identity:
        raise ValueError("The creation needs its original object or face identity.")
    name = operation.values["name"]
    if entity == "object":
        objects.add_object(name, oid=identity)
    else:
        if objects.allocate_face_id(identity) != identity:
            raise ValueError(f"Face {identity} already exists.")
        owner = next((target.removeprefix("object:") for target in operation.targets if target.startswith("object:")), None)
        objects.add_face(Face(identity, name, made=operation.values["made"]), owner)
    if operation.kind == FACE_FROM_PHOTO:
        apply_photo_move(objects, identity, operation.values["previous_faces"])
        for values in operation.values["mark_links"]:
            mark_link_from_values(values, identity).attach_mark_link(objects, identity)


def _apply_catalogue_command(objects, operation, *, base=None, regions=None, split_receipts=None):
    if operation.kind == APPLY_NAME_RULES:
        apply_rule_assignments(objects, operation.values)
        return
    if operation.kind in _CREATIONS:
        _create_catalogue_entity(objects, operation)
        return
    entity, _, identity = next(iter(operation.targets), "").partition(":")
    if operation.kind in SPLIT_COMMANDS:
        if entity != "face" or not identity:
            raise ValueError("The split decision needs its original face.")
        apply_split_command(objects, operation, identity, base=base, regions=regions, split_receipts=split_receipts or {})
        return
    if operation.kind in PICK_COMMANDS:
        if entity != "face" or not identity:
            raise ValueError("The Pick needs its destination face.")
        apply_measured_pick(objects, operation, identity, base, regions)
        return
    if operation.kind in SCAN_MOVE_COMMANDS:
        if entity != "face" or not identity:
            raise ValueError("The move needs its original destination face.")
        apply = apply_measured_point_move if operation.kind == MOVE_MEASURED_POINTS else apply_scan_source_move
        apply(objects, identity, operation.values, base, regions)
        return
    if operation.kind in INSPECTION_COMMANDS:
        if entity != "face" or not identity:
            raise ValueError("The decision needs its original face identity.")
        apply_inspection_decision(objects.face(identity), operation, base, regions)
        return
    if operation.kind in (*MARK_COMMANDS, MOVE_PHOTO):
        if entity != "face" or not identity:
            raise ValueError("The edit needs its original face identity.")
        if operation.kind == MOVE_PHOTO:
            apply_photo_move(objects, identity, operation.values["previous_faces"])
        else:
            apply_mark_command(objects, operation, identity)
        return
    expected, fields, apply = _COMMANDS[operation.kind]
    if entity != expected or not identity:
        raise ValueError("The edit needs its original object or face identity.")
    apply(objects, identity, *(operation.values[field] for field in fields))


def replay_catalogue_command(document, operation, base, *, regions=None, split_receipts=None):
    """Apply a recorded command while retaining the saved Pick attachments."""
    objects = objects_from_payload(document, base, listing=True, regions=regions)
    _apply_catalogue_command(objects, operation, base=base, regions=regions, split_receipts=split_receipts)
    projected = object_catalogue_payload(objects, regions, preserve_attachments=True)
    projected["edits"] = document["edits"]
    return projected


def _apply_catalogue_operation(document, operation, *, base, regions, inspection_evidence, split_receipts):
    if operation.kind == PROJECT_SEED:
        return operation.values["catalogue"]
    if operation.kind == _CATALOGUE_SEED:
        return operation.values["document"]
    try:
        evidence = inspection_evidence.get(operation.identity)
        if evidence is not None:
            verify_inspection_vertices(document, operation, evidence, base, regions)
        if is_catalogue_command(operation):
            updated = replay_catalogue_command(document, operation, base, regions=regions, split_receipts=split_receipts)
            track_replayed_split(split_receipts, operation, document, updated)
            return updated
        return apply_catalogue_changes(document, operation.values)
    except (KeyError, ValueError) as error:
        raise OperationUnavailable(str(error)) from error


def catalogue_operation_history(history):
    """Keep the actions and timeline changes that can affect the catalogue."""
    return history.for_replay(lambda operation: operation.kind == PROJECT_SEED or operation.kind.startswith(_CATALOGUE_ACTION))


def replay_catalogue_operations(history, *, base=None, regions=None, acquisitions=None, split_receipts=None):
    """Rebuild the catalogue at the history's current or selected version."""
    catalogue = catalogue_operation_history(history)
    available = {} if regions is None else regions
    evidence = {} if base is None else inspection_replay_evidence(history, acquisitions or {})
    actions = dict.fromkeys((operation.kind for operation in catalogue.operations),
                            partial(_apply_catalogue_operation, base=base, regions=available, inspection_evidence=evidence,
                                    split_receipts={} if split_receipts is None else split_receipts))
    return replay_operations({}, catalogue, actions)


def is_catalogue_edit(operation):
    """Recognize a catalogue action that belongs in the operator's Undo list."""
    return (operation.kind.startswith(_CATALOGUE_ACTION)
            and operation.kind not in (_CATALOGUE_SEED, _CATALOGUE_INPUT, "catalogue.undo"))


def catalogue_action_label(operation):
    """Name the saved catalogue action for display."""
    if operation.kind in _CREATIONS:
        return f"New {_CREATIONS[operation.kind]}"
    return _MEASUREMENT_LABELS.get(operation.kind) or operation.kind.removeprefix(_CATALOGUE_ACTION).replace("_", " ").capitalize()


def is_measure_catalogue_action(operation):
    """Identify catalogue actions that appear on the Measure timeline."""
    return operation.kind in _MEASUREMENT_LABELS or operation.values.get("workspace") == "measure"


def catalogue_seed_document(history):
    """Find the imported catalogue that existed before the first saved edit."""
    for operation in history.operations:
        if operation.kind == PROJECT_SEED:
            return operation.values["catalogue"]
        if operation.kind == _CATALOGUE_SEED:
            return operation.values["document"]
    return None


def _catalogue_operation(kind, before, after, context=None):
    changes = catalogue_changes(before, after)
    if context:
        changes.update(context)
    targets, names = [], []
    for section, singular in (("objects", "object"), ("faces", "face")):
        rows = changes[section]
        for identity, previous in rows["before"].items():
            qualified = f"{singular}:{identity}"
            if previous is not None:
                targets.append(qualified)
            elif rows["after"][identity] is not None:
                names.append(qualified)
    if kind in (_CATALOGUE_INPUT, "catalogue.undo"):
        targets.extend(names)
        names = []
    return record_operation(kind, targets=targets, values=changes, creates=names)


def prepare_catalogue_operation(history, before, after, action, *, inputs):
    """Capture the operator's change and derive its saveable catalogue."""
    previous = () if history is None else history.operations
    regions = dict(inputs.regions)
    carried = replay_catalogue_operations(OperationHistory(previous), base=inputs.base, regions=regions)
    operations = ()
    if not carried.outcomes:
        operations = (record_operation(_CATALOGUE_SEED, values={"document": before}),)
    elif json_digest(carried.state) != json_digest(before):
        # Edits from a workspace that has not joined the log are an updated input.
        operations = (_catalogue_operation(_CATALOGUE_INPUT, carried.state, before),)
    context = dict(inputs.versions)
    if isinstance(action, Operation):
        operation = replace(action, values={**context, **action.values})
    else:
        if isinstance(action, CatalogueAction):
            label = action.name
            if action.settings is not None:
                context["settings"] = action.settings
            if action.workspace is not None:
                context["workspace"] = action.workspace
        else:
            label = action
        operation = _catalogue_operation(f"{_CATALOGUE_ACTION}{label}", before, after, context)
    operations = (*operations, operation)
    replayed = replay_catalogue_operations(OperationHistory((*previous, *operations)),
                                            base=inputs.base, regions=regions)
    if json_digest(replayed.state) != json_digest(after):
        raise ValueError("The recorded edit does not reproduce the proposed catalogue.")
    return replayed.state, operations


def _historical_faces(operation):
    if operation.kind == PROJECT_SEED:
        yield from stored_object_faces(operation.values["catalogue"])
    elif operation.kind == _CATALOGUE_SEED:
        yield from stored_object_faces(operation.values["document"])
    elif operation.kind.startswith(_CATALOGUE_ACTION) and not is_catalogue_command(operation):
        changes = operation.values
        for side in ("before", "after"):
            yield from (entry["face"] for entry in changes["faces"][side].values() if entry is not None)
        for edits in changes["edits"].values():
            yield from split_face_records(edits)


def retained_catalogue_regions(history, additions=()):
    """Return immutable region names used by a previous or pending edit."""
    operations = (*(() if history is None else history.operations), *additions)
    return {PurePosixPath(source["region"]["file"]).name
            for operation in operations for source in _historical_catalogue_sources(operation) if source.get("region")}


def _historical_catalogue_sources(operation):
    for face in _historical_faces(operation):
        yield from face_source_records(face)
    if operation.kind in INSPECTION_COMMANDS and "decision" in operation.values:
        yield from decision_attachments(operation.values["decision"])
    values = operation.values.get("values", {}) if operation.kind == EDIT_OPERATION else operation.values
    for face in split_receipt_faces(values):
        yield from face_source_records(face)
    yield from (source for source in values.get("mark_support", {}).values() if source is not None)
    yield from values.get("scan_sources", ())
    yield from values.get("selected_vertices", ())
    yield from values.get("owned_vertices", ())
    yield from values.get("added_sources", ())
    yield from values.get("removed_sources", ())
