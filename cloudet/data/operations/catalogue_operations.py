"""Replay scoped catalogue changes and retain the Pick regions they reference."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath

from cloudet.data.operations.catalogue_changes import apply_catalogue_changes, catalogue_changes
from cloudet.data.files import json_digest
from cloudet.data.object_face_records import face_source_records, split_face_records, stored_object_faces
from cloudet.data.objects import Objects, assumed_face_error
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, OperationHistory
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation


_CATALOGUE_ACTION = "catalogue."
_CATALOGUE_SEED = "catalogue.seed"
_CATALOGUE_INPUT = "catalogue.input"
_COMMANDS = {
    "catalogue.rename_face": ("face", ("name",), Objects.rename_face),
    "catalogue.rename_object": ("object", ("name",), Objects.rename_object),
    "catalogue.delete_face": ("face", (), Objects.delete_face),
    "catalogue.assume_face_error": ("face", ("sigma_mm",), Objects.assume_face_error),
    "catalogue.use_photo_point_in_face": ("face", ("point", "use"), Objects.set_face_photo_use),
}


@dataclass(frozen=True)
class CatalogueAction:
    """Name a catalogue change and retain the settings used to make it."""

    name: str
    settings: dict | None = None
    workspace: str | None = None


def _command_kind(name):
    return f"{_CATALOGUE_ACTION}{name.replace(' ', '_')}"


def has_catalogue_command(name):
    """Tell whether a catalogue edit is recorded by its intended action."""
    return _command_kind(name) in _COMMANDS


def is_catalogue_command(operation):
    """Recognize an action that is applied by the catalogue model."""
    return operation.kind in _COMMANDS and "faces" not in operation.values


def record_catalogue_command(objects, name, identity, value, *, workspace=None):
    """Apply and record a catalogue command without appending a second edit."""
    kind = _command_kind(name)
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
    operation = record_operation(kind, targets=targets, values=values)
    _apply_catalogue_command(objects, operation)
    return operation


def _apply_catalogue_command(objects, operation):
    expected, fields, apply = _COMMANDS[operation.kind]
    entity, _, identity = next(iter(operation.targets), "").partition(":")
    if entity != expected or not identity:
        raise ValueError("The edit needs its original object or face identity.")
    apply(objects, identity, *(operation.values[field] for field in fields), record_edit=False)


def replay_catalogue_command(document, operation, base, *, regions=None):
    """Apply a recorded command while retaining the saved Pick attachments."""
    objects = objects_from_payload(document, base, listing=True, regions=regions)
    _apply_catalogue_command(objects, operation)
    projected = object_catalogue_payload(objects, preserve_attachments=True)
    projected["edits"] = document["edits"]
    return projected


def _apply_catalogue_operation(document, operation, *, base, regions):
    if operation.kind == PROJECT_SEED:
        return operation.values["catalogue"]
    if operation.kind == _CATALOGUE_SEED:
        return operation.values["document"]
    try:
        if is_catalogue_command(operation):
            return replay_catalogue_command(document, operation, base, regions=regions)
        return apply_catalogue_changes(document, operation.values)
    except (KeyError, ValueError) as error:
        raise OperationUnavailable(str(error)) from error


def replay_catalogue_operations(history, *, base=None, regions=None):
    """Rebuild the catalogue at the history's current or selected version."""
    catalogue = history.for_replay(lambda operation: operation.kind == PROJECT_SEED or operation.kind.startswith(_CATALOGUE_ACTION))
    actions = dict.fromkeys((operation.kind for operation in catalogue.operations),
                            partial(_apply_catalogue_operation, base=base, regions=regions))
    return replay_operations({}, catalogue, actions)


def is_catalogue_edit(operation):
    """Recognize a catalogue action that belongs in the operator's Undo list."""
    return (operation.kind.startswith(_CATALOGUE_ACTION)
            and operation.kind not in (_CATALOGUE_SEED, _CATALOGUE_INPUT, "catalogue.undo"))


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


def prepare_catalogue_operation(history, before, after, action, *, versions, base):
    """Capture the operator's change and derive its saveable catalogue."""
    previous = () if history is None else history.operations
    carried = replay_catalogue_operations(OperationHistory(previous), base=base)
    operations = ()
    if not carried.outcomes:
        operations = (record_operation(_CATALOGUE_SEED, values={"document": before}),)
    elif json_digest(carried.state) != json_digest(before):
        # Edits from a workspace that has not joined the log are an updated input.
        operations = (_catalogue_operation(_CATALOGUE_INPUT, carried.state, before),)
    context = dict(versions)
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
    replayed = replay_catalogue_operations(OperationHistory((*previous, *operations)), base=base)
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
            for operation in operations for face in _historical_faces(operation)
            for source in face_source_records(face) if source.get("region")}
