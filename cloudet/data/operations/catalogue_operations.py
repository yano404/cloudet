"""Replay scoped catalogue changes and retain the Pick regions they reference."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath

from cloudet.data.operations.catalogue_changes import apply_catalogue_changes, catalogue_changes
from cloudet.data.files import json_digest
from cloudet.data.object_face_records import face_source_records, split_face_records, stored_object_faces
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, OperationHistory
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation


_CATALOGUE_ACTION = "catalogue."
_CATALOGUE_SEED = "catalogue.seed"
_CATALOGUE_INPUT = "catalogue.input"
_RENAMES = {"catalogue.rename_face": "face", "catalogue.rename_object": "object"}


@dataclass(frozen=True)
class CatalogueAction:
    """Name a catalogue change and retain the settings used to make it."""

    name: str
    settings: dict | None = None
    workspace: str | None = None


def is_catalogue_rename(operation):
    """Recognize a rename saved with its entity ID and the requested name."""
    return operation.kind in _RENAMES and "name" in operation.values


def record_catalogue_rename(objects, entity, identity, name, *, workspace=None):
    """Apply and record a rename by stable identity without appending a second edit."""
    values = {"name": str(name).strip()}
    if workspace is not None:
        values["workspace"] = workspace
    operation = record_operation(f"catalogue.rename_{entity}", targets=(f"{entity}:{identity}",), values=values)
    _apply_rename(objects, operation)
    return operation


def _apply_rename(objects, operation):
    target, = operation.targets
    entity, _, identity = target.partition(":")
    if entity != _RENAMES[operation.kind] or not identity:
        raise ValueError("The rename needs its original object or face identity.")
    rename = objects.rename_face if entity == "face" else objects.rename_object
    rename(identity, operation.values["name"], record_edit=False)


def replay_catalogue_rename(document, operation, base, *, regions=None):
    """Apply a recorded rename while retaining the saved Pick attachments."""
    objects = objects_from_payload(document, base, listing=True, regions=regions)
    _apply_rename(objects, operation)
    renamed = object_catalogue_payload(objects, preserve_attachments=True)
    renamed["edits"] = document["edits"]
    return renamed


def _apply_catalogue_operation(document, operation, *, base, regions):
    if operation.kind == PROJECT_SEED:
        return operation.values["catalogue"]
    if operation.kind == _CATALOGUE_SEED:
        return operation.values["document"]
    try:
        if is_catalogue_rename(operation):
            return replay_catalogue_rename(document, operation, base, regions=regions)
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
    elif operation.kind.startswith(_CATALOGUE_ACTION) and not is_catalogue_rename(operation):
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
