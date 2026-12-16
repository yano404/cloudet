"""Retarget Measure's saved face, point and object choices."""

from copy import deepcopy
from dataclasses import replace

from cloudet.data.operations.catalogue_operations import is_catalogue_command, replay_catalogue_command
from cloudet.data.operations.catalogue_photos import APPLY_NAME_RULES
from cloudet.data.operations.catalogue_picks import PICK_COMMANDS
from cloudet.data.operations.catalogue_records import objects_path, projected_catalogue_regions
from cloudet.data.operations.catalogue_scan_moves import MOVE_MEASURED_POINTS, SCAN_MOVE_COMMANDS
from cloudet.data.operations.catalogue_splits import REGION_SPLIT
from cloudet.data.object_faces import qualified_face_name
from cloudet.data.object_face_records import source_to_record
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.history.operands import TargetChoice, TimelineOperand


_PHOTO_USE = "catalogue.use_photo_point_in_face"


def _face_choices(objects):
    return tuple(TargetChoice(face.id, qualified_face_name(None if owner is None else owner.name, face.name))
                 for owner, face in objects.faces())


def _available_choices(choices, excluded):
    return tuple(choice for choice in choices if choice.identity not in excluded)


def _photo_use_operand(operation, objects):
    identity = operation.targets[0].removeprefix("face:")
    point, use = operation.values["point"], operation.values["use"]
    face = objects.face(identity)
    available = tuple(TargetChoice(name, name) for name in face.photo if name != point
                      and (name in face.excluded_photo) == use)
    return (TimelineOperand(("photo_use", face.id), "Photogrammetry point", available),) if available else ()


def _command_operand(operation, objects, *, excluded=()):
    target = operation.targets[0]
    entity, _, identity = target.partition(":")
    choices = (_face_choices(objects) if entity == "face" else
               tuple(TargetChoice(owner.id, owner.name) for owner in objects.objects))
    label = next((choice.label for choice in choices if choice.identity == identity), f"{entity.capitalize()} to edit")
    available = _available_choices(choices, (identity, *excluded))
    return (TimelineOperand((f"{entity}s", identity), label, available),) if available else ()


def _destination_owner(objects, identity, owner):
    choices = tuple(TargetChoice(scope.identity, scope.name) for scope in objects.scopes(include_empty=True))
    available = _available_choices(choices, (owner,))
    return (TimelineOperand(("owner", identity), "Destination object", available),) if available else ()


def _scan_move_origin(operation, objects):
    origin = operation.values["source_face"]
    destination = operation.targets[0].removeprefix("face:")
    required = operation.values["scan_sources"]
    choices = _available_choices(_face_choices(objects), (origin, destination))
    if operation.kind == MOVE_MEASURED_POINTS:
        return _scan_origin_operand(objects, origin, choices)
    compatible = []
    for choice in choices:
        records = tuple(map(source_to_record, objects.face(choice.identity).sources))
        if all(source in records for source in required):
            compatible.append(choice)
    return _scan_origin_operand(objects, origin, tuple(compatible))


def _scan_origin_operand(objects, origin, choices):
    if choices:
        label = next((face.name for _, face in objects.faces() if face.id == origin), "Source face")
        return (TimelineOperand(("scan_origin", origin), label, choices),)
    return ()


def _command_operands(operation, objects):
    if operation.kind == REGION_SPLIT:
        sibling = operation.creates[0].removeprefix("face:")
        saved_owner = operation.values["receipt"]["before"]["original"]["object_id"]
        owner = operation.values.get("sibling_owner", saved_owner)
        name = operation.values["receipt"]["after"]["records"][sibling]["name"]
        return (*_command_operand(operation, objects), *_destination_owner(objects, sibling, owner),
                TimelineOperand(("name", "faces", sibling), "Name", text=name))
    if operation.creates:
        created, = operation.creates
        entity, _, identity = created.partition(":")
        name = TimelineOperand(("name", f"{entity}s", identity), "Name", text=operation.values["name"])
        if entity == "face":
            owner = operation.targets[0].removeprefix("object:") if operation.targets else None
            return (*_destination_owner(objects, identity, owner), name)
        return (name,)
    excluded = (operation.values["source_face"],) if operation.kind in SCAN_MOVE_COMMANDS else ()
    primary = _command_operand(operation, objects, excluded=excluded)
    if operation.kind in SCAN_MOVE_COMMANDS:
        return (*primary, *_scan_move_origin(operation, objects))
    if operation.kind == "catalogue.move_face":
        face = operation.targets[0].removeprefix("face:")
        return (*primary, *_destination_owner(objects, face, operation.values["owner"]))
    return primary


def catalogue_operands(operation, objects):
    """Show replacements for the actual entities changed by this catalogue edit."""
    if operation.kind == _PHOTO_USE:
        try:
            return _photo_use_operand(operation, objects)
        except KeyError:
            return ()
    if operation.kind == APPLY_NAME_RULES:
        return ()
    if operation.kind in PICK_COMMANDS:
        identity = operation.targets[0].removeprefix("face:")
        choices = _available_choices(_face_choices(objects), (identity,))
        return (TimelineOperand(("pick_destination", identity), "Destination for the picked points", choices),) if choices else ()
    if is_catalogue_command(operation):
        return _command_operands(operation, objects)
    return ()


def _replace_catalogue_command(operation, role, destination):
    targets, values = operation.targets, operation.values
    if operation.kind == REGION_SPLIT:
        return _revise_split_presentation(operation, role, destination)
    if role == "name":
        name = destination.strip()
        if not name:
            raise InvalidMeasurement("Enter a nonempty name.")
        values = {**values, "name": name}
    elif role == "owner":
        owner = () if destination is None else (f"object:{destination}",)
        if operation.creates:
            targets = owner
        else:
            targets = (targets[0], *owner)
            values = {**values, "owner": destination}
    elif role == "photo_use":
        targets = (targets[0], f"photo:{destination}")
        values = {**values, "point": destination}
    elif role == "scan_origin":
        targets = (targets[0], f"face:{destination}", *targets[2:])
        values = {**values, "source_face": destination}
    else:
        entity = targets[0].partition(":")[0]
        targets = (f"{entity}:{destination}", *targets[1:])
        if role == "pick_destination":
            values = {**values, "clear_approval": True}
    return replace(operation, targets=targets, values=values)


def _revise_split_presentation(operation, role, destination):
    values = deepcopy(operation.values)
    targets = operation.targets
    if role == "name":
        name = destination.strip()
        if not name:
            raise InvalidMeasurement("Enter a nonempty name.")
        sibling = operation.creates[0].removeprefix("face:")
        values["receipt"]["after"]["records"][sibling]["name"] = name
    elif role == "owner":
        values["sibling_owner"] = destination
        targets = tuple(target for target in targets if not target.startswith("object:"))
        if destination is not None:
            targets = (*targets, f"object:{destination}")
    else:
        raise InvalidMeasurement("Choose the face that contains the original points.")
    return replace(operation, values=values, targets=targets)


def catalogue_operand_edit(context, location, destination, *, inspection=None):
    """Apply the original decision to a replacement and validate its catalogue."""
    operation, document, base = context.action, context.document, context.base
    objects = context.objects_at_operation()
    selected = next((item for item in catalogue_operands(operation, objects) if item.location == location), None)
    if selected is None or (selected.text is None and all(choice.identity != destination for choice in selected.choices)):
        raise InvalidMeasurement("That target was not available at this point in the timeline.")
    approval = None if inspection is None else inspection.approval
    support = None if inspection is None else inspection.mark_support
    regions = {} if support is None else support.regions
    revised = _replace_catalogue_command(operation, location[0], destination)
    values = revised.values
    if approval is not None:
        values = {**values, "decision": {"approved": approval}}
    if support is not None:
        values = {**values, "mark_support": support.records}
    if location[0] == "faces" and operation.kind == MOVE_MEASURED_POINTS:
        values = {**values, "reason": f"Moved to {objects.face(destination).name}"}
    available = {**context.regions, **regions}
    projected = replay_catalogue_command(document, replace(revised, values=values), base, regions=available)
    regions = {**regions, **projected_catalogue_regions(objects_path(context.root), projected, available)}
    return {"targets": list(revised.targets), "values": values}, regions
