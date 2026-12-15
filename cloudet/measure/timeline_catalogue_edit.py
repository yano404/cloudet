"""Retarget Measure's saved face, point and object choices."""

from copy import deepcopy
from dataclasses import replace

import numpy as np

from cloudet.data.operations.catalogue_changes import apply_catalogue_changes, catalogue_changes, catalogue_face_rows
from cloudet.data.operations.catalogue_operations import is_catalogue_command, replay_catalogue_command
from cloudet.data.operations.catalogue_photos import APPLY_NAME_RULES
from cloudet.data.operations.catalogue_picks import PICK_COMMANDS
from cloudet.data.operations.catalogue_records import objects_path, projected_catalogue_regions
from cloudet.data.operations.catalogue_scan_moves import MOVE_MEASURED_POINTS, SCAN_MOVE_COMMANDS
from cloudet.data.operations.catalogue_splits import REGION_SPLIT
from cloudet.data.operations.catalogue_retarget import CatalogueTarget, rebase_catalogue_target
from cloudet.data.object_faces import Source, qualified_face_name
from cloudet.data.object_face_records import face_from_record, face_to_record, source_from_record, source_to_record
from cloudet.data.object_storage import object_catalogue_payload, objects_from_payload
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.timeline_operands import TargetChoice, TimelineOperand


_PHOTO_USE = "catalogue.use_photo_point_in_face"


def _face_choices(objects):
    return tuple(TargetChoice(face.id, qualified_face_name(None if owner is None else owner.name, face.name))
                 for owner, face in objects.faces())


def _available_choices(choices, excluded):
    return tuple(choice for choice in choices if choice.identity not in excluded)


def _row_roles(operation, section, choices):
    changed = operation.values[section]
    for identity, before in changed["before"].items():
        after = changed["after"][identity]
        if before is None:
            continue
        row = before.get("face", before)
        label = row["name"]
        if section == "faces" and after and before["owner"] != after["owner"]:
            label = f"Face to move · {label}"
        available = _available_choices(choices, changed["before"])
        if available:
            yield TimelineOperand((section, identity), label, available)


def _object_roles(operation, objects):
    values = operation.values
    owners = tuple(TargetChoice(scope.identity, scope.name) for scope in objects.scopes(include_empty=True))
    for identity, after in values["faces"]["after"].items():
        if after is None:
            continue
        before = values["faces"]["before"][identity]
        if before is None or before["owner"] != after["owner"]:
            choices = _available_choices(owners, (after["owner"],))
            if choices:
                yield TimelineOperand(("owner", identity), "Destination object", choices)
    for section in ("objects", "faces"):
        for identity, after in values[section]["after"].items():
            if after is not None and values[section]["before"][identity] is None:
                name = after.get("face", after)["name"]
                yield TimelineOperand(("name", section, identity), "Name", text=name)


def _photo_use_operand(operation, objects):
    if is_catalogue_command(operation):
        identity = operation.targets[0].removeprefix("face:")
        point, use = operation.values["point"], operation.values["use"]
    else:
        edit = next(item for item in operation.values["edits"]["append"] if item["op"] == "use photo point in face")
        identity = edit["target"]
        point, use = edit["after"]["point"], edit["after"]["use"]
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
    if operation.kind in PICK_COMMANDS and is_catalogue_command(operation):
        identity = operation.targets[0].removeprefix("face:")
        choices = _available_choices(_face_choices(objects), (identity,))
        return (TimelineOperand(("pick_destination", identity), "Destination for the picked points", choices),) if choices else ()
    if is_catalogue_command(operation):
        return _command_operands(operation, objects)
    faces = _face_choices(objects)
    if operation.kind in PICK_COMMANDS:
        changed = operation.values["faces"]["after"]
        return (*_pick_destinations(faces, changed), *_object_roles(operation, objects))
    owners = tuple(TargetChoice(owner.id, owner.name) for owner in objects.objects)
    return (*_row_roles(operation, "faces", faces), *_row_roles(operation, "objects", owners),
            *_object_roles(operation, objects))


def _edit_owner(values, identity, destination):
    values["faces"]["after"][identity]["owner"] = destination
    for edit in values["edits"].get("append", ()):
        if edit["target"] != identity:
            continue
        if edit["op"] == "add face":
            edit["after"]["object"] = destination
        elif edit["op"] == "move face":
            edit["after"] = destination


def _edit_name(values, section, identity, destination):
    name = destination.strip()
    if not name:
        raise InvalidMeasurement("Enter a nonempty name.")
    after = values[section]["after"][identity]
    after.get("face", after)["name"] = name
    for edit in values["edits"].get("append", ()):
        if edit["target"] != identity:
            continue
        if edit["op"] == "add face":
            edit["after"]["name"] = name
        elif edit["op"] == "add object":
            edit["after"] = name


def _edit_photo_use(values, document, identity, name):
    edit = next(item for item in values["edits"]["append"] if item["op"] == "use photo point in face")
    before = catalogue_face_rows(document)[identity]
    after = deepcopy(before)
    excluded = after["face"].get("excluded_photo", [])
    if edit["after"]["use"]:
        excluded.remove(name)
    else:
        excluded.append(name)
    if excluded:
        after["face"]["excluded_photo"] = excluded
    else:
        after["face"].pop("excluded_photo", None)
    values["faces"]["before"][identity] = before
    values["faces"]["after"][identity] = after
    for side in ("before", "after"):
        edit[side]["point"] = name


def _edit_targets(operation, selected, destination, document):
    section, *keys = selected.location
    source = keys[-1]
    targets = list(operation.targets)
    if section in ("objects", "faces"):
        substitution = CatalogueTarget(section, source, destination)
        values = rebase_catalogue_target(document, operation, substitution)
        singular = section.removesuffix("s")
        targets = [f"{singular}:{destination}" if item == f"{singular}:{source}" else item for item in targets]
        return targets, values
    values = deepcopy(operation.values)
    if section == "owner":
        _edit_owner(values, source, destination)
    elif section == "name":
        _edit_name(values, keys[0], source, destination)
    else:
        _edit_photo_use(values, document, source, destination)
    return targets, values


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
    if is_catalogue_command(operation):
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
    if location == ("faces", _receiving_face(operation)):
        return _retarget_point_destination(operation, document, base, selected, destination)
    targets, values = _edit_targets(operation, selected, destination, document)
    if approval is not None:
        after = values["faces"]["after"][destination]["face"]
        after.setdefault("decisions", {})["approved"] = approval
    if support is not None:
        values["mark_support"] = support.records
    return _finish_catalogue_replacement(document, targets, values, base, regions)


def _finish_catalogue_replacement(document, targets, values, base, regions):
    projected = apply_catalogue_changes(document, values)
    objects_from_payload(projected, base, listing=True, regions=regions)
    return {"targets": targets, "values": {**values, **catalogue_changes(document, projected)}}, regions


def _pick_destinations(faces, changed):
    for identity, after in changed.items():
        if after is None:
            continue
        choices = _available_choices(faces, changed)
        if choices:
            yield TimelineOperand(("pick_destination", identity), "Destination for the picked points", choices)


def _picked_by_scan(row):
    return {source["scan"]: source for source in row["face"].get("sources", ())
            if source["kind"] == "pick"} if row is not None else {}


def _recorded_vertices(record, base, name, regions):
    if record is None:
        return np.empty(0, dtype=np.int64)
    source = source_from_record(record, base, name, regions)
    if source.region is None:
        raise InvalidMeasurement(f"{source.scan}: the recorded Pick has no original vertices.")
    return source.region


def _remove_replaced_vertices(face, scan, removed):
    current = next(iter(face.picks(scan)), None)
    if current is None or current.region is None or not len(removed):
        return
    kept = np.setdiff1d(current.region, removed, assume_unique=True)
    if len(kept) or current.refs:
        index = face.sources.index(current)
        face.sources[index] = replace(current, region=kept, attachment=None)
    else:
        face.sources.remove(current)


def _transfer_pick(face, before, after, base, regions, *, replacing):
    counts = {}
    for scan in dict.fromkeys((*before, *after)):
        previous, revised = before.get(scan), after.get(scan)
        if previous == revised:
            continue
        previous_points = _recorded_vertices(previous, base, face.name, regions)
        revised_points = _recorded_vertices(revised, base, face.name, regions)
        added = np.setdiff1d(revised_points, previous_points, assume_unique=True)
        if replacing:
            removed = np.setdiff1d(previous_points, revised_points, assume_unique=True)
            _remove_replaced_vertices(face, scan, removed)
        if len(added):
            original = next(iter(face.picks(scan)), None)
            length = 0 if original is None or original.region is None else len(original.region)
            face.append_scan_source(Source("pick", scan, region=added))
            counts[scan] = len(next(iter(face.picks(scan))).region) - length
    face.decisions = replace(face.decisions, approved=None)
    return counts


def picked_operand_edit(context, original, location, destination):
    """Apply the recorded point addition or replacement to another face."""
    operation, document, base = context.action, context.document, context.base
    objects = objects_from_payload(document, base, regions=context.regions)
    targets = _pick_destinations(_face_choices(objects), operation.values["faces"]["after"])
    if operation.kind not in PICK_COMMANDS or not any(
        choice.identity == destination for operand in targets if operand.location == location for choice in operand.choices
    ):
        raise InvalidMeasurement("Choose another face that was available for this Pick.")
    choices = original.values["faces"]
    identity, = choices["after"]
    before = _picked_by_scan(choices["before"][identity])
    after = _picked_by_scan(choices["after"][identity])
    face = objects.face(destination)
    counts = _transfer_pick(face, before, after, base, context.regions,
                            replacing=operation.kind == "catalogue.replace_pick")
    regions = {}
    projected = object_catalogue_payload(objects, regions)
    delta = catalogue_changes(document, projected)
    saved_pick = next((edit["after"] for edit in original.values["edits"].get("append", ()) if edit["op"] == "pick region"), {})
    values = {**operation.values, **delta, "vertex_counts": counts}
    if "compute_backend" in saved_pick:
        values["compute_backend"] = saved_pick["compute_backend"]
    return {"targets": [f"face:{destination}"], "values": values}, regions


def _receiving_face(operation):
    if operation.kind == "catalogue.move_scan_sources":
        return next((edit["target"] for edit in operation.values["edits"].get("append", ())
                     if edit["op"] == "move scan sources"), None)
    if operation.kind == "catalogue.move_measured_points":
        changes = operation.values["faces"]
        for identity, revised in changes["after"].items():
            if revised is None:
                continue
            before = changes["before"][identity]["face"]
            after = revised["face"]
            if any(source not in before["sources"] for source in after["sources"]):
                return identity
    return None


def _moved_to_label(changes, source_name, destination_name):
    old_reason = f"Moved to {source_name}"
    for row in changes["after"].values():
        if row is None:
            continue
        for entry in row["face"].get("decisions", {}).get("excluded_regions", ()):
            if entry["reason"]["reason"] == old_reason:
                entry["reason"]["reason"] = f"Moved to {destination_name}"


def _retarget_point_destination(operation, document, base, selected, destination):
    receiver = selected.location[1]
    changes = operation.values["faces"]
    before, after = changes["before"][receiver], changes["after"][receiver]
    neutral = deepcopy(operation.values)
    existing = catalogue_face_rows(document)[destination]["face"]["sources"]
    for side in ("before", "after"):
        neutral["faces"][side][receiver]["face"]["sources"] = existing
    targets, values = _edit_targets(replace(operation, values=neutral), selected, destination, document)
    revised = values["faces"]["after"][destination]
    face = face_from_record(revised["face"], base)
    _transfer_pick(face, _picked_by_scan(before), _picked_by_scan(after), base, replacing=False)
    for source in after["face"]["sources"]:
        if source["kind"] == "mark" and source not in before["face"]["sources"]:
            face.append_scan_source(source_from_record(source, base, face.name))
    regions = {}
    revised["face"] = face_to_record(face, regions)
    _moved_to_label(values["faces"], before["face"]["name"], face.name)
    return _finish_catalogue_replacement(document, targets, values, base, regions)
