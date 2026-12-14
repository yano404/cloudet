"""Retarget Measure's saved face, point and object choices."""

from copy import deepcopy

from cloudet.data.operations.catalogue_changes import apply_catalogue_changes, catalogue_changes, catalogue_face_rows
from cloudet.data.operations.catalogue_retarget import CatalogueTarget, rebase_catalogue_target
from cloudet.data.object_storage import objects_from_payload
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.timeline_operands import TargetChoice, TimelineOperand


_PHOTO_USE = "catalogue.use_photo_point_in_face"


def _face_choices(objects):
    return tuple(TargetChoice(face.id, f"{owner.name} › {face.name}" if owner else face.name)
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
    edit = next(item for item in operation.values["edits"]["append"] if item["op"] == "use photo point in face")
    face = objects.face(edit["target"])
    use = edit["after"]["use"]
    available = tuple(TargetChoice(name, name) for name in face.photo if name != edit["after"]["point"]
                      and (name in face.excluded_photo) == use)
    return (TimelineOperand(("photo_use", face.id), "Photogrammetry point", available),) if available else ()


def catalogue_operands(operation, objects):
    """Show replacements for the actual entities changed by this catalogue edit."""
    if operation.kind == _PHOTO_USE:
        try:
            return _photo_use_operand(operation, objects)
        except KeyError:
            return ()
    faces = _face_choices(objects)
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


def catalogue_operand_edit(operation, document, location, destination, *, base, approval=None):
    """Apply the original decision to a replacement and validate its catalogue."""
    objects = objects_from_payload(document, base, listing=True)
    selected = next((item for item in catalogue_operands(operation, objects) if item.location == location), None)
    if selected is None or (selected.text is None and all(choice.identity != destination for choice in selected.choices)):
        raise InvalidMeasurement("That target was not available at this point in the timeline.")
    targets, values = _edit_targets(operation, selected, destination, document)
    if approval is not None:
        after = values["faces"]["after"][destination]["face"]
        after.setdefault("decisions", {})["approved"] = approval
    projected = apply_catalogue_changes(document, values)
    objects_from_payload(projected, base, listing=True)
    return {"targets": targets, "values": {**values, **catalogue_changes(document, projected)}}
