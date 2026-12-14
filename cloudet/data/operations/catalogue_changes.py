"""Apply changes to individual catalogue records without replacing other faces."""

from cloudet.data.files import json_digest
from cloudet.data.objects import available_object_name


def catalogue_object_rows(document):
    """Read object metadata indexed by stable object ID."""
    return {row["id"]: {key: value for key, value in row.items() if key != "faces"}
            for row in document["objects"]}


def catalogue_face_rows(document):
    """Read face records indexed by stable face ID, including their owners."""
    groups = [(row["id"], row["faces"]) for row in document["objects"]]
    groups.append((None, document["unassigned"]))
    return {face["id"]: {"owner": owner, "face": face}
            for owner, faces in groups for face in faces}


def _same_record(before, after):
    # An operation converts tuples to JSON lists; their meaning is unchanged.
    return before == after or json_digest(before) == json_digest(after)


_MISSING = object()


def _merge_record(current, before, after, label):
    if before is after or (before is not _MISSING and after is not _MISSING and _same_record(before, after)):
        return current
    if isinstance(current, dict) and isinstance(before, dict) and isinstance(after, dict):
        result = dict(current)
        for key in before.keys() | after.keys():
            value = _merge_record(current.get(key, _MISSING), before.get(key, _MISSING),
                                  after.get(key, _MISSING), label)
            if value is _MISSING:
                result.pop(key, None)
            else:
                result[key] = value
        return result
    if current is before or (current is not _MISSING and before is not _MISSING and _same_record(current, before)):
        return after
    raise ValueError(f"{label} changed since this action.")


def _record_changes(before, after):
    changed = {identity for identity in before.keys() | after.keys()
               if not _same_record(before.get(identity), after.get(identity))}
    common = before.keys() & after.keys()
    return {
        "before": {identity: before.get(identity) for identity in sorted(changed)},
        "after": {identity: after.get(identity) for identity in sorted(changed)},
        "order": list(after),
        "reordered": [key for key in before if key in common] != [key for key in after if key in common],
    }


def catalogue_changes(before, after):
    """Capture only changed object and face records and where to reinsert them."""
    fields = ("origin", "proposals")
    previous = {name: before[name] for name in fields if name in before}
    updated = {name: after[name] for name in fields if name in after}
    prefix = len(before["edits"])
    if _same_record(before["edits"], after["edits"][:prefix]):
        edits = {"append": after["edits"][prefix:]}
    else:
        edits = {"before": before["edits"], "after": after["edits"]}
    return {"objects": _record_changes(catalogue_object_rows(before), catalogue_object_rows(after)),
            "faces": _record_changes(catalogue_face_rows(before), catalogue_face_rows(after)),
            "fields": _record_changes(previous, updated), "edits": edits}


def _apply_catalogue_rows(current, change, label, *, strict):
    before, after = change["before"], change["after"]
    records = dict(current)
    for identity, previous in before.items():
        value = current.get(identity)
        target = f"{label} {identity}"
        if strict and not _same_record(value, previous):
            raise ValueError(f"{target} changed after this edit. Undo would replace those changes.")
        records[identity] = _merge_record(value, previous, after[identity], target)
    order = [identity for identity in current if identity not in before]
    requested = change["order"]
    for index, identity in enumerate(requested):
        if identity not in after:
            continue
        successor = next((key for key in requested[index + 1:] if key in order), None)
        if successor is None:
            order.append(identity)
        else:
            order.insert(order.index(successor), identity)
    if change["reordered"]:
        available = set(order)
        order = [key for key in requested if key in available] + [key for key in order if key not in requested]
    return {identity: records[identity] for identity in order}


def _apply_edit_history(current, change):
    if "append" in change:
        return [*current, *change["append"]]
    if not _same_record(current, change["before"]):
        raise ValueError("The catalogue's edit history changed.")
    return change["after"]


def _require_changed_object_names(owners, change):
    for identity, previous in change["before"].items():
        record = owners.get(identity)
        if record is None or (previous is not None and previous["name"] == record["name"]):
            continue
        available_object_name(record["name"], (item["name"] for key, item in owners.items() if key != identity))


def apply_catalogue_changes(current, change, *, undoing=False):
    """Apply a guarded catalogue change and keep records outside its scope."""
    owners = _apply_catalogue_rows(catalogue_object_rows(current), change["objects"], "Object", strict=undoing)
    if not undoing:
        _require_changed_object_names(owners, change["objects"])
    faces = _apply_catalogue_rows(catalogue_face_rows(current), change["faces"], "Face", strict=undoing)
    assembled = {identity: {**record, "faces": []} for identity, record in owners.items()}
    unassigned = []
    for entry in faces.values():
        owner, face = entry["owner"], entry["face"]
        if owner is None:
            unassigned.append(face)
        elif owner in assembled:
            assembled[owner]["faces"].append(face)
        else:
            raise ValueError(f"Object {owner} would be missing for face {face['id']}.")
    fields = {key: current[key] for key in ("origin", "proposals") if key in current}
    fields = _apply_catalogue_rows(fields, change["fields"], "Catalogue", strict=undoing)
    document = {key: value for key, value in current.items() if key not in ("origin", "proposals")}
    document.update(fields, objects=list(assembled.values()), unassigned=unassigned)
    if not undoing:
        document["edits"] = _apply_edit_history(current["edits"], change["edits"])
    return document
