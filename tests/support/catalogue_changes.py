"""Construct catalogue differences for history input and rejection tests."""

from cloudet.data.operations.catalogue_changes import _same_record, catalogue_face_rows, catalogue_object_rows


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
