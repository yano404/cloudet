"""Rebase the changed fields of a catalogue action onto another saved entity."""

from copy import deepcopy
from dataclasses import dataclass

from cloudet.data.operations.catalogue_changes import catalogue_face_rows, catalogue_object_rows


_UNSET = object()
_TRANSFER_LISTS = {"photo", "excluded_photo", "sources", "excluded_marks", "excluded_regions"}
_PHYSICAL_FIELDS = {"scope", "scope_photo", "excluded_regions", "excluded_marks", "excluded_scans"}


@dataclass(frozen=True)
class CatalogueTarget:
    """An object or face substitution in a single operation."""

    section: str
    source: str
    destination: str

    def rebound_id(self, value):
        """Replace a matching ID in a known reference field."""
        return self.destination if value == self.source else value


def _transfer_list(current, before, after, field):
    older = [] if before is _UNSET else before
    newer = [] if after is _UNSET else after
    selected = [] if current is _UNSET else current
    removed = [item for item in older if item not in newer]
    added = [item for item in newer if item not in older]
    if not all(item in selected for item in removed):
        raise ValueError(f"The replacement does not have the recorded {field.replace('_', ' ')}.")
    updated = [item for item in selected if item not in removed]
    updated.extend(item for item in added if item not in updated)
    return updated or (_UNSET if after is _UNSET else [])


def _transfer_fields(current, before, after):
    if before == after:
        return deepcopy(current)
    updated = dict(current)
    for field in before.keys() | after.keys():
        prior, revised = before.get(field, _UNSET), after.get(field, _UNSET)
        if prior == revised:
            continue
        value = _transferred_field(current.get(field, _UNSET), prior, revised, field)
        if value is _UNSET:
            updated.pop(field, None)
        else:
            updated[field] = value
    return updated


def _transferred_field(current, before, after, field):
    if field in _TRANSFER_LISTS:
        return _transfer_list(current, before, after, field)
    if field in {"face", "decisions", "excluded_scans"}:
        return _transfer_fields(*({} if item is _UNSET else item for item in (current, before, after)))
    if field in _PHYSICAL_FIELDS and after is _UNSET and before != current:
        raise ValueError(f"The replacement does not have the recorded {field.replace('_', ' ')}.")
    return after if after is _UNSET else deepcopy(after)


def _linked_face(row, substitution, owner):
    if row is None or substitution.section != "faces":
        return row
    if row["face"].get("made", {}).get("of") == substitution.source:
        row["owner"] = owner
    face = row["face"]
    for group, field in (("made", "of"), ("decisions", "split_from")):
        if field in face.get(group, {}):
            face[group][field] = substitution.rebound_id(face[group][field])
    return row


def _retarget_rows(changes, target, current):
    old, revised = changes["before"].pop(target.source), changes["after"].pop(target.source)
    changes["before"][target.destination] = current
    changes["after"][target.destination] = (None if revised is None else _transfer_fields(current, old, revised))
    changes["order"] = list(dict.fromkeys(map(target.rebound_id, changes["order"])))


def _retarget_split(log, target, current, changes, document):
    before = log["before"]
    earlier = before["original"]
    owner = current["owner"]
    siblings = (document["unassigned"] if owner is None else
                next(row["faces"] for row in document["objects"] if row["id"] == owner))
    ordinal = next(index for index, face in enumerate(siblings) if face["id"] == target.destination)
    earlier.update(object_id=owner, ordinal=ordinal, face=current["face"])
    before.update(photo=current["face"]["photo"], name=current["face"]["name"])
    after = log["after"]
    after["faces"] = [target.rebound_id(identity) for identity in after["faces"]]
    after["records"] = {identity: changes["after"][identity]["face"] for identity in after["faces"]}
    after["parts"] = [record["photo"] for record in after["records"].values()]
    if "picks_to" in after:
        after["picks_to"] = target.rebound_id(after["picks_to"])


def _retarget_journal(values, target, current, document):
    for edit in values["edits"].get("append", ()):
        action = edit["op"]
        if action in ("move photogrammetry point", "assign photogrammetry from Mark plane"):
            edit["before"] = target.rebound_id(edit["before"])
            edit["after"] = target.rebound_id(edit["after"])
        elif action == "move scan sources" and edit["before"] == target.source:
            edit["before"] = target.destination
        elif edit["target"] == target.source:
            edit["target"] = target.destination
            if action == "split face":
                _retarget_split(edit, target, current, values["faces"], document)
            elif action == "move face":
                edit["before"] = current["owner"]
            elif action in ("rename face", "delete face", "rename object"):
                edit["before"] = current.get("face", current)["name"]


def rebase_catalogue_target(document, operation, target):
    """Move the action's changes to an existing record, preserving other fields."""
    records = catalogue_face_rows(document) if target.section == "faces" else catalogue_object_rows(document)
    current = records.get(target.destination)
    if current is None or target.destination in operation.values[target.section]["before"]:
        raise ValueError("Choose another available target for this operation.")
    values = deepcopy(operation.values)
    changes = values[target.section]
    _retarget_rows(changes, target, current)
    if target.section == "faces":
        for identity, row in changes["after"].items():
            if identity != target.destination:
                changes["after"][identity] = _linked_face(row, target, current["owner"])
    _retarget_journal(values, target, current, document)
    return values
