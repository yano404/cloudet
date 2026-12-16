"""Record decisions about splitting a face without running its geometry again."""

from copy import deepcopy
from dataclasses import replace

from cloudet.data.object_face_records import face_from_record, source_to_record
from cloudet.data.operations.catalogue_changes import catalogue_face_rows
from cloudet.data.operations.inspection_commands import REGION_SPLIT
from cloudet.data.operations.operation_updates import record_operation


REJECT_SPLIT = "catalogue.reject_split"
LEVEL_SPLIT = "catalogue.apply_split"
RESTORE_SPLIT = "catalogue.undo_split"
SPLIT_COMMANDS = (REJECT_SPLIT, LEVEL_SPLIT, REGION_SPLIT, RESTORE_SPLIT)


def proposal_photo_groups(proposal):
    """Read the partition to apply, including the partition recorded by earlier edits."""
    if "parts" in proposal:
        return proposal["parts"]
    return [level["photo"] for level in proposal.get("levels", ())]


def replace_split_proposal(objects, identity, proposal, *, status="proposed"):
    """Keep the proposal the operator saw, checking its original membership."""
    face = objects.face(identity)
    members = [name for part in proposal_photo_groups(proposal) for name in part]
    if sorted(members) != sorted(face.photo):
        raise ValueError(f"{face.name}: the photogrammetry points have changed since the proposal.")
    current = objects.proposal(identity)
    if current is None and any(row.get("face") == identity for row in objects.proposals):
        raise ValueError(f"{face.name}: the split proposal is no longer pending.")
    updated = {**deepcopy(proposal), "face": identity, "status": status}
    if current is None:
        objects.proposals.append(updated)
    else:
        current.clear()
        current.update(updated)


def record_split_rejection(objects, identity, proposal, *, workspace=None):
    """Keep one face and record which division the operator declined."""
    replace_split_proposal(objects, identity, proposal, status="rejected")
    values = {"proposal": proposal}
    if workspace is not None:
        values["workspace"] = workspace
    targets = (f"face:{identity}", *(f"photo:{name}" for part in proposal_photo_groups(proposal) for name in part))
    return record_operation(REJECT_SPLIT, targets=targets, values=values)


def record_level_split(objects, identity, proposal, *, workspace=None):
    """Archive the accepted partition and the identities of the resulting faces."""
    photo_groups = proposal_photo_groups(proposal)
    parts = objects.photo_split_parts(identity, photo_groups)
    regions = {}
    receipt = objects.split_receipt(identity, parts, regions, picks_to=parts[0].id)
    replace_split_proposal(objects, identity, proposal)
    objects.install_split_parts(identity, parts)
    objects.proposal(identity)["status"] = "applied"
    targets = (f"face:{identity}", *(f"photo:{name}" for part in photo_groups for name in part))
    values = {"proposal": proposal, "receipt": receipt}
    if workspace is not None:
        values["workspace"] = workspace
    creates = tuple(f"face:{part.id}" for part in parts)
    return record_operation(LEVEL_SPLIT, targets=targets, values=values, creates=creates), regions


def record_region_split(objects, identity, parts, owned_vertices, support):
    """Archive a picked division of a face, including its original point ownership."""
    retained, sibling = parts
    if retained.id != identity or sibling.id == identity:
        raise ValueError("A region split needs the original face and a new face.")
    regions = dict(support.regions)
    receipt = objects.split_receipt(identity, parts, regions)
    sibling_record = receipt["after"]["records"][sibling.id]
    values = {"receipt": receipt, "mark_support": support.records,
              "selected_vertices": sibling_record["sources"],
              "owned_vertices": tuple(source_to_record(source, regions) for source in owned_vertices)}
    targets = (f"face:{identity}", *(f"scan:{source.scan}" for source in sibling.sources),
               *(f"photo:{name}" for name in sibling.photo))
    objects.install_split_parts(identity, parts)
    return record_operation(REGION_SPLIT, targets=targets, values=values, creates=(f"face:{sibling.id}",)), regions


def record_split_restore(objects, identity, applied_splits, base, regions, *, workspace=None):
    """Restore the original face using the accepted split's existing receipt."""
    key, receipt = next(((key, receipt) for key, receipt in reversed(tuple(applied_splits.items()))
                         if receipt["target"] == identity), (None, None))
    if receipt is None:
        receipt = objects.saved_split_receipt(identity)
        values = {"receipt": receipt}
    else:
        values = {"split": key}
    objects.restore_split_parts(receipt, base=base, regions={**objects.split_regions, **regions})
    if workspace is not None:
        values["workspace"] = workspace
    targets = (f"face:{identity}", *(f"face:{part}" for part in receipt["after"]["faces"] if part != identity))
    return record_operation(RESTORE_SPLIT, targets=targets, values=values)


def _apply_level_split(objects, identity, values):
    receipt = values["receipt"]["after"]
    identities = receipt["faces"]
    names = [receipt["records"][part]["name"] for part in identities]
    proposal = values["proposal"]
    parts = objects.photo_split_parts(identity, proposal_photo_groups(proposal), names=names,
                                      picks_to=identities.index(receipt["picks_to"]), identities=identities)
    replace_split_proposal(objects, identity, proposal)
    objects.install_split_parts(identity, parts)
    objects.proposal(identity)["status"] = "applied"


def _apply_region_split(objects, identity, values, base, regions):
    current = objects.face(identity)
    receipt = values["receipt"]["after"]
    retained, sibling = (face_from_record(receipt["records"][part], base, regions=regions, listing=True)
                         for part in receipt["faces"])
    photos = tuple(name for name in current.photo if name not in sibling.photo)
    revised = replace(current, photo=photos, sources=retained.sources, decisions=replace(current.decisions, approved=None))
    objects.install_split_parts(identity, (revised, sibling))
    if "sibling_owner" in values:
        objects.move_face(sibling.id, values["sibling_owner"])


def apply_split_command(objects, operation, identity, *, base, regions, split_receipts):
    """Apply the confirmed split, its rejection or its explicit reversal."""
    values = operation.values
    if operation.kind == REJECT_SPLIT:
        replace_split_proposal(objects, identity, values["proposal"], status="rejected")
    elif operation.kind == LEVEL_SPLIT:
        _apply_level_split(objects, identity, values)
    elif operation.kind == REGION_SPLIT:
        _apply_region_split(objects, identity, values, base, regions)
    else:
        receipt = values.get("receipt") if "split" not in values else split_receipts.get(values["split"])
        if receipt is None or receipt["target"] != identity:
            raise ValueError("The split is no longer available to restore.")
        objects.restore_split_parts(receipt, base=base, regions=regions)


def track_replayed_split(receipts, operation, before, after):
    """Remember what this replay actually divided so its inverse restores that state."""
    if operation.kind == RESTORE_SPLIT:
        receipts.pop(operation.values.get("split"), None)
    if operation.kind not in (LEVEL_SPLIT, REGION_SPLIT):
        return
    recorded = operation.values["receipt"]
    identity = recorded["target"]
    prior = catalogue_face_rows(before)[identity]
    owner, original = prior["owner"], prior["face"]
    home = before["unassigned"] if owner is None else next(row["faces"] for row in before["objects"] if row["id"] == owner)
    ordinal = next(index for index, face in enumerate(home) if face["id"] == identity)
    projected = catalogue_face_rows(after)
    parts = {part: projected[part]["face"] for part in recorded["after"]["faces"]}
    receipts[operation.identity] = {
        "target": identity,
        "before": {"name": original["name"], "photo": original["photo"],
                   "original": {"object_id": owner, "ordinal": ordinal, "face": original}},
        "after": {**recorded["after"], "records": parts},
    }


def split_receipt_faces(values):
    """Keep the vertex attachments needed by a split's recorded inverse."""
    receipt = values.get("receipt")
    if receipt is not None:
        original = receipt["before"].get("original")
        if original is not None:
            yield original["face"]
        yield from receipt["after"].get("records", {}).values()
