"""Record decisions about splitting a face without running its geometry again."""

from copy import deepcopy

from cloudet.data.operations.operation_controls import effective_actions
from cloudet.data.operations.operation_updates import record_operation


REJECT_SPLIT = "catalogue.reject_split"
LEVEL_SPLIT = "catalogue.apply_split"
RESTORE_SPLIT = "catalogue.undo_split"
SPLIT_COMMANDS = (REJECT_SPLIT, LEVEL_SPLIT, RESTORE_SPLIT)


def replace_split_proposal(objects, identity, proposal, *, status="proposed"):
    """Keep the proposal the operator saw, checking its original membership."""
    face = objects.face(identity)
    members = [name for part in proposal["parts"] for name in part]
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
    targets = (f"face:{identity}", *(f"photo:{name}" for part in proposal["parts"] for name in part))
    return record_operation(REJECT_SPLIT, targets=targets, values=values)


def record_level_split(objects, identity, proposal, *, workspace=None):
    """Archive the accepted partition and the identities of the resulting faces."""
    parts = objects.photo_split_parts(identity, proposal["parts"])
    regions = {}
    receipt = objects.split_receipt(identity, parts, regions, picks_to=parts[0].id)
    replace_split_proposal(objects, identity, proposal)
    objects.install_split_parts(identity, parts)
    objects.proposal(identity)["status"] = "applied"
    targets = (f"face:{identity}", *(f"photo:{name}" for part in proposal["parts"] for name in part))
    values = {"proposal": proposal, "receipt": receipt}
    if workspace is not None:
        values["workspace"] = workspace
    creates = tuple(f"face:{part.id}" for part in parts)
    return record_operation(LEVEL_SPLIT, targets=targets, values=values, creates=creates), regions


def split_replay_receipts(history):
    """Index the recorded divisions by the operation that made them."""
    return {operation.identity: operation.values["receipt"] for operation in effective_actions(history).values()
            if operation.kind == LEVEL_SPLIT and "receipt" in operation.values
            and not operation.suppressed and operation.identity not in history.undone_ids}


def _pending_split(history, identity):
    receipts = split_replay_receipts(history)
    restored = {operation.values.get("split") for operation in effective_actions(history).values()
                if operation.kind == RESTORE_SPLIT and not operation.suppressed and operation.identity not in history.undone_ids}
    return next(((key, receipt) for key, receipt in reversed(tuple(receipts.items()))
                 if key not in restored and receipt["target"] == identity), (None, None))


def record_split_restore(objects, identity, history, base, *, workspace=None):
    """Restore the original face using the accepted split's existing receipt."""
    key, receipt = (None, None) if history is None else _pending_split(history, identity)
    if receipt is None:
        receipt = objects.saved_split_receipt(identity)
        values = {"receipt": receipt}
    else:
        values = {"split": key}
    objects.restore_split_parts(receipt, base=base, regions=objects.split_regions)
    if workspace is not None:
        values["workspace"] = workspace
    targets = (f"face:{identity}", *(f"face:{part}" for part in receipt["after"]["faces"] if part != identity))
    return record_operation(RESTORE_SPLIT, targets=targets, values=values)


def _apply_level_split(objects, identity, values):
    receipt = values["receipt"]["after"]
    identities = receipt["faces"]
    names = [receipt["records"][part]["name"] for part in identities]
    proposal = values["proposal"]
    parts = objects.photo_split_parts(identity, proposal["parts"], names=names,
                                      picks_to=identities.index(receipt["picks_to"]), identities=identities)
    replace_split_proposal(objects, identity, proposal)
    objects.install_split_parts(identity, parts)
    objects.proposal(identity)["status"] = "applied"


def apply_split_command(objects, operation, identity, *, base, regions, split_receipts):
    """Apply the confirmed split, its rejection or its explicit reversal."""
    values = operation.values
    if operation.kind == REJECT_SPLIT:
        replace_split_proposal(objects, identity, values["proposal"], status="rejected")
    elif operation.kind == LEVEL_SPLIT:
        _apply_level_split(objects, identity, values)
    else:
        receipt = values.get("receipt") if "split" not in values else split_receipts.get(values["split"])
        if receipt is None or receipt["target"] != identity:
            raise ValueError("The split is no longer available to restore.")
        objects.restore_split_parts(receipt, base=base, regions=regions)


def split_receipt_faces(values):
    """Keep the vertex attachments needed by a split's recorded inverse."""
    receipt = values.get("receipt")
    if receipt is not None:
        original = receipt["before"].get("original")
        if original is not None:
            yield original["face"]
        yield from receipt["after"].get("records", {}).values()
