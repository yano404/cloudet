"""Record decisions about splitting a face without running its geometry again."""

from copy import deepcopy

from cloudet.data.operations.operation_updates import record_operation


REJECT_SPLIT = "catalogue.reject_split"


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
