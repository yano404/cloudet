"""Publish confirmed probe and world-coordinate edits with their operation."""

from cloudet.data.files import project_writer
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.register_inputs import RegisterInput, register_input_action
from cloudet.register.reference_history import probe_action_values, world_action_values
from cloudet.register.reference_points import save_reference_points


_LABELS = {"register.cones.edit": "Edit reference points", "register.cones.import": "Import reference points"}


def is_reference_edit(action):
    """Identify a reference-table operation that records the values to replay."""
    return action.kind in _LABELS and "probe_readings" in action.values and "world_positions" in action.values


def reference_action_label(action):
    """Name the saved action in Edit › Undo."""
    return _LABELS[action.kind]


def save_reference_edit(root, state, references, probe_edits, *, filename=None):
    """Commit the confirmed reference values unless the table changed before saving."""
    with project_writer(root):
        history = read_operation_history(root)
        probes, probe_inputs = probe_action_values(history, probe_edits)
        world, world_inputs = world_action_values(history, state.references, references)
        values = {**probes, **world}
        actions = ()
        if values["probe_readings"] or values["world_positions"]:
            kind = "register.cones.edit" if filename is None else "register.cones.import"
            if filename is not None:
                values["file"] = filename
            targets = (*[f"cone:{identity}" for identity in values["probe_readings"]],
                       *[f"world:{name}" for name in values["world_positions"]])
            imports = register_input_action({RegisterInput.PROBES: probe_inputs, RegisterInput.WORLD: world_inputs})
            actions = (*imports, record_operation(kind, targets=targets, values=values))
        return save_reference_points(root, references, based_on=state.based_on, operations=actions)
