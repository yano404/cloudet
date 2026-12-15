"""Publish confirmed probe and world-coordinate edits with their operation."""

from cloudet.data.device_positions import cone_update_paths
from cloudet.data.files import project_writer
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_updates import publish_operations, record_operation, undo_operation
from cloudet.data.operations.register_inputs import RegisterInput, register_input_action, register_undo_prefixes
from cloudet.register.reference_history import (
    probe_action_values, restore_probe_readings, restore_world_positions, world_action_values,
)
from cloudet.register.reference_points import load_reference_points, save_reference_points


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


def undo_reference_edit(root, identity):
    """Rebuild the affected reference values without the last confirmed action."""
    with undo_operation(root, identity, is_reference_edit) as undo:
        register_undo_prefixes(undo.history, undo.original)
        state = load_reference_points(root)
        restored = restore_reference_values(undo.history, undo.original, state.references, restored_at=undo.reversal.created)
        with publish_operations(root, undo.history, (undo.reversal,), cone_update_paths(root)):
            save_reference_points(root, restored, based_on=state.based_on)


def restore_reference_values(history, action, references, *, restored_at=None):
    """Restore the affected probe readings and world values without publishing them."""
    readings = restore_probe_readings(history, action, references, restored_at=restored_at)
    return restore_world_positions(history, action, readings, restored_at=restored_at)
