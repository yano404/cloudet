"""Replay confirmed probe measurements without reopening their source files."""

from dataclasses import replace
from uuid import uuid4

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import MARKERS, REFERENCES
from cloudet.data.markers import markers_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory
from cloudet.data.operations.operation_replay import replay_operations
from cloudet.data.records import edit_entry
from cloudet.data.references import (
    RefPoint, reference_reading_from_payload, reference_reading_payload, references_from_payload, world_from_payload,
    world_payload,
)
from cloudet.register.reference_points import reference_state_from_records


def probe_action_values(history, edits):
    """Encode the choices made for each reading and any unrecorded starting values."""
    seed = _reading_values(_seed_references(history)) if edits else {}
    changes, inputs, order = {}, {}, {}
    for edit in edits:
        before = _reading_value(edit.previous_marker, edit.previous)
        after = _reading_value(edit.marker, edit.reading)
        identity = (edit.reading or edit.previous).reading_id or uuid4().hex
        if identity in changes:
            raise CalculationRefused("More than one probe edit has the same reading identity.")
        if history is None:
            known = before if edit.previous is None or edit.previous.reading_id else None
        else:
            known = _replay_reference_value(history, "probe_readings", identity, seed.get(identity))
        if before != known:
            inputs[identity] = before
        changes[identity] = after
        if before is not None:
            order[identity] = [edit.previous_point_index, edit.previous_index]
    return {"probe_readings": changes, "input_probe_readings": inputs, "prior_probe_order": order}


def _reading_value(name, reading):
    return None if reading is None else {"marker": name, "reading": reference_reading_payload(reading)}


def _seed_references(history):
    seed = next((action for action in history.operations if action.kind == PROJECT_SEED), None) if history else None
    records = seed.values.get("register", {}) if seed else {}
    marker_values = records.get(MARKERS.name)
    reference_values = records.get(REFERENCES.name)
    markers = markers_from_payload("Starting observations", marker_values) if marker_values is not None else None
    references = references_from_payload(reference_values) if reference_values is not None else None
    return reference_state_from_records(markers, references).references


def _reading_values(references):
    return {reading.reading_id: _reading_value(point.name, reading)
            for point in references.points for reading in point.observations if reading.reading_id}


def _replay_reference_value(history, field, identity, baseline):
    edits = [action for action in history.operations if identity in action.values.get(field, ())]
    for index in range(len(edits) - 1, -1, -1):
        inputs = edits[index].values[f"input_{field}"]
        if identity in inputs:
            baseline, edits = inputs[identity], edits[index:]
            break
    included = {action.identity for action in edits}
    relevant = history.for_replay(lambda action: action.identity in included)

    def apply_value(_previous, action):
        return action.values[field][identity]

    return replay_operations(baseline, relevant, dict.fromkeys((action.kind for action in edits), apply_value)).state


def _changes_after_undo(undo, field, seed):
    before = undo.history.through(undo.original.identity)
    after = OperationHistory((*before.operations, undo.reversal))
    restored = {}
    for identity in undo.original.values[field]:
        current = _replay_reference_value(before, field, identity, seed.get(identity))
        earlier = _replay_reference_value(after, field, identity, seed.get(identity))
        if current != earlier:
            restored[identity] = current, earlier
    return restored


def restore_probe_readings(undo, references):
    """Restore the readings changed by the action, keeping independently edited fields."""
    if not undo.original.values["probe_readings"]:
        return references
    changes = _changes_after_undo(undo, "probe_readings", _reading_values(_seed_references(undo.history)))
    points = [replace(point, observations=list(point.observations)) for point in references.points]
    positions = undo.original.values["prior_probe_order"]
    edits = list(references.edits)
    pending = []
    for identity, (expected, previous) in changes.items():
        matches = [(point, index, row) for point in points for index, row in enumerate(point.observations)
                   if row.reading_id == identity]
        if len(matches) != int(expected is not None):
            raise CalculationRefused("A probe reading changed outside the recorded operations.")
        restored = _restore_reading(matches, expected, previous, positions.get(identity))
        if restored is not None:
            pending.append(restored)
        value = expected if expected is not None else previous
        edits.append(edit_entry("undo probe edit", value["marker"], expected, previous, undo.reversal.created))
    _insert_readings(points, pending)
    return replace(references, edits=edits, points=[point for point in points if point.observations or point.world])


def _restore_reading(matches, expected, previous, order):
    if not matches:
        return order, previous
    point, index, reading = matches[0]
    actual = _reading_value(point.name, reading)
    if actual["marker"] != expected["marker"]:
        raise CalculationRefused("A probe changed name outside the recorded operations.")
    if previous is None:
        if actual != expected:
            raise CalculationRefused("A probe from the import changed outside the recorded operations.")
        point.observations.pop(index)
        return None
    values = dict(actual["reading"])
    fields = set(expected["reading"]) | set(previous["reading"])
    for field in fields:
        saved, earlier = expected["reading"].get(field), previous["reading"].get(field)
        if saved == earlier:
            continue
        if values.get(field) != saved:
            raise CalculationRefused(f"A recorded field of {point.name} changed outside the recorded operations.")
        if field in previous["reading"]:
            values[field] = earlier
        else:
            values.pop(field, None)
    if previous["marker"] == point.name:
        point.observations[index] = reference_reading_from_payload(values)
        return None
    point.observations.pop(index)
    return order, {"marker": previous["marker"], "reading": values}


def _insert_readings(points, pending):
    for (point_index, reading_index), values in sorted(pending, key=lambda entry: entry[0]):
        name = values["marker"]
        point = next((point for point in points if point.name == name), None)
        if point is None:
            point = RefPoint(name)
            points.insert(point_index, point)
        point.observations.insert(reading_index, reference_reading_from_payload(values["reading"]))


def _world_values(references):
    return {point.name: world_payload(point.world) for point in references.points if point.world is not None}


def world_action_values(history, before, after):
    """Record changed world positions and the earlier values missing from the history."""
    current, accepted = _world_values(before), _world_values(after)
    seed = current if history is None or current == accepted else _world_values(_seed_references(history))
    changes, inputs = {}, {}
    for name in sorted(current.keys() | accepted.keys()):
        previous, updated = current.get(name), accepted.get(name)
        if previous == updated:
            continue
        recorded = seed.get(name) if history is None else _replay_reference_value(
            history, "world_positions", name, seed.get(name))
        if recorded != previous:
            inputs[name] = previous
        changes[name] = updated
    return {"world_positions": changes, "input_world_positions": inputs}


def restore_world_positions(undo, references):
    """Restore the world positions changed by the action from the recorded history."""
    if not undo.original.values["world_positions"]:
        return references
    changes = _changes_after_undo(undo, "world_positions", _world_values(_seed_references(undo.history)))
    current = _world_values(references)
    points = {point.name: point for point in references.points}
    edits = list(references.edits)
    for name, (expected, previous) in changes.items():
        if current.get(name) != expected:
            raise CalculationRefused(f"The world position of {name} changed outside the recorded operations.")
        world = world_from_payload(previous) if previous is not None else None
        point = points.get(name, RefPoint(name))
        points[name] = replace(point, world=world)
        edits.append(edit_entry("undo world position", name, expected, previous, undo.reversal.created))
    return replace(references, edits=edits, points=[point for point in points.values()
                                                  if point.observations or point.world])
