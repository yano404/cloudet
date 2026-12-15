"""Replay confirmed probe measurements without reopening their source files."""

from dataclasses import dataclass, replace
from uuid import uuid4

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import MARKERS, REFERENCES
from cloudet.data.markers import markers_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, OperationHistory
from cloudet.data.operations.operation_replay import replay_operations
from cloudet.data.records import edit_entry
from cloudet.data.references import (
    RefPoint, reference_reading_from_payload, reference_reading_payload, references_from_payload, world_from_payload,
    world_payload,
)
from cloudet.register.observation_history import decision_key, is_observation_decision
from cloudet.register.position_history import is_cone_file_move
from cloudet.register.reference_points import reference_state_from_records


@dataclass(frozen=True)
class _ProbeStep:
    action: Operation
    value: dict | None
    input_value: dict | None = None
    input_known: bool = False
    partial: bool = False


def probe_action_values(history, edits):
    """Encode the choices made for each reading and any unrecorded starting values."""
    changes, inputs, order = {}, {}, {}
    identities = [(edit.reading or edit.previous).reading_id or uuid4().hex for edit in edits]
    known = replay_probe_values(history, identities) if history is not None and identities else {}
    for identity, edit in zip(identities, edits):
        before = _reading_value(edit.previous_marker, edit.previous)
        after = _reading_value(edit.marker, edit.reading)
        if identity in changes:
            raise CalculationRefused("More than one probe edit has the same reading identity.")
        if history is None:
            previous = before if edit.previous is None or edit.previous.reading_id else None
        else:
            previous = known.get(identity)
        if before != previous:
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


def _probe_step(action, identity):
    if identity in action.values.get("probe_readings", ()):
        inputs = action.values["input_probe_readings"]
        return _ProbeStep(action, action.values["probe_readings"][identity], inputs.get(identity), identity in inputs)
    if identity in action.values.get("cone_placements", ()):
        inputs = action.values["input_cone_placements"]
        before = _placement_patch(inputs[identity]) if identity in inputs else None
        return _ProbeStep(action, _placement_patch(action.values["cone_placements"][identity]), before,
                          identity in inputs, partial=True)
    if is_observation_decision(action):
        key = decision_key(action)
        if key[0] == "cone" and key[-1] == identity:
            values = action.values
            before = _choice_patch(key[2], values["input_choice"]) if "input_choice" in values else None
            return _ProbeStep(action, _choice_patch(key[2], values), before, before is not None, partial=True)
    return None


def _placement_patch(placement):
    return {"marker": placement["marker"], "reading": {"scan": placement["scan"],
            "position": placement.get("position") or None, "position_id": placement["position_id"] or None}}


def _choice_patch(name, choice):
    return {"marker": name, "reading": {"use": None if choice["use"] else False, "note": choice["note"] or None}}


def _apply_probe_value(current, value, partial):
    if not partial:
        return value
    reading = {**(current["reading"] if current is not None else {}), **value["reading"]}
    return {"marker": value["marker"], "reading": {key: item for key, item in reading.items() if item is not None}}


def _replay_probe(history, identity, baseline):
    steps = [step for action in history.operations if (step := _probe_step(action, identity)) is not None]
    sections = []
    start = 0
    for index, step in enumerate(steps):
        if not step.input_known:
            continue
        if not step.partial:
            sections.clear()
            baseline = step.input_value
        else:
            sections.append((steps[start:index], step.input_value))
        start = index
    for section, patch in sections:
        baseline = _replay_probe_section(history, section, baseline)
        baseline = _apply_probe_value(baseline, patch, partial=True)
    return _replay_probe_section(history, steps[start:], baseline)


def _replay_probe_section(history, steps, baseline):
    commands = {step.action.identity: step for step in steps}
    relevant = history.for_replay(lambda action: action.identity in commands)

    def apply_probe(current, action):
        step = commands[action.identity]
        return _apply_probe_value(current, step.value, step.partial)

    return replay_operations(baseline, relevant, dict.fromkeys((step.action.kind for step in steps), apply_probe)).state


def replay_probe_values(history, identities):
    """Read the verified fields of each probe after imports, moves and observation decisions."""
    seed = _reading_values(_seed_references(history))
    return {identity: _replay_probe(history, identity, seed.get(identity)) for identity in identities}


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
    affected = undo.original.values.get("probe_readings", undo.original.values.get("cone_placements", ()))
    if not affected:
        return references
    changes = _probe_changes_after_undo(undo, affected)
    points = [replace(point, observations=list(point.observations)) for point in references.points]
    positions = undo.original.values.get("prior_probe_order", {})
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


def _probe_changes_after_undo(undo, affected):
    before = undo.history.through(undo.original.identity)
    after = OperationHistory((*before.operations, undo.reversal))
    current_values = replay_probe_values(before, affected)
    previous_values = replay_probe_values(after, affected)
    changes = {}
    for identity in affected:
        current = current_values[identity]
        earlier = previous_values[identity]
        if is_cone_file_move(undo.original) and any(value is None or "scan" not in value["reading"]
                                                  for value in (current, earlier)):
            raise CalculationRefused("The earlier cone-file placement could not be verified.")
        if current != earlier:
            changes[identity] = current, earlier
    return changes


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
