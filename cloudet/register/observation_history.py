"""Replay the decisions about one cone reading, sticker or overlap."""

from dataclasses import asdict, dataclass, field

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import EXCLUSIONS, MARKERS
from cloudet.data.markers import markers_from_payload
from cloudet.data.operations.operation_history import PROJECT_INPUT, PROJECT_SEED
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.register_inputs import (
    RegisterInput, recorded_observation_key, register_input_action, register_input_values, register_undo_prefixes,
)


@dataclass(frozen=True)
class ObservationChoice:
    """The operator's selection and reason for one observation."""

    use: bool
    note: str = ""
    date: str = ""
    extra: dict = field(default_factory=dict)


_LABELS = {"cone": "Cone", "sticker": "Sticker", "overlap": "Overlap"}
_DECISIONS = frozenset(f"register.{kind}.{field}" for kind in _LABELS for field in ("use", "note"))


def is_observation_decision(operation):
    """Tell whether this recorded action changes an observation's selection or note."""
    return operation.kind in _DECISIONS


def observation_action_label(operation):
    """Name the decision in the Edit menu."""
    _, kind, field = operation.kind.split(".")
    return f"{_LABELS[kind]} {field}"


def record_observation_choice(history, key, field, before, after, *, source_version):
    """Record a decision, adding a starting value when its source is newly read."""
    kind = key[0]
    values = {"use": after.use, "note": after.note}
    records = {}
    if history is not None and _choice_inputs_changed(history, key, before, source_version):
        records[RegisterInput.CHOICES] = [{"key": key, "choice": asdict(before), "source_version": source_version}]
    if kind == "overlap":
        values["date"] = after.date or None
        if after.extra:
            values["extra"] = after.extra
        targets = tuple(f"scan:{scan}" for scan in key[1:])
    else:
        values.update({"key": key, "source_version": source_version})
        targets = (f"cone:{key[-1]}",) if kind == "cone" else (f"sticker:{key[1]}:{key[2]}",)
    change = record_operation(f"register.{kind}.{field}", targets=targets, values=values)
    return (*register_input_action(records), change)


def _choice_inputs_changed(history, key, before, source_version):
    if replay_observation_choice(history, key) != before:
        return True
    previous = history.latest_action(lambda action: is_observation_decision(action)
                                     and recorded_observation_key(action) == key and "source_version" in action.values)
    if previous is None or previous.values["source_version"] == source_version:
        return False
    if key[0] != "cone":
        return True
    later = history.operations[len(history.through(previous.identity).operations):]
    return not any(key[-1] in (action.values.get("probe_readings", {}) or action.values.get("cone_placements", {}))
                   for action in later if action.identity not in history.undone_ids and not action.suppressed)


def replay_observation_choice(history, key):
    """Apply the recorded decisions to the last observed initial value."""
    relevant_actions = [action for action in history.operations if _input_choice(action, key) is not None
                        or (is_observation_decision(action) and recorded_observation_key(action) == key)]
    identities = {operation.identity for operation in relevant_actions}
    relevant = history.for_replay(lambda operation: operation.identity in identities)
    return replay_operations(_seed_choice(history, key), relevant,
                             {**_APPLICATORS, PROJECT_INPUT: lambda _previous, action: _input_choice(action, key)}).state


def _input_choice(action, key):
    records = register_input_values(action, RegisterInput.CHOICES) or ()
    return next((ObservationChoice(**entry["choice"]) for entry in records if tuple(entry["key"]) == key), None)


def _seed_choice(history, key):
    seed = next((action for action in history.operations if action.kind == PROJECT_SEED), None)
    if seed is None:
        return None
    inputs = seed.values.get("register", {})
    kind = key[0]
    if kind == "overlap":
        return _initial_overlap(inputs.get(EXCLUSIONS.name), key[1:], seed.values.get("input_versions", {}))
    markers = inputs.get(MARKERS.name)
    if markers is None:
        return None
    observations = markers_from_payload("The starting observations", markers).observations
    matching = [row for row in observations if row.kind == kind and (row.scan, row.marker) == key[1:3]]
    if kind == "cone":
        by_reading = [row for row in matching if row.reading_id == key[3]]
        matching = by_reading or [row for row in matching if not row.reading_id]
    if len(matching) == 1:
        return ObservationChoice(matching[0].use, matching[0].note)
    return None


def _initial_overlap(document, pair, recorded):
    if document is None:
        return ObservationChoice(True) if recorded.get("edge_exclusions") == {"path": None} else None
    for row in document.get("excluded_edges", ()):
        if tuple(sorted(row["scans"])) == pair:
            extra = {name: value for name, value in row.items() if name not in ("scans", "date", "reason", "temporary")}
            return ObservationChoice(False, row["reason"], row.get("date", ""), extra)
    return ObservationChoice(True)


def _apply_choice(previous, operation):
    values = operation.values
    if operation.kind.startswith("register.overlap."):
        if values["use"] is True:
            return ObservationChoice(True)
        if values["use"] is None and previous is None:
            raise OperationUnavailable("The earlier overlap decision is unavailable.")
        date = values.get("date")
        extra = values.get("extra")
        if previous is not None:
            date = date or previous.date
            extra = previous.extra if extra is None else extra
        return ObservationChoice(False, values["note"], date or "", extra or {})
    return ObservationChoice(values["use"], values["note"])


_APPLICATORS = dict.fromkeys(_DECISIONS, _apply_choice)


def restore_observation_choice(history, action, key, current, source_version):
    """Find the previous choice if the latest edit still applies to this reading."""
    after, before = register_undo_prefixes(history, action)
    saved_version = action.values.get("source_version")
    if saved_version is not None and saved_version != source_version:
        raise CalculationRefused("The measurement changed after this decision.")
    if replay_observation_choice(after, key) != current:
        raise CalculationRefused("The observation decision changed outside the recorded operations.")
    previous = replay_observation_choice(before, key)
    if previous is None:
        raise CalculationRefused("The earlier observation decision could not be verified.")
    return previous
