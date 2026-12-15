"""Publish and replay confirmed changes to the inputs of Register actions."""

from enum import Enum

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.operations.operation_history import PROJECT_INPUT, OperationHistory, is_project_input, is_register_input
from cloudet.data.operations.operation_updates import record_operation


class RegisterInput(str, Enum):
    """The Register records that can acquire a new input during an edit."""

    POSITIONS = "positions"
    PROBES = "probe_readings"
    WORLD = "world_positions"
    CHOICES = "observation_choices"


_LABELS = {
    RegisterInput.POSITIONS: "Device positions",
    RegisterInput.PROBES: "Probe readings",
    RegisterInput.WORLD: "World positions",
    RegisterInput.CHOICES: "Observation decisions",
}


def register_input_action(records):
    """Record accepted starting values once, immediately before their first explicit edit."""
    values = {domain.value: value for domain, value in records.items() if value is not None}
    return (record_operation(PROJECT_INPUT, values={"register_inputs": values}),) if values else ()


def register_input_values(action, domain):
    """Read the values supplied by one input import for the requested domain."""
    if not is_project_input(action):
        return None
    return action.values.get("register_inputs", {}).get(domain.value)


def recorded_observation_key(action):
    """Read the stable target of a saved choice about an observation."""
    if "key" in action.values:
        return tuple(action.values["key"])
    _, kind, _ = action.kind.split(".")
    if kind == "overlap":
        return (kind, *(target.removeprefix("scan:") for target in action.targets))
    if kind == "cone":
        return (kind, action.values["scan"], action.values["marker"], action.targets[0].removeprefix("cone:"))
    scan, marker = action.targets[0].removeprefix("sticker:").split(":", 1)
    return (kind, scan, marker)


def _edited_inputs(action):
    domains = set()
    if action.kind.startswith("register.position."):
        domains.add(RegisterInput.POSITIONS)
    if action.values.get("probe_readings") or action.values.get("cone_placements"):
        domains.add(RegisterInput.PROBES)
    if action.values.get("world_positions"):
        domains.add(RegisterInput.WORLD)
    if action.kind.startswith(("register.cone.", "register.sticker.", "register.overlap.")):
        field = action.kind.rsplit(".", 1)[-1]
        if field in ("note", "use"):
            domains.add(RegisterInput.CHOICES)
            if action.kind.startswith("register.cone."):
                domains.add(RegisterInput.PROBES)
    return domains


def register_input_undo_problem(history, action):
    """Explain when a later input import prevents restoring this Register edit."""
    domains = _edited_inputs(action)
    if not domains:
        return None
    through = len(history.through(action.identity).operations)
    newer = history.operations[through:]
    replaced = [domain for domain in sorted(domains) if any(register_input_values(entry, domain) is not None
                                                            for entry in newer)]
    if replaced:
        changed = ", ".join(_LABELS[domain] for domain in replaced)
        return f"Recorded inputs were replaced after this action ({changed})."
    return None


def register_input_notice(history, action):
    """Name the inputs that the operator accepted immediately before this edit."""
    prefix = history.through(action.identity).operations
    if len(prefix) < 2 or not is_register_input(prefix[-2]):
        return None
    records = prefix[-2].values["register_inputs"]
    names = ", ".join(_LABELS[domain] for domain in RegisterInput if domain.value in records)
    return f"New input values were recorded for {names}. Earlier edits to those inputs cannot be undone."


def register_undo_prefixes(history, action):
    """Find the recorded inputs before and after the latest editable action."""
    latest = history.latest_undo_candidate()
    if latest is None or latest.identity != action.identity:
        raise CalculationRefused("The latest recorded action changed. Choose Undo again.")
    reason = register_input_undo_problem(history, action)
    if reason:
        raise CalculationRefused(reason)
    after = history.through(action.identity)
    return after, OperationHistory(after.operations[:-1])
