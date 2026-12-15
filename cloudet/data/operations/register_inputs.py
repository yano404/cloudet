"""Publish and replay confirmed changes to the inputs of Register actions."""

from enum import Enum

from cloudet.data.operations.operation_history import PROJECT_INPUT, is_project_input
from cloudet.data.operations.operation_updates import record_operation


class RegisterInput(str, Enum):
    """The Register records that can acquire a new input during an edit."""

    POSITIONS = "positions"
    PROBES = "probe_readings"
    WORLD = "world_positions"
    CHOICES = "observation_choices"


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
