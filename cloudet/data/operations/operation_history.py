"""Store the ordered operations of one project."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import json_digest, project_reader, project_writer
from cloudet.data.operations.operation_controls import (
    EDIT_OPERATION, UNDO_OPERATION, is_operation_control, is_timeline_change, validate_operation_control,
)
from cloudet.data.records import InvalidRecord, RecordFormat, UnsupportedRecord, read_record, write_record


OPERATION_HISTORY = RecordFormat("cloudet.operations", 1)
PROJECT_SEED = "project.seed"
PROJECT_INPUT = "project.input"
FIND_ACTION = "measure.find"
CATALOGUE_START_RECORD = "catalogue.seed"
CATALOGUE_UPDATE_RECORD = "catalogue.input"
CATALOGUE_UNDO_RECORD = "catalogue.undo"
RECIPE_START_RECORD = "measure.recipe.seed"
RECIPE_UPDATE_RECORD = "measure.recipe.input"
_INPUT_KINDS_REQUIRING_CONVERSION = (
    CATALOGUE_START_RECORD, CATALOGUE_UPDATE_RECORD, CATALOGUE_UNDO_RECORD,
    RECIPE_START_RECORD, RECIPE_UPDATE_RECORD, "measure.recipe.edit",
)
REGISTER_INPUT_FIELDS_REQUIRING_CONVERSION = frozenset({
    "input_positions", "input_probe_readings", "input_cone_placements", "input_world_positions", "input_choice",
})


def is_project_input(operation):
    """Tell whether the recorded event imported an input instead of editing it."""
    return operation.kind == PROJECT_INPUT


def is_register_input(operation):
    """Recognize an import of Register inputs within the saved operation order."""
    return is_project_input(operation) and "register_inputs" in operation.values


def is_acquisition_input(operation):
    """Recognize the acquisition present before a recorded Find."""
    return is_project_input(operation) and "acquisitions" in operation.values


def _required_operation_identity(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise InvalidRecord(f"{field_name}: expected a nonempty identity")
    return value


def _operation_identity_list(values, field_name):
    if not isinstance(values, (list, tuple)):
        raise InvalidRecord(f"{field_name}: expected a list of identities")
    return tuple(_required_operation_identity(value, field_name) for value in values)


def _json_value(value):
    """Copy an operation value into the types that survive a JSON round trip."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_value(item) for key, item in value.items()}
    raise InvalidRecord("Operation values must be finite JSON values with string keys.")


@dataclass(frozen=True)
class Operation:
    """One recorded action and the identities it uses or creates."""

    identity: str
    kind: str
    created: str
    targets: tuple[str, ...] = ()
    values: dict = field(default_factory=dict)
    creates: tuple[str, ...] = ()
    suppressed: bool = False

    def __post_init__(self):
        _required_operation_identity(self.identity, "Operation ID")
        _required_operation_identity(self.kind, "Operation kind")
        try:
            created = datetime.fromisoformat(self.created.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as error:
            raise InvalidRecord("Operation creation time is invalid.") from error
        if created.utcoffset() != timedelta(0):
            raise InvalidRecord("Operation creation time must be in UTC.")
        if type(self.suppressed) is not bool:
            raise InvalidRecord("Operation suppression must be true or false.")
        if not isinstance(self.values, dict):
            raise InvalidRecord("Operation values must be an object.")
        object.__setattr__(self, "targets", _operation_identity_list(self.targets, "Operation targets"))
        object.__setattr__(self, "creates", _operation_identity_list(self.creates, "Created identities"))
        object.__setattr__(self, "values", _json_value(self.values))
        validate_operation_control(self)

    def calculation_values(self):
        """Return the action's semantic fields without time or suppression."""
        return {"kind": self.kind, "targets": list(self.targets), "values": _json_value(self.values),
                "creates": list(self.creates)}

    def _operation_record(self):
        return {"id": self.identity, "created": self.created, "suppressed": self.suppressed,
                **self.calculation_values()}


def _read_operation(row):
    fields = {"id", "kind", "created", "targets", "values", "creates", "suppressed"}
    if not isinstance(row, dict) or set(row) != fields:
        raise InvalidRecord("An operation has missing or unknown fields.")
    return Operation(row["id"], row["kind"], row["created"], targets=row["targets"], values=row["values"],
                     creates=row["creates"], suppressed=row["suppressed"])


@dataclass(frozen=True)
class OperationHistory:
    """An ordered version of the complete set of project operations."""

    operations: tuple[Operation, ...] = ()
    undone_ids: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        operations = tuple(self.operations)
        if any(not isinstance(operation, Operation) for operation in operations):
            raise InvalidRecord("Operation history must contain operations.")
        identities = [operation.identity for operation in operations]
        if len(set(identities)) != len(identities):
            raise InvalidRecord("Operation IDs must be distinct.")
        created = [identity for operation in operations for identity in operation.creates]
        if len(set(created)) != len(created):
            raise InvalidRecord("Created identities must be distinct.")
        object.__setattr__(self, "operations", operations)
        object.__setattr__(self, "undone_ids", frozenset(_undone_operations(operations)))

    def appending(self, operations):
        """Return the ordered steps with the supplied operations at the end."""
        return OperationHistory((*self.operations, *operations))

    def replacing(self, identity, replacement):
        """Replace a step in place, or remove it when no replacement is supplied."""
        if replacement is not None and replacement.identity != identity:
            raise InvalidRecord("An edited step must keep its identity.")
        if not any(operation.identity == identity for operation in self.operations):
            raise ValueError(f"No operation has ID {identity!r}.")
        return OperationHistory(tuple(
            operation if operation.identity != identity else replacement
            for operation in self.operations
            if operation.identity != identity or replacement is not None
        ))

    def through(self, identity=None):
        """Return the history up to and including the chosen operation."""
        if identity is None:
            return self
        for index, operation in enumerate(self.operations):
            if operation.identity == identity:
                return OperationHistory(self.operations[:index + 1])
        raise ValueError(f"No operation has ID {identity!r}.")

    def for_replay(self, predicate):
        """Keep a calculation's actions and their associated undo entries."""
        selected = set()
        actions = []
        for operation in self.operations:
            keep = operation.targets[0] in selected if is_operation_control(operation) else predicate(operation)
            if keep:
                selected.add(operation.identity)
                actions.append(operation)
        return OperationHistory(tuple(actions))

    def timeline_prefix(self, identity, *, include_selected=True):
        """Show a point on today's timeline with current changes applied to its past."""
        operations = self.through(identity).operations
        prefix = {operation.identity for operation in (operations if include_selected else operations[:-1])}
        return self.for_replay(lambda operation: operation.identity in prefix)

    def latest_action(self, predicate):
        """Find the most recent applicable action matching the user's selection."""
        return next((operation for operation in reversed(self.operations)
                     if not operation.suppressed and operation.identity not in self.undone_ids and predicate(operation)), None)

    @property
    def history_version(self):
        """Identify the ordered history independently of the JSON file formatting."""
        return json_digest(self.record_values())

    def record_values(self):
        """Encode the stored order and all permanent operation identities."""
        return {"operations": [operation._operation_record() for operation in self.operations]}


def _undone_operations(operations):
    previous = {}
    undone = set()
    for operation in operations:
        if operation.kind != UNDO_OPERATION:
            if is_timeline_change(operation):
                target = previous.get(operation.targets[0])
                if target is None or is_operation_control(target):
                    raise InvalidRecord("A replay change refers to an unknown action.")
            previous[operation.identity] = operation
            continue
        target = operation.targets[0]
        if target not in previous or target in undone:
            raise InvalidRecord("An undo refers to an action that is no longer available.")
        undone.add(target)
    return undone


class OperationHistoryChanged(CalculationRefused):
    """A saved history changed before an edit could be published."""


def operation_history_path(root):
    """Locate the project-wide operation record."""
    return Path(root) / "operations.json"


def history_from_values(body):
    """Decode the ordered operations in a validated record envelope."""
    if set(body) != {"operations"} or not isinstance(body["operations"], list):
        raise InvalidRecord("Operation history must contain an ordered list of operations.")
    return OperationHistory(tuple(_read_operation(row) for row in body["operations"]))


def history_needs_conversion(body):
    """Recognise earlier kinds without building the replay model on every open."""
    rows = body.get("operations")
    return isinstance(rows, list) and any(_action_needs_conversion(row) for row in rows)


def _action_needs_conversion(row):
    if not isinstance(row, dict):
        return False
    kind = row.get("kind")
    values = row.get("values")
    return kind in _INPUT_KINDS_REQUIRING_CONVERSION or (
        isinstance(values, dict) and (
            (kind == PROJECT_INPUT and "recipe_changes" in values)
            or (kind == FIND_ACTION and "outcome" in values)
            or (kind == EDIT_OPERATION and isinstance(values.get("values"), dict) and "outcome" in values["values"])
            or (isinstance(kind, str) and kind.startswith("register.")
                and bool(REGISTER_INPUT_FIELDS_REQUIRING_CONVERSION & values.keys()))
        ))


def read_operation_history(root) -> OperationHistory | None:
    """Read and validate the saved history. An unconverted project has none."""
    with project_reader(root):
        try:
            body = read_record(operation_history_path(root), OPERATION_HISTORY)["body"]
        except FileNotFoundError:
            return None
    history = history_from_values(body)
    if history_needs_conversion(body):
        raise UnsupportedRecord("The operation history needs conversion. Run cloudet migrate.")
    return history


def save_operation_history(root, history: OperationHistory, *, expected_version: str | None) -> Path:
    """Publish the history under the writer lock after checking the saved version."""
    path = operation_history_path(root)
    with project_writer(root):
        previous = read_operation_history(root)
        actual_version = previous.history_version if previous is not None else None
        if actual_version != expected_version:
            raise OperationHistoryChanged("The operation history changed. Read it before saving again.")
        return write_record(path, OPERATION_HISTORY, history.record_values(), root=root)
