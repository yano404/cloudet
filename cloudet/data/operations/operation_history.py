"""Store the ordered operations of one project."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.catalogue_record_rules import (
    LEVEL_SPLIT, REJECT_SPLIT, RESTORE_SPLIT, require_catalogue_command_values, require_current_catalogue_difference,
    require_current_catalogue_fields, require_current_level_proposal, require_current_split_restore, require_recorded_level_split,
)
from cloudet.data.files import capture_reads, json_digest, project_reader, project_writer, read_bytes
from cloudet.data.operations.inspection_commands import require_inspection_commands
from cloudet.data.operations.photo_commands import require_photo_registration_operations
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.records import (
    InvalidRecord, RecordFormat, UnsupportedRecord, is_nonblank_string, read_record, write_record,
)
from cloudet.data.survey.point_inputs import find_point_receipt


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
    if not is_nonblank_string(value):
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
        """Keep a calculation's actions in their recorded order."""
        return OperationHistory(tuple(operation for operation in self.operations if predicate(operation)))

    def timeline_prefix(self, identity, *, include_selected=True):
        """Return the current steps up to a chosen point on the timeline."""
        operations = self.through(identity).operations
        return OperationHistory(operations if include_selected else operations[:-1])

    def latest_action(self, predicate):
        """Find the most recent applicable action matching the user's selection."""
        return next((operation for operation in reversed(self.operations)
                     if not operation.suppressed and predicate(operation)), None)

    @property
    def history_version(self):
        """Identify the ordered history independently of the JSON file formatting."""
        return json_digest(self.record_values())

    def record_values(self):
        """Encode the stored order and all permanent operation identities."""
        return {"operations": [operation._operation_record() for operation in self.operations]}


class OperationHistoryChanged(CalculationRefused):
    """A saved history changed before an edit could be published."""


def operation_history_path(root):
    """Locate the project-wide operation record."""
    return Path(root) / "operations.json"


def operation_rows(body):
    """Decode the saved operation fields before validating the history."""
    if set(body) != {"operations"} or not isinstance(body["operations"], list):
        raise InvalidRecord("Operation history must contain an ordered list of operations.")
    return tuple(_read_operation(row) for row in body["operations"])


def history_from_values(body):
    """Decode the current sequence of saved steps."""
    operations = operation_rows(body)
    _require_current_operations(operations)
    return OperationHistory(operations)


def operation_has_earlier_inputs(operation):
    """Identify a step with an unsupported input format."""
    kind = operation.kind
    values = operation.values
    return kind in _INPUT_KINDS_REQUIRING_CONVERSION or (
        (kind == PROJECT_INPUT and "recipe_changes" in values)
        or (kind == FIND_ACTION and "outcome" in values)
        or (kind.startswith("register.") and bool(REGISTER_INPUT_FIELDS_REQUIRING_CONVERSION & values.keys()))
    )


def require_current_catalogue_history(operations):
    """Check catalogue snapshots, differences and split restorations before replay."""
    for operation in operations:
        values = operation.values
        if operation.kind.startswith("catalogue."):
            require_current_catalogue_difference(values)
            require_catalogue_command_values(values)
            if operation.kind == LEVEL_SPLIT:
                require_recorded_level_split(operation)
            elif operation.kind == RESTORE_SPLIT:
                require_current_split_restore(values)
            elif operation.kind == REJECT_SPLIT:
                require_current_level_proposal(values.get("proposal"))
            continue
        if operation.kind not in (PROJECT_SEED, PROJECT_INPUT):
            continue
        catalogue = values.get("catalogue")
        if isinstance(catalogue, dict):
            require_current_catalogue_fields(catalogue)
        require_current_catalogue_difference(values.get("catalogue_changes"))


def _require_current_operations(operations):
    """Validate current operation formats and recorded Find inputs."""
    if any(operation.kind.startswith("history.") or operation_has_earlier_inputs(operation) for operation in operations):
        raise UnsupportedRecord("The operation history uses an unsupported format.")
    require_current_catalogue_history(operations)
    require_inspection_commands(operations)
    require_photo_registration_operations(operations)
    for operation in operations:
        if operation.kind == FIND_ACTION:
            find_point_receipt(operation.values)


def read_operation_history(root) -> OperationHistory | None:
    """Read and validate the saved history, or return None if the file is absent."""
    with project_reader(root):
        try:
            body = read_record(operation_history_path(root), OPERATION_HISTORY)["body"]
        except FileNotFoundError:
            return None
    return history_from_values(body)


@contextmanager
def publish_operation_history(root, history: OperationHistory, *, expected_version: str | None, targets=()):
    """Replace a validated history and its projections under one recoverable update."""
    changed_message = "The operation history changed. Read it before saving again."
    path = operation_history_path(root)
    with project_writer(root):
        recover_project_update(root)
        with capture_reads(include_missing=True) as recorded:
            previous = read_operation_history(root)
        actual_version = previous.history_version if previous is not None else None
        if actual_version != expected_version:
            raise OperationHistoryChanged(changed_message)
        _require_current_operations(history.operations)
        with project_update(root, (*targets, path)):
            with capture_reads(isolated=True):
                try:
                    current = read_bytes(path)
                except FileNotFoundError:
                    current = None
            if current != recorded[path.resolve()]:
                raise OperationHistoryChanged(changed_message)
            write_record(path, OPERATION_HISTORY, history.record_values(), root=root)
            yield path
