"""Apply saved operations to a project state without reading or writing files."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.operations.operation_history import UNDO_OPERATION, Operation, OperationHistory
from cloudet.data.records import UnsupportedRecord


State = TypeVar("State")


class OperationUnavailable(CalculationRefused):
    """The operation's recorded target is unavailable in this state."""


class OperationStatus(str, Enum):
    """What happened when the operation reached its turn."""

    APPLIED = "applied"
    SUPPRESSED = "suppressed"
    UNDONE = "undone"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class OperationOutcome:
    """One operation's identity and the reason it could not be applied."""

    identity: str
    status: OperationStatus
    reason: str | None = None


@dataclass(frozen=True)
class ReplayResult(Generic[State]):
    """The state at a known version of an operation history."""

    state: State
    history_version: str
    outcomes: tuple[OperationOutcome, ...]


def replay_operations(
    initial_state: State,
    history: OperationHistory,
    applicators: Mapping[str, Callable[[State, Operation], State]],
    *,
    through: str | None = None,
) -> ReplayResult[State]:
    """Apply a recorded prefix using functions that return a state without side effects."""
    prefix = history.through(through)
    for operation in prefix.operations:
        if operation.kind != UNDO_OPERATION and operation.kind not in applicators:
            raise UnsupportedRecord(f"Operation {operation.identity!r} has unknown kind {operation.kind!r}.")

    state, outcomes = initial_state, []
    for operation in prefix.operations:
        if operation.kind == UNDO_OPERATION:
            outcome = OperationOutcome(operation.identity, OperationStatus.APPLIED)
        elif operation.identity in prefix.undone_ids:
            outcome = OperationOutcome(operation.identity, OperationStatus.UNDONE)
        elif operation.suppressed:
            outcome = OperationOutcome(operation.identity, OperationStatus.SUPPRESSED)
        else:
            try:
                state = applicators[operation.kind](state, deepcopy(operation))
            except OperationUnavailable as error:
                outcome = OperationOutcome(operation.identity, OperationStatus.UNAVAILABLE, str(error))
            else:
                outcome = OperationOutcome(operation.identity, OperationStatus.APPLIED)
        outcomes.append(outcome)
    return ReplayResult(state, prefix.history_version, tuple(outcomes))
