"""Associate each Measure step with the adjustment it actually used."""

from collections.abc import Collection
from dataclasses import dataclass

from cloudet.data.operations.find_history import find_inputs_at
from cloudet.data.operations.operation_history import FIND_ACTION, PROJECT_SEED, is_project_input
from cloudet.data.records import InvalidRecord
from cloudet.data.survey.point_inputs import (
    POINT_FILES_CHANGED, PointReceiptMissing, point_placement, point_receipt_matches, survey_point_receipt,
)
from cloudet.data.survey.recipe_operations import is_build_edit
from cloudet.measure.survey_solution import resolve_survey_solution


@dataclass(frozen=True)
class TimelinePointInputs:
    """The point evidence selected from one operation and its effective Find."""

    receipt: dict
    find: dict | None
    placed: Collection[str] | None
    catalogue: bool

    def require_current(self, root, *, required=()):
        """Check the files and all scan identities used by the historical calculation."""
        same_find = self.receipt == self.find
        _require_timeline_receipt(root, self.receipt, ordered=same_find, placed=self.placed,
                                  all_placed=self.catalogue or same_find, required=required)
        if self.find is not None and not same_find:
            _require_timeline_receipt(root, self.find, ordered=True, placed=self.placed, all_placed=True)


def timeline_adjustments(history, active):
    """Resolve placements in history order without borrowing a later adjustment."""
    baseline = next((operation.values["adjustment"] for operation in history.operations
                     if operation.kind == PROJECT_SEED and operation.values.get("adjustment")), None)
    switch = next((operation for operation in history.operations if operation.kind == "register.solution.use"), None)
    adjustment = baseline or (active if switch is None else switch.values.get("previous_adjustment"))
    placements = {}
    for operation in history.operations:
        if operation.kind == "register.solution.use":
            adjustment = next((target.split(":", 1)[1] for target in operation.targets
                               if target.startswith("adjustment:")), adjustment)
        elif (is_project_input(operation) or operation.kind.startswith(("measure.", "catalogue."))) and operation.values.get("adjustment"):
            adjustment = operation.values["adjustment"]
        placements[operation.identity] = adjustment
    return placements


def timeline_clouds_recorded(root, history, adjustment, *, solution=None):
    """Verify a historical point receipt, or report that no receipt was saved."""
    inputs = timeline_point_inputs(root, history, adjustment, solution=solution)
    if inputs is None:
        return False
    inputs.require_current(root)
    return True


def timeline_point_inputs(root, history, adjustment, *, solution=None):
    """Select the recorded evidence before resolving the points a replay will use."""
    find_inputs = find_inputs_at(history, adjustment)
    for operation in reversed(history.operations):
        values = operation.values
        if operation.suppressed or values.get("adjustment") != adjustment:
            continue
        catalogue = operation.kind.startswith("catalogue.")
        if operation.kind == FIND_ACTION:
            recorded = find_inputs
        else:
            required = catalogue or is_build_edit(operation)
            try:
                recorded = survey_point_receipt(values.get("survey_inputs", ()), required=required)
            except PointReceiptMissing:
                return None
            except InvalidRecord as error:
                raise ValueError(f"Cannot recreate the saved state: {error}.") from error
        if recorded is not None:
            if solution is None:
                solution = resolve_survey_solution(root, adjustment)
            placed = point_placement(root, solution.suffix)
            return TimelinePointInputs(recorded, find_inputs, placed, catalogue)
    return None


def _require_timeline_receipt(root, receipt, *, ordered, placed, all_placed, required=()):
    try:
        if point_receipt_matches(root, receipt, ordered=ordered, placed=placed, all_placed=all_placed,
                                 required=required):
            return
    except InvalidRecord as error:
        raise ValueError(f"Cannot recreate the saved state: {error}.") from error
    raise ValueError(f"Cannot recreate the saved state: {POINT_FILES_CHANGED}.")
