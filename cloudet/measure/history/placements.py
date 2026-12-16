"""Associate each Measure step with the adjustment it actually used."""

from cloudet.data.operations.operation_history import PROJECT_SEED, is_project_input
from cloudet.data.survey.point_inputs import POINT_CONTENT_RECEIPT
from cloudet.measure.measure_records import survey_cloud_change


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


def timeline_clouds_recorded(root, history, adjustment):
    """Verify a historical point receipt, or report that no receipt was saved."""
    for operation in reversed(history.operations):
        values = operation.values
        if values.get("adjustment") != adjustment:
            continue
        inputs = values.get("survey_inputs")
        if "scan_inputs" in values and "scans" in values:
            inputs = ({"scan_input_version": values["scan_inputs"], "scan_version_kind": POINT_CONTENT_RECEIPT,
                       "placed_scans": values["scans"]},)
        if inputs and any("scan_input_version" in entry for entry in inputs):
            if problem := survey_cloud_change(root, inputs):
                raise ValueError(f"Cannot recreate the saved state: {problem}.")
            return True
    return False
