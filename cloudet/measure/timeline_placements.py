"""Associate each Measure step with the adjustment it actually used."""

from cloudet.data.operations.operation_history import PROJECT_SEED
from cloudet.measure.measure_records import read_recorded_survey, survey_cloud_change
from cloudet.measure.survey_solution import result_path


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
        elif operation.kind.startswith(("measure.", "catalogue.")) and operation.values.get("adjustment"):
            adjustment = operation.values["adjustment"]
        placements[operation.identity] = adjustment
    return placements


def require_timeline_clouds(root, history, adjustment):
    """Refuse to show different point data as the result of a historical step."""
    for operation in reversed(history.operations):
        values = operation.values
        if values.get("adjustment") != adjustment:
            continue
        inputs = values.get("survey_inputs")
        if inputs is None and "scan_inputs" in values and "scans" in values:
            inputs = ({"scan_input_version": values["scan_inputs"], "placed_scans": values["scans"]},)
        if inputs is not None:
            break
    else:
        inputs = read_recorded_survey(root, adjustment).inputs if result_path(root, adjustment).is_file() else ()
    if problem := survey_cloud_change(root, inputs):
        raise ValueError(f"Cannot recreate the saved state: {problem}.")
