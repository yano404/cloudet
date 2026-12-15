"""Capture the published records of one test action for session Undo."""

from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.survey.build_commands import result_command
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.survey_workflow import save_survey_build


def recorded_edit(root, edit, *args, **kwargs):
    with capture_project_edit(root) as records:
        result = edit(root, *args, **kwargs)
    return result, records


def delete_measure_step(root, identity):
    """Remove a step from the current Measure timeline."""
    history = read_operation_history(root)
    return change_measure_action(root, history.history_version, identity, TimelineCommand.DELETE)


def save_offset_plane(root, record, choice, label):
    """Save a plane offset 4.5 mm from a chosen face or plane."""
    command = result_command("offset", label, {"plane": choice}, {"distance_mm": 4.5})
    save_survey_build(root, record, command)
