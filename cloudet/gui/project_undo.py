"""Connect persistent catalogue and Build actions to the project menu."""

from functools import partial

from cloudet.data.operations.catalogue_operations import is_catalogue_edit
from cloudet.data.operations.catalogue_inspection import APPROVAL
from cloudet.data.operations.operation_controls import is_timeline_change
from cloudet.gui.common.edit_history import SavedUndoAction, UndoMode, UndoRecord
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.recipe_operations import build_action_label, is_build_edit
from cloudet.measure.survey_workflow import refit_after_edit, undo_build_action
from cloudet.data.operations.find_history import FIND_LABEL, is_find_action
from cloudet.measure.timeline_changes import undo_measure_action
from cloudet.register.observation_history import is_observation_decision, observation_action_label
from cloudet.register.photo_history import (
    photo_registration_action_label, is_photo_registration_action, photo_registration_records, undo_photo_registration,
)
from cloudet.register.polyworks_import import polyworks_undo_values, undo_polyworks_import
from cloudet.register.position_edits import undo_cone_file_move
from cloudet.register.position_history import (
    is_cone_file_import, is_cone_file_move, is_position_edit, position_action_label, position_undo_values,
    restore_position_assignments, undo_position_edit,
)
from cloudet.register.reference_edits import (
    is_reference_edit, reference_action_label, restore_reference_values, undo_reference_edit,
)
from cloudet.register.reference_history import restore_probe_readings
from cloudet.register.reference_points import load_reference_points
from cloudet.register.use_switch import check_observation_undo, undo_observation
from cloudet.data.scans import load_scans


def project_undo_actions(window):
    """Return the saved action handlers available in every workspace."""
    return (
        SavedUndoAction(is_catalogue_edit, window.catalogue_edits.saved_undo),
        SavedUndoAction(is_build_edit, partial(_build_edit, window)),
        SavedUndoAction(is_photo_registration_action, partial(_photo_registration, window)),
        SavedUndoAction(is_observation_decision, partial(_register_edit, window, observation_action_label, undo_observation),
                        check_observation_undo),
        SavedUndoAction(is_cone_file_move, partial(_register_edit, window, position_action_label, undo_cone_file_move),
                        _check_cone_move),
        SavedUndoAction(is_cone_file_import, partial(_register_edit, window, position_action_label, undo_polyworks_import),
                        polyworks_undo_values),
        SavedUndoAction(is_reference_edit, partial(_register_edit, window, reference_action_label, undo_reference_edit),
                        _check_reference_edit),
        SavedUndoAction(is_position_edit, partial(_register_edit, window, position_action_label, undo_position_edit),
                        position_undo_values),
        SavedUndoAction(is_find_action, partial(_timeline_entry, window, FIND_LABEL)),
        SavedUndoAction(is_timeline_change, partial(_timeline_entry, window, "Timeline change")),
    )


def _check_cone_move(root, history, action):
    restore_position_assignments(history, action, load_scans(root))
    restore_probe_readings(history, action, load_reference_points(root).references)


def _check_reference_edit(root, history, action):
    restore_reference_values(history, action, load_reference_points(root).references)


def catalogue_fit_after_undo(root, action):
    """Refit an existing measurement when restored catalogue values affect it."""
    if action != APPROVAL and load_active_survey(root) is not None:
        return partial(refit_after_edit, root)
    return None


def show_current_before_undo(window):
    """Leave a historical Measure preview before applying a project edit."""
    if window.workspace == "measure" and window.measure_page is not None:
        window.measure_page.timeline.show_current_state(reload=False)


def _build_edit(window, root, operation):
    label = build_action_label(operation)
    def undo(project):
        return undo_build_action(project, operation.identity)

    def adopt_restored_assembly(result, workspace):
        if window.measure_page is not None:
            window.measure_page.faces.show_record(result)
        window.status(f"{label} undone.", workspace=workspace)

    return UndoRecord(label, root, undo, adopt_restored_assembly, mode=UndoMode.BACKGROUND)


def _photo_registration(window, root, operation):
    label = photo_registration_action_label(operation)
    records = photo_registration_records(operation)

    def adopt(result, _workspace):
        matches = {"matches": result.matches} if records == ("matches",) else None
        window.register_panes.objects_tab.after_stickers_saved(
            f"{label} undone.", include_precheck="photo" in records, records=records, adopted=matches,
        )

    return UndoRecord(label, root, partial(undo_photo_registration, identity=operation.identity), adopt,
                      mode=UndoMode.BACKGROUND)


def _register_edit(window, action_label, undo, root, operation):
    label = action_label(operation)

    def restore(project):
        return window.files.edit_inputs(partial(undo, project, operation.identity))

    def adopt(_result, workspace):
        window.status(f"{label} undone.", workspace=workspace)

    return UndoRecord(label, root, restore, adopt)


def _timeline_entry(window, label, root, operation):
    def restore(project, *, cancelled):
        return undo_measure_action(project, operation.identity, cancelled=cancelled)

    def adopt(restored, workspace):
        if window.measure_page is not None and workspace == "measure":
            window.measure_page.timeline.present_timeline_change(restored)
        else:
            window.project_state.publish_objects(restored.objects)
            window.status(f"{label} undone.", workspace=workspace)

    return UndoRecord(label, root, restore, adopt, mode=UndoMode.CANCELLABLE)
