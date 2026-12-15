"""Connect persistent catalogue and Build actions to the project menu."""

from functools import partial

from cloudet.data.operations.catalogue_operations import is_catalogue_edit
from cloudet.data.operations.catalogue_inspection import APPROVAL
from cloudet.data.operations.operation_controls import is_timeline_change
from cloudet.gui.common.edit_history import UndoMode, UndoRecord
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.recipe_operations import build_action_label, is_build_edit
from cloudet.measure.survey_workflow import refit_after_edit, undo_build_action
from cloudet.data.operations.find_history import FIND_LABEL, is_find_action
from cloudet.measure.timeline_changes import undo_measure_action
from cloudet.register.match_history import MatchingUndo, is_matching_edit
from cloudet.register.photo_history import is_photo_table_action, photo_table_action_label, undo_photo_table_action
from cloudet.register.photo_inclusion import PhotoExclusionUndo, is_photo_exclusion


def project_undo_actions(window):
    """Return the saved action handlers available in every workspace."""
    return ((is_catalogue_edit, window.catalogue_edits.saved_undo),
            (is_build_edit, partial(_build_edit, window)),
            (is_matching_edit, partial(_matching_edit, window)),
            (is_photo_table_action, partial(_photo_table_edit, window)),
            (is_photo_exclusion, partial(_photo_exclusion, window)),
            (is_find_action, partial(_timeline_entry, window, FIND_LABEL)),
            (is_timeline_change, partial(_timeline_entry, window, "Timeline change")))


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


def _matching_edit(window, root, operation):
    undo = MatchingUndo(operation.identity)

    def adopt_restored_pairs(matches, _workspace):
        window.register_panes.objects_tab.after_stickers_saved("Sticker matching undone.", adopted={"matches": matches})

    return UndoRecord("Sticker matching", root, undo, adopt_restored_pairs)


def _photo_exclusion(window, root, operation):
    undo = PhotoExclusionUndo(operation.identity)

    def adopt_restored_points(_result, _workspace):
        window.register_panes.objects_tab.after_stickers_saved(
            "Photogrammetry exclusion undone.", include_precheck=True, records=("photo", "matches"),
        )

    return UndoRecord("Photogrammetry exclusion", root, undo, adopt_restored_points)


def _photo_table_edit(window, root, operation):
    label = photo_table_action_label(operation)

    def adopt(_points, _workspace):
        window.register_panes.objects_tab.after_stickers_saved(
            f"{label} undone.", include_precheck=True, records=("photo",),
        )

    return UndoRecord(label, root, lambda project: undo_photo_table_action(project, operation.identity), adopt)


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
