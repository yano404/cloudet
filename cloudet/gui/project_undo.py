"""Connect persistent catalogue and Build actions to the project menu."""

from functools import partial

from cloudet.data.operations.catalogue_operations import is_catalogue_edit
from cloudet.gui.common.edit_history import UndoRecord
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.recipe_operations import is_build_edit
from cloudet.measure.survey_workflow import refit_after_edit, undo_build_action
from cloudet.register.match_history import MatchingUndo, is_matching_edit
from cloudet.register.photo_inclusion import PhotoExclusionUndo, is_photo_exclusion


def project_undo_actions(window):
    """Return the saved action handlers available in every workspace."""
    return ((is_catalogue_edit, window.catalogue_edits.reopen_undo),
            (is_build_edit, partial(_build_edit, window)),
            (is_matching_edit, partial(_matching_edit, window)),
            (is_photo_exclusion, partial(_photo_exclusion, window)))


def catalogue_fit_after_undo(root, action):
    """Refit an existing measurement when restored catalogue values affect it."""
    if action != "approval" and load_active_survey(root) is not None:
        return partial(refit_after_edit, root)
    return None


def _build_edit(window, root, operation):
    def undo(project):
        return undo_build_action(project, operation.identity)

    def adopt_restored_assembly(result, workspace):
        if window.measure_page is not None:
            window.measure_page.faces.show_record(result)
        window.status("Build edit undone.", workspace=workspace)

    return UndoRecord("Build edit", root, undo, adopt_restored_assembly, background=True, operation_id=operation.identity)


def _matching_edit(window, root, operation):
    undo = MatchingUndo(operation.identity)

    def adopt_restored_pairs(matches, _workspace):
        window.register_panes.objects_tab.after_stickers_saved("Sticker matching undone.", adopted={"matches": matches})

    return UndoRecord("Sticker matching", root, undo, adopt_restored_pairs, operation_id=operation.identity)


def _photo_exclusion(window, root, operation):
    undo = PhotoExclusionUndo(operation.identity)

    def adopt_restored_points(_result, _workspace):
        window.register_panes.objects_tab.after_stickers_saved(
            "Photogrammetry exclusion undone.", include_precheck=True, records=("photo", "matches"),
        )

    return UndoRecord("Photogrammetry exclusion", root, undo, adopt_restored_points, operation_id=operation.identity)
