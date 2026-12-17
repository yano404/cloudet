"""Describe editable project changes and refresh the views after restoration."""

from functools import partial

from cloudet.data.edit_versions import EditVersions
from cloudet.data.input_versions import INPUTS
from cloudet.data.layout import SCANS_SUBDIR
from cloudet.data.mark_planes.paths import is_saved_plane_record, planes_dir
from cloudet.data.osfiles import glob_files
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.operations.catalogue_inspection import APPROVAL
from cloudet.data.operations.catalogue_operations import catalogue_action_label, is_catalogue_edit
from cloudet.data.operations.find_history import FIND_LABEL, is_find_action
from cloudet.data.operations.operation_history import OPERATION_HISTORY, history_from_values, operation_history_path
from cloudet.data.records import validate_record_document
from cloudet.data.survey.export_preferences import export_preferences_path
from cloudet.data.survey.recipe_operations import build_action_label, is_build_edit
from cloudet.gui.common.undo_stack import UndoProject, WindowUndo
from cloudet.gui.mark.plane_undo import MarkUndo
from cloudet.gui.project_catalogue import catalogue_records_written
from cloudet.register.observation_history import is_observation_decision, observation_action_label
from cloudet.register.photo_history import is_photo_registration_action, photo_registration_action_label
from cloudet.register.position_history import is_position_edit, position_action_label
from cloudet.register.reference_edits import is_reference_edit, reference_action_label


_DESCRIPTION = (
    (is_catalogue_edit, catalogue_action_label),
    (is_build_edit, build_action_label),
    (is_photo_registration_action, photo_registration_action_label),
    (is_observation_decision, observation_action_label),
    (is_position_edit, position_action_label),
    (is_reference_edit, reference_action_label),
)
_NON_EDITING = frozenset(("project.seed", "project.input", "register.adjust", "register.check",
                          "register.precheck", "register.overlaps.compute"))
_NAMES = {
    "register.position.cone_file": "Move cone file",
    "register.position.import_cones": "Import cone files",
    "register.solution.use": "Choose solution",
    "register.solution.keep": "Save solution",
    "register.solution.rename": "Rename solution",
    "measure.settings.apply": "Measure settings",
    "register.settings.apply": "Register settings",
    "mark.settings.apply": "Mark settings",
    "project.settings.apply": "Name rules",
}


def new_project_undo(window):
    """Connect the window stack to the common project records."""
    project = UndoProject(_open_undo_versions, _recorded_edit_label, partial(_refresh_restored_views, window),
                          lambda root: (export_preferences_path(root),), MarkUndo(window))
    return WindowUndo(window, project)


def _open_undo_versions(root):
    inputs = tuple(root / name for kind, name in INPUTS.items() if kind != "overlaps")
    paths = (*inputs, operation_history_path(root), transforms_path(root), covariance_path(root))
    return EditVersions(paths, related_records=partial(_saved_plane_records, root),
                        is_related_record=is_saved_plane_record)


def _saved_plane_records(root):
    return tuple(path for scan in glob_files(root / SCANS_SUBDIR, "*")
                 for path in glob_files(planes_dir(scan), "plane_*.json") if is_saved_plane_record(path))


def _step_map(path, contents):
    if contents is None:
        return {}
    document = validate_record_document(OPERATION_HISTORY, contents, path)
    return {step.identity: step for step in history_from_values(document["body"]).operations}


def _recorded_edit_label(edit):
    path = operation_history_path(edit.root)
    versions = edit.versions_of(path)
    if versions is None:
        return None
    before, after = (_step_map(path, contents) for contents in versions)
    for identity in reversed(tuple(dict.fromkeys((*before, *after)))):
        if before.get(identity) == after.get(identity):
            continue
        operation = after.get(identity) or before[identity]
        if operation.kind not in _NON_EDITING:
            return _step_label(operation)
    return None


def _step_label(operation):
    for matches, label in _DESCRIPTION:
        if matches(operation):
            return label(operation)
    if is_find_action(operation):
        return FIND_LABEL
    return _NAMES.get(operation.kind)


def _removed_approval(edit):
    versions = edit.versions_of(operation_history_path(edit.root))
    if versions is None:
        return None
    before, after = (_step_map(operation_history_path(edit.root), contents) for contents in versions)
    removed = [step for identity, step in after.items() if identity not in before and step.kind == APPROVAL]
    return removed[0] if len(removed) == 1 else None


def _refresh_restored_views(window, paths, edit, undo):
    previous = window.project_state.view.catalogue.objects
    records = catalogue_records_written(edit.root, set(paths))
    window.files.inputs_changed(records=records, precheck=False)
    if transforms_path(edit.root) in paths:
        window.register_panes.refresh_visible_solutions()
    page = window.measure_page
    if page is None:
        return None
    page.timeline.refresh_timeline()
    if window.workspace != "measure":
        return None
    approval = _removed_approval(edit) if undo else None
    restored = window.project_state.view.catalogue.objects
    if approval is not None and previous is not None and restored is not None:
        identity = approval.targets[0].removeprefix("face:")
        updated = yield from page.inspection.refresh_reopened_approval(
            identity, previous.saved_version, restored.saved_version,
        )
        if updated:
            return page.inspection.notice or f"Undid {catalogue_action_label(approval)} on {page.face_name(identity)}."
    page.catalogue.refresh()
    return None
