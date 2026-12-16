"""Start an operation history from already converted project records."""

from contextlib import contextmanager
from pathlib import Path

from cloudet.data.face_acquisition import cached_face_acquisition_path, load_face_acquisition
from cloudet.data.files import project_reader, project_writer, require_committed_update
from cloudet.data.formats import EXCLUSIONS, MARKERS, MATCHES, PHOTOGRAMMETRY, REFERENCES, SCANS, SETTINGS, load_payload
from cloudet.data.input_versions import input_versions
from cloudet.data.markers import markers_path
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_records import (
    object_catalogue_payload, objects_from_payload, objects_path, read_catalogue_projection,
)
from cloudet.data.operations.operation_history import (
    PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import publish_operations, record_operation
from cloudet.data.osfiles import glob_files
from cloudet.data.overlap_exclusions import exclusions_path
from cloudet.data.photo_matches import matches_path
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.references import references_path
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import scans_path
from cloudet.data.schema import RECIPE_VERSION, require_recipe_version
from cloudet.data.survey.paths import SURVEY_RECIPE, SURVEY_RESULTS
from cloudet.data.survey.recipe_faces import recipe_geometry, saved_recipe_for_seed
from cloudet.data.survey.result_format import read_saved_measurement


def initialize_project_history(root, *, dry_run=False):
    """Record the one starting state without replacing existing project files."""
    return _initialize_project_history(root, dry_run, starting_operations)


def initialize_converted_project_history(root, adjustment, *, dry_run=False):
    """Record a converted history with the adjustment reference derived by conversion."""
    if adjustment is None:
        return initialize_project_history(root, dry_run=dry_run)
    return _initialize_project_history(
        root, dry_run, lambda project, _previous: (_project_seed(project, None, adjustment),),
    )


def _initialize_project_history(root, dry_run, starting):
    root = Path(root)
    access = project_reader if dry_run else project_writer
    with access(root):
        require_committed_update(root)
        previous = read_operation_history(root)
        if previous is not None and previous.operations:
            return None
        if dry_run:
            return operation_history_path(root)
        version = previous.history_version if previous is not None else None
        return save_operation_history(root, OperationHistory(starting(root, previous)), expected_version=version)


def starting_operations(root, history, *, measured_recipe=None):
    """Prepare the initial state for publication with a project's first operation."""
    if history is not None and history.operations:
        return ()
    root = Path(root)
    adjustment = active_adjustment_id(root, load_registration(root))
    return (_project_seed(root, measured_recipe, adjustment),)


@contextmanager
def publish_project_actions(root, actions, targets):
    """Save actions and their records, including the starting state on a first write."""
    root = Path(root)
    with project_writer(root):
        require_committed_update(root)
        previous = read_operation_history(root)
        additions = (*starting_operations(root, previous), *actions)
        with publish_operations(root, previous, (previous or OperationHistory()).appending(additions), targets) as provenance:
            yield provenance


def _project_seed(root, measured_recipe, adjustment):
    path = objects_path(root)
    projected, provenance = read_catalogue_projection(path)
    if provenance is not None:
        raise ValueError("The catalogue's operation history is missing.")
    catalogue = object_catalogue_payload(Objects() if projected is None else objects_from_payload(projected, path.parent))
    measurement = read_saved_measurement(root, adjustment)
    survey_inputs = tuple(entry for entry in (measurement or {}).get("inputs", ()) if "scan_input_version" in entry)
    if measured_recipe is None:
        recipe, recipe_bindings, recipe_problems = saved_recipe_for_seed(root / SURVEY_RECIPE, catalogue, measurement)
    else:
        require_recipe_version(measured_recipe.get("version", RECIPE_VERSION))
        recipe, recipe_bindings, recipe_problems = measured_recipe, {}, {}
    values = {
        "catalogue": catalogue, "catalogue_saved": projected is not None, "recipe": recipe_geometry(recipe),
        "acquisitions": _saved_find_results(root),
        "adjustment": adjustment, "survey_inputs": survey_inputs,
        "register": register_baseline(root),
        "input_versions": input_versions(root, index_only=True, photo_objects=True),
    }
    if recipe_problems:
        values["recipe_binding_problems"] = recipe_problems
    if recipe_bindings:
        values["recipe_face_ids"] = recipe_bindings
    return record_operation(PROJECT_SEED, values=values)


def register_baseline(root, *, include=None, converted=None):
    """Capture the Register inputs known at the start of a history."""
    converted = {} if converted is None else converted
    records = ((scans_path(root), SCANS), (markers_path(root), MARKERS), (references_path(root), REFERENCES),
               (root / "settings.json", SETTINGS), (photogrammetry_path(root), PHOTOGRAMMETRY),
               (matches_path(root), MATCHES), (exclusions_path(root), EXCLUSIONS))
    return {kind.name: load_payload(path, kind, contents=converted.get(path)) for path, kind in records
            if (include is None or kind in include) and (path in converted or path.is_file())}


def _saved_find_results(root):
    result = {}
    for path in glob_files(root / SURVEY_RESULTS, "*/face_acquisition.json"):
        adjustment = path.parent.name
        acquisition = load_face_acquisition(root, adjustment, listing=True)
        if acquisition is not None and acquisition.result_key is not None:
            if cached_face_acquisition_path(root, adjustment, acquisition.result_key).is_file():
                result[adjustment] = acquisition.result_key
    return result
