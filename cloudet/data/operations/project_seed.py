"""Start an operation history from already converted project records."""

from contextlib import contextmanager
from pathlib import Path

from cloudet.data.exports import read_export_or_record
from cloudet.data.face_acquisition import cached_face_acquisition_path, load_face_acquisition
from cloudet.data.files import project_reader, project_writer
from cloudet.data.formats import EXCLUSIONS, MARKERS, MATCHES, PHOTOGRAMMETRY, REFERENCES, RECIPE, SCANS, SETTINGS, load_payload
from cloudet.data.input_versions import input_versions
from cloudet.data.markers import markers_path
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import (
    PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import publish_operations, record_operation
from cloudet.data.osfiles import glob_files
from cloudet.data.overlap_exclusions import exclusions_path
from cloudet.data.photo_matches import matches_path
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.project_updates import require_committed_update
from cloudet.data.references import references_path
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import scans_path
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT, SURVEY_RECIPE, SURVEY_RESULTS
from cloudet.data.survey.recipe_faces import bind_recipe_faces, catalogue_face_names
from cloudet.data.survey.result_format import recorded_point_inputs


def initialize_project_history(root, *, dry_run=False):
    """Record the one starting state without replacing existing project files."""
    root = Path(root)
    access = project_reader if dry_run else project_writer
    with access(root):
        require_committed_update(root)
        if read_operation_history(root) is not None:
            return None
        if dry_run:
            return operation_history_path(root)
        seed = _project_seed(root)
        return save_operation_history(root, OperationHistory((seed,)), expected_version=None)


@contextmanager
def publish_project_actions(root, actions, targets):
    """Save actions and their records, including the starting state on a first write."""
    root = Path(root)
    with project_writer(root):
        require_committed_update(root)
        previous = read_operation_history(root)
        additions = tuple(actions)
        if previous is None:
            additions = (_project_seed(root), *additions)
        with publish_operations(root, previous, additions, targets) as provenance:
            yield provenance


def _project_seed(root):
    catalogue = object_catalogue_payload(load_objects(root) or Objects())
    recipe_path = root / SURVEY_RECIPE
    recipe = (read_export_or_record(recipe_path, FACE_RECIPE_EXPORT, RECIPE) if recipe_path.is_file()
              else {"units": "mm", "faces": {}, "construct": [], "measures": []})
    if recipe.get("faces"):
        bind_recipe_faces(recipe, catalogue_face_names(catalogue))
    adjustment = active_adjustment_id(root, load_registration(root))
    values = {
        "catalogue": catalogue, "catalogue_saved": objects_path(root).is_file(), "recipe": recipe,
        "acquisitions": _saved_find_results(root),
        "adjustment": adjustment, "survey_inputs": recorded_point_inputs(root, adjustment),
        "register": _register_baseline(root),
        "input_versions": input_versions(root, index_only=True, photo_objects=True),
    }
    return record_operation(PROJECT_SEED, values=values)


def _register_baseline(root):
    records = ((scans_path(root), SCANS), (markers_path(root), MARKERS), (references_path(root), REFERENCES),
               (root / "settings.json", SETTINGS), (photogrammetry_path(root), PHOTOGRAMMETRY),
               (matches_path(root), MATCHES), (exclusions_path(root), EXCLUSIONS))
    return {kind.name: load_payload(path, kind) for path, kind in records if path.is_file()}


def _saved_find_results(root):
    result = {}
    for path in glob_files(root / SURVEY_RESULTS, "*/face_acquisition.json"):
        adjustment = path.parent.name
        acquisition = load_face_acquisition(root, adjustment, listing=True)
        if acquisition is not None and acquisition.result_key is not None:
            if cached_face_acquisition_path(root, adjustment, acquisition.result_key).is_file():
                result[adjustment] = acquisition.result_key
    return result
