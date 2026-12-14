"""Start an operation history from already converted project records."""

from cloudet.data.face_acquisition import cached_face_acquisition_path, load_face_acquisition
from cloudet.data.formats import MARKERS, MATCHES, PHOTOGRAMMETRY, REFERENCES, RECIPE, SCANS, SETTINGS, load_payload
from cloudet.data.input_versions import input_versions
from cloudet.data.mark_planes.availability import require_mark_planes
from cloudet.data.markers import markers_path
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import (
    PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.osfiles import glob_files
from cloudet.data.photo_matches import matches_path
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.references import references_path
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import scans_path
from cloudet.data.survey.paths import SURVEY_RECIPE, SURVEY_RESULTS


def initialize_project_history(root, *, dry_run=False):
    """Record the one starting state without replacing existing project files."""
    if read_operation_history(root) is not None:
        return None
    path = operation_history_path(root)
    if dry_run:
        return path
    require_mark_planes(root)
    catalogue = load_objects(root)
    recipe = root / SURVEY_RECIPE
    values = {
        "catalogue": object_catalogue_payload(catalogue or Objects()), "catalogue_saved": objects_path(root).is_file(),
        "recipe": load_payload(recipe, RECIPE) if recipe.is_file() else {"units": "mm", "faces": {}, "construct": [], "measures": []},
        "acquisitions": _saved_find_results(root),
        "adjustment": active_adjustment_id(root, load_registration(root)),
        "register": _register_baseline(root),
        "input_versions": input_versions(root, index_only=True, photo_objects=True),
    }
    seed = record_operation(PROJECT_SEED, values=values)
    return save_operation_history(root, OperationHistory((seed,)), expected_version=None)


def _register_baseline(root):
    records = ((scans_path(root), SCANS), (markers_path(root), MARKERS), (references_path(root), REFERENCES),
               (root / "settings.json", SETTINGS), (photogrammetry_path(root), PHOTOGRAMMETRY), (matches_path(root), MATCHES))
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
