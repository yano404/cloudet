"""Keep recorded inputs at the point they first affected the catalogue."""

import pytest

from cloudet.data.files import read_bytes
from cloudet.data.formats import OBJECTS, store_payload
from cloudet.data.object_storage import load_objects, undo_catalogue_action
from cloudet.data.operations.catalogue_changes import catalogue_changes
from cloudet.data.operations.catalogue_operations import record_catalogue_command, replay_catalogue_operations
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_from_payload, objects_path
from cloudet.data.operations.operation_history import (
    CATALOGUE_START_RECORD, CATALOGUE_UPDATE_RECORD, OPERATION_HISTORY, PROJECT_INPUT, PROJECT_SEED,
    RECIPE_UPDATE_RECORD, OperationHistory, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.register_inputs import RegisterInput, register_input_values
from cloudet.data.photo_edits import save_imported_points
from cloudet.data.photo_matches import matches_path
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.register.photo_history import undo_photo_registration
from tests.support.reference_testbed import HELD, saved_reference_project
from cloudet.register.photo_matching import match_project
from cloudet.data.records import conversion_backup_path, record_input, write_record
from cloudet.data.scans import ScanSet, save_scans
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_operations import replay_recipe
from cloudet.measure.history.rows import measure_timeline
from cloudet.measure.history.retarget import require_timeline_action
from cloudet.migrate.conversion_notice import project_conversion_notice
from cloudet.migrate.project_formats import migrate_project
from cloudet.register.position_history import CREATE_POSITION, replay_position_edits
from tests.support.survey_testbed import opposing_faces_project


@pytest.fixture
def recorded_project(project_root):
    opposing_faces_project(project_root)
    objects = load_objects(project_root)
    baseline = record_operation(CATALOGUE_START_RECORD, values={"document": object_catalogue_payload(objects)})
    rename = record_catalogue_command(objects, "rename face", "left", "Edited left", workspace="measure")
    before = object_catalogue_payload(objects)
    objects.rename_face("right", "Imported right")
    imported = record_operation(CATALOGUE_UPDATE_RECORD, targets=("face:right",),
                                values=catalogue_changes(before, object_catalogue_payload(objects)))
    history = OperationHistory((baseline, rename, imported))
    path = save_operation_history(project_root, history, expected_version=None)
    receipt = {**record_input("operations", path.name, read_bytes(path)), "operation": imported.identity,
               "history_version": history.history_version}
    store_payload(objects_path(project_root), OBJECTS, object_catalogue_payload(objects),
                  root=project_root, inputs=(receipt,))
    return project_root, path, history


def test_input_applies_at_its_recorded_step(recorded_project):
    root, _, original = recorded_project
    assert "operations.json" in project_conversion_notice(root)
    planned = migrate_project(root, dry_run=True)
    assert migrate_project(root) == planned
    assert project_conversion_notice(root) is None
    assert migrate_project(root) == []
    history = read_operation_history(root)
    assert [item.identity for item in history.operations] == [item.identity for item in original.operations]
    assert [item.kind for item in history.operations] == [PROJECT_SEED, "catalogue.rename_face", PROJECT_INPUT]

    base = objects_path(root).parent
    before = replay_catalogue_operations(history.through(original.operations[1].identity), base=base).state
    assert objects_from_payload(before, base).face("right").name == "Right"
    assert load_objects(root).face("right").name == "Imported right"


def test_undo_keeps_an_imported_value(recorded_project):
    root, _, original = recorded_project
    migrate_project(root)
    undo_catalogue_action(root, original.operations[1].identity)

    assert load_objects(root).face("right").name == "Imported right"


def test_import_row_is_read_only(recorded_project):
    root, _, original = recorded_project
    migrate_project(root)
    history, rows = measure_timeline(root)
    assert rows[-1].label == "Input imported"

    with pytest.raises(InvalidMeasurement, match="no longer on the timeline"):
        require_timeline_action(root, history.history_version, original.operations[-1].identity)


def test_keeps_the_original_bytes(recorded_project):
    root, path, _ = recorded_project
    original = path.read_bytes()
    migrate_project(root)

    assert conversion_backup_path(path, original).read_bytes() == original


def test_converts_position_baseline(project_root):
    save_scans(project_root, ScanSet())
    seed = record_operation(PROJECT_SEED, values={"catalogue": {}, "recipe": {}})
    action = record_operation(CREATE_POSITION, creates=("position:near",), values={
        "position_edit_version": 1, "name": "Near", "events": {"near": {"event": "position created"}},
        "input_positions": {"exists": True, "positions": [], "memberships": {}},
    })
    save_operation_history(project_root, OperationHistory((seed, action)), expected_version=None)

    migrate_project(project_root)

    history = read_operation_history(project_root)
    _, imported, converted = history.operations
    assert register_input_values(imported, RegisterInput.POSITIONS)["exists"]
    assert converted.identity == action.identity and "input_positions" not in converted.values
    assert replay_position_edits(history).state.positions[0].id == "near"


def test_keeps_imported_recipe_in_place(project_root):
    opposing_faces_project(project_root)
    starting = {"catalogue": object_catalogue_payload(load_objects(project_root)), "catalogue_saved": True, "recipe": {}}
    start = record_operation(PROJECT_SEED, values=starting)
    prior = record_operation("measure.recipe.load", values={"recipe": {"description": "before"}})
    delta = {"fields": {"add": {}, "edit": {"description": "from file"}, "remove": []}, "sections": {}}
    imported = record_operation(RECIPE_UPDATE_RECORD, values={
        **delta, "source": "selected.json", "adjustment": "saved-adjustment",
    })
    later = record_operation("measure.recipe.load", values={"recipe": {"description": "later"}})
    history = OperationHistory((start, prior, imported, later))
    save_operation_history(project_root, history, expected_version=None)

    migrate_project(project_root)

    revised = read_operation_history(project_root)
    assert [operation.identity for operation in revised.operations] == [operation.identity for operation in history.operations]
    assert revised.operations[2].created == imported.created
    assert revised.operations[2].values == {"recipe": {"description": "from file"}, "source": "selected.json",
                                            "adjustment": "saved-adjustment"}
    assert replay_recipe(revised.through(prior.identity), set()).state == {"description": "before"}
    assert replay_recipe(revised.through(imported.identity), set()).state == {"description": "from file"}
    assert replay_recipe(revised, set()).state == {"description": "later"}


def test_undo_restores_the_converted_points(recorded_project):
    root, _, _ = recorded_project
    earlier = PhotoSet([PhotoPoint("P1", (1., 2., 3.)), PhotoPoint("P2", (4., 5., 6.))])
    save_photogrammetry(root, earlier)
    migrate_project(root)

    save_imported_points(root, PhotoSet([PhotoPoint("P3", (10., 11., 12.))]), "points.csv")
    action = read_operation_history(root).latest_undo_candidate()
    undo_photo_registration(root, action.identity)

    assert load_photogrammetry(root) == earlier


def test_import_undo_keeps_an_older_matching(recorded_project, tmp_path):
    root, path, initial = recorded_project
    reference = saved_reference_project(tmp_path / "reference", match_stickers=False)
    match_project(reference, HELD)
    original = load_photogrammetry(reference)
    save_photogrammetry(root, original)
    saved_match = matches_path(reference).read_bytes()
    matches_path(root).parent.mkdir(parents=True, exist_ok=True)
    matches_path(root).write_bytes(saved_match)
    legacy = record_operation("register.match.compute", values={"settings": {}, "inputs": [], "pairs": []})
    history = OperationHistory((*initial.operations, legacy))
    write_record(path, OPERATION_HISTORY, history.record_values(), root=root)
    migrate_project(root)
    saved_match = matches_path(root).read_bytes()

    save_imported_points(root, PhotoSet([PhotoPoint("New", (10., 11., 12.))]), "points.csv")
    identity = read_operation_history(root).latest_undo_candidate().identity
    undo_photo_registration(root, identity)

    assert (load_photogrammetry(root), matches_path(root).read_bytes()) == (original, saved_match)
