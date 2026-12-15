"""Convert a saved Build change only when its command can be recovered."""

import pytest

from cloudet.data.files import json_digest, json_file_bytes, read_bytes
from cloudet.data.formats import RECIPE, encode_payload, store_payload
from cloudet.data.object_faces import Face, Obj
from cloudet.data.object_storage import load_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.operation_controls import (
    DELETE_OPERATION, EDIT_OPERATION, SUPPRESS_OPERATION, UNDO_OPERATION, effective_actions,
)
from cloudet.data.operations.operation_history import (
    OPERATION_HISTORY, PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import conversion_backup_path, read_record, record_document, record_input
from cloudet.data.survey.build_commands import (
    BUILD_ACTION, build_command_revision, centre_command, read_build_command, result_command,
)
from cloudet.data.survey.centre_size_recipe import OppositeFaces
from cloudet.data.survey.dimension_recipe import dimension_recipe
from cloudet.data.survey.editable_recipe import GeometryChoice, recipe_from_result
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.data.survey.recipe_operations import replay_recipe
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.recipe_files import load_recipe, store_recipe_projection
from cloudet.measure.survey_workflow import run_survey, save_survey_build
from cloudet.migrate.build_receipts import survey_recipe_publications
from cloudet.migrate.project_formats import MigrationError, migrate_project
from tests.support.survey_testbed import opposing_faces_project


def _append(entries):
    return {"add": entries, "edit": {}, "remove": []}


def _offset(height):
    return {"id": "Limit", "op": "offset", "plane": "face:left", "distance_mm": height}


def _offset_difference(height):
    return {"fields": _append({}),
            "sections": {"faces": _append({"face:left": {"face_id": "left"}}),
                         "construct": _append({"Limit": _offset(height)})}}


def _new_recipe_sections(recipe):
    return {section: _append({row["id"]: row for row in values} if isinstance(values, list) else values)
            for section, values in recipe.items() if section != "units" and values}


@pytest.fixture
def earlier_build(project_root):
    opposing_faces_project(project_root)
    catalogue = object_catalogue_payload(load_objects(project_root))
    seed = record_operation(PROJECT_SEED, values={"catalogue": catalogue, "recipe": recipe_from_result(None)})
    offset = record_operation("measure.recipe.edit", values=_offset_difference(2.0))
    return project_root, seed, offset


def test_conversion_keeps_timeline_edit(earlier_build):
    root, seed, offset = earlier_build
    revision = record_operation(EDIT_OPERATION, targets=(offset.identity,),
                                values={"targets": ["left"], "values": _offset_difference(3.0)})
    save_operation_history(root, OperationHistory((seed, offset, revision)), expected_version=None)

    migrate_project(root)

    history = read_operation_history(root)
    revised = effective_actions(history)[offset.identity]
    assert revised.kind == BUILD_ACTION
    assert read_build_command(revised).arguments["parameters"] == {"distance_mm": 3.0}


def test_unknown_change_keeps_original(earlier_build):
    root, seed, _ = earlier_build
    action = record_operation("measure.recipe.edit", values={
        "fields": _append({"description": "title only"}), "sections": {},
    })
    path = save_operation_history(root, OperationHistory((seed, action)), expected_version=None)
    original = path.read_bytes()

    with pytest.raises(MigrationError, match="does not identify a single Build command"):
        migrate_project(root)

    assert operation_history_path(root).read_bytes() == original


def test_conversion_reads_centre_choices(earlier_build):
    root, seed, _ = earlier_build
    left = GeometryChoice("left", "Left", "plane", "left")
    right = GeometryChoice("right", "Right", "plane", "right")
    pairs = (OppositeFaces("x", left, right), OppositeFaces("y", None, None), OppositeFaces("z", None, None))
    command = centre_command("housing", "Housing", pairs)
    recipe = command.apply(seed.values["recipe"])
    old = record_operation("measure.recipe.edit", values={"fields": _append({}),
                                                         "sections": _new_recipe_sections(recipe)})
    save_operation_history(root, OperationHistory((seed, old)), expected_version=None)

    migrate_project(root)

    migrated = read_operation_history(root).operations[-1]
    assert read_build_command(migrated) == command


def test_conversion_reads_rename_target(earlier_build):
    root, seed, offset = earlier_build
    rename = {"add": {"Ceiling": {**_offset(2.0), "id": "Ceiling"}}, "edit": {}, "remove": ["Limit"]}
    old = record_operation("measure.recipe.edit", values={"fields": _append({}),
                                                         "sections": {"construct": rename}})
    save_operation_history(root, OperationHistory((seed, offset, old)), expected_version=None)

    migrate_project(root)

    command = read_build_command(read_operation_history(root).operations[-1])
    assert (command.kind, command.target) == ("geometry.rename", "Limit")


def test_conversion_keeps_automatic_inputs(project_root):
    faces = tuple(Face(side.lower(), side, direction=side) for side in ("L", "R", "T", "B", "U", "D"))
    objects = Objects([Obj("housing", "Housing", faces=list(faces))])
    catalogue = object_catalogue_payload(objects)
    seed = record_operation(PROJECT_SEED, values={"catalogue": catalogue, "recipe": recipe_from_result(None)})
    auto, _ = dimension_recipe({face.id: ("housing", "Housing", face.direction) for face in faces})
    choice = GeometryChoice("l", "L", "plane", "l")
    expected = result_command("offset", "Limit", {"plane": choice}, {"distance_mm": 2.0}).apply(auto)
    old = record_operation("measure.recipe.edit", values={"fields": _append({}),
                                                        "sections": _new_recipe_sections(expected)})
    save_operation_history(project_root, OperationHistory((seed, old)), expected_version=None)

    migrate_project(project_root)

    revised = read_operation_history(project_root)
    assert replay_recipe(revised, {face.id for face in faces}).state == expected


def test_conversion_keeps_result_current(earlier_build):
    root, seed, offset = earlier_build
    history = OperationHistory((seed, offset))
    path = operation_history_path(root)
    history_bytes = json_file_bytes(record_document(OPERATION_HISTORY, history.record_values(), created=offset.created))
    recipe_path = root / SURVEY_RECIPE
    recipe = {**seed.values["recipe"], "faces": {"face:left": {"face_id": "left"}}, "construct": [_offset(2.0)]}
    receipt = {**record_input("operations", path.name, history_bytes), "history_version": history.history_version,
               "operation": offset.identity}
    receipt["body_digest"] = json_digest(encode_payload(RECIPE, recipe))
    store_payload(recipe_path, RECIPE, recipe, root=root, inputs=(receipt,))
    measurement = run_survey(root, recipe_path=recipe_path)
    original = read_record(measurement.saved, MEASURE_RESULTS)["body"]
    path.write_bytes(history_bytes)

    migrate_project(root)

    result = load_active_survey(root)
    assert result.is_current and result.body == original



def _build_with_control(root, kind):
    opposing_faces_project(root)
    run_survey(root)
    available = {"plane": GeometryChoice("left", "Left", "plane", "left")}
    command = result_command("offset", "Limit", available, {"distance_mm": 12.0})
    save_survey_build(root, load_active_survey(root), command)
    history = read_operation_history(root)
    action = history.operations[-1]
    values = None
    if kind == EDIT_OPERATION:
        updated = result_command("offset", "Limit", available, {"distance_mm": 9.0})
        values = build_command_revision(action, updated)
    elif kind == SUPPRESS_OPERATION:
        values = {"suppressed": True}
    timeline_command = {
        EDIT_OPERATION: TimelineCommand.EDIT,
        SUPPRESS_OPERATION: TimelineCommand.SUPPRESS,
        DELETE_OPERATION: TimelineCommand.DELETE,
    }[kind]
    change_measure_action(root, history.history_version, action.identity, timeline_command, values)
    changed = read_operation_history(root)
    control = record_operation(kind, targets=(action.identity,), values=values)
    earlier = history.appending((control,))
    path = save_operation_history(root, earlier, expected_version=changed.history_version)
    recipe = root / SURVEY_RECIPE
    receipt = {**record_input("operations", path.name, path.read_bytes()),
               "operation": control.identity, "history_version": earlier.history_version}
    before = read_bytes(recipe)
    store_recipe_projection(root, recipe, load_recipe(recipe), receipt)
    for path, document in survey_recipe_publications(root, recipe, before, read_bytes(recipe)):
        path.write_bytes(json_file_bytes(document))
    return action


def test_edit_replaces_confirmed_values(project_root):
    original = _build_with_control(project_root, EDIT_OPERATION)

    migrate_project(project_root)

    history = read_operation_history(project_root)
    kept = [item for item in history.operations if item.kind == BUILD_ACTION]
    assert len(kept) == 1 and kept[0].identity == original.identity
    assert read_build_command(kept[0]).arguments["parameters"]["distance_mm"] == 9.0


def test_marks_suppressed_step(project_root):
    original = _build_with_control(project_root, SUPPRESS_OPERATION)

    migrate_project(project_root)

    history = read_operation_history(project_root)
    assert any(item.identity == original.identity and item.suppressed for item in history.operations)
    assert all(item.kind != SUPPRESS_OPERATION for item in history.operations)


def test_drops_deleted_step(project_root):
    original = _build_with_control(project_root, DELETE_OPERATION)

    migrate_project(project_root)

    history = read_operation_history(project_root)
    assert all(item.kind != DELETE_OPERATION and item.identity != original.identity for item in history.operations)


def test_keeps_measurement_after_compaction(project_root):
    _build_with_control(project_root, EDIT_OPERATION)
    before = load_active_survey(project_root)

    planned = migrate_project(project_root, dry_run=True)
    assert migrate_project(project_root) == planned

    after = load_active_survey(project_root)
    assert after.is_current and after.body == before.body
    assert migrate_project(project_root) == []


def test_discards_undone_trials(project_root):
    _build_with_control(project_root, EDIT_OPERATION)
    path = operation_history_path(project_root)
    history = read_operation_history(project_root)
    undo = record_operation(UNDO_OPERATION, targets=(history.operations[-1].identity,))
    revised = OperationHistory((*history.operations, undo))
    # A control without a derived recipe is covered independently of publication receipts.
    (project_root / SURVEY_RECIPE).unlink()
    save_operation_history(project_root, revised, expected_version=history.history_version)
    original = path.read_bytes()

    migrate_project(project_root)

    retained = read_operation_history(project_root)
    assert all(item.kind not in (EDIT_OPERATION, UNDO_OPERATION) for item in retained.operations)
    assert read_build_command(retained.operations[-1]).arguments["parameters"]["distance_mm"] == 12.0
    assert conversion_backup_path(path, original).read_bytes() == original
