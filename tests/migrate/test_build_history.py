"""Convert a saved Build change only when its command can be recovered."""

import pytest

from cloudet.data.files import json_digest, json_file_bytes
from cloudet.data.formats import RECIPE, encode_payload, store_payload
from cloudet.data.object_faces import Face, Obj
from cloudet.data.object_storage import load_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.operation_controls import EDIT_OPERATION, effective_actions
from cloudet.data.operations.operation_history import (
    OPERATION_HISTORY, PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import read_record, record_document, record_input
from cloudet.data.survey.build_commands import BUILD_ACTION, centre_command, read_build_command, result_command
from cloudet.data.survey.centre_size_recipe import OppositeFaces
from cloudet.data.survey.dimension_recipe import dimension_recipe
from cloudet.data.survey.editable_recipe import GeometryChoice, recipe_from_result
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.data.survey.recipe_operations import replay_recipe
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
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
