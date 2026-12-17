"""Create survey geometry from explicit saved face choices."""

from dataclasses import replace
import json

import pytest

from cloudet.data.formats import RECIPE, store_payload
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.data.operations.operation_history import (
    PROJECT_INPUT, PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history,
)
from tests.support.project_records import save_operation_history
from cloudet.data.records import InvalidRecord
from cloudet.data.operations.operation_replay import OperationStatus

from cloudet.data.survey.assembly_rows import assembly_rows
from cloudet.data.survey.build_commands import centre_command, result_command
from cloudet.data.survey.centre_size_recipe import OppositeFaces
from cloudet.data.survey.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.recipe_operations import is_build_edit, is_recipe_load, replay_recipe
from cloudet.measure.recipe_files import load_recipe
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.measure.survey_workflow import run_survey, save_survey_build, save_survey_recipe
from tests.support.edit_testbed import delete_measure_step, recorded_edit, save_offset_plane
from cloudet.measure.history.rows import measure_timeline
from tests.support.survey_testbed import fitted_survey


def _centre(fitted_survey, *, nominal=None):
    root, record, choices = fitted_survey
    opposite = None if nominal is not None else choices["right"]
    pairs = (OppositeFaces("x", choices["left"], opposite, nominal), OppositeFaces("y", None, None),
             OppositeFaces("z", None, None))
    save_survey_build(root, record, centre_command("housing", "Housing", pairs))
    run_survey(root)
    return {row.name: row for row in assembly_rows(load_active_survey(root))}


def test_centre_uses_chosen_opposite_faces(fitted_survey):
    """Centre uses the chosen opposite faces."""
    rows = _centre(fitted_survey)

    assert rows["Housing centre x"].values[0] == pytest.approx(0, abs=.05)
    assert rows["Housing width x"].values[0] == pytest.approx(30, abs=.001)


def test_missing_side_leaves_unmeasured_axis(fitted_survey):
    """Missing side leaves the axis unmeasured."""
    rows = _centre(fitted_survey)

    row = rows["Housing centre y"]
    assert not row.values and row.warning == "no opposite faces"


def test_nominal_width_needs_offset(fitted_survey):
    """Nominal width requires an explicit offset."""
    rows = _centre(fitted_survey, nominal=40.)

    row = rows["Housing width x"]
    assert row.nominal and row.values[0] == pytest.approx(40.)


def test_authored_ops_use_stable_ids(fitted_survey):
    """Authored operations bind stable face ids."""
    root, record, choices = fitted_survey
    command = result_command("offset", "Clearance limit", {"plane": choices["left"]}, {"distance_mm": 4.5})
    save_survey_build(root, record, command)
    run_survey(root)

    assembled = load_active_survey(root).body["assembly"]
    operand = assembled["recipe"]["construct"][0]["plane"]
    assert assembled["recipe"]["faces"][operand] == {"face_id": "left"}


def test_dimensions_keep_entered_name(fitted_survey):
    """Named dimensions keep the entered label."""
    root, _, _ = fitted_survey
    _centre(fitted_survey)
    record = load_active_survey(root)
    choices = {choice.identity: choice for choice in available_geometry(record, {})}
    operands = {"point_a": choices["centre:housing:x:near"], "point_b": choices["centre:housing:x:far"]}
    save_survey_build(root, record, result_command("distance_points", "Panel width", operands, {}, measurement=True))
    run_survey(root)

    assert load_active_survey(root).body["assembly"]["measurements"][-1]["label"] == "Panel width"


def test_rebuilds_without_recipe_projection(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Clearance")
    (root / SURVEY_RECIPE).unlink()

    rebuilt = run_survey(root)

    assert "Clearance" in rebuilt.assembly.planes


def test_undo_rebuilds_the_recorded_recipe(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Clearance")
    first = read_operation_history(root).operations[-1].identity
    _, edit = recorded_edit(root, save_offset_plane, load_active_survey(root), choices["right"], "Allowance")
    edit.restore_records(undo=True)

    assert load_active_survey(root).is_current

    rebuilt = run_survey(root)
    assert "Clearance" in rebuilt.assembly.planes and "Allowance" not in rebuilt.assembly.planes
    assert read_operation_history(root).operations[-1].identity == first


@pytest.fixture
def loaded_replacement(fitted_survey):
    root, measured, choices = fitted_survey
    save_offset_plane(root, measured, choices["left"], "Original")
    previous = load_active_survey(root)
    history = read_operation_history(root)
    imported = add_operation(recipe_from_result(measured), action="offset", name="Replacement",
                             choices={"plane": choices["right"]}, values={"distance_mm": 3.5})
    _, edit = recorded_edit(root, save_survey_recipe, previous, imported, loaded_from="replacement.json")
    recorded = read_operation_history(root)
    action, = recorded.operations[len(history.operations):]
    assert is_recipe_load(action)
    return root, recorded, action, edit


def test_loaded_recipe_is_one_replacement(loaded_replacement):
    root, history, action, _ = loaded_replacement
    result = load_active_survey(root).body["assembly"]["planes"]
    assert "Replacement" in result and "Original" not in result
    assert history.operations[-1] == action


def test_undo_load_restores_previous_recipe(loaded_replacement):
    root, _, _, edit = loaded_replacement

    edit.restore_records(undo=True)

    restored = load_active_survey(root).body["assembly"]["planes"]

    assert "Original" in restored and "Replacement" not in restored


def _edit_selected_recipe(fitted_survey, *, after_catalogue_edit):
    root, record, choices = fitted_survey
    if after_catalogue_edit:
        edit_objects(root, "rename face", "right", "Boundary", workspace="measure")
    chosen = root / "selected-recipe.json"
    recipe = add_operation(recipe_from_result(record), action="offset", name="Existing",
                           choices={"plane": choices["left"]}, values={"distance_mm": 4.5})
    store_payload(chosen, RECIPE, recipe, root=root)
    run_survey(root, recipe_path=chosen)
    before = load_active_survey(root)
    _, edit = recorded_edit(root, save_offset_plane, before, choices["right"], "Added")
    return before, edit


def test_shows_external_input_in_order(fitted_survey):
    root, _, _ = fitted_survey
    _edit_selected_recipe(fitted_survey, after_catalogue_edit=True)

    _, rows = measure_timeline(root)

    _, imported, _ = rows
    assert [row.label for row in rows] == ["Rename face", "Input imported", "Offset"]
    assert imported.operation.kind == PROJECT_INPUT
    assert imported.target == "Build recipe · selected-recipe.json"
    assert imported.adjustment == imported.operation.values["adjustment"]


@pytest.mark.parametrize("has_catalogue_action", [False, True])
def test_undo_keeps_selected_recipe(fitted_survey, has_catalogue_action):
    root, _, _ = fitted_survey
    before, edit = _edit_selected_recipe(fitted_survey, after_catalogue_edit=has_catalogue_action)

    edit.restore_records(undo=True)
    restored = load_active_survey(root)

    assert restored.body["assembly"]["planes"] == before.body["assembly"]["planes"]


@pytest.mark.parametrize("version", [2.9, "3", True])
def test_first_build_refuses_invalid_recipe_in_selected_result(fitted_survey, version):
    root, record, choices = fitted_survey
    selected = root / "selected-recipe.json"
    recipe = add_operation(recipe_from_result(record), action="offset", name="Existing",
                           choices={"plane": choices["left"]}, values={"distance_mm": 4.5})
    store_payload(selected, RECIPE, recipe, root=root)
    saved = run_survey(root, recipe_path=selected).saved
    body = json.loads(saved.read_bytes())
    body["body"]["assembly"]["recipe"]["version"] = version
    saved.write_text(json.dumps(body))
    before = load_active_survey(root)
    original = (saved.read_bytes(), selected.read_bytes())

    with pytest.raises(ValueError, match="recipe version must be an integer"):
        save_offset_plane(root, before, choices["left"], "Added")

    assert not operation_history_path(root).exists()
    assert not (root / SURVEY_RECIPE).exists()
    assert (saved.read_bytes(), selected.read_bytes()) == original


def test_undo_refuses_outside_changes(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Clearance")
    _, edit = recorded_edit(root, save_offset_plane, load_active_survey(root), choices["right"], "Allowance")
    path = root / SURVEY_RECIPE
    edited = load_recipe(path)
    edited["construct"][0]["distance_mm"] = 40.0
    store_payload(path, RECIPE, edited, root=root)

    with pytest.raises(ValueError, match="measure_recipe.json changed"):
        edit.restore_records(undo=True)

    assert load_recipe(path) == edited


def test_skips_edit_with_missing_operand(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Clearance")
    saved = load_active_survey(root)
    geometry = {choice.identity: choice for choice in available_geometry(saved, {})}
    save_offset_plane(root, saved, geometry["Clearance"], "Allowance")
    seed, clearance, allowance = read_operation_history(root).operations
    assert seed.kind == PROJECT_SEED
    history = OperationHistory((seed, replace(clearance, suppressed=True), allowance))

    result = replay_recipe(history, {"left", "right"})

    assert result.outcomes[-1].status is OperationStatus.UNAVAILABLE


def test_keeps_independent_edit(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Left limit")
    save_offset_plane(root, load_active_survey(root), choices["right"], "Right limit")
    edit_objects(root, "delete face", "left")

    history = read_operation_history(root)
    replayed = replay_recipe(history, {"right"})
    outcomes = {row.identity: row.status for row in replayed.outcomes}
    left, right = (item for item in history.operations if is_build_edit(item))

    assert outcomes[left.identity] is OperationStatus.UNAVAILABLE
    assert outcomes[right.identity] is OperationStatus.APPLIED
    assert right.targets == ("right",)
    measured = run_survey(root).assembly.planes
    assert "Right limit" in measured and "Left limit" not in measured


def test_continues_without_bound_faces(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Left limit")
    for face in ("left", "right"):
        edit_objects(root, "delete face", face)

    assert not run_survey(root).assembly.planes


def test_keeps_referenced_centre_geometry(fitted_survey):
    root, _, _ = fitted_survey
    _centre(fitted_survey)
    before = load_active_survey(root)
    choices = {choice.identity: choice for choice in available_geometry(before, {})}
    operands = {"point_a": choices["centre:housing:x:near"], "point_b": choices["centre:housing:x:far"]}
    save_survey_build(root, before, result_command("distance_points", "Half width", operands, {}, measurement=True))
    saved = load_active_survey(root)
    previous = (root / SURVEY_RECIPE).read_bytes()
    pairs = tuple(OppositeFaces(axis, None, None) for axis in ("x", "y", "z"))
    with pytest.raises(ValueError, match="Build operand .* is unavailable"):
        save_survey_build(root, saved, centre_command("housing", "Housing", pairs))

    assert (root / SURVEY_RECIPE).read_bytes() == previous


@pytest.fixture
def left_face_deleted(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Left limit")
    edit_objects(root, "delete face", "left", workspace="measure")
    discarded = read_operation_history(root).operations[-1].identity
    run_survey(root)
    return root, choices["right"], discarded


def test_restored_face_keeps_right_limit(left_face_deleted):
    root, right, discarded = left_face_deleted
    save_offset_plane(root, load_active_survey(root), right, "Right limit")
    delete_measure_step(root, discarded)

    result = run_survey(root)
    assert {"Left limit", "Right limit"} <= result.assembly.planes.keys()


def test_discloses_conflicting_step(left_face_deleted):
    root, right, discarded = left_face_deleted
    save_offset_plane(root, load_active_survey(root), right, "Left limit")
    delete_measure_step(root, discarded)

    result = run_survey(root)
    assert any(warning.startswith("Left limit: not applied") for warning in result.assembly.warnings)


def test_saved_recipe_before_replay_is_stale(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Clearance")
    current = load_active_survey(root)
    save_offset_plane(root, current, choices["right"], "Right flange")
    with_both = load_active_survey(root)
    history = read_operation_history(root)
    operation_count = len(history.operations)

    store_payload(root / SURVEY_RECIPE, RECIPE, current.body["assembly"]["recipe"], root=root)
    run_survey(root, recipe_path=root / SURVEY_RECIPE)

    saved = load_active_survey(root)
    assert saved.outdated_inputs == ("Build steps changed",)
    assert "Right flange" not in saved.body["assembly"]["planes"]
    assert "Right flange" in with_both.body["assembly"]["planes"]
    assert len(read_operation_history(root).operations) == operation_count


@pytest.fixture
def bad_operation_log(fitted_survey):
    root, record, choices = fitted_survey
    save_offset_plane(root, record, choices["left"], "Clearance")
    result = load_active_survey(root)
    operation_history_path(root).write_text("{")
    return root, result


def test_reads_saved_values_with_a_bad_log(bad_operation_log):
    root, saved = bad_operation_log

    assert load_active_survey(root).body == saved.body


def test_bad_log_refuses_recalculation(bad_operation_log):
    root, _ = bad_operation_log

    with pytest.raises(InvalidRecord):
        run_survey(root)


def test_reads_result_with_other_history(fitted_survey):
    root = fitted_survey[0]
    edit_objects(root, "rename face", "left", "Measured wall", workspace="measure")
    run_survey(root)
    record = load_active_survey(root)
    plane = next(choice for choice in available_geometry(record, {}) if choice.face_id == "left")
    save_offset_plane(root, record, plane, "Clearance")
    before = load_active_survey(root)

    history = read_operation_history(root)
    revised = tuple(replace(action, values={**action.values, "name": "Different wall"})
                    if action.kind == "catalogue.rename_face" else action for action in history.operations)
    save_operation_history(root, OperationHistory(revised), expected_version=history.history_version)

    assert load_active_survey(root).body == before.body
