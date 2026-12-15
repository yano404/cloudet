"""Create survey geometry from explicit saved face choices."""

from dataclasses import replace

import pytest

from cloudet.data.formats import RECIPE, store_payload
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.data.object_storage import undo_catalogue_action
from cloudet.data.operations.operation_history import (
    PROJECT_INPUT, PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history, save_operation_history,
)
from cloudet.data.records import InvalidRecord
from cloudet.data.operations.operation_replay import OperationStatus

from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.measure.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.recipe_operations import is_recipe_load, replay_recipe
from cloudet.measure.recipe_files import load_recipe
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe, undo_build_action
from cloudet.measure.timeline import measure_timeline
from tests.support.survey_testbed import opposing_faces_project


@pytest.fixture
def fitted(tmp_path):
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    choices = {choice.identity: choice for choice in available_geometry(record, {})}
    return tmp_path, record, choices


def _centre(fitted, *, nominal=None):
    root, record, choices = fitted
    opposite = None if nominal is not None else choices["right"]
    pairs = (OppositeFaces("x", choices["left"], opposite, nominal), OppositeFaces("y", None, None),
             OppositeFaces("z", None, None))
    recipe = add_centre_sizes(recipe_from_result(record), "housing", "Housing", pairs)
    save_survey_recipe(root, record, recipe)
    run_survey(root)
    return {row.name: row for row in assembly_rows(load_active_survey(root))}


def test_centre_uses_chosen_opposite_faces(fitted):
    """Centre uses the chosen opposite faces."""
    rows = _centre(fitted)

    assert rows["Housing centre x"].values[0] == pytest.approx(0, abs=.05)
    assert rows["Housing width x"].values[0] == pytest.approx(30, abs=.001)


def test_missing_side_leaves_unmeasured_axis(fitted):
    """Missing side leaves the axis unmeasured."""
    rows = _centre(fitted)

    row = rows["Housing centre y"]
    assert not row.values and row.warning == "no opposite faces"


def test_nominal_width_needs_offset(fitted):
    """Nominal width requires an explicit offset."""
    rows = _centre(fitted, nominal=40.)

    row = rows["Housing width x"]
    assert row.nominal and row.values[0] == pytest.approx(40.)


def test_authored_ops_use_stable_ids(fitted):
    """Authored operations bind stable face ids."""
    root, record, choices = fitted
    recipe = add_operation(recipe_from_result(record), action="offset", name="Clearance limit",
                           choices={"plane": choices["left"]}, values={"distance_mm": 4.5})
    save_survey_recipe(root, record, recipe)
    run_survey(root)

    assembled = load_active_survey(root).body["assembly"]
    operand = assembled["recipe"]["construct"][0]["plane"]
    assert assembled["recipe"]["faces"][operand] == {"face_id": "left"}


def test_dimensions_keep_entered_name(fitted):
    """Named dimensions keep the entered label."""
    root, _, _ = fitted
    _centre(fitted)
    record = load_active_survey(root)
    choices = {choice.identity: choice for choice in available_geometry(record, {})}
    recipe = add_operation(recipe_from_result(record), action="distance_points", name="Panel width",
                           choices={"point_a": choices["centre:housing:x:near"],
                                    "point_b": choices["centre:housing:x:far"]}, measurement=True)
    save_survey_recipe(root, record, recipe)
    run_survey(root)

    assert load_active_survey(root).body["assembly"]["measurements"][-1]["label"] == "Panel width"


def _save_offset(root, record, choice, label):
    recipe = add_operation(recipe_from_result(record), action="offset", name=label,
                           choices={"plane": choice}, values={"distance_mm": 4.5})
    save_survey_recipe(root, record, recipe)


def test_rebuilds_without_recipe_projection(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
    (root / SURVEY_RECIPE).unlink()

    rebuilt = run_survey(root)

    assert "Clearance" in rebuilt.assembly.planes


def test_undo_rebuilds_the_recorded_recipe(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
    first = read_operation_history(root).operations[-1].identity
    _save_offset(root, load_active_survey(root), choices["right"], "Allowance")
    second = read_operation_history(root).operations[-1].identity

    assert undo_build_action(root, second).is_current

    rebuilt = run_survey(root)
    assert "Clearance" in rebuilt.assembly.planes and "Allowance" not in rebuilt.assembly.planes
    assert first not in read_operation_history(root).undone_ids


@pytest.fixture
def loaded_replacement(fitted):
    root, measured, choices = fitted
    _save_offset(root, measured, choices["left"], "Original")
    previous = load_active_survey(root)
    history = read_operation_history(root)
    imported = add_operation(recipe_from_result(measured), action="offset", name="Replacement",
                             choices={"plane": choices["right"]}, values={"distance_mm": 3.5})
    save_survey_recipe(root, previous, imported, loaded_from="replacement.json")
    recorded = read_operation_history(root)
    action, = recorded.operations[len(history.operations):]
    assert is_recipe_load(action)
    return root, recorded, action


def test_loaded_recipe_is_one_replacement(loaded_replacement):
    root, history, action = loaded_replacement
    result = load_active_survey(root).body["assembly"]["planes"]
    assert "Replacement" in result and "Original" not in result
    assert history.operations[-1] == action


def test_undo_load_restores_previous_recipe(loaded_replacement):
    root, _, action = loaded_replacement

    restored = undo_build_action(root, action.identity).body["assembly"]["planes"]

    assert "Original" in restored and "Replacement" not in restored


def _edit_selected_recipe(fitted, *, after_catalogue_edit):
    root, record, choices = fitted
    if after_catalogue_edit:
        edit_objects(root, "rename face", "right", "Boundary", workspace="measure")
    chosen = root / "selected-recipe.json"
    recipe = add_operation(recipe_from_result(record), action="offset", name="Existing",
                           choices={"plane": choices["left"]}, values={"distance_mm": 4.5})
    store_payload(chosen, RECIPE, recipe, root=root)
    run_survey(root, recipe_path=chosen)
    before = load_active_survey(root)
    _save_offset(root, before, choices["right"], "Added")
    return before


def test_shows_external_input_in_order(fitted):
    root, _, _ = fitted
    _edit_selected_recipe(fitted, after_catalogue_edit=True)

    _, rows = measure_timeline(root)

    _, imported, _ = rows
    assert [row.label for row in rows] == ["Rename face", "Input imported", "Offset"]
    assert imported.operation.kind == PROJECT_INPUT
    assert imported.target == "Build recipe · selected-recipe.json"
    assert imported.adjustment == imported.operation.values["adjustment"]


@pytest.mark.parametrize("has_catalogue_action", [False, True])
def test_undo_keeps_selected_recipe(fitted, has_catalogue_action):
    root, _, _ = fitted
    before = _edit_selected_recipe(fitted, after_catalogue_edit=has_catalogue_action)
    edited = read_operation_history(root).operations[-1]

    restored = undo_build_action(root, edited.identity)

    assert restored.body["assembly"]["planes"] == before.body["assembly"]["planes"]


def test_undo_refuses_outside_changes(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
    _save_offset(root, load_active_survey(root), choices["right"], "Allowance")
    history = read_operation_history(root)
    path = root / SURVEY_RECIPE
    edited = load_recipe(path)
    edited["construct"][0]["distance_mm"] = 40.0
    store_payload(path, RECIPE, edited, root=root)

    with pytest.raises(ValueError, match="recipe changed outside"):
        undo_build_action(root, history.operations[-1].identity)

    assert load_recipe(path) == edited


def test_undo_after_restoring_a_face(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
    first = read_operation_history(root).operations[-1].identity
    edit_objects(root, "delete face", "left")
    deletion = read_operation_history(root).operations[-1].identity
    run_survey(root)
    _save_offset(root, load_active_survey(root), choices["right"], "Allowance")
    second = read_operation_history(root).operations[-1].identity
    undo_build_action(root, second)
    undo_catalogue_action(root, deletion)
    run_survey(root)

    restored = undo_build_action(root, first)

    assert "Clearance" not in restored.body["assembly"]["planes"]


def test_skips_edit_with_missing_operand(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
    saved = load_active_survey(root)
    geometry = {choice.identity: choice for choice in available_geometry(saved, {})}
    _save_offset(root, saved, geometry["Clearance"], "Allowance")
    seed, clearance, allowance = read_operation_history(root).operations
    assert seed.kind == PROJECT_SEED
    history = OperationHistory((seed, replace(clearance, suppressed=True), allowance))

    result = replay_recipe(history, {"left", "right"})

    assert result.outcomes[-1].status is OperationStatus.UNAVAILABLE


def test_keeps_independent_edit(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Left limit")
    _save_offset(root, load_active_survey(root), choices["right"], "Right limit")
    edit_objects(root, "delete face", "left")

    history = read_operation_history(root)
    replayed = replay_recipe(history, {"right"})
    outcomes = {row.identity: row.status for row in replayed.outcomes}
    left, right = (item for item in history.operations if item.kind.startswith("measure.recipe"))

    assert outcomes[left.identity] is OperationStatus.UNAVAILABLE
    assert outcomes[right.identity] is OperationStatus.APPLIED
    assert right.targets == ("right",)
    measured = run_survey(root).assembly.planes
    assert "Right limit" in measured and "Left limit" not in measured


def test_continues_without_bound_faces(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Left limit")
    for face in ("left", "right"):
        edit_objects(root, "delete face", face)

    assert not run_survey(root).assembly.planes


def test_keeps_referenced_centre_geometry(fitted):
    root, _, _ = fitted
    _centre(fitted)
    before = load_active_survey(root)
    choices = {choice.identity: choice for choice in available_geometry(before, {})}
    recipe = add_operation(recipe_from_result(before), action="distance_points", name="Half width",
                           choices={"point_a": choices["centre:housing:x:near"],
                                    "point_b": choices["centre:housing:x:far"]}, measurement=True)
    save_survey_recipe(root, before, recipe)
    saved = load_active_survey(root)
    previous = (root / SURVEY_RECIPE).read_bytes()
    pairs = tuple(OppositeFaces(axis, None, None) for axis in ("x", "y", "z"))
    replacement = add_centre_sizes(recipe_from_result(saved), "housing", "Housing", pairs)

    with pytest.raises(ValueError, match="Build operand .* is unavailable"):
        save_survey_recipe(root, saved, replacement)

    assert (root / SURVEY_RECIPE).read_bytes() == previous


@pytest.fixture
def left_face_deleted(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Left limit")
    edit_objects(root, "delete face", "left")
    discarded = read_operation_history(root).operations[-1].identity
    run_survey(root)
    return root, choices["right"], discarded


def test_restored_face_keeps_right_limit(left_face_deleted):
    root, right, discarded = left_face_deleted
    _save_offset(root, load_active_survey(root), right, "Right limit")
    undo_catalogue_action(root, discarded)

    result = run_survey(root)
    assert {"Left limit", "Right limit"} <= result.assembly.planes.keys()


def test_discloses_conflicting_step(left_face_deleted):
    root, right, discarded = left_face_deleted
    _save_offset(root, load_active_survey(root), right, "Left limit")
    undo_catalogue_action(root, discarded)

    result = run_survey(root)
    assert any(warning.startswith("Left limit: not applied") for warning in result.assembly.warnings)


def test_saved_recipe_before_replay_is_stale(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
    current = load_active_survey(root)
    _save_offset(root, current, choices["right"], "Right flange")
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
def bad_operation_log(fitted):
    root, record, choices = fitted
    _save_offset(root, record, choices["left"], "Clearance")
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


def test_reads_result_with_other_history(fitted):
    root = fitted[0]
    edit_objects(root, "rename face", "left", "Measured wall", workspace="measure")
    run_survey(root)
    record = load_active_survey(root)
    plane = next(choice for choice in available_geometry(record, {}) if choice.face_id == "left")
    _save_offset(root, record, plane, "Clearance")
    before = load_active_survey(root)

    history = read_operation_history(root)
    revised = tuple(replace(action, values={**action.values, "name": "Different wall"})
                    if action.kind == "catalogue.rename_face" else action for action in history.operations)
    save_operation_history(root, OperationHistory(revised), expected_version=history.history_version)

    assert load_active_survey(root).body == before.body
