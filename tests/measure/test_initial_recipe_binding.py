"""Keep implicit recipe attachments separate from explicit name selection."""

import pytest

from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.records import edit_entry
from cloudet.data.survey.editable_recipe import add_operation, recipe_from_result
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import SURVEY_RECIPE, result_path
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.recipe_files import load_recipe, save_portable_recipe, scoped_face_recipe
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import fitted_survey


def _named_recipe(record, choices):
    recipe = recipe_from_result(record)
    for face, name in (("left", "Uncertain limit"), ("right", "Independent limit")):
        recipe = add_operation(recipe, action="offset", name=name, choices={"plane": choices[face]},
                               values={"distance_mm": 4.5})
    recipe["faces"]["face:left"] = {"object": "Housing", "face": "Left"}
    return recipe


def _reuse_left_name(root, moved=False):
    objects = load_objects(root)
    objects.delete_face("left")
    new = Face("replacement", "Left", sources=list(objects.face("right").sources))
    if moved:
        owner = objects.add_object("Other", oid="other")
        objects.add_face(new, owner.id)
        objects.move_face(new.id, "housing")
        change = edit_entry("move face", new.id, owner.id, "housing")
    else:
        objects.add_face(new, "housing")
        change = edit_entry("add face", new.id, None, {"object": "housing", "name": "Left"})
    objects.edits = [
        {**edit_entry("delete face", "left", "Left", None), "at": "2000-01-01T00:00:00+00:00"},
        {**change, "at": "2000-01-01T00:00:00+00:00"},
    ]
    save_objects(root, objects)
    return objects.edits


@pytest.mark.parametrize("case", ["new face", "moved face", "remeasured"])
def test_initial_history_does_not_bind_names_through_old_face_edits(fitted_survey, case):
    root, record, choices = fitted_survey
    recipe_path = root / SURVEY_RECIPE
    store_payload(recipe_path, RECIPE, _named_recipe(record, choices), root=root)
    contents = recipe_path.read_bytes()
    notes = _reuse_left_name(root, moved=case == "moved face")
    if case == "remeasured":
        run_survey(root, recipe_path=recipe_path)
        assert load_active_survey(root).body["assembly"]["recipe"]["faces"]["face:left"]["face_id"] == "replacement"
    assert read_operation_history(root) is None
    edit_objects(root, "rename face", "right", "Right checked", workspace="measure")
    seed = read_operation_history(root).operations[0]

    assert seed.values["catalogue"]["edits"] == notes
    assert "face:left" not in seed.values.get("recipe_face_ids", {})
    assert "could not be verified" in seed.values["recipe_binding_problems"]["face:left"]
    assert seed.values["recipe"]["faces"]["face:right"]["face_id"] == "right"
    assert recipe_path.read_bytes() == contents
    run_survey(root)
    assembly = load_active_survey(root).body["assembly"]
    assert "Uncertain limit" not in assembly["planes"]
    assert "Independent limit" in assembly["planes"]
    assert assembly["recipe"]["faces"]["face:right"]["face_id"] == "right"


@pytest.mark.parametrize("measured", [False, True], ids=["current name", "measurement proof"])
def test_initial_history_keeps_supported_name_and_measurement_evidence(fitted_survey, measured):
    root, record, choices = fitted_survey
    recipe_path = root / SURVEY_RECIPE
    store_payload(recipe_path, RECIPE, _named_recipe(record, choices), root=root)
    if measured:
        run_survey(root)
    objects = load_objects(root)
    objects.edits = [edit_entry("operator note", "left", None, "Keep this note")]
    if measured:
        objects.rename_face("left", "Different current name")
    save_objects(root, objects)
    if not measured:
        run_survey(root)
        assembly = load_active_survey(root).body["assembly"]
        assert assembly["recipe"]["faces"]["face:left"]["face_id"] == "left"
        assert "Uncertain limit" in assembly["planes"]
    edit_objects(root, "rename face", "right", "Right checked", workspace="measure")
    seed = read_operation_history(root).operations[0]
    assert seed.values["recipe_face_ids"]["face:left"] == "left"
    assert "recipe_binding_problems" not in seed.values
    assert seed.values["catalogue"]["edits"] == objects.edits


@pytest.mark.parametrize("case", ["mixed", "all names", "minimal"])
def test_implicit_measurement_does_not_publish_the_reused_name_without_history(fitted_survey, case):
    root, record, choices = fitted_survey
    recipe_path = root / SURVEY_RECIPE
    recipe = _named_recipe(record, choices)
    if case == "all names":
        recipe["faces"]["face:right"] = {"object": "Housing", "face": "Right"}
    if case == "minimal":
        del recipe["construct"], recipe["measures"]
    store_payload(recipe_path, RECIPE, recipe, root=root)
    contents = recipe_path.read_bytes()
    _reuse_left_name(root)
    assert read_operation_history(root) is None

    run_survey(root)
    assembly = load_active_survey(root).body["assembly"]
    assert "face:left" not in assembly["recipe"]["faces"]
    assert "Uncertain limit" not in assembly["planes"]
    assert "Saved recipe: The original face for Housing › Left could not be verified." in assembly["warnings"]
    if case == "all names":
        assert "Independent limit" not in assembly["planes"]
        assert "Saved recipe: The original face for Housing › Right could not be verified." in assembly["warnings"]
    else:
        assert assembly["recipe"]["faces"]["face:right"]["face_id"] == "right"
        assert ("Independent limit" in assembly["planes"]) == (case == "mixed")
    assert recipe_path.read_bytes() == contents
    assert read_operation_history(root) is None
    if case == "minimal":
        edit_objects(root, "rename face", "right", "Right checked", workspace="measure")
        run_survey(root)
        assembly = load_active_survey(root).body["assembly"]
        assert assembly["recipe"]["faces"] == {"face:right": {"face_id": "right"}}
        assert recipe_path.read_bytes() == contents


@pytest.mark.parametrize("entry", ["initial history", "implicit measurement", "explicit measurement"])
@pytest.mark.parametrize("owner", [["Housing"], 3, False], ids=["array", "number", "boolean"])
def test_named_recipe_refuses_invalid_owner_before_binding(fitted_survey, entry, owner):
    root, record, choices = fitted_survey
    recipe = _named_recipe(record, choices)
    recipe["faces"]["face:left"]["object"] = owner
    recipe_path = root / SURVEY_RECIPE if entry != "explicit measurement" else root / "chosen-recipe.json"
    store_payload(recipe_path, RECIPE, recipe, root=root)
    _reuse_left_name(root)
    files = recipe_path, objects_path(root), result_path(root, record.solution.identity)
    before = tuple(path.read_bytes() for path in files)

    with pytest.raises(InvalidMeasurement, match="object must be a name or null"):
        if entry == "initial history":
            edit_objects(root, "rename face", "right", "Right checked", workspace="measure")
        else:
            run_survey(root, recipe_path=recipe_path if entry == "explicit measurement" else None)
    assert tuple(path.read_bytes() for path in files) == before
    assert read_operation_history(root) is None


@pytest.mark.parametrize("name", ["Right", {"object": "Housing", "face": ["Right"]}], ids=["row", "face name"])
def test_implicit_measurement_rejects_malformed_face_with_name_history(fitted_survey, name):
    root, record, choices = fitted_survey
    recipe = _named_recipe(record, choices)
    recipe["faces"]["face:right"] = name
    store_payload(root / SURVEY_RECIPE, RECIPE, recipe, root=root)
    _reuse_left_name(root)
    saved = result_path(root, record.solution.identity)
    contents = saved.read_bytes()

    with pytest.raises(InvalidMeasurement, match="choose an object and face name"):
        run_survey(root)
    assert saved.read_bytes() == contents
    assert read_operation_history(root) is None


@pytest.mark.parametrize("owner", [{}, {"object": None}], ids=["omitted owner", "null owner"])
def test_initial_named_recipe_accepts_an_unassigned_face(fitted_survey, owner):
    root, record, choices = fitted_survey
    recipe = _named_recipe(record, choices)
    recipe["faces"]["face:left"] = {**owner, "face": "Left"}
    store_payload(root / SURVEY_RECIPE, RECIPE, recipe, root=root)
    objects = load_objects(root)
    objects.move_face("left", None)
    save_objects(root, objects)

    run_survey(root)
    assert load_active_survey(root).body["assembly"]["recipe"]["faces"]["face:left"]["face_id"] == "left"
    edit_objects(root, "rename face", "right", "Right checked", workspace="measure")
    seed = read_operation_history(root).operations[0]
    assert seed.values["recipe_face_ids"]["face:left"] == "left"


def test_external_recipe_selection_can_deliberately_use_the_current_named_face(fitted_survey):
    root, record, choices = fitted_survey
    external = root / "portable.json"
    objects = load_objects(root)
    recipe = scoped_face_recipe(_named_recipe(record, choices), objects)
    save_portable_recipe(root, external, recipe, objects)
    _reuse_left_name(root)

    chosen = scoped_face_recipe(load_recipe(external), load_objects(root))
    assert chosen["faces"]["face:left"]["face_id"] == "replacement"
    run_survey(root, recipe_path=external)
    save_survey_recipe(root, load_active_survey(root), chosen, loaded_from=external.name)
    assert load_recipe(root / SURVEY_RECIPE)["faces"]["face:left"]["face_id"] == "replacement"
