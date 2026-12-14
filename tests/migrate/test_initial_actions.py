"""Convert the current project to one baseline operation without changing its results."""

import pytest

from cloudet.cli import main
from cloudet.data.mark_planes.availability import MarkConversionRequired
from cloudet.data.layout import scan_dir
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, objects_path, save_objects, undo_catalogue_action
from cloudet.data.operations.operation_history import PROJECT_SEED, operation_history_path, read_operation_history
from cloudet.data.records import edit_entry
from cloudet.data.scans import ScanSet, save_scans
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.measure.editable_recipe import add_operation, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from cloudet.migrate.project_formats import migrate_project
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_measure_assembly import fitted


def test_preview_does_not_write(fitted, capsys):
    root, _, _ = fitted

    assert main(["migrate", str(root), "--dry-run", "--operation-history"]) == 0

    assert "operations.json" in capsys.readouterr().out
    assert read_operation_history(root) is None


def test_second_conversion_is_idempotent(fitted):
    root, _, _ = fitted
    migrate_project(root, operation_history=True)
    path = operation_history_path(root)
    before = path.stat().st_mtime_ns, path.read_bytes()

    assert migrate_project(root, operation_history=True) == []

    assert (path.stat().st_mtime_ns, path.read_bytes()) == before


def test_seeds_a_scan_catalogue(project_root):
    save_scans(project_root, ScanSet())
    migrate_project(project_root)

    seed, = read_operation_history(project_root).operations
    assert seed.kind == PROJECT_SEED


def test_seed_retains_pick_after_deletion(fitted):
    root, _, _ = fitted
    before = objects_path(root).read_bytes()
    migrate_project(root, operation_history=True)
    assert objects_path(root).read_bytes() == before
    edit_objects(root, "delete face", "left", authored=True)
    seed, deletion = read_operation_history(root).operations
    assert seed.kind == PROJECT_SEED

    undo_catalogue_action(root, deletion.identity)

    assert load_objects(root).face("left").picks()[0].point_count > 0


def test_seed_replays_existing_build(fitted):
    root, measured, faces = fitted
    recipe = add_operation(recipe_from_result(measured), action="offset", name="Clearance",
                           choices={"plane": faces["left"]}, values={"distance_mm": 4.5})
    store_payload(root / SURVEY_RECIPE, RECIPE, recipe, root=root)
    before = run_survey(root).assembly
    migrate_project(root, operation_history=True)
    assert run_survey(root).assembly.planes == before.planes
    measured = load_active_survey(root)
    updated = add_operation(recipe_from_result(measured), action="offset", name="Allowance",
                            choices={"plane": faces["right"]}, values={"distance_mm": 9.0})
    save_survey_recipe(root, measured, updated)

    seed, edit = read_operation_history(root).operations

    assert (seed.kind, edit.kind) == (PROJECT_SEED, "measure.recipe.edit")


def _save_named_recipe(fitted, names=None, *, independent=False):
    root, measured, faces = fitted
    recipe = add_operation(recipe_from_result(measured), action="offset", name="Clearance",
                           choices={"plane": faces["right"]}, values={"distance_mm": 9.0})
    if independent:
        recipe = add_operation(recipe, action="offset", name="Left limit",
                               choices={"plane": faces["left"]}, values={"distance_mm": 4.5})
    catalogue = load_objects(root)
    for binding in recipe["faces"].values():
        face = catalogue.face(binding.pop("face_id"))
        binding.update(object="Housing", face=(names or {}).get(face.id, face.name))
    path = root / SURVEY_RECIPE
    store_payload(path, RECIPE, recipe, root=root)


def test_seed_binds_names_to_original_faces(fitted):
    root, _, _ = fitted
    _save_named_recipe(fitted)
    before = run_survey(root).assembly

    migrate_project(root, operation_history=True)
    edit_objects(root, "rename face", "right", "Rack boundary", authored="measure")

    assert run_survey(root).assembly.planes == before.planes


def test_restores_name_used_by_saved_recipe(fitted):
    root, _, _ = fitted
    _save_named_recipe(fitted)
    before = run_survey(root).assembly.planes
    catalogue = load_objects(root)
    earlier = catalogue.face("right").name
    catalogue.rename_face("right", "Boundary")
    catalogue.edits.append(edit_entry("rename face", "right", earlier, "Boundary"))
    save_objects(root, catalogue)

    edit_objects(root, "rename face", "right", "Right", authored="measure")

    assert run_survey(root).assembly.planes == before


def test_unresolved_recipe_does_not_rebind(fitted):
    root, _, _ = fitted
    _save_named_recipe(fitted, {"right": "Missing"})

    edit_objects(root, "rename face", "left", "Missing", authored="measure")

    assembly = run_survey(root).assembly
    assert "Clearance" not in assembly.planes
    assert any("Missing is not in this project" in warning for warning in assembly.warnings)


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("remeasured", [False, True])
def test_reused_name_does_not_rebind_recipe(fitted, moved, remeasured):
    root, _, _ = fitted
    if moved:
        catalogue = load_objects(root)
        owner = catalogue.add_object("Other")
        catalogue.add_face(Face("other-right", "Right", sources=list(catalogue.face("left").sources)), owner.id)
        save_objects(root, catalogue)
    _save_named_recipe(fitted)
    assert "Clearance" in run_survey(root).assembly.planes

    catalogue = load_objects(root)
    earlier = catalogue.face("right").name
    catalogue.delete_face("right")
    catalogue.edits.append(edit_entry("delete face", "right", earlier, None))
    if moved:
        catalogue.move_face("other-right", "housing")
        catalogue.edits.append(edit_entry("move face", "other-right", owner.id, "housing"))
    save_objects(root, catalogue)
    if not moved:
        catalogue = edit_objects(root, "new face", "housing", "Right")
        replacement = next(face for _, face in catalogue.faces() if face.name == "Right")
        replacement.sources = list(catalogue.face("left").sources)
        catalogue.edits.append(edit_entry("add face", replacement.id, None, {"name": "Right", "object": "housing"}))
        save_objects(root, catalogue)
    if remeasured:
        assert "Clearance" in run_survey(root).assembly.planes
    edit_objects(root, "rename face", "left", "Boundary", authored="measure")

    assembly = run_survey(root).assembly
    assert "Clearance" not in assembly.planes
    assert any("Housing › Right" in warning for warning in assembly.warnings)


def test_unresolved_face_keeps_other_steps(fitted):
    root, _, _ = fitted
    _save_named_recipe(fitted, {"right": "Missing"}, independent=True)
    edit_objects(root, "rename face", "right", "Boundary", authored="measure")

    assembly = run_survey(root).assembly

    assert "Left limit" in assembly.planes
    assert "Clearance" not in assembly.planes


def test_other_face_deletion_keeps_binding(fitted):
    root, _, _ = fitted
    catalogue = load_objects(root)
    owner = catalogue.add_object("Other")
    catalogue.add_face(Face("other-right", "Right", sources=list(catalogue.face("left").sources)), owner.id)
    save_objects(root, catalogue)
    _save_named_recipe(fitted)
    before = run_survey(root).assembly.planes["Clearance"]
    catalogue = load_objects(root)
    earlier = catalogue.face("other-right").name
    catalogue.delete_face("other-right")
    catalogue.edits.append(edit_entry("delete face", "other-right", earlier, None))
    save_objects(root, catalogue)

    edit_objects(root, "rename face", "left", "Boundary", authored="measure")

    assert run_survey(root).assembly.planes["Clearance"] == before


@pytest.mark.parametrize("dry_run", [False, True], ids=["execute", "preview"])
def test_refuses_unconverted_plane_records(fitted, dry_run):
    root, _, _ = fitted
    groups = scan_dir(root, "left") / "groups"
    groups.mkdir(parents=True)
    (groups / "group_001.json").write_text("{}")
    files = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    with pytest.raises(MarkConversionRequired, match="convert-project"):
        migrate_project(root, operation_history=True, dry_run=dry_run)

    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == files
