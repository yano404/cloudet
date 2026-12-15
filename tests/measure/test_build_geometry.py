"""Evaluate the same geometry in a preview and a saved survey recipe."""

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.objects import Objects
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.data.survey.build_commands import build_command_revision, centre_command, read_build_command, result_command
from cloudet.data.operations.operation_controls import DELETE_OPERATION, EDIT_OPERATION
from cloudet.measure.build_geometry import construction_preview, match_measurement
from cloudet.data.survey.centre_size_recipe import add_centre_sizes
from cloudet.measure.centre_face_choices import opposite_face_pairs
from cloudet.data.survey.editable_recipe import (
    GeometryChoice, add_operation, available_geometry, change_operation, operation_dependents, recipe_from_result,
)
from cloudet.measure.export_selection import export_choices
from cloudet.measure.measure_export import export_measure
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.history.changes import change_measure_action
from cloudet.measure.history.rows import measure_timeline
from cloudet.data.survey.recipe_checks import build_frame_spec
from cloudet.measure.recipe_files import load_recipe, save_portable_recipe, scoped_face_recipe
from cloudet.migrate.project_formats import migrate_project
from cloudet.measure.survey_workflow import run_survey, save_survey_build, save_survey_recipe
from tests.support.edit_testbed import recorded_edit
from tests.support.survey_testbed import opposing_faces_project, picked_project


@pytest.fixture
def fitted(tmp_path):
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    return tmp_path, record, {choice.identity: choice for choice in available_geometry(record, {})}


def test_saves_the_previewed_offset(fitted):
    """Offset preview is the plane saved by apply."""
    root, record, choices = fitted
    command = result_command("offset", "limit", {"plane": choices["left"]}, {"distance_mm": 2.5})
    shape = construction_preview(record, command.apply(recipe_from_result(record)), "limit")
    save_survey_build(root, record, command)
    saved = run_survey(root).assembly.planes["limit"]

    assert shape.value.d == pytest.approx(saved["d"], abs=1e-12)


def test_adjusting_values_keeps_one_step(fitted):
    root, record, choices = fitted
    command = result_command("offset", "Allowance", {"plane": choices["left"]}, {"distance_mm": 12})
    save_survey_build(root, record, command)
    history, (row,) = measure_timeline(root)
    identity = row.operation.identity
    for distance in (9, 12):
        current = read_build_command(row.operation)
        revised = replace(current, arguments={**current.arguments, "parameters": {"distance_mm": distance}})
        values = build_command_revision(row.operation, revised)
        change_measure_action(root, history.history_version, identity, EDIT_OPERATION, values)
        history, (row,) = measure_timeline(root)

    assert row.operation.identity == identity
    assert read_build_command(row.operation).arguments["parameters"]["distance_mm"] == 12


def test_undo_restores_the_deleted_step(fitted):
    root, record, faces = fitted
    command = result_command("offset", "Allowance", {"plane": faces["left"]}, {"distance_mm": 12})
    save_survey_build(root, record, command)
    history, (row,) = measure_timeline(root)
    _, edit = recorded_edit(root, change_measure_action, history.history_version, row.operation.identity, DELETE_OPERATION)

    edit.restore_records(undo=True)

    assert "Allowance" in load_active_survey(root).body["assembly"]["planes"]


def test_measurement_uses_operand_types():
    """Measurement chooses operand fields by type."""
    plane = GeometryChoice("face", "Face", "plane", "face")
    point = GeometryChoice("datum", "Datum", "point")

    operation, operands = match_measurement("distance", (plane, point))

    assert operation == "distance_point_plane"
    assert operands == {"plane": plane, "point": point}


@pytest.fixture
def portable_recipe(fitted):
    root, record, choices = fitted
    recipe = add_operation(recipe_from_result(record), action="offset", name="limit", choices={"plane": choices["left"]},
                           values={"distance_mm": 2.5})
    return root, save_portable_recipe(root, root / "recipe.json", recipe, load_objects(root))


def test_recipe_resolves_names_after_move(portable_recipe):
    """Portable recipe binds scoped names in a different project."""
    _, destination = portable_recipe
    envelope = json.loads(destination.read_bytes())
    assert envelope["format"] == "cloudet.export.face_recipe"
    saved = envelope["body"]
    assert saved["version"] == 2
    assert saved["faces"]["face:left"] == {"object": "Housing", "face": "Left"}
    another = Objects([Obj("replacement", "Housing", faces=[Face("different", "Left")]),
                       Obj("unrelated", "Other housing", faces=[Face("other", "Left")])])

    rebound = scoped_face_recipe(load_recipe(destination), another)

    assert rebound["faces"]["face:left"]["face_id"] == "different"


def test_conversion_leaves_recipe_export(portable_recipe):
    root, destination = portable_recipe
    assert str(destination) not in migrate_project(root, dry_run=True)


def test_refuses_ambiguous_portable_face(fitted):
    root, record, choices = fitted
    recipe = add_operation(recipe_from_result(record), action="offset", name="limit",
                           choices={"plane": choices["left"]}, values={"distance_mm": 2.5})
    objects = load_objects(root)
    objects.objects.append(Obj("duplicate", "Housing", faces=[Face("another", "Left")]))
    destination = root / "recipe.json"

    with pytest.raises(ValueError, match="matches several faces"):
        save_portable_recipe(root, destination, recipe, objects)

    assert not destination.exists()


def test_reserves_unwritten_history(portable_recipe):
    root, exported = portable_recipe
    objects = load_objects(root)
    recipe = scoped_face_recipe(load_recipe(exported), objects)
    destination = root / "operations.json"
    assert not destination.exists()

    with pytest.raises(ValueError, match="outside the project records"):
        save_portable_recipe(root, destination, recipe, objects)

    assert not destination.exists()


def test_lists_transitive_dependents():
    """Removing a construction lists its transitive dependents."""
    recipe = {"faces": {"body": {"face_id": "first"}},
              "construct": [{"id": "a", "op": "offset", "plane": "body"}, {"id": "b", "op": "offset", "plane": "a"}],
              "measures": [{"id": "angle", "op": "angle_planes", "plane_a": "a", "plane_b": "b"}]}
    lost = operation_dependents(recipe, "a")
    assert lost == ("b", "angle")

    change_operation(recipe, "a", remove=lost)

    assert not recipe["construct"] and not recipe["measures"]


def test_rename_keeps_the_operand_reference():
    recipe = {"faces": {"body": {"face_id": "first"}}, "measures": [],
              "construct": [{"id": "a", "op": "offset", "plane": "body"}, {"id": "b", "op": "offset", "plane": "a"}]}

    renamed = change_operation(recipe, "a", rename="Moved")

    assert renamed["construct"][1]["plane"] == "Moved"


def _measured_box(root):
    picked_project(root)
    cloud_file = root / "sample.ply"
    base = read_ply_xyz(cloud_file)
    count = len(base)
    faces, points = [], []
    for axis, names in enumerate(("LR", "TB", "UD")):
        for index, name in enumerate(names):
            plane = np.roll(base, axis + 1, axis=1)
            plane[:, axis] += (index * 2 - 1) * (axis + 1) * 15.
            rows = np.arange(count) + len(points) * count
            faces.append(Face(name, name, direction=name, sources=[Source("pick", "scan", region=rows)]))
            points.append(plane)
    write_ply_xyz(cloud_file, np.concatenate(points))
    save_objects(root, Objects([Obj("box", "Box", faces=faces)]))
    return faces


def test_one_object_yields_three_widths(tmp_path):
    faces = _measured_box(tmp_path)
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    choices = available_geometry(record, {})
    command = centre_command("box", "Box", opposite_face_pairs(record, faces, choices))
    save_survey_build(tmp_path, record, command)

    geometry = run_survey(tmp_path).assembly
    assert [row["value"] for row in geometry.measurements] == pytest.approx([30., 60., 90.], abs=.01)
    assert geometry.points["centre:box:point"]["xyz"] == pytest.approx([0., 0., 0.], abs=.01)


@pytest.fixture
def aligned_build(fitted):
    root, record, choices = fitted
    faces = load_objects(root).object("housing").faces
    recipe = add_centre_sizes(recipe_from_result(record), "housing", "Housing", opposite_face_pairs(record, faces, choices.values()))
    recipe["frame"] = build_frame_spec(axis="centre:housing:x:axis", origin="centre:housing:x:far")
    recipe.pop("export", None)
    save_survey_recipe(root, record, recipe)
    return root, load_active_survey(root)


def test_aligned_export_keeps_survey_point(aligned_build):
    """Aligned export keeps the survey point."""
    root, record = aligned_build
    name = "centre:housing:x:centre"
    path = export_measure(root, root / "geometry.json", chosen=(name,), aligned=True)
    body = json.loads(Path(path).read_bytes())["body"]

    assert body["points"][name]["xyz"] != body["aligned"]["points"][name]["xyz"]
    assert body["solution"]["adjustment_id"] == record.solution.identity


def test_anchor_matches_its_plane(aligned_build):
    root, record = aligned_build
    key = next(row.identity for row in export_choices(record) if row.face_id == "left")
    destination = export_measure(root, root / "geometry.json", chosen=(key,), aligned=True)
    body = json.loads(destination.read_bytes())["body"]

    for geometry, frame in ((body, "survey"), (body["aligned"], "aligned")):
        plane = geometry["planes"][key]
        assert plane["uncertainty_origin_frame"] == frame
        assert abs(np.dot(plane["normal"], plane["uncertainty_origin_xyz_mm"]) + plane["d"]) < 1e-10


def test_explains_centre_operands(tmp_path):
    """Centre operands show their purpose in each table."""
    faces = _measured_box(tmp_path)
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    choices = available_geometry(record, {})
    command = centre_command("box", "Box", opposite_face_pairs(record, faces, choices))
    save_survey_build(tmp_path, record, command)
    run_survey(tmp_path)

    record = load_active_survey(tmp_path)
    for include_helpers in (False, True):
        rows = {row.identity: row for row in assembly_rows(record, include_helpers=include_helpers)}
        assert rows["centre:box:point"].sources == ("Box x mid-plane", "Box y mid-plane", "Box z mid-plane")
