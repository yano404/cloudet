"""Replay Measure history, including revisions and dependent Build steps."""

from dataclasses import replace
from shutil import copytree

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data import object_storage
from cloudet.data.files import content_digest
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, objects_version
from cloudet.data.operations.catalogue_picks import record_measured_pick
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.settings import load_settings
from cloudet.data.survey.assembly_rows import assembly_geometry_labels
from cloudet.data.survey.build_commands import centre_command, geometry_command, result_command
from cloudet.data.survey.centre_size_recipe import OppositeFaces
from cloudet.data.survey.editable_recipe import available_geometry, recipe_from_result
from cloudet.data.survey.face_scope import face_point_digest
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import SURVEY_RECIPE, result_path
from cloudet.measure.build_step_edit import read_build_step_edit
from cloudet.measure.history import changes
from cloudet.measure.find_faces import find_faces
from cloudet.measure.inspection import inspect_faces
from cloudet.measure.inspection_edits import accept_face, fit_in_region, move_measured_face_points, separate_face
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.review_projection import read_face_plots
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.history.changes import TimelineCommand, change_measure_action, retarget_measure_action
from cloudet.measure.history.retarget import timeline_replacements
from cloudet.measure.survey_workflow import run_survey, save_survey_build
from cloudet.register.results import use_in_measure
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_find_faces import search_project
from tests.measure.test_inspection import fitted_project
from tests.support.edit_testbed import save_offset_plane
from tests.measure.test_measure_history import opposing_project
from tests.support.project_records import save_plane
from tests.support.survey_testbed import fitted_survey


@pytest.fixture
def dependent_build(fitted_survey):
    return _build_chain(fitted_survey, "left")


def _build_chain(fitted_survey, first_face):
    root, record, faces = fitted_survey
    save_offset_plane(root, record, faces[first_face], "Clearance")
    record = load_active_survey(root)
    faces = {face.identity: face for face in available_geometry(record, {})}
    save_offset_plane(root, record, faces["Clearance"], "Allowance")
    save_offset_plane(root, load_active_survey(root), faces["right"], "Independent")
    history, rows = measure_timeline(root)
    return root, history, rows


def test_lists_the_entered_offset(dependent_build):
    _, _, rows = dependent_build
    assert rows[0].value == "4.5 mm"


def test_leaves_a_measurement_value_blank(fitted_survey):
    root, record, choices = fitted_survey
    operands = {"plane_a": choices["left"], "plane_b": choices["right"]}
    command = result_command("angle_planes", "Included angle", operands, {}, measurement=True)
    save_survey_build(root, record, command)
    _, (row,) = measure_timeline(root)
    assert row.value == ""


def test_prefix_shows_the_selected_edit(fitted_survey):
    root, _, _ = fitted_survey
    edit_objects(root, "rename face", "left", "Boundary", workspace="measure")
    edit_objects(root, "rename face", "left", "Working face", workspace="measure")
    history, rows = measure_timeline(root)

    past = preview_measure_action(root, history.history_version, rows[0].operation.identity)

    assert past.objects.face("left").name == "Boundary"
    assert load_objects(root).face("left").name == "Working face"


def test_inspect_earlier_fit_uses_its_scope(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    rules = load_settings(root).rules
    fit_in_region(root, "front", record, lambda uv: uv[:, 0] < 0, expected_version=objects_version(root))
    run_survey(root)
    first = load_active_survey(root)
    first_plots = read_face_plots(root, first, "front")
    first_findings = inspect_faces(root, first, rules, cancelled=lambda: False)
    fit_in_region(root, "front", first, lambda uv: uv[:, 0] > 0, expected_version=objects_version(root))
    run_survey(root)
    current = load_active_survey(root)
    history, rows = measure_timeline(root)
    earlier = preview_measure_action(root, history.history_version, rows[0].operation.identity)

    assert earlier.catalogue.result_key is None
    assert earlier.record.body["point_samples"] == first.body["point_samples"]
    assert earlier.record.body["point_samples"] != current.body["point_samples"]
    with pytest.raises(InvalidMeasurement, match="points changed"):
        read_face_plots(root, earlier.record, "front")
    historical = read_face_plots(root, earlier.record, "front", catalogue=earlier.catalogue)
    findings = inspect_faces(root, earlier.record, rules, cancelled=lambda: False, catalogue=earlier.catalogue)
    np.testing.assert_array_equal(historical.residuals.point_residuals_mm, first_plots.residuals.point_residuals_mm)
    assert tuple(issue.key for issue in findings.issues) == tuple(issue.key for issue in first_findings.issues)
    assert findings.approved == first_findings.approved
    assert load_active_survey(root) == current

    cloud = root / "sample.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + [0.5, 0., 0.])
    with pytest.raises(InvalidMeasurement, match="points changed"):
        read_face_plots(root, earlier.record, "front", catalogue=earlier.catalogue)
    with pytest.raises(InvalidMeasurement, match="points changed"):
        inspect_faces(root, earlier.record, rules, cancelled=lambda: False, catalogue=earlier.catalogue)


def test_approved_history_rejects_changed_coordinates_with_the_same_point_numbers(fitted_project):
    root = fitted_project
    accept_face(root, "front", load_active_survey(root), expected_version=objects_version(root))
    history, rows = measure_timeline(root)
    approval = preview_measure_action(root, history.history_version, rows[-1].operation.identity)
    rules = load_settings(root).rules
    face = approval.objects.face("front")
    point_numbers = face_point_digest(root, face)
    assert inspect_faces(root, approval.record, rules, cancelled=lambda: False,
                         catalogue=approval.catalogue).approved == {"front"}

    cloud = root / "sample.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + [0.5, 0., 0.])
    assert face_point_digest(root, face) == point_numbers
    with pytest.raises(InvalidMeasurement, match="points changed"):
        inspect_faces(root, approval.record, rules, cancelled=lambda: False, catalogue=approval.catalogue)


@pytest.mark.parametrize("decision", ["scope", "move", "split"])
def test_skips_action_without_its_vertices(fitted_survey, decision):
    root = fitted_survey[0]
    objects = load_objects(root)
    face = objects.face("left")
    original, = face.sources
    retained = len(original.region) // 2
    face.sources = [replace(original, region=original.region[:retained], attachment=None)]
    object_storage.save_objects(root, objects)
    previous = tuple(face.sources)
    face.sources = [original]
    pick, regions = record_measured_pick(face, previous, {original.scan: len(original.region) - retained}, None,
                                        created=False, replacing=False)
    object_storage.save_objects(root, objects, action=pick, additional_regions=regions)
    run_survey(root)
    record, version = load_active_survey(root), objects_version(root)
    if decision == "move":
        move_measured_face_points(root, "left", "right", record, expected_version=version)
    else:
        edit_face = fit_in_region if decision == "scope" else separate_face
        edit_face(root, "left", record, lambda uv: np.arange(len(uv)) >= retained, expected_version=version)
    history, rows = measure_timeline(root)

    change_measure_action(root, history.history_version, rows[0].operation.identity, TimelineCommand.SUPPRESS, {"suppressed": True})

    _, visible = measure_timeline(root)
    assert visible[-1].status is OperationStatus.UNAVAILABLE


@pytest.fixture
def found_scope_project(search_project):
    root = search_project
    objects = load_objects(root)
    objects.add_face(Face("unused", "Unused"))
    object_storage.save_objects(root, objects)
    find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(root)
    fit_in_region(root, "top", load_active_survey(root), lambda uv: uv[:, 0] < np.median(uv[:, 0]),
                  expected_version=objects_version(root))
    return root


def test_skips_scope_after_find_reassigned(found_scope_project):
    root = found_scope_project
    history, rows = measure_timeline(root)

    retarget_measure_action(root, history.history_version, rows[0].operation.identity, ("find",), ("unused",))

    _, revised = measure_timeline(root)
    assert revised[-1].status is OperationStatus.UNAVAILABLE


@pytest.fixture
def mark_scope_resaved(fitted_project):
    root = fitted_project
    objects = load_objects(root)
    left, right = np.array_split(objects.face("front").sources[0].region, 2)
    points = read_ply_xyz(root / "sample.ply")
    folder = scan_dir(root, "scan")
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "inlier_source": left}}
    plane = save_plane(folder, 1, "Side", points[left], left, None, None, fit_summary=fit)
    objects.face("front").sources = [
        Source("mark", "scan", plane_id=1, fingerprint=content_digest(plane.read_bytes()))
    ]
    other = objects.add_face(Face("other", "Other", sources=[Source("pick", "scan", region=right[:1000])]))
    object_storage.save_objects(root, objects)
    previous = tuple(other.sources)
    other.sources = [Source("pick", "scan", region=right)]
    pick, regions = record_measured_pick(other, previous, {"scan": len(right) - 1000}, None,
                                        created=False, replacing=False)
    object_storage.save_objects(root, objects, action=pick, additional_regions=regions)
    run_survey(root)
    fit_in_region(root, "front", load_active_survey(root), lambda uv: uv[:, 0] < np.median(uv[:, 0]),
                  expected_version=objects_version(root))
    history, rows = measure_timeline(root)
    change_measure_action(root, history.history_version, rows[0].operation.identity, TimelineCommand.SUPPRESS, {"suppressed": True})
    save_plane(folder, 1, "Renamed side", points[left], left, None, None, fit_summary=fit)
    return root


def test_unrelated_fit_survives_mark_resave(mark_scope_resaved):
    run_survey(mark_scope_resaved)

    assert load_active_survey(mark_scope_resaved).face("other").plane is not None


@pytest.mark.parametrize("first_face", ["left", "right"])
def test_delete_skips_only_its_dependants(fitted_survey, first_face):
    root, history, rows = _build_chain(fitted_survey, first_face)

    updated = change_measure_action(root, history.history_version, rows[0].operation.identity, TimelineCommand.DELETE)

    _, visible = measure_timeline(root)
    assert [row.status for row in visible] == [OperationStatus.UNAVAILABLE, OperationStatus.APPLIED]
    assert "Independent" in updated.record.body["assembly"]["planes"]


@pytest.mark.parametrize(("first_face", "replacement"), [("left", "right"), ("right", "left")])
def test_retarget_keeps_independent_plane(fitted_survey, first_face, replacement):
    root, history, rows = _build_chain(fitted_survey, first_face)
    before = load_active_survey(root).body["assembly"]["planes"]["Independent"]
    request = root, history.history_version, rows[0].operation.identity
    operand, = timeline_replacements(*request)

    revised = retarget_measure_action(*request, operand.location, replacement)

    after = revised.record.body["assembly"]["planes"]["Independent"]
    assert {key: value for key, value in after.items() if key != "uncertainty"} == {
        key: value for key, value in before.items() if key != "uncertainty"
    }
    np.testing.assert_allclose(after["uncertainty"]["combined"]["covariance"],
                               before["uncertainty"]["combined"]["covariance"], atol=1e-12)


def test_step_names_its_constructed_source(dependent_build):
    _, _, rows = dependent_build

    assert rows[1].target == "Allowance · Clearance"


def test_worksheet_names_centre_geometry(dependent_build):
    root, _, _ = dependent_build
    record = load_active_survey(root)
    geometry = {item.identity: item for item in available_geometry(record, {})}
    pairs = (OppositeFaces("x", geometry["left"], geometry["right"]),
             OppositeFaces("y", None, None), OppositeFaces("z", None, None))
    save_survey_build(root, record, centre_command("housing", "Housing", pairs))
    current = load_active_survey(root)
    labels = assembly_geometry_labels(current.body, recipe_from_result(current))
    history, rows = measure_timeline(root)
    clearance = read_build_step_edit(root, history.history_version, rows[0].operation.identity, cancelled=lambda: False)
    generated = tuple(f"centre:housing:x:{suffix}" for suffix in ("far", "axis", "near", "centre", "size"))

    for reserved in ("Allowance", generated[0]):
        with pytest.raises(InvalidMeasurement, match="used by another result"):
            clearance.revise(clearance.operands, reserved, clearance.step)
    for name in ("New clearance", labels[generated[0]]):
        assert clearance.revise(clearance.operands, name, clearance.step).arguments["name"] == name

    assert clearance.dependent == ("Allowance",)
    assert clearance.independent == ("Independent", *(labels[identity] for identity in generated))
    assert current == load_active_survey(root)


def test_history_keeps_generated_operand_name(dependent_build):
    root, _, _ = dependent_build
    record = load_active_survey(root)
    geometry = {item.identity: item for item in available_geometry(record, {})}
    pairs = (OppositeFaces("x", geometry["left"], geometry["right"]),
             OppositeFaces("y", None, None), OppositeFaces("z", None, None))
    save_survey_build(root, record, centre_command("housing", "Housing", pairs))
    centre = "centre:housing:x:centre"
    record = load_active_survey(root)
    geometry = {item.identity: item for item in available_geometry(record, {})}
    command = result_command("plane_from_plane_point", "Centre datum",
                             {"plane": geometry["left"], "point": geometry[centre]}, {})
    save_survey_build(root, record, command)
    _, rows = measure_timeline(root)
    target = "Centre datum · Housing › Left · Housing centre x"
    assert rows[-1].target == target
    step_id = rows[-1].operation.identity

    def change_geometry(identity, *, name=None):
        previous = load_active_survey(root)
        save_survey_build(root, previous, geometry_command(recipe_from_result(previous), identity, name=name))
        return measure_timeline(root)

    history, rows = change_geometry("Independent", name="Named flange")
    edit = read_build_step_edit(root, history.history_version, rows[-1].operation.identity, cancelled=lambda: False)
    assert [choice.label for choice in edit.geometry if choice.identity == centre] == ["Housing centre x"]
    for identity, name in ((centre, "Named centre"), ("Named centre", None)):
        _, rows = change_geometry(identity, name=name)
        assert next(row.target for row in rows if row.operation.identity == step_id) == target


def test_delete_row_names_only_the_target(fitted_survey):
    root, record, geometry = fitted_survey
    command = result_command("angle_planes", "Included angle",
                             {"plane_a": geometry["left"], "plane_b": geometry["right"]}, {}, measurement=True)
    save_survey_build(root, record, command)
    previous = load_active_survey(root)
    save_survey_build(root, previous, geometry_command(recipe_from_result(previous), "Included_angle",
                                                      name="Opening angle"))
    previous = load_active_survey(root)
    save_survey_build(root, previous, geometry_command(recipe_from_result(previous), "Opening_angle"))

    _, (created, renamed, deleted) = measure_timeline(root)
    assert created.target == "Included angle · Housing › Left · Housing › Right"
    assert renamed.target == "Opening angle · Included angle"
    assert deleted.target == "Opening angle"
    assert deleted.label == "Delete geometry"
    assert not load_active_survey(root).body["assembly"]["measurements"]


@pytest.mark.parametrize("first_face", ["left", "right"])
def test_skipped_step_explains_suppression(fitted_survey, first_face):
    root, history, rows = _build_chain(fitted_survey, first_face)
    change_measure_action(root, history.history_version, rows[0].operation.identity, TimelineCommand.SUPPRESS,
                          {"suppressed": True})

    _, visible = measure_timeline(root)

    assert visible[1].reason == "Clearance is suppressed."
    assert visible[2].status is OperationStatus.APPLIED


def test_cancel_restores_published_records(dependent_build, monkeypatch):
    root, history, rows = dependent_build
    survey = load_active_survey(root)
    paths = (operation_history_path(root), root / SURVEY_RECIPE, result_path(root, survey.solution.identity))
    before = [path.read_bytes() for path in paths]
    stopped = False

    def stop_at_measure(_root, *, cancelled):
        nonlocal stopped
        stopped = True
        assert cancelled()

    monkeypatch.setattr(changes, "run_survey", stop_at_measure)
    result = change_measure_action(root, history.history_version, rows[0].operation.identity, TimelineCommand.DELETE,
                                   cancelled=lambda: stopped)

    assert result is None
    assert [path.read_bytes() for path in paths] == before


def test_unsuppress_reapplies_dependants(dependent_build):
    root, history, rows = dependent_build
    identity = rows[0].operation.identity
    change_measure_action(root, history.history_version, identity, TimelineCommand.SUPPRESS, {"suppressed": True})
    revised, _ = measure_timeline(root)

    restored = change_measure_action(root, revised.history_version, identity, TimelineCommand.SUPPRESS, {"suppressed": False})

    assert "Allowance" in restored.record.body["assembly"]["planes"]


def test_can_rebind_an_unavailable_face(fitted_survey):
    root, record, faces = fitted_survey
    save_offset_plane(root, record, faces["left"], "Clearance")
    edit_objects(root, "delete face", "left")
    history, rows = measure_timeline(root)
    assert rows[0].status is OperationStatus.UNAVAILABLE
    request = root, history.history_version, rows[0].operation.identity
    operand, = timeline_replacements(*request)

    updated = retarget_measure_action(*request, operand.location, "right")

    assert "Clearance" in updated.record.body["assembly"]["planes"]
    assert all(not name.startswith("face:left") for name in updated.record.body["assembly"]["planes"])


def test_rebinds_one_of_two_planes(fitted_survey):
    root, record, faces = fitted_survey
    save_offset_plane(root, record, faces["left"], "Datum")
    record = load_active_survey(root)
    operands = {"plane_a": faces["left"], "plane_b": faces["right"]}
    save_survey_build(root, record, result_command("angle_planes", "Included angle", operands, {}, measurement=True))
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    _, second = timeline_replacements(*request)

    updated = retarget_measure_action(*request, second.location, "Datum")

    step, = updated.record.body["assembly"]["recipe"]["measures"]
    assert (step["id"], step["plane_a"], step["plane_b"]) == ("Included_angle", "face:left", "Datum")


def test_later_geometry_is_not_offered(dependent_build):
    root, history, rows = dependent_build

    operand, = timeline_replacements(root, history.history_version, rows[0].operation.identity)

    assert {choice.identity for choice in operand.choices} == {"right"}


def test_unfitted_face_is_not_offered(fitted_survey):
    root, record, faces = fitted_survey
    objects = load_objects(root)
    objects.unassigned.append(Face("empty", "No points"))
    object_storage.save_objects(root, objects)
    run_survey(root)
    save_offset_plane(root, load_active_survey(root), faces["left"], "Clearance")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity

    operand, = timeline_replacements(*request)

    assert [choice.identity for choice in operand.choices] == ["right"]


def test_renaming_keeps_sources(fitted_survey):
    root, _, _ = fitted_survey
    right = load_objects(root).face("right")
    edit_objects(root, "rename face", "left", "Working face", workspace="measure")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    operand, = timeline_replacements(*request)

    retarget_measure_action(*request, operand.location, "right")

    revised = load_objects(root).face("right")
    assert (revised.name, revised.sources) == ("Working face", right.sources)


def test_moved_creation_keeps_face_id(fitted_survey):
    root, _, _ = fitted_survey
    prior = load_objects(root)
    owner = prior.objects[0].id
    created = edit_objects(root, "new face", owner, "Extra", workspace="measure")
    identity = next(face.id for _, face in created.faces() if face.name == "Extra")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    location = next(item.location for item in timeline_replacements(*request) if item.label == "Destination object")

    retarget_measure_action(*request, location, None)

    assert [face.id for face in load_objects(root).unassigned] == [identity]


def test_move_uses_the_selected_owner(fitted_survey):
    root, _, _ = fitted_survey
    owner = edit_objects(root, "new object", None, "Stand", workspace="measure").objects[-1]
    edit_objects(root, "move face", "left", owner.id, workspace="measure")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    destination = next(operand for operand in timeline_replacements(*request) if operand.location[0] == "owner")

    updated = retarget_measure_action(*request, destination.location, None)

    assert updated.objects.owner("left") is None


def test_rejects_unavailable_photo_target(fitted_survey):
    root, _, _ = fitted_survey
    objects = load_objects(root)
    original = objects.face("left")
    if not original.photo:
        original.photo = ("Photo-01",)
        object_storage.save_objects(root, objects)
    edit_objects(root, "use photo point in face", "left", (original.photo[0], False), workspace="measure")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity

    with pytest.raises(ValueError, match="not available"):
        retarget_measure_action(*request, ("faces", "left"), "right")

    assert read_operation_history(root).history_version == history.history_version


def test_retargets_a_photo_exclusion(fitted_survey):
    root, _, _ = fitted_survey
    objects = load_objects(root)
    objects.face("left").photo = ("Photo-01", "Photo-02")
    object_storage.save_objects(root, objects)
    edit_objects(root, "use photo point in face", "left", ("Photo-01", False), workspace="measure")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    operand, = timeline_replacements(*request)

    updated = retarget_measure_action(*request, operand.location, "Photo-02")

    assert updated.objects.face("left").excluded_photo == ("Photo-02",)


def test_renames_a_different_construction(dependent_build):
    root, _, _ = dependent_build
    record = load_active_survey(root)
    command = geometry_command(recipe_from_result(record), "Clearance", name="Limit")
    save_survey_build(root, record, command)
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    operand, = timeline_replacements(*request)

    revised = retarget_measure_action(*request, operand.location, "Independent")

    geometry = revised.record.body["assembly"]["planes"]
    assert set(geometry) >= {"Clearance", "Allowance", "Limit"} and "Independent" not in geometry


def test_deletes_the_replacement_geometry(dependent_build):
    root, _, _ = dependent_build
    record = load_active_survey(root)
    save_survey_build(root, record, geometry_command(recipe_from_result(record), "Clearance"))
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    operand, = timeline_replacements(*request)

    revised = retarget_measure_action(*request, operand.location, "Independent")

    geometry = revised.record.body["assembly"]["planes"]
    assert set(geometry) >= {"Clearance", "Allowance"} and "Independent" not in geometry


def test_creation_rejects_duplicate_name(fitted_survey):
    root, _, _ = fitted_survey
    edit_objects(root, "new object", None, "Fixture", workspace="measure")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[-1].operation.identity
    operand, = timeline_replacements(*request)

    with pytest.raises(ValueError, match="already exists"):
        retarget_measure_action(*request, operand.location, "hOUSING")

    assert read_operation_history(root).history_version == history.history_version


def test_approval_uses_replacement_fit(fitted_survey):
    root, record, _choices = fitted_survey
    accept_face(root, "left", record, expected_version=load_objects(root).saved_version)
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[0].operation.identity

    retarget_measure_action(*request, ("faces", "left"), "right")

    face = load_objects(root).face("right")
    assert face.decisions.approved.point_digest == face_point_digest(root, face)


@pytest.fixture
def switched_project(opposing_project):
    root = opposing_project
    run_survey(root)
    recorded = load_active_survey(root)
    right = next(choice for choice in available_geometry(recorded, {}) if choice.identity == "right")
    save_offset_plane(root, recorded, right, "Clearance")
    before = load_active_survey(root)
    use_in_measure(root, "s0002")
    run_survey(root)
    return root, before


def test_history_keeps_its_adjustment(switched_project):
    root, recorded = switched_project
    history, rows = measure_timeline(root)

    past = preview_measure_action(root, history.history_version, rows[-1].operation.identity)

    assert past.record.solution.identity == recorded.solution.identity == "first"
    assert past.record.body["assembly"]["planes"] == recorded.body["assembly"]["planes"]


def test_rejects_a_changed_point_file(switched_project):
    root, _ = switched_project
    file = root / "right.ply"
    write_ply_xyz(file, read_ply_xyz(file) + [0.5, 0.0, 0.0])
    history, rows = measure_timeline(root)

    with pytest.raises(ValueError, match="scan point files changed"):
        preview_measure_action(root, history.history_version, rows[-1].operation.identity)


def test_catalogue_keeps_its_point_receipt(fitted_survey):
    root, _, _ = fitted_survey
    edit_objects(root, "rename face", "left", "Boundary", workspace="measure")
    edit_objects(root, "rename face", "left", "Working face", workspace="measure")
    cloud = root / "sample.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + [0.5, 0.0, 0.0])
    run_survey(root)
    history, rows = measure_timeline(root)

    with pytest.raises(ValueError, match="scan point files changed"):
        preview_measure_action(root, history.history_version, rows[0].operation.identity)


def test_missing_receipt_hides_measurement(opposing_project, monkeypatch):
    root = opposing_project
    monkeypatch.setattr(object_storage, "placed_point_inputs", lambda _root: {"adjustment": "first"})
    edit_objects(root, "rename face", "left", "Boundary", workspace="measure")
    edit_objects(root, "rename face", "left", "Working face", workspace="measure")
    run_survey(root)
    history, rows = measure_timeline(root)

    past = preview_measure_action(root, history.history_version, rows[0].operation.identity)

    assert past.record is None
    assert not past.transforms
    assert "were not recorded" in past.limitation
    assert past.objects.face("left").name == "Boundary"


@pytest.mark.parametrize("copy_project", [False, True], ids=["move", "copy"])
def test_moved_project_keeps_point_receipt(opposing_project, copy_project):
    root = opposing_project
    edit_objects(root, "rename face", "left", "Boundary", workspace="measure")
    history, rows = measure_timeline(root)
    before = preview_measure_action(root, history.history_version, rows[0].operation.identity)
    destination = root.with_name("relocated-project")
    if copy_project:
        copytree(root, destination)
        assert (root / "right.ply").stat().st_ino != (destination / "right.ply").stat().st_ino
    else:
        root.rename(destination)

    after = preview_measure_action(destination, history.history_version, rows[0].operation.identity)

    assert after.record.body == before.record.body
