"""The Measure CLI uses one saved input set and keeps shared errors correlated."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.formats import RECIPE, TRANSFORMS, store_payload
from tests.support.project_records import write_project_record
from cloudet.cli import main
from cloudet.data.files import content_digest
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.presence import project_cli_writer
from cloudet.data.records import write_record
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.core.block_plane_fit import FaceChart
from cloudet.data.object_faces import Obj
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.register.results import adjust_project
from tests.support.reference_testbed import HELD, saved_reference_project
from cloudet.measure.face_covariance import FaceSourceEstimate, SharedFaceErrors, combine_face
from cloudet.measure import survey_workflow
from cloudet.measure import survey_reads
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.measure_records import load_active_survey, read_measure_result, select_recorded_solution
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.migrate.project_formats import migrate_project
from tests.support.survey_testbed import picked_project


@pytest.fixture
def sampled_survey(tmp_path, request):
    picked_project(tmp_path, with_photo=getattr(request, "param", False))
    return tmp_path


def test_uses_cli_entry_point(sampled_survey, capsys):
    """Measure faces uses the cli entry point."""
    assert main(["measure", "faces", str(sampled_survey)]) == 0
    report = capsys.readouterr().out
    assert "laser only" in report
    assert "front (Front) | face | fit |" in report
    assert "unavailable" not in report


def test_cli_reports_tilt_in_microradians(tmp_path, capsys):
    """Cli reports face tilts in microradians."""
    picked_project(tmp_path)
    assert main(["measure", "faces", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    row = next(line for line in lines if "front (Front) | face | combined |" in line)
    face = load_active_survey(tmp_path).face("front")
    tilt = np.sqrt(np.diag(face.covariance["combined"])[1:])

    assert row.rsplit("|", 1)[1].strip() == f"{tilt[0] * 1e6:.3f} / {tilt[1] * 1e6:.3f}"


def test_pick_records_selected_vertices(sampled_survey):
    """Pick provenance is the selected rows."""
    result = measure_survey(sampled_survey)
    assert len(result.point_samples[0]["sha256_points"]) == 64
    assert all(not record["path"].endswith(".ply") for record in result.provenance())


@pytest.mark.parametrize("sampled_survey", [True], indirect=True)
def test_repeated_photo_keeps_same_fit(sampled_survey):
    before = measure_survey(sampled_survey).faces[0]
    path = objects_path(sampled_survey)
    document = json.loads(path.read_bytes())
    points = document["body"]["objects"][0]["faces"][0]["photo"]
    points.append(points[0])
    path.write_text(json.dumps(document))
    original = path.read_bytes()

    after = measure_survey(sampled_survey).faces[0]

    assert any(source.label == "photogrammetry" for source in after.sources)
    np.testing.assert_array_equal(after.value, before.value)
    for part, covariance in before.covariance.items():
        np.testing.assert_array_equal(after.covariance[part], covariance)
    assert path.read_bytes() == original


@pytest.mark.parametrize("sampled_survey", [True], indirect=True)
def test_repeated_photo_saved_once(sampled_survey):
    objects = load_objects(sampled_survey)
    front = objects.face("front")
    assignments = front.photo
    front.photo = (*assignments, assignments[0])
    path = save_objects(sampled_survey, objects)

    document = json.loads(path.read_bytes())
    assert document["body"]["objects"][0]["faces"][0]["photo"] == list(assignments)


@pytest.mark.parametrize("sampled_survey", [True], indirect=True)
def test_two_faces_cannot_share_photo(sampled_survey):
    objects = load_objects(sampled_survey)
    back = objects.face("back")
    name = objects.face("front").photo[0]
    back.photo = (*back.photo, name)
    original = objects_path(sampled_survey).read_bytes()

    with pytest.raises(ValueError, match=f"{name} on two faces: front, back"):
        save_objects(sampled_survey, objects)

    assert objects_path(sampled_survey).read_bytes() == original


def test_an_old_pick_needs_to_be_made_again(tmp_path):
    picked_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.unassigned[0].sources = [Source("pick", "scan", refs=(("register", "p0", ""),))]
    save_objects(tmp_path, objects)
    face, = measure_survey(tmp_path).faces
    assert any("Pick the face again" in warning for warning in face.warnings)
    assert face.covariance is None


@pytest.mark.parametrize("has_values", [False, True])
def test_empty_object_keeps_fit_current(tmp_path, has_values):
    """An empty object keeps the saved fit current."""
    from cloudet.surfaces.catalogue_edits import edit_objects

    project = tmp_path
    picked_project(project)
    saved = run_survey(project).saved
    if not has_values:
        document = json.loads(saved.read_bytes())
        for entry in document["inputs"]:
            if entry["path"] == "objects/objects.json":
                entry.pop("values")
        saved.write_text(json.dumps(document))
        migrate_project(project)
    before = saved.read_bytes()

    edit_objects(project, "new object", "housing", "Housing")
    edit_objects(project, "new object", "frame", "Frame")

    assert load_active_survey(project).is_current
    assert saved.read_bytes() == before


def test_shared_pose_error_does_not_average():
    """Shared pose error does not average away."""
    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    sources = [FaceSourceEstimate(name, name, np.zeros(3), np.eye(3), np.eye(3), np.zeros((3, 3)))
               for name in ("scan-a", "scan-b")]
    shared = SharedFaceErrors(np.eye(3), np.zeros((3, 3)), {}, {})
    fitted = combine_face(Face("plane", "Plane"), chart, sources, [], shared)
    np.testing.assert_allclose(fitted.covariance["combined"], 1.5 * np.eye(3), atol=1e-12)


@pytest.fixture
def unequal_observations():
    """Fit two plane offsets of variances 4 and 9, with covariance 1."""
    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    sources = [
        FaceSourceEstimate(scan, scan, np.array([offset, 0., 0.]), derivative=np.eye(3), fit=variance * np.eye(3),
                           photo_noise=np.zeros((3, 3)))
        for scan, offset, variance in (("first", 3., 3.), ("second", 14., 8.))
    ]
    shared = SharedFaceErrors(np.eye(3), np.zeros((3, 3)), {}, {})
    return combine_face(Face("plane", "Plane"), chart, sources, [], shared)


def test_offsets_use_covariance_weights(unequal_observations):
    """Correlated offsets use their covariance weights."""
    assert unequal_observations.value[0] == pytest.approx((8 * 3 + 3 * 14) / 11)


def test_combined_variance_keeps_shared_term(unequal_observations):
    """Combined variance includes the shared error."""
    np.testing.assert_allclose(unequal_observations.covariance["combined"], (35 / 11) * np.eye(3), atol=1e-12)


def test_measure_options_round_trip(tmp_path):
    face = Face("front", "Front", photo=("p", "q"), assumed_error_mm=0.04, excluded_photo=("q",))
    save_objects(tmp_path, Objects(unassigned=[face]))
    loaded = load_objects(tmp_path).face("front")
    assert (loaded.assumed_error_mm, loaded.excluded_photo) == (0.04, ("q",))


def test_comparison_cancels_a_shared_pose():
    from types import SimpleNamespace

    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    sources = [
        FaceSourceEstimate(name, name, np.array([offset, 0., 0.]), np.eye(3), np.eye(3), np.zeros((3, 3)))
        for name, offset in (("left", -2.), ("right", 2.))
    ]
    shared = SharedFaceErrors(100 * np.eye(3), np.zeros((3, 3)), {}, {})
    face = combine_face(Face("surface", "Surface"), chart, sources, [], shared)
    (_, compared), = compare_survey(SimpleNamespace(faces=(face,), shared=shared))
    np.testing.assert_allclose([entry.difference_mm for entry in compared], [-2., 2.])
    np.testing.assert_allclose([entry.sigma_mm for entry in compared], [np.sqrt(0.5), np.sqrt(0.5)])


def test_compare_explains_the_single_source(tmp_path, capsys):
    picked_project(tmp_path)
    assert main(["measure", "compare", str(tmp_path), "--face", "front"]) == 0
    assert "tilt not checked (one source)" in capsys.readouterr().out


def _save_fixed_pose(root, adjustment_id):
    path = transforms_path(root)
    path.parent.mkdir(exist_ok=True)
    write_project_record(path, TRANSFORMS, {"units": "mm", "version": 1, "adjustment_id": adjustment_id,
                                "transforms": {"scan": np.eye(4).tolist()},
                                "scans": {"scan": {"fixed": True}}, "converged": True,
                                "origin": [0., 0., 0.], "reference": {"kind": "scan"}})
    np.savez(covariance_path(root), adjustment_id=adjustment_id, covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int))


def test_measure_results_are_solution_scoped(tmp_path, capsys):
    """Solutions keep separate measure results."""
    picked_project(tmp_path)
    directory = tmp_path / "objects" / "measure_results"
    _save_fixed_pose(tmp_path, "first")
    assert main(["measure", "faces", str(tmp_path)]) == 0
    first = directory / "first.json"
    digest = content_digest(first.read_bytes())
    _save_fixed_pose(tmp_path, "second")
    assert main(["measure", "faces", str(tmp_path)]) == 0
    assert content_digest(first.read_bytes()) == digest
    second = json.loads((directory / "second.json").read_bytes())
    assert second["body"]["solution_id"] == "second"
    assert "front" in second["body"]["comparisons"]
    inputs = {entry["path"]: entry["digest"] for entry in second["inputs"]}
    assert inputs["registration/transforms.json"] == content_digest(transforms_path(tmp_path).read_bytes())
    assert main(["measure", "diff", str(tmp_path), "first", "second"]) == 0
    assert "Δ 1σ unavailable" in capsys.readouterr().out


def test_editor_blocks_result_write(tmp_path, capsys):
    """Editor blocks the measure result write."""
    picked_project(tmp_path)
    with project_cli_writer(tmp_path):
        assert main(["measure", "faces", str(tmp_path)]) == 1
    assert "open for editing" in capsys.readouterr().err
    assert not (tmp_path / "objects" / "measure_results").exists()


def test_relative_diff_across_frames(tmp_path, capsys):
    """Diff compares relative distances in different frames."""
    directory = tmp_path / "objects" / "measure_results"
    for name, frame, distance in (("photo", "photogrammetry", 9.0), ("laser", "scan", 9.75)):
        body = {"solution_id": name, "frame": frame, "faces": {}, "warnings": [], "point_samples": [],
                "comparisons": {}, "assembly": {"recipe": {}, "planes": {}, "lines": {}, "points": {},
                "warnings": [], "measurements": [{"id": "gap", "value": distance, "unit": "mm"}]}}
        write_record(directory / f"{name}.json", MEASURE_RESULTS, body, root=tmp_path)
    assert main(["measure", "diff", str(tmp_path), "photo", "laser"]) == 0
    assert "measurement gap | 0.75 | mm" in capsys.readouterr().out



def test_read_uses_selected_adjustment(tmp_path):
    """Read uses the previously selected adjustment."""
    picked_project(tmp_path)
    _save_fixed_pose(tmp_path, "first")
    assert main(["measure", "faces", str(tmp_path)]) == 0

    selection = select_recorded_solution(tmp_path, "")
    _save_fixed_pose(tmp_path, "second")

    assert read_measure_result(tmp_path, selection)["solution_id"] == "first"



def test_diff_reports_a_malformed_assembly(tmp_path, capsys):
    directory = tmp_path / "objects" / "measure_results"
    body = {"solution_id": "broken", "frame": "scan", "warnings": [], "point_samples": [],
            "faces": {}, "comparisons": {}, "assembly": []}
    write_record(directory / "broken.json", MEASURE_RESULTS, body, root=tmp_path)

    assert main(["measure", "diff", str(tmp_path), "broken", "broken"]) == 1
    assert "assembly: expected an object" in capsys.readouterr().err


def test_result_names_missing_comparison(tmp_path):
    """A result identifies a missing source comparison."""
    picked_project(tmp_path)
    run = run_survey(tmp_path)
    body = json.loads(run.saved.read_text())["body"]
    del body["comparisons"]["front"]
    write_record(run.saved, MEASURE_RESULTS, body, root=tmp_path)

    with pytest.raises(InvalidMeasurement, match="Missing comparisons.*front"):
        read_measure_result(tmp_path, run.measurement.solution)



def test_editor_uses_shared_publisher(tmp_path):
    """An editor can publish a survey through the shared entry."""
    picked_project(tmp_path)

    with project_cli_writer(tmp_path):
        run = run_survey(tmp_path)

    assert run.saved.is_file()



def test_recipe_change_blocks_publication(tmp_path, monkeypatch):
    """An external recipe change refuses publication."""
    project = tmp_path / "project"
    project.mkdir()
    picked_project(project)
    recipe = tmp_path / "recipe.json"
    store_payload(recipe, RECIPE, {"faces": {"front": {"face_id": "front"}}})
    build = survey_workflow.build_survey

    def change_recipe(*args):
        assembly = build(*args)
        store_payload(recipe, RECIPE, {"faces": {"renamed": {"face_id": "front"}}})
        return assembly

    monkeypatch.setattr(survey_workflow, "build_survey", change_recipe)
    with pytest.raises(InvalidMeasurement, match="recipe.json changed"):
        run_survey(project, recipe_path=recipe)


@pytest.fixture
def linked_recipe(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    picked_project(project)
    original = tmp_path / "original.json"
    store_payload(original, RECIPE, {"faces": {"front": {"face_id": "front"}}})
    replacement = tmp_path / "replacement.json"
    store_payload(replacement, RECIPE, {"faces": {"renamed": {"face_id": "front"}}})
    selected = tmp_path / "selected.json"
    selected.symlink_to(original)

    def retarget():
        selected.unlink()
        selected.symlink_to(replacement)

    return project, selected, retarget


def test_moved_photo_requires_adjustment(linked_recipe):
    project, _, _ = linked_recipe
    survey = project / "survey"
    saved_reference_project(survey)
    adjust_project(survey, replace(HELD, reference="photogrammetry"))
    save_objects(survey, Objects(objects=[Obj("frame", "Frame", faces=[Face("front", "Front", photo=("P00", "P01", "P02"))])]))
    photos = load_photogrammetry(survey)
    moved = PhotoPoint("P00", tuple(np.asarray(photos.points[0].xyz) + [6., 0., 0.]), sigma_mm=3.)
    save_photogrammetry(survey, PhotoSet([moved, *photos.points[1:]], photos.sigma_mm))
    with pytest.raises(InvalidMeasurement, match="Photo observations used by this adjustment changed"):
        measure_survey(survey)


def test_retargeted_recipe_blocks_publish(linked_recipe, monkeypatch):
    """Retargeted recipe link refuses publication."""
    project, selected, retarget = linked_recipe
    build = survey_workflow.build_survey

    def retarget_recipe(*args):
        assembly = build(*args)
        retarget()
        return assembly

    monkeypatch.setattr(survey_workflow, "build_survey", retarget_recipe)
    with pytest.raises(InvalidMeasurement, match="selected.json changed its target"):
        run_survey(project, recipe_path=selected)
    assert not list((project / "objects" / "measure_results").glob("*.json"))


def test_retargeting_keeps_saved_result(linked_recipe, monkeypatch):
    """Retargeting during verification preserves the saved result."""
    project, selected, retarget = linked_recipe
    saved = run_survey(project, recipe_path=selected).saved
    previous = saved.read_bytes()
    digest = survey_reads.file_digest_if_readable
    original = selected.resolve()

    def digest_after_retargeting(path):
        if path == original:
            retarget()
        return digest(path)

    monkeypatch.setattr(survey_reads, "file_digest_if_readable", digest_after_retargeting)
    with pytest.raises(InvalidMeasurement, match="selected.json changed its target"):
        run_survey(project, recipe_path=selected)
    assert saved.read_bytes() == previous


def test_edit_history_keeps_result_current(tmp_path):
    """Edit history does not expire the measurement."""
    from cloudet.data.object_storage import load_objects, save_objects
    from cloudet.measure.measure_records import load_active_survey

    picked_project(tmp_path)
    run = run_survey(tmp_path)
    before = run.saved.read_bytes()

    save_objects(tmp_path, load_objects(tmp_path))

    assert load_active_survey(tmp_path).is_current
    assert run.saved.read_bytes() == before


@pytest.mark.parametrize("field, updated", [("name", "Upper"), ("direction", "U")])
def test_a_face_changes_the_assembly_inputs(tmp_path, field, updated):
    from cloudet.measure.measure_records import load_active_survey

    picked_project(tmp_path)
    objects = load_objects(tmp_path)
    owner = objects.add_object("Frame")
    objects.move_face("front", owner.id)
    save_objects(tmp_path, objects)
    run_survey(tmp_path)

    setattr(objects.face("front"), field, updated)
    save_objects(tmp_path, objects)

    assert load_active_survey(tmp_path).outdated_inputs == ("objects.json",)


def test_object_rename_expires_assembly(tmp_path):
    """Renaming an object expires the assembly."""
    from cloudet.measure.measure_records import load_active_survey

    picked_project(tmp_path)
    objects = load_objects(tmp_path)
    owner = objects.add_object("Frame")
    objects.move_face("front", owner.id)
    save_objects(tmp_path, objects)
    run_survey(tmp_path)

    objects.rename_object(owner.id, "Cradle")
    save_objects(tmp_path, objects)

    assert load_active_survey(tmp_path).outdated_inputs == ("objects.json",)


def test_refit_reuses_selected_recipe(linked_recipe):
    """Refitting a survey uses its selected recipe."""
    from cloudet.measure.measure_records import load_active_survey
    from cloudet.measure.survey_workflow import refit_stale
    from cloudet.surfaces.catalogue_edits import edit_objects

    project, selected, _ = linked_recipe
    run_survey(project, recipe_path=selected)
    before = load_active_survey(project)
    edit_objects(project, "assume face error", "front", 0.05)

    after = refit_stale(project, before.solution.identity)

    assert after.body["assembly"]["recipe"] == before.body["assembly"]["recipe"]
    assert after.is_current


def test_cancel_between_faces_keeps_result(tmp_path):
    """Cancelling between faces keeps the previous result."""
    from tests.support.survey_testbed import opposing_faces_project

    opposing_faces_project(tmp_path)
    saved = run_survey(tmp_path).saved
    previous = saved.read_bytes()
    requests = iter((False, False, True))

    assert run_survey(tmp_path, cancelled=lambda: next(requests)) is None
    assert saved.read_bytes() == previous


def test_fit_reports_each_completed_face(tmp_path):
    from tests.support.survey_testbed import opposing_faces_project

    opposing_faces_project(tmp_path)
    counts = []

    result = run_survey(tmp_path, progress=lambda done, total: counts.append((done, total)))

    assert counts == [(0, 2), (1, 2), (2, 2)]
    assert result.saved.is_file()
