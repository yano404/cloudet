"""The Measure CLI uses one saved input set and keeps shared errors correlated."""

import json

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.data.files import content_digest
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.presence import project_cli_writer
from cloudet.data.records import write_record
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.measure.face_block_fit import FaceChart
from cloudet.measure.face_covariance import FaceSourceEstimate, SharedFaceErrors, combine_face
from cloudet.measure import survey_workflow
from cloudet.measure import survey_reads
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.measure_records import load_active_survey, read_measure_result, select_recorded_solution
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_record_format import MEASURE_RESULTS
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_workflow import run_survey
from survey_testbed import picked_project


def test_measure_faces_uses_the_cli_entry_point(tmp_path, capsys):
    picked_project(tmp_path)
    assert main(["measure", "faces", str(tmp_path)]) == 0
    report = capsys.readouterr().out
    assert "laser only" in report
    assert "front (Front) | face | fit |" in report
    assert "unavailable" not in report


def test_cli_reports_face_tilts_in_microradians(tmp_path, capsys):
    picked_project(tmp_path)
    assert main(["measure", "faces", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    row = next(line for line in lines if "front (Front) | face | combined |" in line)
    face = load_active_survey(tmp_path).face("front")
    tilt = np.sqrt(np.diag(face.covariance["combined"])[1:])

    assert row.rsplit("|", 1)[1].strip() == f"{tilt[0] * 1e6:.3f} / {tilt[1] * 1e6:.3f}"


def test_pick_provenance_is_the_selected_rows(tmp_path):
    picked_project(tmp_path)
    result = measure_survey(tmp_path)
    assert len(result.point_samples[0]["sha256_points"]) == 64
    assert all(not record["path"].endswith(".ply") for record in result.provenance())


def test_an_old_pick_needs_to_be_made_again(tmp_path):
    picked_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.unassigned[0].sources = [Source("pick", "scan", refs=(("register", "p0", ""),))]
    save_objects(tmp_path, objects)
    face, = measure_survey(tmp_path).faces
    assert any("Pick the face again" in warning for warning in face.warnings)
    assert face.covariance is None


@pytest.mark.parametrize("has_values", [False, True])
def test_an_empty_object_keeps_the_saved_fit_current(tmp_path, has_values):
    from cloudet.register.object_edits import edit_objects

    picked_project(tmp_path)
    saved = run_survey(tmp_path).saved
    if not has_values:
        document = json.loads(saved.read_bytes())
        for entry in document["inputs"]:
            if entry["path"] == "objects/objects.json":
                entry.pop("values")
        saved.write_text(json.dumps(document))
    before = saved.read_bytes()

    edit_objects(tmp_path, "new object", "housing", "Housing")
    edit_objects(tmp_path, "new object", "frame", "Frame")

    assert load_active_survey(tmp_path).is_current
    assert saved.read_bytes() == before


def test_shared_pose_error_does_not_average_away():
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


def test_correlated_offsets_use_their_covariance_weights(unequal_observations):
    assert unequal_observations.value[0] == pytest.approx((8 * 3 + 3 * 14) / 11)


def test_combined_variance_includes_the_shared_error(unequal_observations):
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
    import json

    path = transforms_path(root)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"units": "mm", "version": 1, "adjustment_id": adjustment_id,
                                "transforms": {"scan": np.eye(4).tolist()},
                                "scans": {"scan": {"fixed": True}}, "converged": True,
                                "origin": [0., 0., 0.], "reference": {"kind": "scan"}}))
    np.savez(covariance_path(root), adjustment_id=adjustment_id, covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int))


def test_solutions_keep_separate_measure_results(tmp_path, capsys):
    import json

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


def test_editor_blocks_the_measure_result_write(tmp_path, capsys):
    picked_project(tmp_path)
    with project_cli_writer(tmp_path):
        assert main(["measure", "faces", str(tmp_path)]) == 1
    assert "open for editing" in capsys.readouterr().err
    assert not (tmp_path / "objects" / "measure_results").exists()


def test_diff_compares_relative_distances_in_different_frames(tmp_path, capsys):
    directory = tmp_path / "objects" / "measure_results"
    for name, frame, distance in (("photo", "photogrammetry", 9.0), ("laser", "scan", 9.75)):
        body = {"solution_id": name, "frame": frame, "faces": {}, "warnings": [], "point_samples": [],
                "comparisons": {}, "assembly": {"recipe": {}, "planes": {}, "lines": {}, "points": {},
                "warnings": [], "measurements": [{"id": "gap", "value": distance, "unit": "mm"}]}}
        write_record(directory / f"{name}.json", MEASURE_RESULTS, body, root=tmp_path)
    assert main(["measure", "diff", str(tmp_path), "photo", "laser"]) == 0
    assert "measurement gap | 0.75 | mm" in capsys.readouterr().out



def test_read_uses_the_previously_selected_adjustment(tmp_path):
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


def test_a_result_identifies_a_missing_source_comparison(tmp_path):
    picked_project(tmp_path)
    run = run_survey(tmp_path)
    body = json.loads(run.saved.read_text())["body"]
    del body["comparisons"]["front"]
    write_record(run.saved, MEASURE_RESULTS, body, root=tmp_path)

    with pytest.raises(InvalidMeasurement, match="Missing comparisons.*front"):
        read_measure_result(tmp_path, run.measurement.solution)



def test_an_editor_can_publish_a_survey_through_the_shared_entry(tmp_path):
    picked_project(tmp_path)

    with project_cli_writer(tmp_path):
        run = run_survey(tmp_path)

    assert run.saved.is_file()



def test_an_external_recipe_change_refuses_publication(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    picked_project(project)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"faces": {"front": {"face_id": "front"}}}))
    build = survey_workflow.build_survey

    def change_recipe(*args):
        assembly = build(*args)
        recipe.write_text(json.dumps({"faces": {"renamed": {"face_id": "front"}}}))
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
    original.write_text(json.dumps({"faces": {"front": {"face_id": "front"}}}))
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps({"faces": {"renamed": {"face_id": "front"}}}))
    selected = tmp_path / "selected.json"
    selected.symlink_to(original)

    def retarget():
        selected.unlink()
        selected.symlink_to(replacement)

    return project, selected, retarget


def test_retargeted_recipe_link_refuses_publication(linked_recipe, monkeypatch):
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


def test_retargeting_during_verification_preserves_the_saved_result(linked_recipe, monkeypatch):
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


def test_edit_history_does_not_expire_the_measurement(tmp_path):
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


def test_renaming_an_object_expires_the_assembly(tmp_path):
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


def test_refitting_a_survey_uses_its_selected_recipe(linked_recipe):
    from cloudet.measure.measure_records import load_active_survey
    from cloudet.measure.survey_workflow import refit_stale
    from cloudet.register.object_edits import edit_objects

    project, selected, _ = linked_recipe
    run_survey(project, recipe_path=selected)
    before = load_active_survey(project)
    edit_objects(project, "assume face error", "front", 0.05)

    after = refit_stale(project, before.solution.identity)

    assert after.body["assembly"]["recipe"] == before.body["assembly"]["recipe"]
    assert after.is_current


def test_cancelling_between_faces_keeps_the_previous_result(tmp_path):
    from survey_testbed import opposing_faces_project

    opposing_faces_project(tmp_path)
    saved = run_survey(tmp_path).saved
    previous = saved.read_bytes()
    requests = iter((False, False, True))

    assert run_survey(tmp_path, cancelled=lambda: next(requests)) is None
    assert saved.read_bytes() == previous
