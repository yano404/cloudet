"""Keep a measured recipe and compare geometry only in verified coordinate frames."""


import numpy as np
import pytest

from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition
from cloudet.data.files import read_bytes, track_publications
from cloudet.data.formats import RECIPE, TRANSFORMS, store_payload
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, photogrammetry_path, save_photogrammetry
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.survey.build_commands import result_command
from cloudet.data.survey.editable_recipe import available_geometry
from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.survey.assembly_rows import assembly_rows
from cloudet.measure.find_faces import find_faces
from cloudet.measure.measure_records import compare_measure_results, load_active_survey
from cloudet.measure.survey_calculation import SurveyPlan, calculate_survey
from cloudet.measure.survey_workflow import refit_switched_survey, run_survey, save_survey_build
from cloudet.register.results import use_in_measure
from tests.support.survey_testbed import fixed_adjustment, opposing_scans_project, photogrammetry_search_project, picked_project


@pytest.fixture
def opposing_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    opposing_scans_project(project)
    use_in_measure(project, "s0001")
    return project


def test_calculation_writes_no_results(opposing_project):
    published = []
    with track_publications(lambda _source, path: published.append(path)):
        calculate_survey(opposing_project, SurveyPlan())

    assert published == []


def test_switch_back_reuses_recipe(opposing_project):
    """Switching back reuses the explicit recipe."""
    project = opposing_project
    recipe = project.parent / "inspection.json"
    store_payload(recipe, RECIPE, {
        "faces": {"left": {"face_id": "left"}, "right": {"face_id": "right"}},
        "construct": [{"op": "intersect_normal_plane", "id": "limit",
                       "source_plane": "left", "destination_plane": "right"}],
        "measures": [{"op": "distance_point_plane", "id": "clearance", "point": "limit", "plane": "left"}],
    })
    original = run_survey(project, recipe_path=recipe).assembly.measurements

    use_in_measure(project, "s0002")
    second = refit_switched_survey(project, "second", "first")
    assert not second.refit_block and second.record.is_current
    assert second.record.body["assembly"]["measurements"][0]["id"] == "clearance"
    use_in_measure(project, "s0001")
    restored = refit_switched_survey(project, "first")

    assert not restored.refit_block and restored.record.is_current
    assert restored.record.body["assembly"]["measurements"] == list(original)
    assert next(entry["recipe_selection"] for entry in restored.record.inputs
                if "recipe_selection" in entry) == "../inspection.json"


def _measure_in_photo_frame(root, suffix, name, height, point_height, *, versioned=True):
    photo_path = photogrammetry_path(root)
    save_photogrammetry(root, PhotoSet([PhotoPoint("datum", (0., 0., point_height))]))
    fixed_adjustment(root, name, name=suffix, height=height)
    registration = load_registration(root, suffix)
    registration["reference"] = {"kind": "photogrammetry"}
    registration["photogrammetry"] = {
        "similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.], "scale": 1.},
    }
    if versioned:
        snapshot = InputSnapshot(root, {photo_path: read_bytes(photo_path)})
        registration["observation_versions"] = snapshot.observation_versions()
    store_payload(transforms_path(root, suffix), TRANSFORMS, registration, root=root)
    run_survey(root, solution=suffix)


@pytest.mark.parametrize("second_height", [0.0, 100.0])
def test_absolute_change_needs_shared_photo(tmp_path, second_height):
    """Absolute change requires matching photogrammetry coordinates."""
    picked_project(tmp_path)
    _measure_in_photo_frame(tmp_path, "s0001", "first", 0.0, 0.0)
    _measure_in_photo_frame(tmp_path, "s0002", "second", 100.0, second_height)

    _, _, changes, _ = compare_measure_results(tmp_path, "s0001", "s0002")

    if second_height:
        assert not changes
    else:
        assert dict((name, delta) for name, delta, _ in changes)["face front"] == pytest.approx(100.0, abs=.01)


def test_unrecorded_datum_cannot_prove_frame(tmp_path):
    """An unrecorded datum does not prove a shared frame."""
    picked_project(tmp_path)
    _measure_in_photo_frame(tmp_path, "s0001", "first", 0.0, 0.0, versioned=False)
    _measure_in_photo_frame(tmp_path, "s0002", "second", 100.0, 0.0, versioned=False)

    _, _, changes, notes = compare_measure_results(tmp_path, "s0001", "s0002")

    assert not changes
    assert any("shared photogrammetry frame could not be verified" in note for note in notes)


def test_unavailable_face_names_failed_step(tmp_path):
    """An unavailable face names the failed step."""
    opposing_scans_project(tmp_path)
    use_in_measure(tmp_path, "s0001")
    recipe = tmp_path / "build.json"
    store_payload(recipe, RECIPE, {
        "faces": {"left": {"face_id": "left"}, "right": {"face_id": "right"}},
        "construct": [{"op": "offset", "id": "from left", "plane": "left", "distance_mm": 2.},
                      {"op": "offset", "id": "from right", "plane": "right", "distance_mm": 2.}],
    })
    objects = load_objects(tmp_path)
    objects.face("right").sources.clear()
    save_objects(tmp_path, objects)
    run_survey(tmp_path, recipe_path=recipe)

    rows = {row.identity: row for row in assembly_rows(load_active_survey(tmp_path), solution_label="Revised")}
    assert rows["from left"].values
    assert rows["from right"].warning == "Housing › Right is not found in Revised."


@pytest.fixture
def searched_project(tmp_path):
    photogrammetry_search_project(tmp_path)
    find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(tmp_path)
    return tmp_path


@pytest.fixture
def damaged_search_index(searched_project):
    project = searched_project
    saved = load_active_survey(project)
    face_acquisition_path(project, saved.solution.identity).write_bytes(b"{")
    return project, saved


def test_saved_fit_survives_a_damaged_index(damaged_search_index):
    project, saved = damaged_search_index

    assert load_active_survey(project).body == saved.body


def test_damaged_index_marks_saved_fit_stale(damaged_search_index):
    project, _ = damaged_search_index

    assert load_active_survey(project).outdated_inputs == ("face_acquisition.json",)


@pytest.fixture
def damaged_find_history(searched_project):
    before = load_active_survey(searched_project)
    log = operation_history_path(searched_project)
    assert log.is_file()
    log.write_bytes(b"{")

    return searched_project, before


def test_automatic_fit_survives_a_bad_log(damaged_find_history):
    project, before = damaged_find_history

    assert load_active_survey(project).body == before.body


def test_bad_log_stales_automatic_fit(damaged_find_history):
    project, _ = damaged_find_history

    assert load_active_survey(project).outdated_inputs == ("Operation history could not be read.",)


def test_missing_log_stales_saved_geometry(opposing_project):
    run_survey(opposing_project)
    before = load_active_survey(opposing_project)
    plane = next(choice for choice in available_geometry(before, {}) if choice.identity == "left")
    command = result_command("offset", "Limit", {"plane": plane}, {"distance_mm": 2.0})
    save_survey_build(opposing_project, before, command)
    operation_history_path(opposing_project).unlink()

    assert load_active_survey(opposing_project).outdated_inputs == ("Operation history could not be read.",)


def test_switch_reacquires_automatic_faces(searched_project):
    """Switching reacquires automatic faces under the new adjustment."""
    project = searched_project
    before = face_acquisition_path(project, "placed").read_bytes()
    photo = load_registration(project)["photogrammetry"]
    fixed_adjustment(project, "second", name="s0001", translations={"first": (0, 0, 0), "second": (0, 0, .04)})
    second = load_registration(project, "s0001")
    second.update(reference={"kind": "photogrammetry"}, photogrammetry=photo)
    store_payload(transforms_path(project, "s0001"), TRANSFORMS, second, root=project)

    use_in_measure(project, "s0001")
    state = refit_switched_survey(project, "second", "placed")

    assert not state.refit_block and state.record.is_current
    assert state.record.solution.identity == "second"
    assert load_face_acquisition(project, "second").faces["top"].scans == ("first", "second")
    assert face_acquisition_path(project, "placed").read_bytes() == before


def test_unreadable_scan_keeps_other_fit(opposing_project):
    cloud = opposing_project / "right.ply"
    cloud.unlink()
    cloud.mkdir()

    result = run_survey(opposing_project)
    saved = load_active_survey(opposing_project)
    assert saved.face("left").plane is not None
    assert saved.face("right").plane is None
    assert result.saved.exists()


def test_unassigned_scan_does_not_expire_fit(opposing_project):
    objects = load_objects(opposing_project)
    objects.face("right").sources = []
    save_objects(opposing_project, objects)
    run_survey(opposing_project)

    cloud = opposing_project / "right.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + (5.0, 2.0, 1.0))

    assert load_active_survey(opposing_project).is_current


def test_restored_cloud_expires_omitted_fit(searched_project):
    cloud = searched_project / "first.ply"
    original = cloud.read_bytes()
    write_ply_xyz(cloud, read_ply_xyz(cloud) + (7000.0, 0.0, 0.0))
    run_survey(searched_project)
    assert load_active_survey(searched_project).is_current

    cloud.write_bytes(original)

    assert load_active_survey(searched_project).outdated_inputs == ("scan point files changed",)
    recalculated = run_survey(searched_project)
    assert len(recalculated.measurement.point_samples) == 2
