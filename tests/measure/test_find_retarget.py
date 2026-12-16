"""Edit the faces searched by a saved Find operation."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.layout import scan_dir

from cloudet.data.face_acquisition import adopt_cached_face_acquisition, load_face_acquisition
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.find_history import FIND_SELECTION_CHANGED
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.photogrammetry import PhotoPoint, load_photogrammetry, save_photogrammetry
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.registration_files import covariance_path, load_registration, transforms_path
from cloudet.data.solutions import record_solution, save_solution
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.survey.editable_recipe import available_geometry
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_stale_survey, refit_switched_survey, run_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.history.rows import measure_timeline
from cloudet.measure.history.changes import retarget_measure_action
from tests.support.edit_testbed import delete_measure_step, save_offset_plane
from cloudet.measure.history.retarget import timeline_replacements
from cloudet.register.results import use_in_measure
from tests.measure.test_find_faces import changed_cloud, find, manually_claimed_mark, search_project
from tests.support.project_records import save_plane


@pytest.fixture
def recorded_search(search_project):
    objects = load_objects(search_project)
    objects.unassigned.append(Face("unused", "No photo points"))
    save_objects(search_project, objects)
    before = find(search_project)
    return search_project, before


def _latest_request(root):
    history, rows = measure_timeline(root)
    return root, history.history_version, rows[-1].operation.identity


def test_scope_keeps_original_vertices(recorded_search):
    root, original = recorded_search
    request = _latest_request(root)
    scope, = timeline_replacements(*request)
    assert scope.selected == ("top", "unused")

    retarget_measure_action(*request, scope.location, ("top",))

    result = load_face_acquisition(root, original.solution)
    assert tuple(result.faces) == ("top",)
    for revised, saved in zip(result.faces["top"].sources, original.faces["top"].sources, strict=True):
        np.testing.assert_array_equal(revised.region, saved.region)


def test_deselected_face_can_be_restored(recorded_search):
    root, original = recorded_search
    retarget_measure_action(*_latest_request(root), ("find",), ("top",))

    retarget_measure_action(*_latest_request(root), ("find",), ("top", "unused"))

    result = load_face_acquisition(root, original.solution)
    assert result.result_key == original.result_key


def test_rejects_changed_cloud(changed_cloud):
    root, original = changed_cloud

    with pytest.raises(InvalidMeasurement, match="source clouds changed"):
        retarget_measure_action(*_latest_request(root), ("find",), ("top",))

    assert load_face_acquisition(root, original.solution).result_key == original.result_key


def test_earlier_edit_keeps_active_result(recorded_search):
    root = recorded_search[0]
    request = _latest_request(root)
    # A later Find has different settings and gets its own result key.
    settings = load_settings(root)
    settings.rules = replace(settings.rules, pick_same_face_mm=settings.rules.pick_same_face_mm + 0.5)
    save_settings(root, settings)
    active = find(root)
    history = measure_timeline(root)[0]

    retarget_measure_action(root, history.history_version, request[2], ("find",), ("top",))

    assert load_face_acquisition(root, active.solution).result_key == active.result_key


def test_missing_face_skips_dependent_steps(recorded_search):
    root = recorded_search[0]
    request = _latest_request(root)
    run_survey(root)
    for source, label in (("top", "Clearance"), ("Clearance", "Further")):
        current = load_active_survey(root)
        choice = next(item for item in available_geometry(current, {}) if item.identity == source)
        save_offset_plane(root, current, choice, label)
    history = measure_timeline(root)[0]

    result = retarget_measure_action(root, history.history_version, request[2], ("find",), ("unused",))

    rows = measure_timeline(root)[1]
    assert result.skipped == 2
    assert [row.status for row in rows[1:]] == [OperationStatus.UNAVAILABLE, OperationStatus.UNAVAILABLE]


def test_rejects_changed_competing_mark(manually_claimed_mark):
    root, _ = manually_claimed_mark
    saved = find(root)
    points = read_ply_xyz(root / "first.ply")[:400]
    rows = np.arange(len(points))
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "n_points": len(points), "inlier_local": rows}}
    save_plane(scan_dir(root, "first"), 7, "Marked", points, rows, None, None, fit_summary=fit)

    with pytest.raises(InvalidMeasurement, match="original Mark vertices could not be verified"):
        retarget_measure_action(*_latest_request(root), ("find",), ("top",))

    assert load_face_acquisition(root, saved.solution).result_key == saved.result_key


def _saved_search_poses(root):
    for name, identity, shift in (("s0001", "placed", 0), ("s0002", "shifted", 0.1)):
        registration = load_registration(root)
        registration["adjustment_id"] = identity
        registration["transforms"]["second"][1][3] += shift
        path = transforms_path(root, name)
        store_payload(path, TRANSFORMS, registration, root=root)
        with np.load(covariance_path(root), allow_pickle=False) as archive:
            np.savez(covariance_path(root, name), **{**dict(archive), "adjustment_id": identity})
        save_solution(root, record_solution(name, {}, adjustment_id=identity, transforms=path.name))


@pytest.fixture
def edited_inactive_search(recorded_search):
    root, original = recorded_search
    _saved_search_poses(root)
    run_survey(root)
    request = _latest_request(root)
    use_in_measure(root, "s0002")
    switched = refit_switched_survey(root, "shifted", "placed")
    assert not switched.refit_block and switched.record.is_current
    history = measure_timeline(root)[0]
    retarget_measure_action(root, history.history_version, request[2], ("find",), ("unused",))
    return root, original


def test_updates_the_inactive_acquisition(edited_inactive_search):
    root, original = edited_inactive_search

    assert tuple(load_face_acquisition(root, original.solution).faces) == ("unused",)


def test_other_solution_is_outdated(edited_inactive_search):
    root, _ = edited_inactive_search

    record = load_active_survey(root)

    assert record.solution.identity == "shifted"
    assert FIND_SELECTION_CHANGED in record.outdated_inputs


def test_refit_uses_the_revised_selection(edited_inactive_search):
    root, _ = edited_inactive_search

    state = refit_stale_survey(root, "shifted")

    assert not state.refit_block and state.record.is_current
    assert tuple(load_face_acquisition(root, "shifted").faces) == ("unused",)


def test_undo_drops_the_inherited_search(recorded_search):
    root, _ = recorded_search
    request = _latest_request(root)
    _saved_search_poses(root)
    use_in_measure(root, "s0002")
    switched = refit_switched_survey(root, "shifted", "placed")
    assert not switched.refit_block and switched.record.is_current
    assert load_face_acquisition(root, "shifted").faces["top"].sources

    delete_measure_step(root, request[2])
    state = refit_stale_survey(root, "shifted")

    assert not state.refit_block and state.record.is_current
    assert load_face_acquisition(root, "shifted").faces == {}


def test_scope_survives_a_solution_switch(edited_inactive_search):
    root, original = edited_inactive_search
    adopt_cached_face_acquisition(root, original.solution, original.result_key)

    use_in_measure(root, "s0001")
    switched = refit_switched_survey(root, "placed", "shifted")

    assert not switched.refit_block and switched.record.is_current
    assert tuple(load_face_acquisition(root, original.solution).faces) == ("unused",)


@pytest.fixture
def inherited_side(search_project):
    root = search_project
    photos = load_photogrammetry(root)
    corners = ((52., -20., .28), (82., -20., .28), (82., 20., .28), (52., 20., .28))
    side_points = [PhotoPoint(f"S{index}", corner) for index, corner in enumerate(corners)]
    photos.points.extend(side_points)
    save_photogrammetry(root, photos)
    objects = load_objects(root)
    objects.unassigned.append(Face("side", "Side", photo=tuple(point.name for point in side_points)))
    save_objects(root, objects)
    _saved_search_poses(root)
    use_in_measure(root, "s0001")
    find(root)
    run_survey(root)
    _, _, original = _latest_request(root)

    use_in_measure(root, "s0002")
    switched = refit_switched_survey(root, "shifted", "placed")
    assert not switched.refit_block and switched.record.is_current
    history = read_operation_history(root)
    retarget_measure_action(root, history.history_version, original, ("find",), ("side",))
    state = refit_stale_survey(root, "shifted")
    assert not state.refit_block and state.record.is_current
    return root


def test_undo_restores_the_inherited_plane(inherited_side):
    root = inherited_side
    find(root)
    run_survey(root)
    _, _, local = _latest_request(root)

    delete_measure_step(root, local)
    restored = refit_stale_survey(root, "shifted")

    assert not restored.refit_block and restored.record.face("side").plane is not None


def test_refit_accepts_restored_selection(inherited_side):
    root = inherited_side
    find(root)
    run_survey(root)
    _, _, local = _latest_request(root)

    delete_measure_step(root, local)
    restored = refit_stale_survey(root, "shifted")

    assert not restored.refit_block and restored.record.is_current
