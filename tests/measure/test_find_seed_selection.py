"""Initial Measure history records the acquisition that was actually active."""

from dataclasses import replace

import pytest

from cloudet.data.face_acquisition import (
    FACE_ACQUISITION, FaceAcquisition, cached_face_acquisition_path, face_acquisition_path, prepare_acquisition_write,
    save_face_acquisition,
)
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.find_history import starting_find_key
from cloudet.data.operations.operation_history import PROJECT_SEED, is_acquisition_input, operation_history_path, read_operation_history
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import InvalidRecord, read_record, write_record
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.measure.find_faces import find_faces
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.rows import preview_measure_action
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import fixed_adjustment, photogrammetry_search_project, picked_project


def _find(root, *, reuse=False):
    return find_faces(root, cancelled=lambda: False, progress=lambda *_: None, reuse=reuse)


def _new_rules(root):
    settings = load_settings(root)
    save_settings(root, replace(settings, detection=replace(settings.detection, seed=settings.detection.seed + 1)))


def _file_state(*paths):
    return tuple(path.read_bytes() if path.is_file() else None for path in paths)


def test_first_recorded_edit_preserves_an_active_key_with_no_retained_index(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    saved = _find(root, reuse=True)
    run_survey(root)
    ordinary = load_active_survey(root).face("top")
    assert ordinary.sources and not operation_history_path(root).exists()
    retained = cached_face_acquisition_path(root, saved.solution, saved.result_key)
    retained.unlink()
    active = face_acquisition_path(root, saved.solution)
    paths = (active, retained, operation_history_path(root), objects_path(root), result_path(root, saved.solution))
    before = _file_state(*paths)

    with capture_project_edit(root) as edit:
        edit_objects(root, "rename face", "top", "First recorded name", workspace="measure")

    history = read_operation_history(root)
    seed, rename = history.operations
    assert seed.kind == PROJECT_SEED and seed.values["acquisitions"] == {saved.solution: saved.result_key}
    assert starting_find_key(history, saved.solution) == saved.result_key
    after = _file_state(*paths)
    preview = preview_measure_action(root, history.history_version, rename.identity)
    assert preview.record is None and "saved Find result is unavailable" in preview.limitation
    assert _file_state(*paths) == after and active.read_bytes() == before[0] and not retained.exists()
    edit.restore_records(undo=True)
    assert _file_state(*paths) == before
    edit.restore_records(undo=False)
    assert _file_state(*paths) == after


def test_first_explicit_find_records_the_actual_preceding_automatic_key(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    automatic = _find(root, reuse=True)
    retained = cached_face_acquisition_path(root, automatic.solution, automatic.result_key)
    retained.unlink()
    assert not operation_history_path(root).exists()

    explicit = _find(root)

    history = read_operation_history(root)
    assert explicit.result_key == automatic.result_key and retained.exists()
    assert history.operations[0].values["acquisitions"] == {automatic.solution: automatic.result_key}
    assert [row.kind for row in history.operations] == [PROJECT_SEED, "measure.find"]
    assert starting_find_key(history, automatic.solution) == automatic.result_key


def test_changed_pre_find_key_is_recorded_and_missing_selection_rolls_back(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    first = _find(root, reuse=True)
    edit_objects(root, "rename face", "top", "Earlier name", workspace="measure")
    seed, rename = read_operation_history(root).operations
    assert seed.values["acquisitions"] == {first.solution: first.result_key}
    _new_rules(root)
    next_acquisition = _find(root, reuse=True)
    assert next_acquisition.result_key != first.result_key
    missing = cached_face_acquisition_path(root, first.solution, next_acquisition.result_key)
    missing.unlink()
    _new_rules(root)
    explicit = _find(root)
    assert explicit.result_key not in (first.result_key, next_acquisition.result_key)
    run_survey(root)
    history = read_operation_history(root)
    assert history.operations[0] == seed
    _, _, imported, action = history.operations
    assert is_acquisition_input(imported) and imported.values["acquisitions"] == {first.solution: next_acquisition.result_key}
    assert starting_find_key(history, first.solution) == next_acquisition.result_key
    current = face_acquisition_path(root, first.solution)
    explicit_path = cached_face_acquisition_path(root, first.solution, explicit.result_key)
    paths = (current, missing, explicit_path, operation_history_path(root), objects_path(root), result_path(root, first.solution))
    before = _file_state(*paths)

    prior = preview_measure_action(root, history.history_version, imported.identity)
    assert prior.record is None and "saved Find result is unavailable" in prior.limitation
    with pytest.raises(InvalidMeasurement, match="saved Find result is unavailable"):
        change_measure_action(root, history.history_version, action.identity, TimelineCommand.SUPPRESS, {"suppressed": True})
    assert _file_state(*paths) == before

    with capture_project_edit(root) as edit:
        changed = change_measure_action(root, history.history_version, rename.identity, TimelineCommand.SUPPRESS,
                                        {"suppressed": True})
    assert changed.objects.face("top").name == "Top" and changed.record.is_current
    assert _file_state(current, missing, explicit_path) == before[:3]
    assert read_operation_history(root).operations[0] == seed
    after = _file_state(*paths)
    edit.restore_records(undo=True)
    assert _file_state(*paths) == before
    edit.restore_records(undo=False)
    assert _file_state(*paths) == after


def test_seed_records_only_actual_keyed_acquisitions_across_adjustments(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    primary = _find(root, reuse=True)
    fixed_adjustment(root, "separate", name="s0002", translations={"first": (0., 0., 0.), "second": (0., 0., 0.)})
    other = replace(primary, solution="separate", result_key="b" * 64)
    save_face_acquisition(root, other)
    cached_face_acquisition_path(root, other.solution, other.result_key).unlink()
    retained_only = FaceAcquisition("unselected", result_key="c" * 64)
    retained = prepare_acquisition_write(root, retained_only, active=False).store(root, inputs=())
    unkeyed = save_face_acquisition(root, FaceAcquisition("old"))
    files = (face_acquisition_path(root, primary.solution), face_acquisition_path(root, other.solution), retained, unkeyed)
    before = _file_state(*files)

    edit_objects(root, "rename face", "top", "First recorded name", workspace="measure")

    seed = read_operation_history(root).operations[0]
    assert seed.values["acquisitions"] == {primary.solution: primary.result_key, other.solution: other.result_key}
    assert _file_state(*files) == before


def test_manual_only_project_with_no_current_find_starts_with_no_acquisition(tmp_path):
    root = tmp_path
    picked_project(root)
    edit_objects(root, "rename face", "front", "Manual front", workspace="measure")
    history = read_operation_history(root)
    seed, edit = history.operations
    assert seed.values["acquisitions"] == {}
    preview = preview_measure_action(root, history.history_version, edit.identity)
    assert not preview.limitation and preview.record.face("front").sources == ("scan: P (2,500 points)",)


def test_invalid_current_key_pair_cannot_publish_an_initial_seed(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    found = _find(root, reuse=True)
    active = face_acquisition_path(root, found.solution)
    cached = cached_face_acquisition_path(root, found.solution, found.result_key)
    record = read_record(cached, FACE_ACQUISITION)
    record["body"]["confirmed_sha256"] = "8" * 64
    write_record(cached, FACE_ACQUISITION, record["body"], root=root, inputs=record["inputs"])
    paths = (active, cached, objects_path(root), operation_history_path(root))
    before = _file_state(*paths)

    with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
        edit_objects(root, "rename face", "top", "Invalid seed", workspace="measure")

    assert _file_state(*paths) == before and not operation_history_path(root).exists()
    assert load_objects(root).face("top").name == "Top"
