"""One Find key must not identify two different confirmed results."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.face_acquisition import (
    CONFIRMED_ACQUISITION, FACE_ACQUISITION, adopt_cached_face_acquisition, cached_face_acquisition_path,
    confirmed_acquisition_path, face_acquisition_path, load_face_acquisition, load_face_candidates,
    read_acquisition_index, save_face_acquisition,
)
from cloudet.data.files import PROJECT_UPDATE_DIR, capture_reads, track_publications
from cloudet.data.operations.operation_history import FIND_ACTION, operation_history_path, read_operation_history
from cloudet.data.project_updates import capture_project_edit, project_update
from cloudet.data.records import InvalidRecord, read_record, write_record
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.measure import find_faces as discovery
from cloudet.measure.find_faces import find_faces
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.rows import preview_measure_action
from cloudet.measure.measure_records import load_active_survey, read_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import photogrammetry_search_project


@pytest.fixture
def acquired_project(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    found = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    active = face_acquisition_path(root, found.solution)
    cached = cached_face_acquisition_path(root, found.solution, found.result_key)
    assert active.is_file() and cached.is_file() and found.faces["top"].sources
    return root, found, active, cached


def _without_sources(acquisition):
    altered = replace(acquisition.faces["top"], sources=())
    return replace(acquisition, faces={**acquisition.faces, "top": altered})


@pytest.mark.parametrize("missing", ["neither", "active", "retained", "both"])
@pytest.mark.parametrize("conflict", ["adopted sources", "point cloud version"])
def test_conflicting_confirmed_result_is_refused_before_any_publication(acquired_project, missing, conflict):
    root, found, active, cached = acquired_project
    if missing in ("active", "both"):
        active.unlink()
    if missing in ("retained", "both"):
        cached.unlink()
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    targets = (active, cached, confirmed, operation_history_path(root))
    before = tuple(path.read_bytes() if path.is_file() else None for path in targets)
    writes = []
    altered = _without_sources(found) if conflict == "adopted sources" else replace(found, scan_input_version=None)

    with track_publications(lambda _source, destination: writes.append(destination)):
        with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
            save_face_acquisition(root, altered)

    assert not writes
    assert tuple(path.read_bytes() if path.is_file() else None for path in targets) == before


def test_find_checks_confirmed_results_before_staging_its_operation(acquired_project, monkeypatch):
    root, _, active, cached = acquired_project
    targets = (active, cached, operation_history_path(root))
    before = tuple(path.read_bytes() for path in targets)
    original = discovery._acquisition_record
    monkeypatch.setattr(discovery, "_acquisition_record", lambda *args: _without_sources(original(*args)))
    writes = []

    with track_publications(lambda _source, destination: writes.append(destination)):
        with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
            find_faces(root, cancelled=lambda: False, progress=lambda *_: None)

    assert not set(writes).intersection(targets)
    assert tuple(path.read_bytes() for path in targets) == before


@pytest.mark.parametrize("conflict", ["adopted sources", "point cloud version"])
def test_replaced_confirmed_result_is_not_chosen_or_restored(acquired_project, conflict):
    root, found, active, cached = acquired_project
    run_survey(root)
    path = confirmed_acquisition_path(root, found.solution, found.result_key)
    original = read_record(path, CONFIRMED_ACQUISITION)
    if conflict == "adopted sources":
        original["body"]["faces"]["top"]["sources"] = []
    else:
        del original["body"]["scan_input_version"]
    write_record(path, CONFIRMED_ACQUISITION, original["body"], root=root, inputs=original["inputs"])
    files = (active, cached, path, operation_history_path(root))
    before = tuple(path.read_bytes() for path in files)

    for key in (None, found.result_key):
        with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
            read_acquisition_index(root, found.solution, result_key=key)
    with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
        adopt_cached_face_acquisition(root, found.solution, found.result_key)
    with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
        run_survey(root)
    assert read_active_survey(root).refit_block == "Saved Find results could not be read."
    assert not load_active_survey(root).is_current
    assert tuple(path.read_bytes() for path in files) == before


@pytest.mark.parametrize("change", ["missing common record", "different active reference", "different retained reference"])
def test_unverifiable_indexes_refuse_the_same_search(acquired_project, change):
    root, found, active, cached = acquired_project
    run_survey(root)
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    if change == "missing common record":
        confirmed.unlink()
        message = "confirmed contents of the saved Find result are missing"
    else:
        path = active if change == "different active reference" else cached
        original = read_record(path, FACE_ACQUISITION)
        original["body"]["confirmed_sha256"] = "8" * 64
        write_record(path, FACE_ACQUISITION, original["body"], root=root, inputs=original["inputs"])
        message = "same key have different confirmed contents"
    files = (active, cached, confirmed, operation_history_path(root))
    before = tuple(path.read_bytes() if path.exists() else None for path in files)

    for key in (None, found.result_key):
        with pytest.raises(InvalidRecord, match=message):
            read_acquisition_index(root, found.solution, result_key=key)
    with pytest.raises(InvalidRecord, match=message):
        adopt_cached_face_acquisition(root, found.solution, found.result_key)
    with pytest.raises(InvalidRecord, match=message):
        run_survey(root)
    assert not load_active_survey(root).is_current
    assert tuple(path.read_bytes() if path.exists() else None for path in files) == before


def test_repeated_find_keeps_confirmed_contents_when_candidates_change(acquired_project):
    root, found, active, cached = acquired_project
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    retained, confirmed_bytes = cached.read_bytes(), confirmed.read_bytes()
    original = run_survey(root)
    current = load_active_survey(root)
    assert current.is_current and current.face("top").sources
    assert {entry["path"] for entry in current.inputs} >= {
        path.relative_to(root).as_posix() for path in (active, confirmed)
    }
    assert cached.relative_to(root).as_posix() not in {entry["path"] for entry in current.inputs}
    top = replace(found.faces["top"], candidates=None)
    save_face_acquisition(root, replace(found, faces={**found.faces, "top": top}))
    assert not load_active_survey(root).is_current
    current = read_record(active, FACE_ACQUISITION)
    assert current["body"].keys() == {"solution", "result_key", "confirmed_sha256", "candidates"}
    assert "top" not in current["body"]["candidates"]
    assert "top" in read_record(cached, FACE_ACQUISITION)["body"]["candidates"]
    write_record(active, FACE_ACQUISITION, current["body"], root=root, created="2000-01-01T00:00:00Z", inputs=())
    assert load_face_acquisition(root, found.solution).faces["top"].scans == top.scans
    updated = run_survey(root)
    assert updated.assembly == original.assembly
    assert load_active_survey(root).is_current

    again = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)

    assert again.result_key == found.result_key and cached.read_bytes() == retained
    assert confirmed.read_bytes() == confirmed_bytes
    assert read_record(active, FACE_ACQUISITION)["body"] == read_record(cached, FACE_ACQUISITION)["body"]


def test_each_index_captures_its_selected_side_and_the_common_record(acquired_project):
    root, found, active, cached = acquired_project
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    for key, selected in ((None, active), (found.result_key, cached)):
        with capture_reads(include_missing=True) as reads:
            result = read_acquisition_index(root, found.solution, result_key=key)
        assert result.load_face("top", listing=False).sources
        assert set(reads) == {selected.resolve(), confirmed.resolve()}


@pytest.mark.parametrize("target", ["points", "confirmed", "retained", "active"])
def test_interrupted_first_explicit_find_does_not_publish_partial_evidence(tmp_path, target):
    root = tmp_path
    photogrammetry_search_project(root)
    history = operation_history_path(root)
    active = face_acquisition_path(root, "placed")
    events = []

    def fail_before_replace(_source, path):
        if path == active:
            role = "active"
        elif path.parent == active.parent and path.name.startswith("acquisition-confirmed-"):
            role = "confirmed"
        elif path.parent == active.parent and path.name.startswith("acquisition-"):
            role = "retained"
        elif path.parent == active.parent / "picks" and path.suffix == ".npy":
            role = "points"
        else:
            return
        events.append(role)
        if role == target:
            assert history.is_file()
            if target in ("retained", "active"):
                assert any(active.parent.glob("acquisition-confirmed-*.json"))
            if target == "active":
                assert any(path for path in active.parent.glob("acquisition-*.json")
                           if not path.name.startswith("acquisition-confirmed-"))
            raise OSError(f"stop before {target}")

    with track_publications(fail_before_replace):
        with pytest.raises(OSError, match=f"stop before {target}"):
            find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    assert events[-1] == target
    assert not history.exists() and not active.exists() and not (root / PROJECT_UPDATE_DIR).exists()
    assert not list(active.parent.glob("acquisition-*.json"))
    assert not list((active.parent / "picks").glob("*.npy"))


def test_normal_measure_refuses_a_change_to_the_common_record_before_save(acquired_project):
    root, found, active, cached = acquired_project
    run_survey(root)
    saved = result_path(root, found.solution)
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    evidence = confirmed.read_bytes()
    before = tuple(path.read_bytes() for path in (saved, active, cached))
    injected = []

    def alter_before_publication(_source, target):
        if target == saved and not injected:
            injected.append(target)
            confirmed.write_bytes(evidence + b"\n")

    with track_publications(alter_before_publication):
        with pytest.raises(InvalidMeasurement, match="changed during Measure"):
            run_survey(root)

    assert injected == [saved]
    assert tuple(path.read_bytes() for path in (saved, active, cached)) == before
    assert not load_active_survey(root).is_current
    assert load_face_acquisition(root, found.solution).faces["top"].sources


def test_distinct_candidates_are_kept_with_their_indexes_on_reselection(acquired_project):
    root, found, active, cached = acquired_project
    accepted = found.faces["top"]
    original_candidate = accepted.candidates
    original_source = original_candidate.sources[0]
    revised_region = np.array([1, 3], dtype=np.int64)
    candidate = replace(original_candidate, sources=(replace(original_source, region=revised_region),))
    save_face_acquisition(root, replace(found, faces={**found.faces, "top": replace(accepted, candidates=candidate)}))
    active_record = read_record(active, FACE_ACQUISITION)
    retained_record = read_record(cached, FACE_ACQUISITION)
    assert active_record["body"]["confirmed_sha256"] == retained_record["body"]["confirmed_sha256"]
    assert active_record["body"]["candidates"] != retained_record["body"]["candidates"]
    keys = {"top": original_candidate.key}
    current = load_face_candidates(root, found.solution, keys)
    retained = load_face_candidates(root, found.solution, keys, result_key=found.result_key)
    np.testing.assert_array_equal(current["top"].sources[0].region, revised_region)
    np.testing.assert_array_equal(retained["top"].sources[0].region, original_source.region)
    assert len(original_source.region) > len(revised_region)
    candidate_only = active.parent / active_record["body"]["candidates"]["top"]["sources"][0]["region"]["file"]
    assert candidate_only.is_file()
    candidate_only.unlink()
    with pytest.raises(ValueError, match="region .* is missing"):
        load_face_candidates(root, found.solution, keys)
    run_survey(root)
    assert load_active_survey(root).is_current and load_active_survey(root).face("top").sources
    history = read_operation_history(root)
    first_find = next(step for step in history.operations if step.kind == FIND_ACTION)
    historical = preview_measure_action(root, history.history_version, first_find.identity)
    assert not historical.limitation and historical.record.face("top").sources

    edit_objects(root, "new face", None, "Second face", workspace="measure")
    latest = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    assert latest.result_key != found.result_key
    history = read_operation_history(root)
    latest_find = [step for step in history.operations if step.kind == FIND_ACTION][-1]
    selected = change_measure_action(root, history.history_version, latest_find.identity,
                                     TimelineCommand.SUPPRESS, {"suppressed": True})
    assert selected.record.is_current
    assert active.read_bytes() == cached.read_bytes()
    np.testing.assert_array_equal(load_face_candidates(root, found.solution, keys)["top"].sources[0].region,
                                  original_source.region)


def _suppress_latest_find(root):
    history = read_operation_history(root)
    find = [step for step in history.operations if step.kind == FIND_ACTION][-1]
    return change_measure_action(root, history.history_version, find.identity, TimelineCommand.SUPPRESS,
                                 {"suppressed": True})


def _record_bytes(paths):
    return tuple(path.read_bytes() if path.is_file() else None for path in paths)


@pytest.mark.parametrize("switch", ["suppress", "replace"])
def test_undo_requires_the_previous_finds_confirmed_points(acquired_project, switch):
    root, found, active, _ = acquired_project
    proof = confirmed_acquisition_path(root, found.solution, found.result_key)
    assert found.faces["top"].scans == ("first", "second")
    history = operation_history_path(root)
    measurement = result_path(root, found.solution)
    paths = (active, history, measurement)
    if switch == "replace":
        edit_objects(root, "new face", None, "Other face", workspace="measure")
    run_survey(root)
    before = _record_bytes(paths)
    with capture_project_edit(root) as edit:
        if switch == "suppress":
            _suppress_latest_find(root)
            assert not active.exists()
        else:
            newer = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
            assert newer.result_key != found.result_key and newer.faces["top"].sources
            run_survey(root)
            assert load_face_acquisition(root, found.solution).result_key == newer.result_key
    after = _record_bytes(paths)
    assert all(old != new for old, new in zip(before, after))
    common = read_record(proof, CONFIRMED_ACQUISITION)
    source = common["body"]["faces"]["top"]["sources"][0]
    point_file = active.parent / source["region"]["file"]
    assert point_file.is_file()
    original = proof.read_bytes(), point_file.read_bytes()

    proof.unlink()
    attempts = []
    with track_publications(lambda _source, target: attempts.append(target)):
        with pytest.raises(InvalidRecord, match="confirmed contents .* are missing"):
            edit.restore_records(undo=True)
    assert not attempts and _record_bytes(paths) == after

    common["body"]["faces"]["top"]["sources"] = []
    write_record(proof, CONFIRMED_ACQUISITION, common["body"], root=root)
    with track_publications(lambda _source, target: attempts.append(target)):
        with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
            edit.restore_records(undo=True)
    assert not attempts and _record_bytes(paths) == after

    proof.write_bytes(original[0])
    point_file.unlink()
    with track_publications(lambda _source, target: attempts.append(target)):
        with pytest.raises(ValueError, match="the pick's region .* is missing"):
            edit.restore_records(undo=True)
    assert not attempts and _record_bytes(paths) == after

    np.save(point_file, np.array(7, dtype=np.int64))
    with track_publications(lambda _source, target: attempts.append(target)):
        with pytest.raises(ValueError, match="a pick's region is vertex numbers"):
            edit.restore_records(undo=True)
    assert not attempts and _record_bytes(paths) == after

    point_file.write_bytes(original[1])
    edit.restore_records(undo=True)
    assert _record_bytes(paths) == before and load_active_survey(root).is_current
    assert load_face_acquisition(root, found.solution).faces["top"].scans == ("first", "second")
    proof.unlink()
    edit.restore_records(undo=False)
    assert _record_bytes(paths) == after and not proof.exists()


def test_undo_does_not_require_retained_index_or_candidate_points(acquired_project):
    root, found, active, cached = acquired_project
    top = found.faces["top"]
    candidate = top.candidates
    alternative = replace(candidate.sources[0], region=np.array([1, 3], dtype=np.int64))
    top = replace(top, candidates=replace(candidate, sources=(alternative,)))
    save_face_acquisition(root, replace(found, faces={**found.faces, "top": top}))
    pointer = read_record(active, FACE_ACQUISITION)["body"]
    candidate_path = active.parent / pointer["candidates"]["top"]["sources"][0]["region"]["file"]
    run_survey(root)
    paths = (active, operation_history_path(root), result_path(root, found.solution))
    before = _record_bytes(paths)
    with capture_project_edit(root) as edit:
        _suppress_latest_find(root)
    assert not active.exists()
    cached.unlink()
    candidate_path.unlink()

    edit.restore_records(undo=True)

    assert _record_bytes(paths) == before and load_active_survey(root).is_current
    assert load_face_acquisition(root, found.solution).faces["top"].scans == ("first", "second")
    assert not cached.exists() and not candidate_path.exists()


def test_new_find_does_not_load_the_previous_keys_confirmed_record(acquired_project):
    root, found, _, _ = acquired_project
    edit_objects(root, "new face", None, "Other face", workspace="measure")
    proof = confirmed_acquisition_path(root, found.solution, found.result_key)
    proof.unlink()

    newer = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(root)

    assert newer.result_key != found.result_key and newer.faces["top"].sources
    assert load_active_survey(root).is_current and not proof.exists()


def test_several_publications_restore_only_the_first_and_last_selection(acquired_project):
    root, first, active, _ = acquired_project
    edit_objects(root, "new face", None, "Second face", workspace="measure")
    middle = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    edit_objects(root, "new face", None, "Third face", workspace="measure")
    last = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    assert len({first.result_key, middle.result_key, last.result_key}) == 3
    assert all(acquisition.faces["top"].sources for acquisition in (first, middle, last))
    adopt_cached_face_acquisition(root, first.solution, first.result_key)
    before = active.read_bytes()
    with capture_project_edit(root) as edit:
        for chosen in (middle, last):
            with project_update(root, (active,)):
                adopt_cached_face_acquisition(root, chosen.solution, chosen.result_key)
    after = active.read_bytes()
    assert after != before
    confirmed_acquisition_path(root, middle.solution, middle.result_key).unlink()

    edit.restore_records(undo=True)
    assert active.read_bytes() == before
    assert load_face_acquisition(root, first.solution).result_key == first.result_key
    edit.restore_records(undo=False)
    assert active.read_bytes() == after
    assert load_face_acquisition(root, last.solution).result_key == last.result_key
