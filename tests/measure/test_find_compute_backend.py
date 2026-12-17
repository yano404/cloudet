"""Find keeps execution choices separate from the measured face's input evidence."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core import plane_ransac
from cloudet.data.face_acquisition import face_acquisition_path, load_face_candidates
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.find_history import find_action_at, find_result_key
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.scans import load_scans, save_scans
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.gui.measure import face_search
from cloudet.measure import find_faces as find_module
from cloudet.measure.face_guides import read_face_guides
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_switched_survey
from cloudet.surfaces import coarse_face_search
from tests.support.survey_testbed import photogrammetry_search_project
from tests.support.project_records import save_operation_history


def test_find_job_captures_compute_preference_before_running(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(face_search, "find_faces", lambda _root, **settings: calls.append(settings["compute_backend"]))
    preferences = SimpleNamespace(compute_backend="numpy")
    view = SimpleNamespace(window=SimpleNamespace(
        preferences=preferences, edit_history=SimpleNamespace(run_job=lambda _root, work, job: work(job)),
    ), found=SimpleNamespace(emit=lambda *_: None))
    request = SimpleNamespace(selection=(tmp_path,))
    job = SimpleNamespace(cancelled=lambda: False, report_progress=lambda *_: None)
    work = face_search.FaceSearch._search(view, request)
    preferences.compute_backend = "cupy"

    work(job)

    assert calls == ["numpy"]


@pytest.fixture
def search_project(tmp_path, monkeypatch):
    photogrammetry_search_project(tmp_path)
    monkeypatch.setenv("CLOUDET_COMPUTE_BACKEND", "numpy")
    monkeypatch.setattr(coarse_face_search, "MAX_SAMPLE_POINTS", 16000)
    monkeypatch.setattr(plane_ransac, "cupy_available", lambda: False)
    return tmp_path


def _find(root, *, reuse=False, compute_backend="auto"):
    return find_module.find_faces(root, cancelled=lambda: False, progress=lambda *_: None,
                                  reuse=reuse, compute_backend=compute_backend)


def _revision(root, action, acquisition):
    return find_module.revise_find(root, action, load_objects(root), ("top",), evidence_key=acquisition.result_key,
                                  cancelled=lambda: False).acquisition


@pytest.mark.parametrize("backend, sampler", [("auto", "seeded"), ("numpy", "seeded_cpu"), ("cupy", "seeded")])
def test_find_executes_and_replays_the_recorded_device(search_project, monkeypatch, backend, sampler):
    root = search_project
    calls = []
    resolutions = []
    original_pick = coarse_face_search.pick_face

    def resolve(request):
        resolutions.append(request)
        return request

    def capture_pick(points, rows, point, direction, up, detection, **options):
        calls.append((len(points), detection.compute_backend, detection.ransac_backend))
        if detection.compute_backend == "cupy":
            detection = detection.on_device("numpy")  # Exercise the GPU selection with CPU scoring.
        return original_pick(points, rows, point, direction, up, detection, **options)

    monkeypatch.setattr(find_module, "resolve_compute_backend", resolve)
    monkeypatch.setattr(coarse_face_search, "pick_face", capture_pick)
    if backend == "numpy":
        # The original seeded route would try GPU if availability was reported.
        monkeypatch.setattr(plane_ransac, "cupy_available", lambda: True)
        monkeypatch.setattr(plane_ransac, "get_context", lambda *_args, **_kwargs: pytest.fail("unexpected GPU selector"))

    acquisition = _find(root, compute_backend=backend)
    face = acquisition.faces["top"]
    assert face.scans == ("first", "second")
    assert face.inputs["plane_detection"]["compute_backend"] == "auto"
    assert {count for count, _, _ in calls} == {13467, 40401}
    assert {(compute, ransac) for _, compute, ransac in calls} == {(backend, sampler)}
    assert resolutions == ([] if backend == "auto" else [backend])
    action = find_action_at(read_operation_history(root), "placed")
    assert action.values["detection"]["compute_backend"] == backend
    assert action.values["detection"]["ransac_backend"] == "seeded"
    assert find_result_key(action) == acquisition.result_key
    saved = read_face_guides(root).acquired.faces["top"]
    assert saved.scans == face.scans and not saved.stale
    path = face_acquisition_path(root, "placed")
    history = operation_history_path(root)
    before = (path.read_bytes(), history.read_bytes())

    calls.clear()
    resolutions.clear()

    def unavailable(request):
        raise ImportError(f"{request} unavailable on this machine")

    monkeypatch.setattr(find_module, "resolve_compute_backend", unavailable)
    refitted = refit_switched_survey(root, "placed")
    assert refitted.record.is_current and refitted.record.face("top").plane is not None
    assert _find(root, reuse=True).result_key == acquisition.result_key
    assert _revision(root, action, acquisition).result_key == acquisition.result_key
    assert not calls and not resolutions
    assert load_active_survey(root).is_current
    assert (path.read_bytes(), history.read_bytes()) == before

    monkeypatch.setattr(find_module, "load_face_candidates", lambda *_args, **_kw: {})
    if backend == "cupy":
        with pytest.raises(ImportError, match="cupy unavailable"):
            _revision(root, action, acquisition)
        assert not calls
    else:
        monkeypatch.setattr(find_module, "resolve_compute_backend", resolve)
        recalculated = _revision(root, action, acquisition)
        assert recalculated.result_key == acquisition.result_key
        assert recalculated.faces["top"].candidates.key == face.candidates.key
        assert {(compute, ransac) for _, compute, ransac in calls} == {(backend, sampler)}
        for old, new in zip(face.sources, recalculated.faces["top"].sources):
            np.testing.assert_array_equal(new.region, old.region)
    assert (path.read_bytes(), history.read_bytes()) == before


def test_different_devices_do_not_reuse_each_others_candidates(search_project, monkeypatch):
    project = search_project
    original = _find(project)
    cpu = _find(project, compute_backend="numpy")
    monkeypatch.setattr(find_module, "resolve_compute_backend", lambda _: "cupy")
    original_pick = coarse_face_search.pick_face

    def simulate_gpu(points, rows, point, direction, up, detection, **options):
        assert detection.compute_backend == "cupy"
        return original_pick(points, rows, point, direction, up, detection.on_device("numpy"), **options)

    monkeypatch.setattr(coarse_face_search, "pick_face", simulate_gpu)
    gpu = _find(project, compute_backend="cupy")
    results = (original, cpu, gpu)
    keys = [acquisition.faces["top"].candidates.key for acquisition in results]
    assert len(set(keys)) == len({acquisition.result_key for acquisition in results}) == 3
    assert all(acquisition.faces["top"].inputs == original.faces["top"].inputs for acquisition in results)
    assert load_face_candidates(project, "placed", {"top": keys[1]}, result_key=cpu.result_key).keys() == {"top"}
    assert not load_face_candidates(project, "placed", {"top": keys[2]}, result_key=cpu.result_key)


def test_no_placed_scan_does_not_require_the_recorded_gpu(search_project, monkeypatch):
    root = search_project
    scans = load_scans(root)
    save_scans(root, replace(scans, scans=[replace(scan, enabled=False) for scan in scans.scans]))
    resolutions = []

    def available(request):
        resolutions.append(request)
        return request

    def unavailable(request):
        raise ImportError(f"{request} unavailable on this machine")

    monkeypatch.setattr(find_module, "resolve_compute_backend", available)
    acquired = _find(root, compute_backend="cupy")
    assert not acquired.faces["top"].scans
    action = find_action_at(read_operation_history(root), "placed")
    assert action.values["detection"]["compute_backend"] == "cupy"
    path = face_acquisition_path(root, "placed")
    history = operation_history_path(root)
    before = (path.read_bytes(), history.read_bytes())

    monkeypatch.setattr(find_module, "resolve_compute_backend", unavailable)
    assert _find(root, reuse=True).result_key == acquired.result_key
    monkeypatch.setattr(find_module, "load_face_candidates", lambda *_args, **_kwargs: {})
    revised = _revision(root, action, acquired)
    assert revised.result_key == acquired.result_key
    assert not revised.faces["top"].scans
    assert not resolutions
    assert (path.read_bytes(), history.read_bytes()) == before


@pytest.mark.parametrize("route", ["initial", "reuse", "revise"])
def test_find_refuses_unknown_device_before_changing_records(search_project, monkeypatch, route):
    root = search_project
    scans = load_scans(root)
    save_scans(root, replace(scans, scans=[replace(scan, enabled=False) for scan in scans.scans]))
    monkeypatch.setattr(find_module, "resolve_compute_backend", lambda _: pytest.fail("unexpected hardware check"))
    acquired = _find(root, compute_backend="cupy")
    assert not acquired.faces["top"].scans
    assert _find(root, reuse=True).result_key == acquired.result_key

    history = read_operation_history(root)
    action = find_action_at(history, "placed")
    if route != "initial":
        detection = {**action.values["detection"], "compute_backend": "unknown"}
        action = replace(action, values={**action.values, "detection": detection})
        if route == "reuse":
            save_operation_history(root, history.replacing(action.identity, action), expected_version=history.history_version)
    files = (face_acquisition_path(root, "placed"), operation_history_path(root))
    before = tuple(file.read_bytes() for file in files)

    with pytest.raises(InvalidMeasurement, match="Unknown Find compute backend 'unknown'"):
        if route == "initial":
            _find(root, compute_backend="unknown")
        elif route == "reuse":
            _find(root, reuse=True)
        else:
            _revision(root, action, acquired)
    assert tuple(file.read_bytes() for file in files) == before
