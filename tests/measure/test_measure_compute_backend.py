"""Use a Measure job's captured device only for its new plane fits."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import sys
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core import array_backend, plane_geometry, plane_ransac, residual_maps
from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition
from cloudet.data.files import json_digest
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, objects_version, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.find_history import find_action_at
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.rules import RuleValues
from cloudet.gui.common.work_sequence import CancellableStep, WorkSequence
from cloudet.gui.measure.face_details import DisplayedFit, FaceDetails
from cloudet.gui.measure.face_search import FaceSearch
from cloudet.gui.measure.inspection_view import InspectionView, _InspectionInputs
from cloudet.gui.measure.timeline_view import TimelineView
from cloudet.gui.window import ProjectWindow
from cloudet.measure import find_faces as find_module, inspection
from cloudet.measure.compute_backend import measure_compute_backend, with_measure_compute_backend
from cloudet.measure.history.changes import retarget_measure_action
from cloudet.measure.inspection_edits import fit_in_region
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces import coarse_face_search
from tests.support.survey_testbed import fixed_adjustment, photogrammetry_search_project, placed_scan_project


@pytest.fixture
def fit_contexts(monkeypatch):
    monkeypatch.delenv("CLOUDET_COMPUTE_BACKEND", raising=False)
    monkeypatch.setattr(array_backend, "cupy_available", lambda: True)
    monkeypatch.setattr(plane_ransac, "cupy_available", lambda: False)
    calls = []

    def record_context(backend, *, n_points):
        frame = sys._getframe(1)
        caller = frame.f_back.f_code.co_name if frame.f_code.co_name == "fit_plane_lsq" else frame.f_code.co_name
        selection = array_backend.resolve_compute_backend(backend, n_points=n_points)
        if caller in {"fit_block_plane", "fit_photo_plane", "residual_uv_map"}:
            calls.append((caller, n_points, backend, selection))
        # Exercise the actual device selection and run the fit on the test host.
        return array_backend.ArrayContext("numpy")

    monkeypatch.setattr(plane_geometry, "get_context", record_context)
    monkeypatch.setattr(residual_maps, "get_context", record_context)
    return calls


def _job(cancelled=False):
    return SimpleNamespace(cancelled=lambda: cancelled, report_progress=lambda *_: None)


def _find_work(root, preferences):
    view = SimpleNamespace(window=SimpleNamespace(
        preferences=preferences, edit_history=SimpleNamespace(run_job=lambda _root, calculate, job: calculate(job)),
    ), found=SimpleNamespace(emit=lambda *_: None), fitting=SimpleNamespace(emit=lambda *_: None))
    return FaceSearch._search(view, SimpleNamespace(selection=(root,)))


def test_find_measures_on_its_device_and_preview_uses_its_own(tmp_path, fit_contexts):
    photogrammetry_search_project(tmp_path)
    preferences = SimpleNamespace(compute_backend="numpy")
    work = _find_work(tmp_path, preferences)
    preferences.compute_backend = "auto"
    acquisition, measured_solution = work(_job())
    assert measured_solution == "placed"
    assert acquisition.faces["top"].scans == ("first", "second")
    assert fit_contexts == [("fit_block_plane", 40400, "numpy", "numpy")] * 2 + [
        ("fit_photo_plane", 4, "numpy", "numpy"),
    ]
    recorded = load_active_survey(tmp_path)
    assert recorded.is_current and recorded.face("top").plane is not None
    paths = (face_acquisition_path(tmp_path, "placed"), operation_history_path(tmp_path))
    before = tuple(path.read_bytes() for path in paths)
    history = read_operation_history(tmp_path)
    action = find_action_at(history, "placed")
    assert action.values["detection"]["compute_backend"] == "numpy"

    fit_contexts.clear()
    preferences.compute_backend = "cupy"
    timeline = SimpleNamespace(window=SimpleNamespace(preferences=preferences))
    request = SimpleNamespace(root=tmp_path, version=history.history_version, operation=action.identity)
    preview = TimelineView._preview_work(timeline, request)
    preferences.compute_backend = "numpy"
    assert json_digest(preview(_job()).record.body) == json_digest(recorded.body)
    assert fit_contexts == [("fit_block_plane", 40400, "cupy", "cupy")] * 2 + [
        ("fit_photo_plane", 4, "cupy", "cupy"),
    ]
    assert tuple(path.read_bytes() for path in paths) == before

    fit_contexts.clear()
    run_survey(tmp_path)
    assert load_active_survey(tmp_path).body == recorded.body
    assert fit_contexts == [("fit_block_plane", 40400, "auto", "cupy")] * 2 + [
        ("fit_photo_plane", 4, "auto", "numpy"),
    ]
    saved = load_face_acquisition(tmp_path, "placed")
    for original, retained in zip(acquisition.faces["top"].sources, saved.faces["top"].sources):
        np.testing.assert_array_equal(retained.region, original.region)


def test_history_edit_preserves_extraction_device_and_refits_on_current_device(tmp_path, fit_contexts, monkeypatch):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.unassigned.append(Face("unused", "No photo points"))
    save_objects(tmp_path, objects)
    preferences = SimpleNamespace(compute_backend="numpy")
    original, _ = _find_work(tmp_path, preferences)(_job())
    history = read_operation_history(tmp_path)
    action = find_action_at(history, "placed")
    assert tuple(action.targets) == ("top", "unused")

    find_devices = []
    pick_face = coarse_face_search.pick_face

    def trace_pick(points, indices, point, direction, up, detection, **options):
        find_devices.append(detection.compute_backend)
        return pick_face(points, indices, point, direction, up, detection, **options)

    monkeypatch.setattr(coarse_face_search, "pick_face", trace_pick)
    monkeypatch.setattr(find_module, "load_face_candidates", lambda *_args, **_kwargs: {})
    fit_contexts.clear()
    edit = partial(retarget_measure_action, tmp_path, history.history_version, action.identity, ("find",), ("top",))
    assert with_measure_compute_backend("cupy", edit)() is not None
    assert find_devices == ["numpy"] * 4
    assert fit_contexts == [("fit_block_plane", 40400, "cupy", "cupy")] * 2 + [
        ("fit_photo_plane", 4, "cupy", "cupy"),
    ]
    record = load_active_survey(tmp_path)
    assert record.is_current and record.face("top").plane is not None
    revised = find_action_at(read_operation_history(tmp_path), "placed")
    assert tuple(revised.targets) == ("top",) and revised.values["detection"]["compute_backend"] == "numpy"
    current = load_face_acquisition(tmp_path, "placed")
    for before, after in zip(original.faces["top"].sources, current.faces["top"].sources, strict=True):
        np.testing.assert_array_equal(after.region, before.region)


@pytest.fixture
def picked_face(tmp_path):
    points = placed_scan_project(tmp_path)
    face = Face("top", "Top", sources=[Source("pick", "first", region=np.arange(len(points["first"])))])
    save_objects(tmp_path, Objects(unassigned=[face]))
    return tmp_path


def test_switch_fits_new_adjustment_and_reuses_current_result(picked_face, fit_contexts, monkeypatch):
    root = picked_face
    previous = run_survey(root).measurement.solution.identity
    fixed_adjustment(root, "other", translations={"first": (0., 0., .1), "second": (0., 0., .1)})
    preferences = SimpleNamespace(compute_backend="numpy")
    details = SimpleNamespace(window=SimpleNamespace(preferences=preferences))
    request = SimpleNamespace(selection=(root, "other", previous, "", None))
    fit_contexts.clear()
    work = FaceDetails._recalculate(details, request)
    preferences.compute_backend = "auto"
    record = work(_job()).record
    assert record.is_current and record.solution.identity == "other"
    assert fit_contexts == [("fit_block_plane", 40401, "numpy", "numpy")]

    fit_contexts.clear()
    preferences.compute_backend = "cupy"
    monkeypatch.setattr(array_backend, "cupy_available", lambda: pytest.fail("unexpected device availability check"))
    assert FaceDetails._recalculate(details, request)(_job()).record == record
    assert not fit_contexts


def test_inspection_fits_and_display_residuals_use_their_job_device(picked_face, fit_contexts, monkeypatch):
    root = picked_face
    run_survey(root)
    record = load_active_survey(root)
    patch = SimpleNamespace(contains=lambda uv: uv[:, 0] > 0)
    monkeypatch.setattr(inspection, "residual_patches", lambda *_: (patch,))
    preferences = SimpleNamespace(compute_backend="numpy")
    view = SimpleNamespace(window=SimpleNamespace(preferences=preferences))
    displayed = DisplayedFit(record)
    inputs = _InspectionInputs(displayed.record, RuleValues(inspect_opening_mm=1.), objects_version(root),
                               displayed.catalogue)
    request = SimpleNamespace(selection=(root, inputs, displayed))
    work = InspectionView._calculate(view, request)
    preferences.compute_backend = "auto"
    fit_contexts.clear()

    assert work(_job(cancelled=True)).issues == ()
    assert not fit_contexts and measure_compute_backend() == "auto"
    result = work(_job())
    assert result.issues[0].patch is patch
    assert fit_contexts[0] == ("residual_uv_map", 40401, "numpy", "numpy")
    assert len(fit_contexts) == 3
    assert all(kind == "fit_block_plane" and count >= 10_000 and backend == selection == "numpy"
               for kind, count, backend, selection in fit_contexts[1:])

    fit_contexts.clear()
    preferences.compute_backend = "numpy"
    map_request = SimpleNamespace(selection=(root, displayed, "top"))
    read_map = FaceDetails._map_work(view, map_request)
    preferences.compute_backend = "auto"
    plotted = read_map(_job()).residuals
    default = FaceDetails._map_work(view, map_request)(_job()).residuals
    assert fit_contexts == [("residual_uv_map", 40401, "numpy", "numpy"),
                            ("residual_uv_map", 40401, "auto", "cupy")]
    np.testing.assert_array_equal(plotted.mean_mm, default.mean_mm)
    np.testing.assert_array_equal(plotted.point_residuals_mm, default.point_residuals_mm)
    np.testing.assert_array_equal(plotted.u_edges_mm, default.u_edges_mm)
    np.testing.assert_array_equal(plotted.v_edges_mm, default.v_edges_mm)
    np.testing.assert_array_equal(plotted.scan_points[0].xyz, default.scan_points[0].xyz)
    assert load_active_survey(root) == record


def test_measure_steps_capture_device_for_ordinary_and_cancellable_work(picked_face, fit_contexts):
    root = picked_face
    run_survey(root)
    record = load_active_survey(root)
    preferences = SimpleNamespace(compute_backend="numpy")
    launch_options = {}
    window = SimpleNamespace(preferences=preferences, guard=lambda *_: None,
                             edit_history=SimpleNamespace(steps=lambda steps: steps),
                             job_queue=SimpleNamespace(sequence=SimpleNamespace(
                                 start=lambda *_args, **options: launch_options.update(options),
                             )))
    ProjectWindow.run_steps(window, "Refit selected region", iter(()), workspace="measure", snapshot=lambda: ())
    preferences.compute_backend = "auto"
    results = []

    def launch(calculate, _done):
        results.append(calculate(_job()))
        return object()

    runner = SimpleNamespace(_sequence=SimpleNamespace(wrap_calculation=launch_options["wrap_calculation"]),
                             _launch=launch, _computed=None, _stop_button=None)
    WorkSequence._start_step(runner, CancellableStep("Read geometry", lambda job: measure_compute_backend()))
    fit_contexts.clear()
    edit = partial(fit_in_region, root, "top", record, lambda uv: uv[:, 0] >= 0,
                   expected_version=objects_version(root))
    WorkSequence._start_step(runner, edit)
    assert results[0] == "numpy" and results[1].requires_fit
    assert len(fit_contexts) == 1
    assert fit_contexts[0][1] >= 10_000 and fit_contexts[0][2:] == ("numpy", "numpy")
    assert measure_compute_backend() == "auto"
    ProjectWindow.run_steps(window, "Unrelated job", iter(()), workspace="register", snapshot=lambda: ())
    assert launch_options["wrap_calculation"] is None


def test_measure_job_devices_are_thread_local_and_restore_after_nested_errors():
    concurrent = Barrier(2, timeout=5)

    def outer(backend, inner):
        assert measure_compute_backend() == backend
        concurrent.wait()
        assert measure_compute_backend() == backend

        def fail():
            assert measure_compute_backend() == inner
            raise ValueError("fit failed")

        with pytest.raises(ValueError, match="fit failed"):
            with_measure_compute_backend(inner, fail)()
        return measure_compute_backend()

    def job(selected, nested):
        assert with_measure_compute_backend(selected, outer)(selected, nested) == selected
        return measure_compute_backend()

    with ThreadPoolExecutor(max_workers=2) as pool:
        cpu = pool.submit(job, "numpy", "cupy")
        gpu = pool.submit(job, "cupy", "numpy")
        assert cpu.result() == gpu.result() == "auto"
    assert measure_compute_backend() == "auto"
