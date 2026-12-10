"""Map requests, failures and retained axes in the actual Mark workspace."""

from dataclasses import replace
from threading import Event, get_ident

import numpy as np
import pytest

from cloudet.gui.mark import face_map_cache
from mark_face_testbed import STICKERS, make_face, sticker_face


pytestmark = pytest.mark.rendering


def test_map_generation_does_not_run_in_the_selection_event(make_face, monkeypatch):
    ui_thread = get_ident()
    workers = []
    calculate = face_map_cache.plane_uv_data

    def observe(*args, **kwargs):
        workers.append(get_ident())
        return calculate(*args, **kwargs)

    monkeypatch.setattr(face_map_cache, "plane_uv_data", observe)
    make_face(sticker_face([]))
    assert len(workers) == 1
    assert workers[0] != ui_thread


def test_unchanged_face_reuses_the_map(make_face, monkeypatch):
    calls = []
    calculate = face_map_cache.plane_uv_data

    def observe(*args, **kwargs):
        calls.append(True)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(face_map_cache, "plane_uv_data", observe)
    trial = make_face(sticker_face([]))
    original = trial.mark.uv_panel.data["uv"]
    trial.choose_group()
    trial.choose_plane(0)
    trial.wait_for_map()
    assert trial.mark.uv_panel.data["uv"] is original
    assert calls == [True]


def test_a_failed_map_is_reported_once_for_the_same_inputs(make_face, qtbot, monkeypatch, ui_errors):
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("test map failure")

    monkeypatch.setattr(face_map_cache, "plane_uv_data", fail)
    trial = make_face(sticker_face([]), wait=False)
    qtbot.waitUntil(lambda: "Residual map failed" in trial.view.uv_meta_label.text())
    assert str(ui_errors.expect("residual map", RuntimeError)) == "test map failure"
    trial.choose_group()
    trial.choose_plane(0)
    assert "Residual map failed" in trial.view.uv_meta_label.text()
    assert calls == [True]


def test_map_band_includes_points_above_the_plane_inliers(make_face):
    trial = make_face(sticker_face([(-25., -20., 0.31)]))
    data = trial.mark.uv_panel.data["uv"]
    assert data["map_band_mm"] >= 0.31
    assert float(np.nanmax(np.abs(data["mean"]))) == pytest.approx(0.31, abs=0.08)


@pytest.fixture
def hold_region(monkeypatch):
    started, release = Event(), Event()
    requests = []
    region_request = face_map_cache.FaceMapCache.region_request

    def hold(cache, *args):
        compute = region_request(cache, *args)
        requests.append(True)

        def read():
            started.set()
            assert release.wait(10), "test did not release the region calculation"
            return compute()

        return read

    monkeypatch.setattr(face_map_cache.FaceMapCache, "region_request", hold)
    yield started, release, requests
    release.set()


def test_region_shows_calculation_until_points_arrive(make_face, qtbot, hold_region):
    trial = make_face(sticker_face([]))
    started, release, _ = hold_region
    try:
        trial.view.apply_map_region(-10., 10., -10., 10.)
        qtbot.waitUntil(started.is_set)
        assert "counting points" in trial.view.controls.region_hint.text()
        assert trial.mark.uv_panel.data["hist"] is None
    finally:
        release.set()
    qtbot.waitUntil(lambda: trial.view.region_indices() is not None)
    assert len(trial.view.region_indices()) > 0


def test_fit_waits_for_the_requested_region_points(make_face, qtbot, hold_region):
    trial = make_face(sticker_face())
    started, release, requests = hold_region
    trial.select_region(STICKERS[0])
    try:
        qtbot.waitUntil(started.is_set)
        trial.view.fit_region_btn.click()
        assert trial.view.region_fit_pending
    finally:
        release.set()
    trial.ready()
    assert len(trial.circles) == 1
    assert requests == [True]


def test_display_range_changes_the_histogram_threshold(make_face, qtbot):
    trial = make_face(sticker_face([]))
    trial.view.display.range_um.setValue(200.)
    qtbot.waitUntil(lambda: trial.view.has_current_map
                    and trial.mark.uv_panel.data["hist"]["threshold_mm"] == pytest.approx(0.2))
    assert trial.mark.uv_panel.data["uv"]["vlim_mm"] == pytest.approx(0.2)


def test_map_ignores_region_input_while_the_new_map_is_pending(make_face, qtbot, monkeypatch):
    trial = make_face(sticker_face([]))
    calculate = face_map_cache.plane_uv_data
    started, release = Event(), Event()

    def wait_for_release(*args, **kwargs):
        started.set()
        assert release.wait(10), "test did not release the map calculation"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(face_map_cache, "plane_uv_data", wait_for_release)
    trial.view.display.range_um.setValue(200.)
    try:
        qtbot.waitUntil(started.is_set)
        trial.view.apply_map_region(-5., 5., -5., 5.)
        assert trial.view.region_bounds is None
    finally:
        release.set()
    trial.wait_for_map()


def test_map_waiting_for_new_inputs_rejects_clicks(make_face):
    trial = make_face(sticker_face([]))
    trial.view.uv_fit_circle_btn.click()
    trial.view.display.range_um.setValue(200.)
    assert not trial.view.click_map(0., 0.)
    assert not trial.circles
    trial.wait_for_map()


def test_without_points_the_map_asks_to_open_the_scan(make_face, qtbot):
    trial = make_face(sticker_face([]))
    trial.mark.state.replace_cloud()
    trial.choose_group()
    trial.choose_plane(0)
    qtbot.waitUntil(lambda: "Open the scan's cloud" in trial.view.uv_meta_label.text())
    assert not trial.view.has_current_map


def _refit_off_center(trial):
    trial.view.apply_map_region(5., 25., -40., 40.)
    trial.view.uv_refit_btn.click()
    trial.ready()
    trial.wait_for_map()
    plane = trial.mark.uv_panel.data["plane_entry"]
    assert "selection_refit" in plane["reasons"]
    return plane


def test_refitted_plane_keeps_the_selection_coordinates(make_face):
    trial = make_face(sticker_face([]))
    before = trial.coordinates((12., -4., 0.))
    _refit_off_center(trial)
    np.testing.assert_allclose(trial.coordinates((12., -4., 0.)), before, atol=0.01)


def test_retry_of_a_failed_map_keeps_the_refit_axes(make_face, qtbot, monkeypatch, ui_errors):
    trial = make_face(sticker_face([]))
    plane = _refit_off_center(trial)
    prior = trial.mark.edits.aux_peek(plane)["uv_basis"]

    def unavailable(*args, **kwargs):
        raise RuntimeError("test retry")

    with monkeypatch.context() as patch:
        patch.setattr(face_map_cache, "plane_uv_data", unavailable)
        trial.view.display.range_um.setValue(200.)
        qtbot.waitUntil(lambda: "test retry" in trial.messages[-1])
        ui_errors.expect(kind=RuntimeError)
    trial.view.request_display()
    trial.wait_for_map()

    current = trial.mark.edits.aux_peek(plane)["uv_basis"]
    for name in ("u", "v", "center"):
        np.testing.assert_allclose(current[name], prior[name], atol=1e-3)


@pytest.mark.parametrize("input_name", ["bin", "range", "band", "backend", "cloud", "indices"])
def test_map_key_changes_with_each_input(make_face, input_name):
    trial = make_face(sticker_face([]))
    group = trial.group
    plane = trial.planes[0]
    cache = trial.view.cache
    key = cache.key(group, plane)
    mark = trial.mark
    if input_name == "bin":
        editor = trial.view.display.bin_mm
        editor.setValue(editor.value() * 2)
        trial.view.display.commit_bin()
    elif input_name == "range":
        trial.view.display.range_um.setValue(200.)
    elif input_name == "band":
        mark.state.settings.features = replace(mark.state.settings.features, height_mm=2.0)
    elif input_name == "backend":
        backend = "numpy" if mark.state.settings.detection.compute_backend != "numpy" else "auto"
        mark.state.settings.detection = replace(mark.state.settings.detection, compute_backend=backend)
    elif input_name == "cloud":
        mark.state.replace_cloud(np.array(mark.state.full_points, copy=True))
    else:
        group = {**group, "indices": group["indices"][:-1]}
    assert cache.key(group, plane) != key


def test_reselecting_a_face_does_not_start_a_second_pending_map(make_face, qtbot, monkeypatch):
    calculate = face_map_cache.plane_uv_data
    entered, release = Event(), Event()
    calls = []

    def block_first_request(*args, **kwargs):
        calls.append(True)
        entered.set()
        assert release.wait(10), "test did not release the map calculation"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(face_map_cache, "plane_uv_data", block_first_request)
    trial = make_face(sticker_face([]), wait=False)
    try:
        qtbot.waitUntil(entered.is_set)
        trial.choose_group()
        trial.choose_plane(0)
    finally:
        release.set()
    trial.wait_for_map()
    assert calls == [True]


def test_closing_drops_the_waiting_map_request(make_face, qtbot, monkeypatch):
    calculate = face_map_cache.plane_uv_data
    entered, release = Event(), Event()
    calls = []

    def block_first_request(*args, **kwargs):
        calls.append(True)
        entered.set()
        assert release.wait(10), "test did not release the map calculation"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(face_map_cache, "plane_uv_data", block_first_request)
    def save_faces(trial):
        plane = {**trial.planes[0], "d": 0.02}
        trial.mark.edits.append_entity(trial.group_id, "plane", plane)
        trial.mark.stickers.save_all_scans()
        trial.choose_plane(0)

    trial = make_face(sticker_face([]), wait=False, configure=save_faces)
    try:
        qtbot.waitUntil(entered.is_set)
        trial.choose_plane(1)
        assert not trial.mark.scans_panel.has_dirty_groups()
    finally:
        release.set()
    assert trial.window.close()
    assert calls == [True]
