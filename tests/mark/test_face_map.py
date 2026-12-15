"""Map requests, failures and retained axes in the actual Mark workspace."""

from dataclasses import replace
from threading import Event, get_ident

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent

from cloudet.gui.mark import plane_map_cache
from tests.support.mark_face_testbed import STICKERS, make_face, sticker_face


pytestmark = pytest.mark.rendering


def test_selection_defers_map_generation(make_face, monkeypatch):
    """Map generation does not run in the selection event."""
    ui_thread = get_ident()
    workers = []
    calculate = plane_map_cache.plane_uv_data

    def observe(*args, **kwargs):
        workers.append(get_ident())
        return calculate(*args, **kwargs)

    monkeypatch.setattr(plane_map_cache, "plane_uv_data", observe)
    make_face(sticker_face([]))
    assert len(workers) == 1
    assert workers[0] != ui_thread


def test_unchanged_face_reuses_the_map(make_face, monkeypatch):
    calls = []
    calculate = plane_map_cache.plane_uv_data

    def observe(*args, **kwargs):
        calls.append(True)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(plane_map_cache, "plane_uv_data", observe)
    trial = make_face(sticker_face([]))
    original = trial.mark.face.displayed_map.uv
    trial.choose_plane()
    trial.wait_for_map()
    assert trial.mark.face.displayed_map.uv is original
    assert calls == [True]


def test_same_failure_reported_once(make_face, qtbot, monkeypatch, ui_errors):
    """A failed map is reported once for the same inputs."""
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise ValueError("test map failure")

    monkeypatch.setattr(plane_map_cache, "plane_uv_data", fail)
    trial = make_face(sticker_face([]), wait=False)
    qtbot.waitUntil(lambda: "Residual map failed" in trial.view.uv_meta_label.text())
    assert str(ui_errors.expect("residual map", ValueError)) == "test map failure"
    trial.choose_plane()
    assert "Residual map failed" in trial.view.uv_meta_label.text()
    assert calls == [True]


def test_includes_points_above_inliers(make_face):
    """Map band includes points above the plane inliers."""
    trial = make_face(sticker_face([(-25., -20., 0.31)]))
    data = trial.mark.face.displayed_map.uv
    assert data["map_band_mm"] >= 0.31
    assert float(np.nanmax(np.abs(data["mean"]))) == pytest.approx(0.31, abs=0.08)


@pytest.fixture
def hold_region(monkeypatch):
    started, release = Event(), Event()
    requests = []
    region_request = plane_map_cache.PlaneMapCache.region_request

    def hold(cache, *args):
        compute = region_request(cache, *args)
        requests.append(True)

        def read():
            started.set()
            assert release.wait(10), "test did not release the region calculation"
            return compute()

        return read

    monkeypatch.setattr(plane_map_cache.PlaneMapCache, "region_request", hold)
    yield started, release, requests
    release.set()


def test_region_reports_work_while_loading(make_face, qtbot, hold_region):
    """Region shows calculation until points arrive."""
    trial = make_face(sticker_face([]))
    started, release, _ = hold_region
    try:
        trial.view.apply_map_region(-10., 10., -10., 10.)
        qtbot.waitUntil(started.is_set)
        assert "counting points" in trial.view.controls.region_hint.text()
        assert trial.mark.face.region_selection.histogram is None
    finally:
        release.set()
    qtbot.waitUntil(lambda: trial.view.region_indices() is not None)
    assert len(trial.view.region_indices()) > 0


def test_fit_waits_for_region_points(make_face, qtbot, hold_region):
    """Fit waits for the requested region points."""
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


def test_range_controls_histogram_threshold(make_face, qtbot):
    """Display range changes the histogram threshold."""
    trial = make_face(sticker_face([]))
    trial.view.display.range_um.setValue(200.)
    qtbot.waitUntil(lambda: trial.view.has_current_map
                    and trial.mark.face.region_selection.histogram["threshold_mm"] == pytest.approx(0.2))
    assert trial.mark.face.displayed_map.uv["vlim_mm"] == pytest.approx(0.2)


def test_pending_map_ignores_region_input(make_face, qtbot, monkeypatch):
    """Map ignores region input while the new map is pending."""
    trial = make_face(sticker_face([]))
    calculate = plane_map_cache.plane_uv_data
    started, release = Event(), Event()

    def wait_for_release(*args, **kwargs):
        started.set()
        assert release.wait(10), "test did not release the map calculation"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(plane_map_cache, "plane_uv_data", wait_for_release)
    trial.view.display.range_um.setValue(200.)
    try:
        qtbot.waitUntil(started.is_set)
        trial.view.apply_map_region(-5., 5., -5., 5.)
        assert trial.view.region_bounds is None
    finally:
        release.set()
    trial.wait_for_map()


def test_pending_map_ignores_clicks(make_face):
    """Map waiting for new inputs rejects clicks."""
    trial = make_face(sticker_face([]))
    trial.view.uv_fit_circle_btn.click()
    trial.view.display.range_um.setValue(200.)
    assert not trial.view.click_map(0., 0.)
    assert not trial.circles
    trial.wait_for_map()


def test_missing_points_ask_to_open_scan(make_face, qtbot):
    """Without points the map asks to open the scan."""
    trial = make_face(sticker_face([]))
    trial.mark.state.replace_cloud()
    trial.choose_plane()
    qtbot.waitUntil(lambda: "Open the scan's cloud" in trial.view.uv_meta_label.text())
    assert not trial.view.has_current_map


def _refit_off_center(trial):
    trial.view.apply_map_region(5., 25., -40., 40.)
    trial.view.uv_refit_btn.click()
    trial.ready()
    trial.wait_for_map()
    plane = trial.mark.face.displayed_map.plane_entry
    assert "selection_refit" in plane["reasons"]
    return plane


def test_refit_keeps_selection_coordinates(make_face):
    """Refitted plane keeps the selection coordinates."""
    trial = make_face(sticker_face([]))
    before = trial.coordinates((12., -4., 0.))
    _refit_off_center(trial)
    np.testing.assert_allclose(trial.coordinates((12., -4., 0.)), before, atol=0.01)


def test_retry_keeps_refit_axes(make_face, qtbot, monkeypatch, ui_errors):
    """Retry of a failed map keeps the refit axes."""
    trial = make_face(sticker_face([]))
    plane = _refit_off_center(trial)
    prior = trial.mark.edits.aux_peek(plane)["uv_basis"]

    def unavailable(*args, **kwargs):
        raise RuntimeError("test retry")

    with monkeypatch.context() as patch:
        patch.setattr(plane_map_cache, "plane_uv_data", unavailable)
        trial.view.display.range_um.setValue(200.)
        qtbot.waitUntil(lambda: "test retry" in trial.messages[-1])
        ui_errors.expect(kind=RuntimeError)
    trial.view.request_display()
    trial.wait_for_map()

    current = trial.mark.edits.aux_peek(plane)["uv_basis"]
    for name in ("u", "v", "center"):
        np.testing.assert_allclose(current[name], prior[name], atol=1e-3)


@pytest.mark.parametrize("input_name", ["bin", "range", "band", "backend", "cloud", "indices"])
def test_map_key_changes_with_each_input(make_face, input_name, monkeypatch):
    trial = make_face(sticker_face([]))
    group = trial.region
    plane = trial.geometry
    cache = trial.view.residual_map.cache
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
        backend = mark.compute_for_work(len(group["indices"]))
        different = "cupy" if backend == "numpy" else "numpy"
        monkeypatch.setattr(mark, "compute_for_work", lambda count: different)
    elif input_name == "cloud":
        mark.state.replace_cloud(np.array(mark.state.full_points, copy=True))
    else:
        group = {**group, "indices": group["indices"][:-1]}
    assert cache.key(group, plane) != key


def test_reselection_reuses_pending_map(make_face, qtbot, monkeypatch):
    """Reselecting a face does not start a second pending map."""
    calculate = plane_map_cache.plane_uv_data
    entered, release = Event(), Event()
    calls = []

    def block_first_request(*args, **kwargs):
        calls.append(True)
        entered.set()
        assert release.wait(10), "test did not release the map calculation"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(plane_map_cache, "plane_uv_data", block_first_request)
    trial = make_face(sticker_face([]), wait=False)
    try:
        qtbot.waitUntil(entered.is_set)
        trial.choose_plane()
    finally:
        release.set()
    trial.wait_for_map()
    assert calls == [True]


def test_closing_cancels_pending_map(make_face, qtbot, monkeypatch):
    """Closing drops the waiting map request."""
    calculate = plane_map_cache.plane_uv_data
    entered, release = Event(), Event()
    calls = []

    def block_first_request(*args, **kwargs):
        calls.append(True)
        entered.set()
        assert release.wait(10), "test did not release the map calculation"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(plane_map_cache, "plane_uv_data", block_first_request)
    def save_faces(trial):
        plane = {**trial.geometry, "d": 0.02}
        trial.add_plane(plane)
        trial.mark.stickers.save_all_scans()
        trial.choose_plane()

    trial = make_face(sticker_face([]), wait=False, configure=save_faces)
    drawn, released_after_close = [], []
    monkeypatch.setattr(trial.view, "map_drawn", lambda displayed, **_kwargs: drawn.append(displayed))

    def release_when_closing():
        released_after_close.append(trial.window.closed)
        release.set()

    try:
        qtbot.waitUntil(entered.is_set)
        trial.choose_plane(1)
        assert not trial.mark.scans.has_dirty_planes()
        trial.window.lifetime.detach.callback(release_when_closing)
        assert trial.window.close()
    finally:
        release.set()
    QCoreApplication.sendPostedEvents(None, QEvent.MetaCall)
    assert released_after_close == [True]
    assert calls == [True]
    assert drawn == []
