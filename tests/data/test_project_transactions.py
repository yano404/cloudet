"""Regression checks for durable project records and window state."""

from cloudet.gui.common.jobs import JobName
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier, Event

import numpy as np
import pytest
from tests.support.adjustment_window_testbed import project, qapp, walls, window  # noqa: F401
from tests.support.window_actions import wait_for_result


def test_reopen_does_not_reuse_deleted_id(tmp_path):
    """A deleted group id is not reused after reopening."""
    from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel

    points = np.eye(3)
    repo = DiskPlaneRepository(root=tmp_path, points_for=lambda _scan: points)
    model = ProjectModel(repo)
    model.open_scan("s")
    first = model.add_plane(np.arange(3))
    model.save("s")
    model.delete_planes([first])
    model.save("s")

    reopened = ProjectModel(repo)
    reopened.open_scan("s")
    assert reopened.add_plane(np.arange(3)) > first


def test_pending_allocations_get_unique_ids(tmp_path):
    """Two pending group allocations have different ids."""
    from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel

    barrier = Barrier(2)

    def allocate():
        model = ProjectModel(DiskPlaneRepository(root=tmp_path))
        model.open_scan("s")
        barrier.wait(timeout=10)
        return model.add_plane(np.arange(3))

    with ThreadPoolExecutor(2) as executor:
        ids = list(executor.map(lambda _: allocate(), range(2)))
    assert len(set(ids)) == 2


def test_adjust_versions_worker_marker_reads(project, monkeypatch):
    """Adjust versions describe the markers read by the worker."""
    from cloudet.data.input_versions import input_versions
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
    from cloudet.data.settings import load_settings
    from cloudet.register import results

    save_markers(project, MarkerSet([Observation("a", "T1", (0, 0, 0))], sigma_mm=0.03))
    before = input_versions(project)["markers"]
    write_project = results.project_writer

    @contextmanager
    def update_before_reading(root):
        with write_project(root):
            markers = load_markers(root)
            rows = [replace(o, note="updated") for o in markers.observations]
            save_markers(root, replace(markers, observations=rows))
            yield

    monkeypatch.setattr(results, "project_writer", update_before_reading)
    _, versions = results.adjustment_with_inputs(project, load_settings(project).registration)
    assert versions["markers"] != before
    assert versions["markers"] == input_versions(project)["markers"]


def test_second_open_cannot_edit_the_project(tmp_path):
    from cloudet.data.presence import ProjectPresence

    first, second = ProjectPresence(), ProjectPresence()
    messages = []
    try:
        first.open(tmp_path, messages.append)
        second.open(tmp_path, messages.append)
        assert first.read_only is False
        assert second.read_only is True
        assert len(messages) == 1
    finally:
        second.close()
        first.close()


@pytest.mark.rendering
def test_compare_completion_enables_buttons(qtbot, window, qapp):
    """Completing a compare enables registration buttons."""
    window.job_queue.submit(JobName.COMPARE, lambda _: None, lambda _: None)
    assert not window.register_panes.summary.buttons["Adjust"].isEnabled()
    wait_for_result(qtbot, lambda: JobName.COMPARE not in window.job_queue.active, timeout=30_000)
    assert window.register_panes.summary.buttons["Adjust"].isEnabled()


def test_concurrent_marker_edits_merge(project, tmp_path, monkeypatch):
    """Concurrent marker edits do not overwrite each other."""
    from cloudet.register import reference_points
    from cloudet.register.use_switch import _set_sticker
    from cloudet.data.markers import load_markers
    from tests.support.overlap_testbed import project_with_cones

    root, sticker = project_with_cones((project,), tmp_path)
    state = reference_points.load_reference_points(root)
    state.references.set_observation("NEW", "a", (10., 20., 30.))
    entered, resume, sticker_done = Event(), Event(), Event()
    save = reference_points.save_references

    def paused(*args, **kwargs):
        entered.set()
        assert resume.wait(10)
        return save(*args, **kwargs)

    def use_sticker():
        _set_sticker(root, sticker.scan, sticker.marker, use=False, note=None)
        sticker_done.set()

    monkeypatch.setattr(reference_points, "save_references", paused)
    with ThreadPoolExecutor(2) as executor:
        cones = executor.submit(reference_points.save_reference_points, root, state.references, based_on=state.based_on)
        try:
            assert entered.wait(10)
            stickers = executor.submit(use_sticker)
            sticker_done.wait(0.2)
        finally:
            resume.set()
        cones.result(timeout=10)
        stickers.result(timeout=10)
    rows = {row.marker: row for row in load_markers(root).observations}
    assert "NEW" in rows
    assert rows[sticker.marker].use is False


@pytest.fixture
def read_only_registration(window, monkeypatch):
    from cloudet.gui.window import ProjectWindow
    from cloudet.gui.project_files import ProjectFiles

    monkeypatch.setattr(ProjectFiles, "_warn_project_open", lambda *_: None)
    other = ProjectWindow(window.project_state.view.root)
    try:
        assert other.files.read_only
        yield other
    finally:
        other.close()


@pytest.mark.rendering
def test_read_only_disables_adjustment(read_only_registration):
    """Read only window disables adjustment controls."""
    summary = read_only_registration.register_panes.summary
    assert not summary.buttons["Adjust"].isEnabled()
    assert not summary.boxes["use_edges"].isEnabled()


@pytest.mark.rendering
def test_read_only_refuses_settings_write(read_only_registration):
    """Read only window refuses to write settings."""
    from cloudet.gui.common.errors import UserError

    window = read_only_registration
    settings_file = window.project_state.view.root / "settings.json"
    before = settings_file.read_bytes()
    with pytest.raises(UserError, match="read-only"):
        window.files.set_registration_settings({"use_edges": False})
    assert settings_file.read_bytes() == before


@pytest.mark.rendering
def test_saved_inputs_match_worker_reads(qtbot, window, monkeypatch):
    """Saving an adjustment keeps the inputs read by its worker."""
    from PySide6.QtWidgets import QDialog

    from cloudet.data.input_versions import input_versions
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.solutions import load_solutions

    root = window.project_state.view.root
    calculated_with = input_versions(root)
    window.registration.adjust()
    wait_for_result(qtbot, lambda: window.project_state.view.pending is not None)

    save_markers(root, MarkerSet([Observation("a", "T1", (0, 0, 0))], sigma_mm=0.03))
    assert input_versions(root)["markers"] != calculated_with["markers"]

    monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Accepted)
    window.files.save_solution()

    assert load_solutions(root)[-1].inputs == calculated_with
