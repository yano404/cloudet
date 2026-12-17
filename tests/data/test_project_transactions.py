"""Regression checks for durable project records and window state."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier, Event

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

from cloudet.data.calculation_values import calculation_input_version
from cloudet.data.files import FileLock, project_write_lock_path, track_publications
from cloudet.data.input_records import INPUTS
from cloudet.data.input_versions import input_versions, observation_version_changes
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.presence import ProjectPresence
from cloudet.data.references import references_path
from cloudet.data.settings import load_settings
from cloudet.data.solutions import load_solutions
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobName
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.window import ProjectWindow
from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel
from cloudet.register import results
from cloudet.register.reference_points import load_reference_points, save_reference_points
from cloudet.register.use_switch import set_use
from tests.support.adjustment_window_testbed import project, qapp, walls, window  # noqa: F401
from tests.support.overlap_testbed import project_with_cones
from tests.support.window_actions import wait_for_result


def test_reopen_does_not_reuse_deleted_id(tmp_path):
    """A deleted group id is not reused after reopening."""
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
    root, sticker = project_with_cones((project,), tmp_path)
    assert next(row for row in load_markers(root).observations if row.marker == sticker.marker).use
    state = load_reference_points(root)
    state.references.set_observation("NEW", "a", (10., 20., 30.))
    cones_publishing, resume, sticker_waiting = Event(), Event(), Event()
    acquire = FileLock.acquire
    record = references_path(root)
    writer_lock = project_write_lock_path(root)

    def pause_cones(_source, target):
        if target == record:
            cones_publishing.set()
            assert resume.wait(10)

    def save_cones():
        with track_publications(pause_cones):
            save_reference_points(root, state.references, based_on=state.based_on)

    def observe_writer(lock, *, wait=True, shared=False):
        if lock.path == writer_lock and cones_publishing.is_set() and not resume.is_set():
            assert not acquire(lock, wait=False, shared=shared)
            sticker_waiting.set()
        return acquire(lock, wait=wait, shared=shared)

    monkeypatch.setattr(FileLock, "acquire", observe_writer)
    with ThreadPoolExecutor(2) as executor:
        cones = executor.submit(save_cones)
        try:
            assert cones_publishing.wait(10)
            stickers = executor.submit(set_use, root, ("sticker", sticker.scan, sticker.marker), False)
            assert sticker_waiting.wait(10)
        finally:
            resume.set()
        cones.result(timeout=10)
        stickers.result(timeout=10)
    rows = {row.marker: row for row in load_markers(root).observations}
    assert "NEW" in rows
    assert rows[sticker.marker].use is False


@pytest.fixture
def read_only_registration(window, monkeypatch):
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
    window = read_only_registration
    settings_file = window.project_state.view.root / "settings.json"
    before = settings_file.read_bytes()
    with pytest.raises(UserError, match="read-only"):
        window.files.set_registration_settings({"use_edges": False})
    assert settings_file.read_bytes() == before


@pytest.mark.rendering
def test_saved_inputs_match_worker_reads(qtbot, window, monkeypatch):
    """Saving an adjustment keeps the inputs read by its worker."""
    root = window.project_state.view.root
    markers = INPUTS["markers"]
    window.registration.adjust()
    wait_for_result(qtbot, lambda: window.project_state.view.pending is not None)

    calculated_with = window.project_state.view.pending.result.snapshot.observation_versions()
    assert markers in calculated_with
    assert calculated_with[markers] is None
    assert not (root / markers).exists()
    previous = {solution.id for solution in load_solutions(root)}

    marker_file = save_markers(root, MarkerSet([Observation("a", "T1", (0, 0, 0))], sigma_mm=0.03))
    current = calculation_input_version(root, markers, marker_file.read_bytes())
    assert current is not None and current != calculated_with[markers]
    monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Accepted)
    window.files.save_solution()

    saved = {solution.id: solution for solution in load_solutions(root)}
    assert previous <= saved.keys()
    identity, = saved.keys() - previous
    recorded = saved[identity].extra["observation_versions"]
    assert recorded == calculated_with
    assert observation_version_changes(root, recorded)[markers] == "changed"
