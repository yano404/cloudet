"""Mark work finishes through Qt and applies only to its starting inputs."""

import pytest

from concurrent.futures import Future
from functools import partial
from threading import Event, get_ident

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton, QWidget

from cloudet.gui.project_state import ProjectState
from cloudet.gui.common.job_queue import JobQueue
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.mark.job_inputs import MarkInputs
from tests.gui.mark.test_mark_behavior import project, tree_row, window
from tests.gui.mark.test_mark_interaction_behavior import add_second_scan


def _operations(qtbot):
    window = QWidget()
    qtbot.addWidget(window)
    button = QPushButton("Edit", window)
    window.show()
    state = ProjectState()
    points = object()
    documents = [object()]
    queue = JobQueue(window, state, deliver=lambda apply: apply(), closed=lambda: False, changed=lambda: None)
    start = partial(
        queue.sequence.start, "operation", snapshot=lambda: MarkInputs("scan", points, documents[0], ()),
        apply=lambda apply: apply(),
    )
    return queue, start, button, documents


def _held_result(started, release, results):
    def calculate():
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("test did not release the computation")
        return "finished"

    results.append((yield calculate))


def test_busy_input_is_dropped(qtbot):
    queue, start, button, _ = _operations(qtbot)
    started, release = Event(), Event()
    clicks = []
    button.clicked.connect(lambda: clicks.append(1))

    with qtbot.waitSignal(queue.sequence.finished, timeout=10_000):
        try:
            start(_held_result(started, release, []))
            qtbot.waitUntil(started.is_set)
            qtbot.mouseClick(button, Qt.LeftButton)
        finally:
            release.set()

    assert clicks == []


def test_changed_edit_discards_completion(qtbot):
    queue, start, _, documents = _operations(qtbot)
    started, release = Event(), Event()
    results = []

    with qtbot.waitSignal(queue.sequence.finished, timeout=10_000):
        try:
            start(_held_result(started, release, results))
            qtbot.waitUntil(started.is_set)
            documents[0] = object()
        finally:
            release.set()

    assert results == []


def test_operation_waits_for_pick_index(qtbot):
    """An operation can wait for the pick index."""
    queue, start, _, _ = _operations(qtbot)
    completed = []
    index = object()

    def operation():
        ready = Future()
        queue.launch(JobPurpose.PICK_INDEX, lambda _cancelled: index,
                     lambda worker: ready.set_result(worker.result))
        completed.append((yield ready))

    with qtbot.waitSignal(queue.sequence.finished):
        start(operation())

    assert completed == [index]


@pytest.mark.rendering
def test_double_click_keeps_the_open_cloud(qtbot, window, project):
    host = add_second_scan(qtbot, window, project)
    opened_points = host.state.full_points
    row = tree_row(host.browser.tree, ("scan", host.state.open_scan))

    host.browser.tree.itemDoubleClicked.emit(row, 0)

    assert host.state.full_points is opened_points
    assert not host.window().job_queue.sequence.busy


@pytest.mark.rendering
def test_index_cache_write_runs_in_worker(window, project, qtbot, monkeypatch):
    """Spatial index cache is written off the ui thread."""
    from cloudet.gui.mark import cloud_access

    host = add_second_scan(qtbot, window, project)
    ui_thread = get_ident()
    writes = []
    save_index = cloud_access.save_voxel_grid

    def observe_write(*args, **kwargs):
        writes.append(get_ident())
        return save_index(*args, **kwargs)

    monkeypatch.setattr(cloud_access, "save_voxel_grid", observe_write)
    host.browser.tree.itemDoubleClicked.emit(tree_row(host.browser.tree, ("scan", "second")), 0)
    qtbot.waitUntil(lambda: host.state.open_scan == "second" and host.state.grid is not None, timeout=15_000)

    assert writes
    assert ui_thread not in writes
