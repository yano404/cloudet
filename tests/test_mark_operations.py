"""Mark work finishes through Qt and applies only to its starting inputs."""

from functools import partial
from threading import Event, get_ident

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton, QWidget

from cloudet.data.project_state import ProjectState
from cloudet.gui.common.job_queue import JobQueue
from cloudet.gui.mark.job_inputs import MarkInputs
from test_mark_behavior import project, tree_row, window
from test_mark_interaction_behavior import add_second_scan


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
    return queue.sequence.finished, start, button, documents


def _held_result(started, release, results):
    def calculate():
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("test did not release the computation")
        return "finished"

    results.append((yield calculate))


def test_busy_input_is_dropped(qtbot):
    finished, start, button, _ = _operations(qtbot)
    started, release = Event(), Event()
    clicks = []
    button.clicked.connect(lambda: clicks.append(1))

    with qtbot.waitSignal(finished, timeout=10_000):
        try:
            start(_held_result(started, release, []))
            qtbot.waitUntil(started.is_set)
            qtbot.mouseClick(button, Qt.LeftButton)
        finally:
            release.set()

    assert clicks == []


def test_changed_edit_discards_completion(qtbot):
    finished, start, _, documents = _operations(qtbot)
    started, release = Event(), Event()
    results = []

    with qtbot.waitSignal(finished, timeout=10_000):
        try:
            start(_held_result(started, release, results))
            qtbot.waitUntil(started.is_set)
            documents[0] = object()
        finally:
            release.set()

    assert results == []


def test_double_click_keeps_the_open_cloud(qtbot, window, project):
    host = add_second_scan(qtbot, window, project)
    opened_points = host.full_points
    row = tree_row(host.tree, ("scan", host.open_scan))

    host.tree.itemDoubleClicked.emit(row, 0)

    assert host.full_points is opened_points
    assert not host.background_operation_pending()


def test_spatial_index_cache_is_written_off_the_ui_thread(window, project, qtbot, monkeypatch):
    from cloudet.gui.mark import cloud_access

    host = add_second_scan(qtbot, window, project)
    ui_thread = get_ident()
    writes = []
    save_index = cloud_access.save_voxel_grid

    def observe_write(*args, **kwargs):
        writes.append(get_ident())
        return save_index(*args, **kwargs)

    monkeypatch.setattr(cloud_access, "save_voxel_grid", observe_write)
    host.tree.itemDoubleClicked.emit(tree_row(host.tree, ("scan", "second")), 0)
    qtbot.waitUntil(lambda: host.open_scan == "second" and host.grid is not None, timeout=15_000)

    assert writes
    assert ui_thread not in writes
