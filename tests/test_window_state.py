"""The shared window state batches and drains view notifications."""

import pytest

from cloudet.gui.mark.state import MarkState
from cloudet.gui.project_state import ProjectState


def _view_state(log):
    w = MarkState(ProjectState())
    w.set_view_listener(prepare=lambda: log.append("prepare"), sync=lambda: log.append("sync"))
    return w


def test_view_notifications_inside_a_batch_sync_once_at_its_end_then_what_waited():
    log = []
    w = _view_state(log)
    with w.batch_view_updates():
        w.view_inputs_changed()
        w.after_view_sync(lambda: log.append("camera"))
        w.view_inputs_changed()
        assert log == []
    assert log == ["prepare", "sync", "camera"]
    log.clear()
    with w.batch_view_updates():
        w.after_view_sync(lambda: log.append("labels"))  # nothing changed: what waited still runs
    assert log == ["labels"]


def test_input_changes_during_sync_run_after_the_current_sync():
    log = []
    w = _view_state(log)
    n = {"sync": 0}

    def sync():
        n["sync"] += 1
        log.append(f"sync{n['sync']}-start")
        if n["sync"] == 1:
            w.view_inputs_changed()  # e.g. display points attached while preparing
            with w.batch_view_updates():
                w.after_view_sync(lambda: log.append("after"))
        log.append(f"sync{n['sync']}-end")

    w.set_view_listener(prepare=lambda: log.append("prepare"), sync=sync)
    w.view_inputs_changed()
    assert log == ["prepare", "sync1-start", "sync1-end", "prepare", "sync2-start", "sync2-end", "after"]


@pytest.fixture
def failing_view():
    log = []
    state = _view_state(log)

    def broken():
        raise RuntimeError("drawing failed")

    state.set_view_listener(prepare=None, sync=broken)
    return state, log


def test_a_failed_sync_discards_the_work_waiting_for_it(failing_view):
    state, log = failing_view
    with pytest.raises(RuntimeError, match="drawing failed"):
        with state.batch_view_updates():
            state.view_inputs_changed()
            state.after_view_sync(lambda: log.append("camera"))
    assert not state._view_running and state._view_after == ()
    assert "camera" not in log


def test_the_error_inside_a_batch_is_reported_over_a_sync_failure(failing_view):
    state, _ = failing_view
    with pytest.raises(KeyError, match="the batch's own"):
        with state.batch_view_updates():
            state.view_inputs_changed()
            raise KeyError("the batch's own")


def test_a_failed_sync_does_not_block_later_updates(failing_view):
    state, log = failing_view
    with pytest.raises(RuntimeError, match="drawing failed"):
        state.view_inputs_changed()
    state.set_view_listener(prepare=None, sync=lambda: log.append("sync"))
    state.view_inputs_changed()
    assert log[-1] == "sync"
