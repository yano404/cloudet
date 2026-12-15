"""The shared window state batches and drains view notifications."""

import pytest

from cloudet.gui.mark.state import MarkState
from cloudet.gui.project_state import ProjectState


def _view_state(log):
    state = MarkState(ProjectState())
    state.set_view_listener(prepare=lambda: log.append("prepare"), sync=lambda: log.append("sync"))
    return state


def test_batch_notifies_before_queued_work():
    """View notifications inside a batch sync once at its end then what waited."""
    log = []
    state = _view_state(log)
    with state.batch_view_updates():
        state.view_inputs_changed()
        state.after_view_sync(lambda: log.append("camera"))
        state.view_inputs_changed()
        assert log == []
    assert log == ["prepare", "sync", "camera"]
    log.clear()
    with state.batch_view_updates():
        state.after_view_sync(lambda: log.append("labels"))  # nothing changed: what waited still runs
    assert log == ["labels"]


def test_updates_wait_for_current_sync():
    """Input changes during sync run after the current sync."""
    log = []
    state = _view_state(log)
    sync_count = 0

    def sync():
        nonlocal sync_count
        sync_count += 1
        log.append(f"sync{sync_count}-start")
        if sync_count == 1:
            state.view_inputs_changed()  # e.g. display points attached while preparing
            with state.batch_view_updates():
                state.after_view_sync(lambda: log.append("after"))
        log.append(f"sync{sync_count}-end")

    state.set_view_listener(prepare=lambda: log.append("prepare"), sync=sync)
    state.view_inputs_changed()
    assert log == ["prepare", "sync1-start", "sync1-end", "prepare", "sync2-start", "sync2-end", "after"]


@pytest.fixture
def failing_view():
    log = []
    state = _view_state(log)

    def broken():
        raise RuntimeError("drawing failed")

    state.set_view_listener(prepare=None, sync=broken)
    return state, log


def test_failed_sync_drops_waiting_work(failing_view):
    """A failed sync discards the work waiting for it."""
    state, log = failing_view
    with pytest.raises(RuntimeError, match="drawing failed"):
        with state.batch_view_updates():
            state.view_inputs_changed()
            state.after_view_sync(lambda: log.append("camera"))
    with state.batch_view_updates():
        state.after_view_sync(lambda: log.append("labels"))
    assert log == ["labels"]


def test_batch_error_takes_precedence(failing_view):
    """The error inside a batch is reported over a sync failure."""
    state, _ = failing_view
    with pytest.raises(KeyError, match="the batch's own"):
        with state.batch_view_updates():
            state.view_inputs_changed()
            raise KeyError("the batch's own")


def test_failed_sync_allows_later_updates(failing_view):
    """A failed sync does not block later updates."""
    state, log = failing_view
    with pytest.raises(RuntimeError, match="drawing failed"):
        state.view_inputs_changed()
    state.set_view_listener(prepare=None, sync=lambda: log.append("sync"))
    state.view_inputs_changed()
    assert log[-1] == "sync"
