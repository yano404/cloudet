"""The shared window state batches and drains view notifications."""

import pytest


def _view_state(log):
    from cloudet.ui.window_state import WindowState

    w = WindowState()
    w._view_prepare = lambda: log.append("prepare")
    w._view_sync = lambda: log.append("sync")
    return w


def test_view_notifications_inside_a_batch_sync_once_at_its_end_then_what_waited():
    log = []
    w = _view_state(log)
    with w._view_batch():
        w.view_inputs_changed()
        w.after_view_sync(lambda: log.append("camera"))
        w.view_inputs_changed()
        assert log == []
    assert log == ["prepare", "sync", "camera"]
    log.clear()
    with w._view_batch():
        w.after_view_sync(lambda: log.append("labels"))  # nothing changed: what waited still runs
    assert log == ["labels"]


def test_a_notification_during_a_sync_syncs_again_and_none_nests():
    log = []
    w = _view_state(log)
    n = {"sync": 0}

    def sync():
        n["sync"] += 1
        log.append(f"sync{n['sync']}-start")
        if n["sync"] == 1:
            w.view_inputs_changed()  # e.g. display points attached while preparing
            with w._view_batch():
                w.after_view_sync(lambda: log.append("after"))
        log.append(f"sync{n['sync']}-end")

    w._view_sync = sync
    w.view_inputs_changed()
    assert log == ["prepare", "sync1-start", "sync1-end", "prepare", "sync2-start", "sync2-end", "after"]


def test_a_failed_sync_drops_what_waited_for_it_and_a_batch_raises_its_own_error():
    log = []
    w = _view_state(log)

    def broken():
        raise RuntimeError("drawing failed")

    w._view_sync = broken
    with pytest.raises(RuntimeError, match="drawing failed"):
        with w._view_batch():
            w.view_inputs_changed()
            w.after_view_sync(lambda: log.append("camera"))
    assert not w._view_running and w._view_after == () and "camera" not in log
    with pytest.raises(KeyError, match="the batch's own"):  # not the sync's failure
        with w._view_batch():
            w.view_inputs_changed()
            raise KeyError("the batch's own")
    w._view_sync = lambda: log.append("sync")
    w.view_inputs_changed()  # still works
    assert log[-1] == "sync"
