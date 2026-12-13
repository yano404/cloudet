"""OneAtATime: at most one background build; stale results are dropped (no Qt)."""

from __future__ import annotations

import random

import pytest

from cloudet.gui.common.one_at_a_time import OneAtATime


def _queue():
    started = []
    q = OneAtATime(started.append)
    return q, started


def test_an_idle_queue_starts_the_request():
    queue, started = _queue()
    queue.request("a")
    assert started == ["a"] and queue.running == "a"


def test_completion_delivers_result():
    """Completing the requested job delivers its result."""
    queue, _ = _queue()
    queue.request("a")
    assert queue.done("a") is True
    assert queue.running is None and queue.wanted is None


def test_cancel_does_not_overlap_builds():
    """Cancel does not start another build while one runs."""
    q, started = _queue()
    q.request("a")
    q.cancel()  # e.g. switched scans: the build cannot be stopped
    q.request("b")
    q.request("c")
    assert started == ["a"]  # still only one running
    assert q.done("a") is False  # stale: dropped
    assert started == ["a", "c"]  # only the latest request runs next
    assert q.done("c") is True
    assert started == ["a", "c"]


def test_cancelled_work_stays_cancelled():
    """Cancelled work is not delivered or restarted."""
    q, started = _queue()
    q.request("a")
    q.cancel()
    assert q.done("a") is False
    assert started == ["a"] and q.running is None


def test_duplicate_request_waits_for_worker():
    """Rerequesting the running job waits for it."""
    q, started = _queue()
    q.request("a")
    q.cancel()
    q.request("a")
    assert q.done("a") is True and started == ["a"]


def test_failure_counts_as_done():
    q, started = _queue()
    q.request("a")
    q.request("b")
    assert q.done("a") is False and started == ["a", "b"]
    assert q.done("b") is True


def test_never_more_than_one_running():
    rng = random.Random(3)
    running = set()

    def start(job):
        assert not running, (running, job)
        running.add(job)

    q = OneAtATime(start)
    for step in range(2000):
        op = rng.choice(["request", "cancel", "done"])
        if op == "request":
            q.request(rng.choice("abcd"))
        elif op == "cancel":
            q.cancel()
        elif running:
            job = running.pop()
            wanted = q.wanted
            assert q.done(job) is (job == wanted)
        assert len(running) <= 1 and (q.running is None) == (not running)


def test_failed_start_is_not_running():
    """A job that fails to start is not left running."""
    def start(job):
        raise RuntimeError("no thread")

    q = OneAtATime(start)
    with pytest.raises(RuntimeError):
        q.request("a")
    assert q.running is None
