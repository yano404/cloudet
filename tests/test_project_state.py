"""Project changes notify consumers independently of the window."""

from cloudet.gui.common.jobs import JobName
from cloudet.gui.project_state import ProjectState


def test_opening_another_project_discards_the_previous_request(tmp_path):
    state = ProjectState()
    state.open(tmp_path / "first")
    request = state.request(JobName.REVIEW, ("a", "b", 1), ("solution",))
    state.open(tmp_path / "second")
    assert not state.accepts(request)


def test_new_request_supersedes_the_previous_selection():
    state = ProjectState()
    first = state.request(JobName.REVIEW, ("a", "b", 1))
    second = state.request(JobName.REVIEW, ("a", "b", 2))
    assert not state.accepts(first)
    assert state.accepts(second)


def test_notification_sees_the_published_view():
    state = ProjectState()
    events = []
    state.subscribe(lambda fields: events.append((fields, state.view.solution)))
    state.update(solution="s0002")
    assert events == [(frozenset({"solution"}), "s0002")]


def test_closing_detaches_project_subscribers():
    state = ProjectState()
    changes = []
    unsubscribe = state.subscribe(changes.append)
    state.close()

    state.update(solution="later")
    unsubscribe()

    assert changes == []
