"""Project changes notify consumers independently of the window."""

from cloudet.gui.common.jobs import JobName
from cloudet.gui.project_selection import ObservationKey, OverlapKey
from cloudet.gui.project_state import ProjectState


def test_new_project_drops_previous_request(tmp_path):
    """Opening another project discards the previous request."""
    state = ProjectState()
    state.open(tmp_path / "first")
    request = state.request(JobName.REVIEW, ("a", "b", 1), ("solution",))
    state.open(tmp_path / "second")
    assert not state.accepts(request)


def test_new_request_supersedes_selection():
    """New request supersedes the previous selection."""
    state = ProjectState()
    first = state.request(JobName.REVIEW, ("a", "b", 1))
    second = state.request(JobName.REVIEW, ("a", "b", 2))
    assert not state.accepts(first)
    assert state.accepts(second)


def test_notification_sees_published_view():
    """Notification sees the published view."""
    state = ProjectState()
    events = []
    state.subscribe(lambda fields: events.append((fields, state.view.solution)))
    state.update(solution="s0002")
    assert events == [(frozenset({"solution"}), "s0002")]


def test_closing_detaches_subscribers():
    """Closing detaches project subscribers."""
    state = ProjectState()
    changes = []
    unsubscribe = state.subscribe(changes.append)
    state.close()

    state.update(solution="later")
    unsubscribe()

    assert changes == []


def test_same_pair_keeps_review_face():
    """Selecting the reverse branch keeps the face already open in Review."""
    state = ProjectState()
    state.select_overlap(("second", "first"))
    state.select_overlap_face(("first", "second"), 2, "joint")
    state.select_overlap(("first", "second"))

    assert state.selection.current == OverlapKey(("first", "second"), 2)


def test_reselecting_emits_one_notification():
    """Projecting the same keys does not publish a second change."""
    state = ProjectState()
    notifications = []
    record = ObservationKey(("cone", "second", "C1"))
    state.subscribe(notifications.append)

    state.update_selection(ObservationKey, (record,))
    state.update_selection(ObservationKey, (record,), current=record)

    assert notifications == [frozenset({"selection"})]


def test_open_drops_chosen_items():
    """Opening another project clears the preceding project selection."""
    state = ProjectState()
    record = ObservationKey(("cone", "second", "C1"))
    state.update_selection(ObservationKey, (record,))

    state.open(None)

    assert state.selection.keys == ()
