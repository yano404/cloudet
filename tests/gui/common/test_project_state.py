"""Project changes notify consumers independently of the window."""

from cloudet.data.object_faces import Face
from cloudet.data.objects import Objects
from cloudet.gui.common.jobs import JobName
from cloudet.gui.project_selection import FaceKey, ObservationKey, OverlapKey, PlaneKey
from cloudet.gui.project_state import ProjectState
from tests.support.mark_model_testbed import plane_model, plane_region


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


def test_mark_opens_on_chosen_plane():
    """The first Mark view publishes the existing plane choice immediately."""
    state = ProjectState()
    model, _ = plane_model(scan=(plane_region(0), plane_region(1)))
    picked = PlaneKey("scan", 1)
    state.update_selection(PlaneKey, (picked,))
    state.bind_mark(model)
    displayed = []
    state.subscribe(lambda fields: displayed.append(model.view().active_plane_id) if "mark" in fields else None)

    state.open_mark_scan("scan")

    assert displayed == [1]


def test_deleted_face_loses_its_choice():
    """A saved face deletion retires its selection before notifying views."""
    state = ProjectState()
    state.publish_objects(Objects(unassigned=[Face("top", "Top")]))
    state.update_selection(FaceKey, (FaceKey("top"),))
    seen = []
    state.subscribe(lambda _parts: seen.append(state.selection.current))

    state.publish_objects(Objects())

    assert seen == [None]
