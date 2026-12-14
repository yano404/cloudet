"""Check that a selected overlap still has the point files used to find it."""

from dataclasses import replace
from threading import Event

import pytest

from cloudet.data.scans import load_scans, resolve_cloud_path, save_scans
from cloudet.gui.common.errors import UserError
from cloudet.register import overlap_review
from tests.gui.register.test_overlap_review_view import reviewed_overlap
from tests.support.adjustment_window_testbed import adjusted, project, qapp, walls
from tests.support.window_actions import wait_for_result


@pytest.mark.rendering
def test_rejects_changed_cloud_pointer(reviewed_overlap):
    window, _ = reviewed_overlap
    positions = window.register_panes.scans_tab
    root = window.project_state.view.root
    scans = load_scans(root)
    current = scans.get(positions.look_result.source)
    replacement = root / "replacement.ply"
    replacement.write_bytes(resolve_cloud_path(root, current).read_bytes())
    scans.scans = [replace(scan, cloud=replacement.name) if scan.id == current.id else scan for scan in scans]
    save_scans(root, scans)

    with pytest.raises(UserError, match="scan files changed"):
        positions.review_face(0, "joint")


@pytest.fixture
def completed_closed_review(reviewed_overlap, qtbot, monkeypatch):
    window, _ = reviewed_overlap
    window.show()
    window.dockset.raise_("review")
    panes = window.register_panes
    dock = panes.review_dock
    review = panes.face_review
    started, release = Event(), Event()
    calculate = overlap_review.face_review

    def held_face(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "face_review", held_face)
    try:
        review.place["alone"].click()
        wait_for_result(qtbot, started.is_set)
        assert dock.close()
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    return window, dock, review


@pytest.mark.rendering
def test_reopen_presents_latest_result(completed_closed_review):
    _, dock, review = completed_closed_review
    assert dock.isHidden()
    assert review.placement == "joint"

    dock.toggleViewAction().trigger()

    assert dock.isVisible()
    assert review.placement == "alone"


@pytest.mark.rendering
def test_closed_pane_clears_progress(completed_closed_review):
    window, _, _ = completed_closed_review

    assert not window.status_message(workspace="register").startswith("Reviewing face")
