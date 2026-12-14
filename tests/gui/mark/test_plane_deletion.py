"""Restore the plane and its observations after saving a deletion."""

import pytest

from cloudet.data.layout import scan_dir
from cloudet.data.marker_types import marker_point
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from tests.support.scan_project_testbed import open_mark, sticker_feature, write_saved_features, write_scan_project
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def saved_deletion(tmp_path, qtbot, open_mark):
    root = write_scan_project(tmp_path, ids=("scan_5",))
    circle = sticker_feature(0, (0.0, 0.0, 0.0), name="Reference")
    write_saved_features(scan_dir(root, "scan_5"), [circle])
    dot = circle["dot"]
    previously = Observation("scan_5", "Reference", marker_point(circle), use=False, kind="sticker",
                             normal=dot["normal"], face_xyz=dot["face_xyz"], offset_mm=dot["height_mm"],
                             sigma_mm=0.12, note="Hand reviewed", plane_id=0, circle_index=0)
    save_markers(root, MarkerSet([previously]))
    mark = open_mark(root)
    window = mark.window()
    model = window.project_state.mark
    wait_for_result(qtbot, lambda: model.open_sid == "scan_5" and model.planes())
    original, = model.planes()
    model.select(original.id)
    mark.browser.delete_selection.trigger()
    mark.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert not list(load_markers(root))
    return root, mark, original


def test_undo_restores_saved_vertices(saved_deletion):
    _, mark, original = saved_deletion
    window = mark.window()

    window.edit_history.action.trigger()

    restored, = window.project_state.mark.planes()
    assert restored.digest == original.digest


@pytest.mark.parametrize("workspace", ["mark", "register"])
def test_undo_preserves_sticker_review(saved_deletion, qtbot, workspace):
    root, mark, _ = saved_deletion
    window = mark.window()
    if workspace == "register":
        window.set_workspace("register")
    window.edit_history.action.trigger()

    if workspace == "mark":
        mark.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    observation, = load_markers(root)
    assert (observation.marker, observation.use, observation.sigma_mm, observation.note) == (
        "Reference", False, 0.12, "Hand reviewed",
    )
    assert tuple(window.project_state.view.catalogue.markers) == (observation,)
