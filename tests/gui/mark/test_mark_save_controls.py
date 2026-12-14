from __future__ import annotations

import pytest
from tests.support.photo_testbed import make_photo_window, qapp
from tests.support.photo_testbed import mark_window
from tests.support.mark_export_testbed import close_without_retry, save_sticker, mark_export_window


pytestmark = pytest.mark.rendering


def test_save_all_keeps_empty_scan(mark_export_window):
    """Save all saves the deletion of the last group."""
    from tests.support.project_records import load_plane_doc

    window = mark_export_window
    plane_id = save_sticker(window)
    browser = window.mark_page.browser
    model = browser.tree.model()
    browser.tree.setCurrentIndex(model.index(0, 0, model.index(0, 0)))
    browser.delete_btn.click()

    assert browser.save_all_btn.isEnabled()
    browser.save_all_btn.click()
    assert load_plane_doc(window.mark_page.state.project_dir, plane_id) is None
    assert not browser.save_all_btn.isEnabled()


@pytest.fixture
def picked_in_first_scan(qapp, qtbot, tmp_path):
    """Pick a plane in a dense cloud, then open a scan without groups."""
    import numpy as np

    from cloudet.core.plyio import write_ply_xyz
    from tests.support.photo_testbed import project_walls, write_photo_project
    from tests.support.register_testbed import project_window

    project = write_photo_project(tmp_path)
    points = project_walls(110, 2.0)
    points += np.random.default_rng(34).normal(0, 0.02, points.shape)
    write_ply_xyz(project / "ply" / "scan_1.ply", points)

    with project_window(project) as window:
        window.show()
        window.set_workspace("mark")
        mark = window.mark_page
        try:
            qtbot.waitUntil(mark.isVisible)
            browser = mark.browser
            mark.settings_panel.s_radius.setValue(22)
            mark.settings_panel.apply_btn.click()
            browser.snap_front_cb.setChecked(False)
            browser.plane_actions.pick_point((1000, 100, 100))
            qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
            assert len(mark.edits.planes) == 1

            second_scan = browser.tree.model().index(1, 0)
            browser.tree.doubleClicked.emit(second_scan)
            qtbot.waitUntil(lambda: mark.state.open_scan == "scan_2" and not window.job_queue.sequence.busy)
            yield mark
        finally:
            close_without_retry(window)


def test_save_all_covers_other_scans(picked_in_first_scan):
    """Save all is available when another scan has edits."""
    browser = picked_in_first_scan.browser
    assert browser.save_all_btn.isEnabled()
    browser.save_all_btn.click()
    assert not browser.save_all_btn.isEnabled()


def test_dirty_badge_stays_with_scan(picked_in_first_scan):
    """Unsaved badge stays with the edited scan."""
    tree = picked_in_first_scan.browser.tree
    model = tree.model()
    badges = {model.index(row, 0).data().split()[0] for row in range(model.rowCount())
              if "unsaved" in model.index(row, 1).data()}
    assert badges == {"scan_1"}
