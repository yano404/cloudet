from __future__ import annotations

import pytest
from photo_testbed import make_photo_window, qapp
from photo_testbed import mark_window
from mark_export_testbed import close_without_retry, save_sticker, mark_export_window


pytestmark = pytest.mark.rendering


def test_save_all_saves_the_deletion_of_the_last_group(mark_export_window):
    from support import load_group_doc

    window = mark_export_window
    group_id = save_sticker(window)
    browser = window.mark_page.groups_panel
    browser.tree.setCurrentItem(browser.tree.topLevelItem(0).child(0))
    browser.delete_btn.click()

    assert browser.save_all_btn.isEnabled()
    browser.save_all_btn.click()
    assert load_group_doc(window.mark_page.state.project_dir, group_id) is None
    assert not browser.save_all_btn.isEnabled()


@pytest.fixture
def picked_in_first_scan(qapp, qtbot, tmp_path):
    """Pick a plane in a dense cloud, then open a scan without groups."""
    import numpy as np

    from cloudet.core.plyio import write_ply_xyz
    from photo_testbed import project_walls, write_photo_project
    from register_testbed import project_window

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
            browser = mark.groups_panel
            mark.settings_panel.s_radius.setValue(22)
            mark.settings_panel.apply_btn.click()
            browser.snap_front_cb.setChecked(False)
            browser.planes.pick_point((1000, 100, 100))
            qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
            assert len(mark.edits.groups) == 1

            second_scan = browser.tree.topLevelItem(1)
            browser.tree.itemDoubleClicked.emit(second_scan, 0)
            qtbot.waitUntil(lambda: mark.state.open_scan == "scan_2" and not window.job_queue.sequence.busy)
            yield mark
        finally:
            close_without_retry(window)


def test_save_all_is_available_when_another_scan_has_edits(picked_in_first_scan):
    browser = picked_in_first_scan.groups_panel
    assert browser.save_all_btn.isEnabled()
    browser.save_all_btn.click()
    assert not browser.save_all_btn.isEnabled()


def test_unsaved_badge_stays_with_the_edited_scan(picked_in_first_scan):
    tree = picked_in_first_scan.groups_panel.tree
    badges = {tree.topLevelItem(row).text(0).split()[0] for row in range(tree.topLevelItemCount())
              if "unsaved" in tree.topLevelItem(row).text(1)}
    assert badges == {"scan_1"}
