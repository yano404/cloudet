"""Keep the local face context while moving Review's sections."""

from threading import Event

import numpy as np
import pytest
from pyqtgraph import ImageItem
from PySide6.QtWidgets import QMessageBox

from cloudet.register import overlap_review
from register_testbed import adjusted_template, overlap_root, overlap_window
from window_actions import tab


def test_moving_a_section_keeps_the_map_and_cloud(overlap_window, qtbot):
    window = overlap_window
    tab(window.tabs, "Positions")
    window.scans_tab.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.card_table.rowCount() > 0 and not window.jobs, timeout=15_000)
    window.card_table.selectRow(0)
    qtbot.waitUntil(lambda: window.face_review.current and not window.jobs, timeout=15_000)
    review = window.face_review.review
    legend = review.plots.legend_list.item(0)
    map_items = [item for item in review.plots.proj_plot.items() if isinstance(item, ImageItem)]
    cloud_names = [name for name in review.zoom.actors if name.startswith("p_")]
    clouds = {name: review.zoom.actors[name].GetAddressAsString("") for name in cloud_names}
    prior = review.zoom.actors["line_v"].GetMapper().GetInput().points.copy()
    coordinate = review.data.cross_u + 2 * review.face.bin_mm

    review.select_at(coordinate, review.data.cross_v)

    assert review.plots.legend_list.item(0) is legend
    assert map_items and all(item in review.plots.proj_plot.items() for item in map_items)
    assert clouds and clouds == {name: review.zoom.actors[name].GetAddressAsString("") for name in cloud_names}
    updated = review.zoom.actors["line_v"].GetMapper().GetInput().points
    assert not np.array_equal(updated, prior)
    np.testing.assert_allclose(updated[:, 0], coordinate)


def test_nonreviewable_face_supersedes_pending_selection(overlap_window, monkeypatch, qtbot):
    from dataclasses import replace
    from threading import Event

    from cloudet.register import overlap_review

    window = overlap_window
    tab(window.tabs, "Positions")
    calculate_look = overlap_review.look_at_overlap
    started, release = Event(), Event()
    evaluate_face = overlap_review.face_review

    def with_curved_face(*args, **kwargs):
        look = calculate_look(*args, **kwargs)
        planar = look.found.faces[0]
        curved = replace(planar, kind="curved")
        return replace(look, found=replace(look.found, faces=[planar, curved]))

    def hold_face(*args, **kwargs):
        started.set()
        assert release.wait(10), "the test did not release Review"
        return evaluate_face(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "look_at_overlap", with_curved_face)
    monkeypatch.setattr(overlap_review, "face_review", hold_face)
    window.scans_tab.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.card_table.rowCount() == 2 and not window.jobs, timeout=15_000)
    try:
        window.card_table.selectRow(0)
        qtbot.waitUntil(started.is_set)
        window.card_table.selectRow(1)
        assert "not for this surface" in window.statusBar().currentMessage()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.jobs, timeout=15_000)
    assert not window.face_review.current
    assert not window.view3d.overlay_lines


@pytest.fixture
def displayed_review(overlap_window, qtbot):
    window = overlap_window
    tab(window.tabs, "Positions")
    window.scans_tab.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.card_table.rowCount() > 0 and not window.jobs, timeout=15_000)
    window.card_table.selectRow(0)
    qtbot.waitUntil(lambda: window.face_review.current and not window.jobs, timeout=15_000)
    return window


def test_placement_changes_when_its_result_arrives(displayed_review, qtbot, monkeypatch):
    window = displayed_review
    view = window.face_review
    started, release = Event(), Event()
    calculate = overlap_review.face_review

    def wait_for_release(*args, **kwargs):
        started.set()
        assert release.wait(10), "test did not release Review"
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "face_review", wait_for_release)
    try:
        view.place["alone"].click()
        qtbot.waitUntil(started.is_set)
        assert view.head.text().startswith("Computing ICP only")
        assert view.place["joint"].isChecked()
        assert not view.place["alone"].isChecked()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.jobs, timeout=15_000)
    assert view.place["alone"].isChecked()
    assert "ICP only =" in view.head.toolTip()


def test_failed_placement_keeps_the_displayed_result(displayed_review, qtbot, monkeypatch):
    window = displayed_review
    view = window.face_review
    heading = view.head.toolTip()
    window.raise_errors = False

    def refuse(*args, **kwargs):
        raise ValueError("the solution changed")

    monkeypatch.setattr(overlap_review, "face_review", refuse)
    view.place["alone"].click()
    qtbot.waitUntil(lambda: not window.jobs)
    assert window.errors == ["review: the solution changed"]
    window.errors.clear()
    for message in window.findChildren(QMessageBox):
        message.close()
    assert view.place["joint"].isChecked()
    assert view.head.toolTip() == heading
