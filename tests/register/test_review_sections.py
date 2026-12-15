"""Keep the local face context while moving Review's sections."""

from threading import Event

import numpy as np
import pytest
from pyqtgraph import ImageItem
from PySide6.QtWidgets import QMessageBox

from cloudet.gui.common.jobs import JobName
from cloudet.register import overlap_review
from tests.support.register_testbed import adjusted_template, overlap_root, overlap_window
from tests.support.window_actions import tab


pytestmark = pytest.mark.rendering


@pytest.fixture
def moved_review_section(overlap_window, qtbot):
    window = overlap_window
    tab(window.register_panes.tabs, "Positions")
    window.register_panes.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.register_panes.scans_tab.overlap_card.details.table.model().rowCount() > 0 and not window.job_queue.active, timeout=120_000)
    window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
    qtbot.waitUntil(lambda: window.register_panes.face_review.matches_selection and not window.job_queue.active, timeout=120_000)
    review = window.register_panes.face_review.review
    legend = review.plots.legend_list.item(0)
    maps = [item for item in review.plots.proj_plot.items() if isinstance(item, ImageItem)]
    clouds = review_cloud_addresses(review)
    previous = review.zoom.actors["line_v"].GetMapper().GetInput().points.copy()
    coordinate = review.data.cross_u + 2 * review.face.bin_mm

    review.select_at(coordinate, review.data.cross_v)

    return review, legend, maps, clouds, previous, coordinate


def review_cloud_addresses(review):
    return {name: actor.GetAddressAsString("") for name, actor in review.zoom.actors.items() if name.startswith("p_")}


def test_moving_section_keeps_map_items(moved_review_section):
    review, legend, maps, _, _, _ = moved_review_section
    assert review.plots.legend_list.item(0) is legend
    assert maps and all(item in review.plots.proj_plot.items() for item in maps)


def test_moving_section_keeps_cloud_actors(moved_review_section):
    review, _, _, clouds, _, _ = moved_review_section
    assert clouds and clouds == review_cloud_addresses(review)


def test_moving_section_updates_cross_line(moved_review_section):
    review, _, _, _, previous, coordinate = moved_review_section
    updated = review.zoom.actors["line_v"].GetMapper().GetInput().points
    assert not np.array_equal(updated, previous)
    np.testing.assert_allclose(updated[:, 0], coordinate)


def test_new_unreviewable_face_wins(overlap_window, monkeypatch, qtbot):
    """Nonreviewable face supersedes pending selection."""
    from dataclasses import replace
    from threading import Event

    from cloudet.register import overlap_review

    window = overlap_window
    tab(window.register_panes.tabs, "Positions")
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
    window.register_panes.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.register_panes.scans_tab.overlap_card.details.table.model().rowCount() == 2 and not window.job_queue.active, timeout=120_000)
    try:
        window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
        qtbot.waitUntil(started.is_set)
        window.register_panes.scans_tab.overlap_card.details.table.selectRow(1)
        assert "not for this surface" in window.statusBar().currentMessage()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.job_queue.active, timeout=120_000)
    assert not window.register_panes.face_review.matches_selection
    assert not window.placed_view.overlay_lines


@pytest.fixture
def displayed_review(overlap_window, qtbot):
    _open_review_face(overlap_window, qtbot)
    return overlap_window


def test_placement_waits_for_result(displayed_review, qtbot, monkeypatch):
    """Placement changes when its result arrives."""
    window = displayed_review
    view = window.register_panes.face_review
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
    qtbot.waitUntil(lambda: not window.job_queue.active, timeout=120_000)
    assert view.place["alone"].isChecked()
    assert "ICP only =" in view.head.toolTip()


def test_failed_placement_keeps_result(displayed_review, qtbot, monkeypatch):
    """Failed placement keeps the displayed result."""
    from cloudet.core.calculation_errors import CalculationRefused

    window = displayed_review
    view = window.register_panes.face_review
    heading = view.head.toolTip()
    window.actions.raise_errors = False

    def refuse(*args, **kwargs):
        raise CalculationRefused("the solution changed")

    monkeypatch.setattr(overlap_review, "face_review", refuse)
    view.place["alone"].click()
    qtbot.waitUntil(lambda: not window.job_queue.active)
    assert window.actions.errors == ["review: the solution changed"]
    window.actions.errors.clear()
    for message in window.findChildren(QMessageBox):
        message.close()
    assert view.place["joint"].isChecked()
    assert view.head.toolTip() == heading


def _without_blocks(root, archive):
    from cloudet.data.block_cache import blocks_dir

    archive.mkdir()
    for scan in ("a", "b"):
        blocks_dir(root, scan).rename(archive / scan)


def _open_review_face(window, qtbot):
    tab(window.register_panes.tabs, "Positions")
    window.register_panes.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.register_panes.scans_tab.overlap_card.details.table.model().rowCount() > 0 and not window.job_queue.active, timeout=120_000)
    window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
    qtbot.waitUntil(lambda: window.register_panes.face_review.matches_selection and not window.job_queue.active, timeout=120_000)


def test_open_prepares_missing_blocks(overlap_window, tmp_path, qtbot):
    """Opening review prepares missing blocks."""
    from cloudet.data.block_cache import has_source_blocks

    root = overlap_window.project_state.view.root
    _without_blocks(root, tmp_path / "previous-blocks")
    _open_review_face(overlap_window, qtbot)

    assert all(has_source_blocks(root, scan) for scan in ("a", "b"))


def test_read_only_leaves_blocks_unwritten(overlap_window, tmp_path, qtbot, monkeypatch):
    """Read only review leaves missing blocks unwritten."""
    from cloudet.data.block_cache import blocks_dir
    from cloudet.gui.project_files import ProjectFiles
    from tests.support.register_testbed import open_window

    root = overlap_window.project_state.view.root
    _without_blocks(root, tmp_path / "previous-blocks")
    monkeypatch.setattr(ProjectFiles, "_warn_project_open", lambda *_: None)

    with open_window(qtbot, root) as read_only:
        _open_review_face(read_only, qtbot)
        assert not any(blocks_dir(root, scan).exists() for scan in ("a", "b"))


def test_overlap_use_can_change_during_build(overlap_window, tmp_path, qtbot, monkeypatch):
    """Overlap use can change while review builds blocks."""
    from cloudet.core import plyio
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    window = overlap_window
    root = window.project_state.view.root
    _without_blocks(root, tmp_path / "previous-blocks")
    tab(window.register_panes.tabs, "Positions")
    window.register_panes.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.register_panes.scans_tab.overlap_card.details.table.model().rowCount() > 0 and not window.job_queue.active, timeout=120_000)
    original = plyio.iter_ply_xyz
    entered, release = Event(), Event()

    def paused(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(30), "the use change waited for block preparation"
        yield from original(*args, **kwargs)

    monkeypatch.setattr(plyio, "iter_ply_xyz", paused)
    try:
        window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
        qtbot.waitUntil(entered.is_set)
        window.register_panes.scans_tab.overlap_card.details.use.setChecked(False)
        assert any(entry.scans == ("a", "b") for entry in load_edge_exclusions(root))
        assert JobName.REVIEW in window.job_queue.active
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.job_queue.active, timeout=120_000)


def test_review_falls_back_to_point_file(overlap_window, tmp_path, qtbot, monkeypatch):
    """Review reads point files when blocks will not fit."""
    from types import SimpleNamespace

    from cloudet.data import block_cache

    window = overlap_window
    root = window.project_state.view.root
    _without_blocks(root, tmp_path / "previous-blocks")
    monkeypatch.setattr(block_cache, "disk_usage", lambda _path: SimpleNamespace(free=0))

    _open_review_face(window, qtbot)

    assert window.register_panes.face_review.rows
    assert not any(block_cache.blocks_dir(root, scan).exists() for scan in ("a", "b"))
    assert window.statusBar().currentMessage().count("not enough free space") == 1


def test_close_skips_late_point_read(overlap_window, tmp_path, qtbot, monkeypatch):
    """Closing during block preparation skips the point file read."""
    from cloudet.register import review_blocks
    from cloudet.surfaces import face_crops

    window = overlap_window
    _without_blocks(window.project_state.view.root, tmp_path / "previous-blocks")
    tab(window.register_panes.tabs, "Positions")
    window.register_panes.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: window.register_panes.scans_tab.overlap_card.details.table.model().rowCount() > 0 and not window.job_queue.active, timeout=120_000)
    entered, release = Event(), Event()
    reads = []

    def wait_for_cancel(*_args, cancelled, **_options):
        entered.set()
        assert release.wait(30), "the window did not request cancellation"
        assert cancelled()
        return None

    def read_points(*args, **kwargs):
        reads.append(args[1])
        raise AssertionError("a cancelled Review must not read a point file")

    monkeypatch.setattr(review_blocks, "prepare_source_blocks", wait_for_cancel)
    monkeypatch.setattr(face_crops, "read_crop", read_points)
    window.register_panes.scans_tab.overlap_card.details.table.selectRow(0)
    try:
        qtbot.waitUntil(entered.is_set)
        worker = window.job_queue.active[JobName.REVIEW]
        stop = worker.stop

        def cancel():
            stop()
            release.set()

        monkeypatch.setattr(worker, "stop", cancel)
        assert window.close()
        assert worker.isFinished() and worker.error is None
        assert reads == []
    finally:
        release.set()


def test_closing_review_suspends_its_canvas(displayed_review, qtbot):
    panes = displayed_review.register_panes
    dock = panes.review_dock
    zoom = panes.face_review.review.zoom

    assert dock.close()
    qtbot.waitUntil(lambda: not zoom.isVisible())

    assert zoom.suppress_rendering
    assert not displayed_review.view_controls.actions["review"].isChecked()


def test_view_reopens_the_same_review_canvas(displayed_review, qtbot):
    panes = displayed_review.register_panes
    zoom = panes.face_review.review.zoom
    assert panes.review_dock.close()

    displayed_review.view_controls.actions["review"].trigger()
    qtbot.waitUntil(zoom.isVisible)

    assert panes.face_review.review.zoom is zoom
    assert displayed_review.view_controls.actions["review"].isChecked()


def test_another_overlap_keeps_review_closed(overlap_root, qtbot):
    from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
    from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans
    from cloudet.data.settings import load_settings
    from cloudet.register.overlaps import compute_edges
    from cloudet.register.results import adjust_project
    from tests.support.register_testbed import open_window

    scans = load_scans(overlap_root)
    third_position = DevicePosition("third", "Third")
    write_ply_xyz(overlap_root / "c.ply", read_ply_xyz(overlap_root / "a.ply") + [-0.35, 0.12, 0.19])
    save_scans(overlap_root, ScanSet([*scans, Scan("c", "c.ply", position_id=third_position.id)],
                                    (*scans.positions, third_position)))
    settings = load_settings(overlap_root)
    compute_edges(overlap_root, settings.registration)
    adjust_project(overlap_root, settings.registration)

    with open_window(qtbot, overlap_root) as window:
        _open_review_face(window, qtbot)
        assert window.register_panes.review_dock.close()
        positions = window.register_panes.scans_tab
        window.register_panes.select_overlap(("a", "c"))
        qtbot.waitUntil(lambda: not window.job_queue.active)

        chosen = positions.look_result
        assert {chosen.source, chosen.target} == {"a", "c"}
        assert window.register_panes.review_dock.isHidden()


def test_close_releases_hidden_review(displayed_review, qtbot):
    """Window close releases the hidden review canvas."""
    from vtkmodules.vtkCommonCore import vtkCommand

    window = displayed_review
    panes = window.register_panes
    zoom = panes.face_review.review.zoom
    assert panes.review_dock.close()
    frames = []
    zoom.ren_win.AddObserver(vtkCommand.EndEvent, lambda *_: frames.append(True))
    zoom.render()

    assert window.close()
    qtbot.waitUntil(lambda: not window.isVisible())

    assert zoom.render_window is None
    assert not frames


@pytest.fixture
def review_ready_while_in_mark(overlap_window, qtbot, monkeypatch):
    window = overlap_window
    panes = window.register_panes
    tab(panes.tabs, "Positions")
    panes.select_overlap(("a", "b"))
    qtbot.waitUntil(lambda: panes.scans_tab.overlap_card.details.table.model().rowCount() > 0 and not window.job_queue.active, timeout=120_000)
    started, release = Event(), Event()
    calculate = overlap_review.face_review

    def held_review(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "face_review", held_review)
    panes.scans_tab.overlap_card.details.table.selectRow(0)
    try:
        qtbot.waitUntil(started.is_set)
        window.set_workspace("mark")
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.job_queue.active, timeout=120_000)
    return window


def test_review_does_not_draw_in_mark(review_ready_while_in_mark):
    """Review does not render while mark is visible."""
    face_review = review_ready_while_in_mark.register_panes.face_review
    assert face_review.review.face is None


def test_return_shows_waiting_review(review_ready_while_in_mark, qtbot):
    """Returning to register displays the waiting review."""
    window = review_ready_while_in_mark
    window.set_workspace("register")

    qtbot.waitUntil(lambda: window.register_panes.face_review.matches_selection, timeout=120_000)
    assert window.register_panes.face_review.review.face is not None


def test_return_drops_stale_review(review_ready_while_in_mark, qtbot):
    """Returning to register drops review of changed inputs."""
    from dataclasses import replace

    from cloudet.data.settings import load_settings, save_settings

    window = review_ready_while_in_mark
    root = window.project_state.view.root
    settings = load_settings(root)
    changed = replace(settings.rules, review_band_mm=settings.rules.review_band_mm + 1)
    save_settings(root, replace(settings, rules=changed))

    window.set_workspace("register")
    qtbot.waitUntil(lambda: not window.job_queue.active, timeout=120_000)

    assert window.register_panes.face_review.review.face is None
