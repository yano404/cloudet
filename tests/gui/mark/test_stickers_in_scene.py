"""Warn about duplicate stickers and synchronize their selection."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QToolButton

from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.gui.mark.duplicate_stickers import DUPLICATE_COLOUR
from cloudet.gui.project_selection import CircleKey
from tests.support.register_testbed import open_window
from tests.support.mark_project import CENTRES, add_mark_regions, write_mark_scene
from tests.support.window_actions import screen_point, tree_row, wait_for_result


pytestmark = pytest.mark.rendering


def _look_at_stickers(plotter):
    plotter.camera_position = [(0.0, 0.0, 310.0), (0.0, 0.0, 12.0), (0.0, 1.0, 0.0)]
    plotter.reset_camera_clipping_range()


@pytest.fixture
def duplicate_warning(tmp_path, qtbot):
    count = write_mark_scene(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.open_scan == "sample" and page.state.base_display_xyz is not None)
        add_mark_regions(page, count, "S001")
        wait_for_result(qtbot, lambda: page.face.has_current_map, timeout=5_000)
        warning, = (button for button in window.statusBar().findChildren(QToolButton)
                    if "stickers named" in button.text() and button.isVisible())
        warning.click()
        yield page


def test_warning_marks_both_stickers(duplicate_warning):
    """Warning draws both rings and their distance."""
    strokes, points, targets = duplicate_warning.duplicate_stickers.scene()
    assert len(targets) == 2 and all(stroke.colour == DUPLICATE_COLOUR for stroke in strokes)
    assert "90 mm" in points[0].label


def test_warning_opens_mark_from_measure(qtbot, duplicate_warning):
    """Duplicate warning can return from measure."""
    window = duplicate_warning.window()
    warning, = (button for button in window.statusBar().findChildren(QToolButton)
                if "stickers named" in button.text())

    window.project_state.mark.save()
    for workspace in ("register", "measure"):
        window.set_workspace(workspace)
        assert window.workspace == workspace
        assert warning.isVisible()
    warning.click()

    wait_for_result(qtbot, lambda: len(duplicate_warning.duplicate_stickers.scene()[2]) == 2)
    assert window.workspace == "mark"


def test_renaming_a_red_ring_is_undoable(qtbot, duplicate_warning, monkeypatch):
    page = duplicate_warning
    window = page.window()
    model = window.project_state.mark
    _, _, targets = page.duplicate_stickers.scene()
    target = next(target for target in targets if target.key == ("sample", 0, 0))

    def rename(dialog):
        dialog.setTextValue("S002")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", rename)
    plotter = window.view3d.plotter
    _look_at_stickers(plotter)
    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, target.points[0]))
    wait_for_result(qtbot, lambda: model.plane(0).entity("circle", 0)["name"] == "S002", timeout=5_000)

    window.edit_history.action.trigger()

    assert [model.plane(plane).entity("circle", 0)["name"] for plane in (0, 1)] == ["S001", "S001"]


def test_duplicates_warn_within_scan_only(tmp_path, qtbot):
    """The same sticker name warns only within one scan."""
    count = write_mark_scene(tmp_path)
    scans = ScanSet([Scan("sample", "sample.ply", fixed=True), Scan("other", "sample.ply")])
    save_scans(tmp_path, scans)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.base_display_xyz is not None)
        add_mark_regions(page, count, "S001", centres=CENTRES[:1])
        window.project_state.mark.save()
        page.scans.open_scan("other")
        wait_for_result(qtbot, lambda: page.state.open_scan == "other" and page.face.has_current_map is False
                        and page.state.base_display_xyz is not None)
        add_mark_regions(page, count, "S001", centres=CENTRES[:1])

        def warnings():
            return [button.text() for button in window.statusBar().findChildren(QToolButton)
                    if button.isVisible() and "stickers named" in button.text()]

        assert not warnings()
        add_mark_regions(page, count, "S001", centres=CENTRES[1:], first=1)

        wait_for_result(qtbot, lambda: warnings() == ["2 stickers named S001 in other"])


@pytest.fixture
def sticker_rows(duplicate_warning):
    page = duplicate_warning
    tree = page.browser.tree
    plane = tree_row(tree, ("plane", 0))
    return page, plane, tree.model().index(0, 0, plane)


def test_rows_start_collapsed(sticker_rows):
    page, plane, sticker = sticker_rows

    assert not page.browser.tree.isExpanded(plane)
    assert sticker.data() == "S001"
    assert "h 0.30 mm" in sticker.siblingAtColumn(1).data()


def test_browser_selects_face_marker(qtbot, sticker_rows):
    page, plane, sticker = sticker_rows
    page.browser.tree.expand(plane)
    page.browser.tree.setCurrentIndex(sticker)
    table = page.face.face_markers

    wait_for_result(qtbot, lambda: page.face.has_current_map and table.currentIndex().isValid())
    assert page.edits.selected_circle == 0
    assert page.window().project_state.selection.current == CircleKey("sample", 0, 0)
    assert table.currentIndex().siblingAtColumn(1).data() == "S001"
    assert table.highlight.isVisible()


def test_browser_renames_marker(qtbot, sticker_rows):
    page, plane, sticker = sticker_rows
    page.browser.tree.expand(plane)
    sticker.model().setData(sticker, "S002")

    model = page.window().project_state.mark
    wait_for_result(qtbot, lambda: model.plane(0).entity("circle", 0).get("name") == "S002")


def test_sticker_uses_shared_centre(sticker_rows):
    from cloudet.gui.common.scene_content import sticker_symbol

    page, _, _ = sticker_rows
    _, _, _, centres = page.scan_markers.scene_geometry()
    expected = sticker_symbol("test", CENTRES[0])

    np.testing.assert_allclose(centres[0].position, expected.position)
    assert (centres[0].symbol, centres[0].colour, centres[0].point_size) == (
        expected.symbol, expected.colour, expected.point_size)


@pytest.fixture
def selectable_stickers(tmp_path, qtbot):
    count = write_mark_scene(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.base_display_xyz is not None)
        add_mark_regions(page, count, "First")
        model = window.project_state.mark
        page.edits.edit_entity(1, "circle", 0, name="Second")
        model.select(0, "circle", 0)
        wait_for_result(qtbot, lambda: page.face.has_current_map and page.face.face_markers.currentIndex().isValid())
        plotter = window.view3d.plotter
        _look_at_stickers(plotter)
        yield page


def _assert_sticker_selection(page, identity, name):
    current = page.browser.tree.currentIndex()
    assert page.browser.tree.selectionModel().isSelected(current) and current.data() == name
    assert page.edits.selected_marker == ("sample", identity, 0)
    assert page.face.face_markers.currentIndex().siblingAtColumn(1).data() == name
    _, _, _, centres = page.scan_markers.scene_geometry()
    assert [point.label for point in centres if point.size is not None] == [name]


def test_browser_replaces_previous_sticker(selectable_stickers, qtbot):
    page = selectable_stickers
    tree = page.browser.tree
    for identity, name in ((1, "Second"), (0, "First")):
        plane = tree_row(tree, ("plane", identity))
        page.browser.tree.expand(plane)
        row = tree.model().index(0, 0, plane)
        tree.scrollTo(row)
        y = tree.visualRect(row).center().y()
        qtbot.mouseClick(tree.viewport(), Qt.LeftButton, pos=QPoint(tree.columnWidth(0) // 2, y))
        wait_for_result(qtbot, lambda: page.edits.selected_marker == ("sample", identity, 0), timeout=5_000)
        wait_for_result(qtbot, lambda: page.face.has_current_map and page.face.face_markers.currentIndex().isValid())

        _assert_sticker_selection(page, identity, name)


def test_view_replaces_previous_sticker(selectable_stickers, qtbot):
    page = selectable_stickers
    plotter = page.window().view3d.plotter
    for index, name in ((1, "Second"), (0, "First")):
        point = screen_point(plotter, CENTRES[index])
        qtbot.mouseClick(plotter, Qt.LeftButton, pos=point)
        wait_for_result(qtbot, lambda: page.edits.selected_marker == ("sample", index, 0), timeout=5_000)
        wait_for_result(qtbot, lambda: page.face.has_current_map and page.face.face_markers.currentIndex().isValid())

        _assert_sticker_selection(page, index, name)
