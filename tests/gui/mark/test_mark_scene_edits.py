"""Select planes and resolve duplicate sticker names in the scan view."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QToolButton

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.marker_types import marker_point
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings
from cloudet.data.objects import Objects
from cloudet.gui.common.mark_assignment import mark_assignment_commands
from cloudet.gui.mark.duplicate_stickers import DUPLICATE_COLOUR
from cloudet.gui.project_selection import CircleKey, PlaneKey
from cloudet.mark.sticker_measurements import measure_marker_point
from cloudet.mark.sticker_table import sticker_table
from cloudet.surfaces.mark_guides import read_mark_guides
from tests.support.register_testbed import open_window
from tests.support.mark_face_testbed import sticker_face
from tests.support.sticker_testbed import sticker_circle
from tests.gui.mark.test_mark_behavior import select_tree_row, tree_row
from tests.support.window_actions import screen_point, wait_for_result


pytestmark = pytest.mark.rendering


CENTRES = ((-45., 0., 12.), (45., 0., 12.08))


def write_mark_scene(root, centres=CENTRES):
    """Create separated, sampled flat patches that can be merged."""
    axis = np.linspace(-24.0, 24.0, 41)
    u, v = (values.ravel() for values in np.meshgrid(axis, axis))
    generator = np.random.default_rng(11)
    patches = []
    for centre in centres:
        normal = generator.normal(0., 0.003, len(u))
        patches.append(np.column_stack((u, v, normal)) + centre)
    cloud = np.vstack(patches)
    write_ply_xyz(root / "sample.ply", cloud)
    save_scans(root, ScanSet([Scan("sample", "sample.ply", fixed=True)]))
    defaults = CloudetSettings()
    save_settings(root, replace(defaults, registration=RegistrationParams(use_edges=False, use_photogrammetry=False)))
    return len(u)


def add_mark_regions(mark, count, name=None, *, centres=CENTRES, first=0):
    """Set patch fits, optionally with a sticker on each."""
    model = mark.window().project_state.mark
    for plane, centre in enumerate(centres, start=first):
        points = np.arange(plane * count, (plane + 1) * count)
        geometry = {"normal": [0., 0., 1.], "d": -centre[2], "threshold_mm": 0.03, "mad_sigma_mm": 0.003,
                    "n_points": count, "status": "ok", "inlier_local": np.arange(count)}
        circles = [] if name is None else [
            {"circle_index": 0, "name": name, "center": centre, "normal": [0., 0., 1.], "diameter_mm": 20.32,
             "status": "ok", "reasons": ["circular_feature"],
             "dot": {"face_xyz": centre, "normal": [0., 0., 1.], "height_mm": 0.3, "n_dot": 60}},
        ]
        model.add_plane(points, fit={"plane": geometry, "circles": circles})


@pytest.fixture
def mark_scene(tmp_path, qtbot, request):
    centres = getattr(request, "param", CENTRES)
    count = write_mark_scene(tmp_path, centres)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.open_scan == "sample" and page.state.base_display_xyz is not None)
        add_mark_regions(page, count, centres=centres)
        wait_for_result(qtbot, lambda: page.face.has_current_map, timeout=5_000)
        plotter = window.view3d.plotter
        plotter.camera_position = [(0., 0., 310.), (0., 0., 12.), (0., 1., 0.)]
        plotter.reset_camera_clipping_range()
        yield page


def click_plane(mark, plane, modifiers=Qt.NoModifier):
    plotter = mark.window().view3d.plotter
    QTest.mouseClick(plotter, Qt.LeftButton, modifiers, pos=screen_point(plotter, CENTRES[plane]))


def test_shift_click_updates_browser_rows(qtbot, mark_scene):
    """Shift click selects the same rows in the browser."""
    tree = mark_scene.browser.tree
    click_plane(mark_scene, 0)
    wait_for_result(qtbot, lambda: mark_scene.browser.plane_tree.selected_plane_ids() == [0], timeout=5_000)
    wait_for_result(qtbot, lambda: mark_scene.face.has_current_map, timeout=5_000)

    click_plane(mark_scene, 1, Qt.ShiftModifier)
    wait_for_result(qtbot, lambda: mark_scene.browser.plane_tree.selected_plane_ids() == [0, 1], timeout=5_000)

    assert all(tree.selectionModel().isSelected(tree_row(tree, ("plane", index))) for index in (0, 1))
    selected = mark_scene.window().project_state.selection
    assert set(selected.of_type(PlaneKey)) == {PlaneKey("sample", 0), PlaneKey("sample", 1)}


def test_first_mark_visit_reveals_target(tmp_path, qtbot):
    """Show in mark selects the requested plane on first entry."""
    count = write_mark_scene(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        page = window.mark_page
        wait_for_result(qtbot, lambda: page.state.base_display_xyz is not None)
        add_mark_regions(page, count)
        window.project_state.mark.save()
    guide = next(guide for guide in read_mark_guides(tmp_path, {"sample": np.eye(4)}) if guide.plane_id == 1)

    with open_window(qtbot, tmp_path) as window:
        assert window.mark_page is None
        commands = dict(mark_assignment_commands(window, guide, None, None, Objects(), save=None))
        commands["Show in Mark"]()
        wait_for_result(qtbot, lambda: window.mark_page.browser.plane_tree.selected_plane_ids() == [guide.plane_id])


def test_selection_previews_merge_opening(qtbot, mark_scene):
    """A tree selection previews the opening before merge."""
    tree = mark_scene.browser.tree
    for index in (0, 1):
        select_tree_row(tree, ("plane", index))
    wait_for_result(qtbot, mark_scene.browser.merge_btn.isEnabled)

    assert mark_scene.merge_preview.result.maximum.distance_mm == pytest.approx(0.08, abs=0.005)
    assert "2 planes · up to 0.08" in mark_scene.merge_preview.label.text()
    assert mark_scene.merge_preview.label.text().endswith("mm apart")


def test_merge_confirms_unfitted_planes(qtbot, mark_scene, monkeypatch):
    """Unfitted planes require merge confirmation."""
    window = mark_scene.window()
    model = window.project_state.mark
    model.update_plane(0, fit=None)
    model.select_planes({0, 1}, 0)
    shown = []

    def cancel(dialog):
        shown.extend(label.text() for label in dialog.findChildren(QLabel))
        return QDialog.Rejected

    monkeypatch.setattr(window.dialogs, "run", cancel)
    wait_for_result(qtbot, mark_scene.browser.merge_btn.isEnabled)
    mark_scene.browser.merge_btn.click()

    assert shown == ["The opening could not be checked: some planes have no fit with enough points. Merge anyway?"]
    assert len(mark_scene.edits.planes) == 2


@pytest.fixture
def merge_with_stickers(tmp_path, qtbot, monkeypatch, request):
    centres = ((-35., 0., 0.), (35., 0., 0.))
    cloud = sticker_face(tuple((x, y, 0.3) for x, y, _ in centres))
    write_ply_xyz(tmp_path / "sample.ply", cloud)
    save_scans(tmp_path, ScanSet([Scan("sample", "sample.ply", fixed=True)]))
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("mark")
        mark = window.mark_page
        wait_for_result(qtbot, lambda: mark.state.base_display_xyz is not None)
        model = window.project_state.mark
        points = mark.state.full_points
        observations = []
        for index, centre in enumerate(centres):
            indices = np.flatnonzero((points[:, 0] < 0) if index == 0 else (points[:, 0] >= 0))
            circle = sticker_circle(0, centre, name=f"Sticker {index}", reasons=["circular_feature"])
            circle["dot"] = dot = measure_marker_point(circle, points[indices])
            geometry = {"normal": [0., 0., 1.], "d": 0., "status": "ok", "n_points": len(indices),
                        "inlier_local": np.arange(len(indices)), "threshold_mm": 0.1, "mad_sigma_mm": 0.015}
            plane = model.add_plane(indices, name=f"Patch {index}", fit={"plane": geometry, "circles": [circle]})
            observations.append(Observation("sample", circle["name"], marker_point(circle), use=index == 0,
                                            kind="sticker", normal=dot["normal"], face_xyz=dot["face_xyz"],
                                            offset_mm=dot["height_mm"], plane_id=plane, circle_index=0,
                                            sigma_mm=0.12, note="Hand reviewed"))
        save_markers(tmp_path, MarkerSet(observations))
        if getattr(request, "param", False):
            from cloudet.mark import merge_fit

            remeasure = merge_fit.measure_scan_markers

            def shifted(planes, *args, **kwargs):
                edits, unavailable = remeasure(planes, *args, **kwargs)
                second = planes[0].entities("circle")[1]
                dot = {**second["dot"], "height_mm": second["dot"]["height_mm"] + 0.02}
                edits.append((planes[0].id, second["circle_index"], {"dot": dot}))
                return edits, unavailable

            monkeypatch.setattr(merge_fit, "measure_scan_markers", shifted)
        previous = model.planes()
        model.select_planes({plane.id for plane in previous})
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Accepted)
        wait_for_result(qtbot, mark.browser.merge_btn.isEnabled)
        mark.browser.merge_btn.click()
        wait_for_result(qtbot, lambda: len(model.planes()) == 1 and not window.job_queue.sequence.busy, timeout=30_000)
        yield window, model, previous


def test_merge_refits(merge_with_stickers):
    _, model, previous = merge_with_stickers
    merged, = model.planes()

    assert merged.fit["plane"]["n_points"] > max(len(plane.indices) for plane in previous)
    np.testing.assert_array_equal(merged.indices, np.union1d(*[plane.indices for plane in previous]))


def test_merge_carries_reviewed_stickers(tmp_path, merge_with_stickers):
    """A retained sticker keeps the review of its measurement."""
    _, model, _ = merge_with_stickers
    merged, = model.planes()
    model.save()
    _, proposed = sticker_table(tmp_path, ["sample"], include_warned=True)
    first, second = proposed.markers.observations

    assert (first.marker, second.marker) == ("Sticker 0", "Sticker 1")
    assert not second.use and second.note == "Hand reviewed" and second.sigma_mm == 0.12
    assert merged.fit["circles"][1]["merge_source"] == "Patch 1/Sticker 1"


def test_undo_restores_original_fits(merge_with_stickers):
    window, model, previous = merge_with_stickers

    window.edit_history.action.trigger()

    assert tuple(plane.digest for plane in model.planes()) == tuple(plane.digest for plane in previous)


@pytest.mark.parametrize("merge_with_stickers", [True], indirect=True)
@pytest.mark.parametrize("rename", ["no rename", "before Save All", "after Save All"])
def test_undo_restores_sticker_review(tmp_path, qtbot, merge_with_stickers, rename):
    """Restore the reviewed measurement after saving, including when a rename was saved."""
    window, model, _ = merge_with_stickers
    mark = window.mark_page
    mark.stickers.include_warned.setChecked(True)

    def rename_plane():
        merged, = model.planes()
        item = mark.browser.tree.currentIndex()
        assert item.data() == merged.name
        item.model().setData(item, "Renamed plane")

    if rename == "before Save All":
        rename_plane()
    mark.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    remeasured, = (row for row in load_markers(tmp_path) if row.marker == "Sticker 1")
    assert remeasured.use and remeasured.sigma_mm == mark.stickers.sigma.value()
    if rename == "after Save All":
        rename_plane()
        mark.browser.save_all_btn.click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    if rename != "no rename":
        window.edit_history.action.trigger()
    window.edit_history.action.trigger()
    mark.browser.save_all_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    restored, = (row for row in load_markers(tmp_path) if row.marker == "Sticker 1")
    assert not restored.use
    assert restored.note == "Hand reviewed"
    assert restored.sigma_mm == 0.12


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
    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, target.points[0]))
    wait_for_result(qtbot, lambda: model.plane(0).entity("circle", 0)["name"] == "S002", timeout=5_000)

    window.edit_history.action.trigger()

    assert [model.plane(plane).entity("circle", 0)["name"] for plane in (0, 1)] == ["S001", "S001"]


@pytest.fixture
def failed_opening(qtbot, mark_scene, monkeypatch):
    from cloudet.gui.mark import merge_preview

    measure = merge_preview.measure_openings

    def fail(*_args):
        raise OSError("Could not measure the opening")

    monkeypatch.setattr(merge_preview, "measure_openings", fail)
    for index in (0, 1):
        select_tree_row(mark_scene.browser.tree, ("plane", index))
    wait_for_result(qtbot, lambda: "Opening check failed" in mark_scene.merge_preview.label.text(), timeout=5_000)
    monkeypatch.setattr(merge_preview, "measure_openings", measure)
    return mark_scene


def test_a_failed_opening_cannot_merge(failed_opening):
    assert not failed_opening.browser.merge_btn.isEnabled()

    failed_opening.browser.plane_tree.edits.merge_selected()

    assert len(failed_opening.edits.planes) == 2


def test_a_failed_opening_can_be_retried(qtbot, failed_opening):
    label = failed_opening.merge_preview.label
    assert "Could not measure the opening" in label.toolTip()
    label.linkActivated.emit("retry")
    wait_for_result(qtbot, failed_opening.browser.merge_btn.isEnabled, timeout=5_000)

    assert "mm apart" in label.text()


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


@pytest.mark.parametrize("mark_scene", [(*CENTRES, (0., 72., 13.5))], indirect=True)
def test_late_preview_keeps_latest_selection(qtbot, mark_scene, monkeypatch):
    """Merge uses the replacement selection after a late opening."""
    from cloudet.gui.mark import merge_preview

    calculate = merge_preview.measure_openings
    ready, release = Event(), Event()

    def pause_larger_opening(cloud, supports, cancelled):
        if len(supports) != 3:
            return calculate(cloud, supports, cancelled)
        result = calculate(cloud, supports)
        ready.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(merge_preview, "measure_openings", pause_larger_opening)
    model = mark_scene.window().project_state.mark
    try:
        model.select_planes({0, 1, 2}, 0)
        wait_for_result(qtbot, ready.is_set)
        model.select_planes({0, 1}, 0)
        assert not mark_scene.browser.merge_btn.isEnabled()
    finally:
        release.set()
    wait_for_result(qtbot, mark_scene.browser.merge_btn.isEnabled)
    assert mark_scene.merge_preview.result.maximum.distance_mm == pytest.approx(.08, abs=.005)

    def unexpected_confirmation(_dialog):
        pytest.fail("the opening of the removed plane was used for confirmation")

    monkeypatch.setattr(mark_scene.window().dialogs, "run", unexpected_confirmation)
    mark_scene.browser.merge_btn.click()
    wait_for_result(qtbot, lambda: not mark_scene.window().job_queue.sequence.busy)
    assert tuple(plane["id"] for plane in mark_scene.edits.planes) == (0, 2)


@pytest.fixture
def sticker_rows(duplicate_warning):
    page = duplicate_warning
    tree = page.browser.tree
    plane = tree_row(tree, ("plane", 0))
    return page, plane, tree.model().index(0, 0, plane)


def test_stickers_start_collapsed(sticker_rows):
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
        plotter.camera_position = [(0., 0., 310.), (0., 0., 12.), (0., 1., 0.)]
        plotter.reset_camera_clipping_range()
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
