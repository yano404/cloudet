"""Exercise the Build controls through the shared survey entry point."""

import json

import pytest
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QToolButton

from cloudet.cli import main
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.common.viewport import PointerRay
from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.measure import build_results_view
from cloudet.gui.measure.build_actions import BuildActions
from cloudet.gui.measure.build_catalogue import BuildSection
from cloudet.gui.measure.construct_icons import construct_icon
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.data.survey.ops import CONSTRUCTION_OPS
from cloudet.measure.survey_workflow import run_survey
from cloudet.gui.project_selection import ConstructionKey, FaceKey, ObjectKey
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import opposing_faces_project


pytestmark = pytest.mark.rendering


@pytest.fixture
def assembly(tmp_path, qtbot):
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.browser.catalogue_index(ObjectKey("housing")).isValid())
        page.browser.tree.setCurrentIndex(page.browser.catalogue_index(ObjectKey("housing")))
        page.choose_stage(MeasureStage.BUILD)
        qtbot.waitUntil(page.assembly.actions.commands["centre"].isEnabled)
        yield window, tmp_path


def _build(window, qtbot):
    page = window.measure_page
    page.assembly.actions.commands["centre"].click()
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "left"))
    page.assembly.actions.apply_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)


def _result(page, identity, column=0):
    key = BuildSection.CONSTRUCTION if identity is None else ConstructionKey(identity)
    return page.browser.catalogue_index(key).siblingAtColumn(column)


def _click_tree(qtbot, page, index):
    assert index.isValid()
    tree = page.browser.tree
    tree.scrollTo(index)
    qtbot.mouseClick(tree.viewport(), Qt.LeftButton, pos=tree.visualRect(index).center())


def test_shortcut_builds_supported_axes(assembly, qtbot):
    """The shortcut builds the axes that have faces."""
    window, root = assembly
    _build(window, qtbot)

    assert _result(window.measure_page, "centre:housing:x:centre").data().endswith("Housing centre x")
    assert load_active_survey(root).body["assembly"]["measurements"][0]["value"] == pytest.approx(30., abs=.001)


def test_construction_names_its_frame(assembly):
    window, _ = assembly
    heading = window.measure_page.browser.construction_note.text()
    assert heading == "Construction survey frame (laser only)"


def test_timeline_selects_construction(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    page = window.measure_page
    qtbot.waitUntil(lambda: bool(page.timeline.rows))
    latest = page.timeline.model.index(len(page.timeline.rows) - 1, 0)
    page.timeline.table.clicked.emit(latest)

    assert page.assembly.results.selected_result == "centre:housing:x:centre"


def test_reports_saved_geometry(assembly, qtbot):
    window, _ = assembly

    _build(window, qtbot)

    assert window.status_message(workspace="measure") == "Build changes saved."


def test_load_uses_the_saved_undo(assembly, qtbot, monkeypatch):
    window, root = assembly
    initial = load_active_survey(root)
    left = next(choice for choice in available_geometry(initial, {}) if choice.identity == "left")
    replacement = add_operation(recipe_from_result(initial), action="offset", name="Replacement",
                                choices={"plane": left}, values={"distance_mm": 3.5})
    path = store_payload(root / "replacement.json", RECIPE, replacement, root=root)
    _build(window, qtbot)
    before = load_active_survey(root).body["assembly"]["measurements"]
    monkeypatch.setattr(window.dialogs, "open_file", lambda *_: str(path))

    window.measure_page.assembly.file_operations.open_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    assert window.edit_history.action.text() == "Undo Load recipe"
    window.edit_history.action.trigger()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_active_survey(root).body["assembly"]["measurements"] == before


def test_dimensions_show_object_names(tmp_path, qtbot):
    """Dimensions show the object name instead of its internal identity."""
    opposing_faces_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.objects[0].id = "internal housing"
    save_objects(tmp_path, objects)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.browser.catalogue_index(ObjectKey("internal housing")).isValid())
        page.browser.tree.setCurrentIndex(page.browser.catalogue_index(ObjectKey("internal housing")))
        page.choose_stage(MeasureStage.BUILD)
        qtbot.waitUntil(page.assembly.actions.commands["centre"].isEnabled)

        _build(window, qtbot)

        parent = page.browser.catalogue_index(BuildSection.DIMENSIONS)
        model = page.browser.proxy
        labels = [model.index(row, 0, parent).data() for row in range(model.rowCount(parent))]
        assert any(label.endswith("Housing width x") for label in labels)


def test_preview_precedes_recipe_change(assembly, qtbot):
    """Preview is visible before the recipe changes."""
    window, root = assembly
    page = window.measure_page
    page.assembly.actions.constructions["offset"].click()
    _click_tree(qtbot, page, page.browser.catalogue_index(FaceKey("left")))
    page.assembly.actions.name.setText("Inspection limit")
    page.assembly.actions.parameters_by_key["distance_mm"].setValue(2.5)

    assert page.assembly.preview is not None
    assert "Inspection limit" not in load_active_survey(root).body["assembly"]["planes"]
    assert any(mark.key == ("operand", 1) for mark in page.viewport.placed.content.points)
    page.assembly.actions.apply_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    assert "Inspection limit" in load_active_survey(root).body["assembly"]["planes"]


def _align(window, qtbot):
    page = window.measure_page
    page.assembly.actions.commands["align"].click()
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, "centre:housing:x:axis"))
    _click_tree(qtbot, page, _result(page, "centre:housing:x:centre"))
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)


def test_export_cell_keeps_align_pending(assembly, qtbot):
    window, root = assembly
    _build(window, qtbot)
    page = window.measure_page
    history_path = operation_history_path(root)
    previous_history = history_path.read_bytes()
    page.assembly.actions.commands["align"].click()
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, "centre:housing:x:axis"))

    export = _result(page, "centre:housing:x:centre", 3)
    assert export.data(Qt.CheckStateRole) is not None
    assert not export.flags() & Qt.ItemIsUserCheckable
    _click_tree(qtbot, page, export)

    assert not window.job_queue.sequence.busy
    assert page.assembly.draft is not None
    assert not page.assembly.draft.complete
    assert history_path.read_bytes() == previous_history
    assert load_active_survey(root).body["assembly"]["aligned"] is None


def test_display_frame_keeps_distance(assembly, qtbot):
    """The display frame keeps the measured distance."""
    window, root = assembly
    _build(window, qtbot)
    before = load_active_survey(root).body["assembly"]["measurements"][0]["value"]
    _align(window, qtbot)

    record = load_active_survey(root)
    assert record.body["assembly"]["aligned"] is not None
    assert record.body["assembly"]["measurements"][0]["value"] == before


def test_display_pick_uses_survey_ray(assembly, qtbot, monkeypatch):
    """Picking in display axes uses the survey ray."""
    window, _ = assembly
    _build(window, qtbot)
    _align(window, qtbot)
    page = window.measure_page
    frame = page.viewport.coordinates.frame
    origin, direction, up = np.array([12., 20., 30.]), np.array([1., 0., 0.]), np.array([0., 0., 1.])
    displayed = PointerRay(frame.apply_points(origin), frame.apply_direction(direction), frame.apply_direction(up))
    monkeypatch.setattr(window.view3d, "pointer_ray", lambda: displayed)

    ray = page.viewport.survey_ray()

    np.testing.assert_allclose(np.stack((ray.origin, ray.direction, ray.up)), np.stack((origin, direction, up)), atol=1e-12)


def test_export_matches_cli(assembly, qtbot, monkeypatch):
    """Dimensions exports the same results as the cli."""
    window, root = assembly
    _build(window, qtbot)
    from_window, from_cli = root / "measure-window.json", root / "measure-cli.json"

    def choose_file(_title, default, _filters):
        assert default.name == "geometry.json"
        return str(from_window)

    monkeypatch.setattr(window.dialogs, "save_file", choose_file)
    width = _result(window.measure_page, "centre:housing:x:size", 3)
    assert width.data(Qt.CheckStateRole) == Qt.Checked
    assert window.measure_page.browser.proxy.setData(width, Qt.Unchecked, Qt.CheckStateRole)
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    window.measure_page.assembly.file_operations.export_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    window.close()
    assert main(["measure", "export", str(root), str(from_cli)]) == 0
    gui, cli = (json.loads(path.read_text()) for path in (from_window, from_cli))
    for document in (gui, cli):
        document.pop("created")

    assert gui == cli
    assert not gui["body"]["measures"]


def test_tables_use_qualified_face_names(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    model = window.measure_page.browser.proxy
    parent = _result(window.measure_page, None)
    origins = [model.index(row, 0, parent).data(Qt.ToolTipRole) for row in range(model.rowCount(parent))]
    assert any("From: Housing › Left, Housing › Right" in label.splitlines() for label in origins)
    assert all("centre:" not in label and "face:" not in label for label in origins)


def test_width_tip_explains_scan_limit(assembly, qtbot):
    """The width tooltip explains the scan limit."""
    window, _ = assembly
    _build(window, qtbot)
    index = _result(window.measure_page, "centre:housing:x:size", 2)
    assert "Limit: 100 µm (within one scan)." in index.data(Qt.ToolTipRole)


def test_constructions_use_the_browser(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    page = window.measure_page
    assert [page.browser.proxy.headerData(index, Qt.Horizontal) for index in range(4)] == [
        "object › face", "value", "1σ", "export",
    ]
    assert page.stage_panes() == ("measure_browser", "measure_construct", "measure_timeline")
    assert window.dockset.docks["measure_browser"].isAncestorOf(page.assembly.file_operations.export_button)


def test_recipe_controls_live_in_timeline(assembly):
    window, _ = assembly
    page = window.measure_page
    assert page.timeline.isAncestorOf(page.assembly.file_operations.recipe_controls)


def test_scene_picks_only_quantities(recorded_steps):
    window, _ = recorded_steps
    scene = window.measure_page.assembly.results.scene(lambda points: points)
    assert {target.key.kind for target in scene.targets} == {SceneItemKind.QUANTITY}


@pytest.fixture
def recorded_steps(assembly, qtbot):
    window, root = assembly
    page = window.measure_page
    action = page.assembly.actions.constructions["offset"]
    for source, name in (("left", "Clearance"), ("Clearance", "Allowance"), ("right", "Right flange")):
        action.click()
        if source in ("left", "right"):
            page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, source))
        else:
            page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, source))
        page.assembly.actions.name.setText(name)
        page.assembly.actions.apply_button.click()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    return window, root


def test_recipe_operations_have_buttons(assembly):
    window, _ = assembly
    actions = window.measure_page.assembly.actions

    assert {key: button.text() for key, button in actions.constructions.items()} == {
        definition.recipe_op: definition.menu_label for definition in CONSTRUCTION_OPS
    }
    assert all(not button.icon().isNull() for button in actions.constructions.values())


def test_icons_follow_the_pane_palette(assembly):
    window, _ = assembly
    actions = window.measure_page.assembly.actions
    button = actions.constructions["offset"]
    light = QPalette(button.palette())
    light.setColor(QPalette.Base, QColor("white"))
    button.setPalette(light)
    dark = QPalette(actions.palette())
    dark.setColor(QPalette.Base, QColor("#1f2026"))

    actions.setPalette(dark)

    size = button.iconSize()
    ratio = button.devicePixelRatioF()
    expected = construct_icon("offset", dark, ratio)
    assert button.icon().pixmap(size, ratio).toImage() == expected.pixmap(size, ratio).toImage()


@pytest.mark.parametrize("name", ["MAKE AN AXIS", "MAKE A POINT"])
def test_reopens_saved_sections(assembly, qtbot, name):
    window, _ = assembly
    actions = window.measure_page.assembly.actions
    heading = next(button for button in actions.findChildren(QToolButton) if button.text() == name)
    assert not heading.isChecked()
    heading.click()

    reopened = BuildActions(MacPreferences())
    qtbot.addWidget(reopened)
    heading = next(button for button in reopened.findChildren(QToolButton) if button.text() == name)
    assert heading.isChecked()


def test_editor_disables_other_commands(assembly):
    window, _ = assembly
    actions = window.measure_page.assembly.actions
    actions.constructions["offset"].click()

    assert actions.editor.isVisible()
    assert all(not button.isEnabled() for button in actions.constructions.values())


def _open_clearance(window, qtbot, *, browser=False):
    page = window.measure_page
    if browser:
        page.browser.tree.doubleClicked.emit(_result(page, "Clearance"))
    else:
        table = page.timeline.table
        table.doubleClicked.emit(table.model().index(0, 0))
    qtbot.waitUntil(lambda: page.assembly.editing_history and not window.job_queue.sequence.busy)
    return page


def test_edit_opens_the_original_worksheet(recorded_steps, qtbot):
    window, _ = recorded_steps
    page = _open_clearance(window, qtbot, browser=True)
    actions = page.assembly.actions

    assert actions.name.text() == "Clearance"
    assert actions.title.text() == "Edit 1 · Offset plane · Clearance"
    assert actions.parameters_values() == {"distance_mm": 12.0}
    assert "Housing › Left" in actions.slots.itemAt(0).widget().text()
    assert "Allowance (follows)" in actions.effects.text()
    assert "Not affected: Right flange" in actions.effects.text()
    assert not page.timeline.preview.record.body["assembly"]["planes"]
    assert page.timeline.table.currentIndex().row() == 0


def test_selection_highlights_its_step(recorded_steps):
    window, _ = recorded_steps
    page = window.measure_page

    page.browser.tree.setCurrentIndex(_result(page, "Clearance"))

    assert page.timeline.table.currentIndex().row() == 0
    assert not page.timeline.historical



@pytest.mark.parametrize("gesture", ["click", "return"])
def test_picks_an_already_selected_result(recorded_steps, qtbot, gesture):
    window, _ = recorded_steps
    page = window.measure_page
    tree = page.browser.tree
    index = _result(page, "Clearance")
    tree.setCurrentIndex(index)
    page.assembly.actions.constructions["offset"].click()

    if gesture == "return":
        window.activateWindow()
        tree.setFocus()
        qtbot.waitUntil(tree.hasFocus)
        qtbot.keyClick(tree, Qt.Key_Return)
    else:
        _click_tree(qtbot, page, index)

    assert page.assembly.actions.apply_button.isEnabled()


def test_renames_the_selected_result(recorded_steps, qtbot, monkeypatch):
    window, _ = recorded_steps
    page = window.measure_page
    tree = page.browser.tree
    index = _result(page, "Clearance")
    tree.setCurrentIndex(index)
    monkeypatch.setattr(build_results_view, "ask_text", lambda *_arguments: "Renamed clearance")

    tree.customContextMenuRequested.emit(tree.visualRect(index).center())
    menu = QApplication.activePopupWidget()
    next(action for action in menu.actions() if action.text() == "Rename…").trigger()
    menu.close()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert _result(page, "Renamed clearance").isValid()


def test_edit_keeps_saved_results(recorded_steps, qtbot):
    window, _ = recorded_steps
    page = _open_clearance(window, qtbot)

    names = ("Clearance", "Allowance", "Right flange")
    assert all(_result(page, name).data().endswith(name) for name in names)
    assert page.browser.construction_note.text() == "Saved results · editing an earlier operation"


def test_edit_replays_the_following_steps(recorded_steps, qtbot):
    window, root = recorded_steps
    before = load_active_survey(root).body["assembly"]["planes"]
    page = _open_clearance(window, qtbot)

    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "right"))
    page.assembly.actions.parameters_by_key["distance_mm"].setValue(9.0)
    page.assembly.actions.apply_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    after = load_active_survey(root).body["assembly"]["planes"]
    assert {name for name in before if not name.startswith("face:")} == {
        name for name in after if not name.startswith("face:")
    }
    assert before["Allowance"]["d"] != after["Allowance"]["d"]
    assert before["Right flange"]["d"] == after["Right flange"]["d"]
    assert page.timeline.history.operations[-1].kind == "history.edit"
    assert page.timeline.preview is None
    window.edit_history.action.trigger()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    assert load_active_survey(root).body["assembly"]["planes"] == before


def test_cancel_preserves_saved_operations(recorded_steps, qtbot):
    window, _ = recorded_steps
    version = window.measure_page.timeline.history.history_version
    page = _open_clearance(window, qtbot)
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "right"))

    page.assembly.actions.cancel_button.click()

    assert page.timeline.history.history_version == version
    assert page.timeline.preview is None


def test_edit_displays_the_centre_faces(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    page = window.measure_page
    table = page.timeline.table
    table.doubleClicked.emit(table.model().index(0, 0))
    qtbot.waitUntil(lambda: page.assembly.editing_history and not window.job_queue.sequence.busy)

    choices = page.assembly.actions.slots
    assert "Housing › Left" in choices.itemAt(0).widget().text()
    assert "Housing › Right" in choices.itemAt(1).widget().text()


def test_edit_offers_prior_frame_operands(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    _align(window, qtbot)
    page = window.measure_page
    table = page.timeline.table
    table.doubleClicked.emit(table.model().index(1, 0))
    qtbot.waitUntil(lambda: page.assembly.editing_history and not window.job_queue.sequence.busy)

    choices = page.assembly.actions.slots
    assert "Z axis" in choices.itemAt(0).widget().text()
    assert "Origin" in choices.itemAt(1).widget().text()
    assert not page.assembly.actions.apply_button.isEnabled()
