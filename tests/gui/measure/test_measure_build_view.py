"""Exercise the Build controls through the shared survey entry point."""

import json

import pytest
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QToolButton

from cloudet.cli import main
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.common.viewport import PointerRay
from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.measure.build_actions import BuildActions
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.data.survey.ops import CONSTRUCTION_OPS
from cloudet.measure.survey_workflow import run_survey
from cloudet.gui.project_selection import ObjectKey
from tests.support.window_actions import table_records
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


def test_shortcut_builds_supported_axes(assembly, qtbot):
    """The shortcut builds the axes that have faces."""
    window, root = assembly
    _build(window, qtbot)

    build = window.measure_page.assembly.results.panel
    assert build.table.model().index(0, 1).data() == "Housing centre x"
    assert load_active_survey(root).body["assembly"]["measurements"][0]["value"] == pytest.approx(30., abs=.001)


def test_construction_names_its_frame(assembly):
    window, _ = assembly
    heading = window.measure_page.assembly.results.panel.heading.text()
    assert heading == "Construction survey frame (laser only) · click a row or the drawing"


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

    window.measure_page.assembly.actions.load_recipe.click()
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

        assert "Housing width x" in {row.name for row in table_records(page.assembly.results.panel.table) if row.measurement}


def test_preview_precedes_recipe_change(assembly, qtbot):
    """Preview is visible before the recipe changes."""
    window, root = assembly
    page = window.measure_page
    page.assembly.actions.constructions["offset"].click()
    page.browser.choose_face("left")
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
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, "centre:housing:x:centre"))
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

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
    window.dockset.raise_("measure_build")
    from_window, from_cli = root / "measure-window.json", root / "measure-cli.json"

    def choose_file(_title, default, _filters):
        assert default.name == "geometry.json"
        return str(from_window)

    monkeypatch.setattr(window.dialogs, "save_file", choose_file)
    window.measure_page.viewport.choose_scene_item(SceneItem(SceneItemKind.EXPORT_MARK, "centre:housing:x:size"))
    window.measure_page.assembly.actions.export.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    window.close()
    assert main(["measure", "export", str(root), str(from_cli)]) == 0
    gui, cli = (json.loads(path.read_text()) for path in (from_window, from_cli))
    for document in (gui, cli):
        document.pop("created")

    assert gui == cli


def test_tables_use_qualified_face_names(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    table = window.measure_page.assembly.results.panel.table

    origins = [table.model().index(row, 1).data(Qt.ToolTipRole) for row in range(table.model().rowCount())]
    assert "From: Housing › Left, Housing › Right" in origins
    assert all("centre:" not in label and "face:" not in label for label in origins)


def test_width_tip_explains_scan_limit(assembly, qtbot):
    """The width tooltip explains the scan limit."""
    window, _ = assembly
    _build(window, qtbot)
    table = window.measure_page.assembly.results.panel.table
    index = next(index for index, row in enumerate(table_records(table)) if row.measurement)

    assert "Limit: 100 µm (within one scan)." in table.model().index(index, 3).data(Qt.ToolTipRole)


def test_built_has_one_results_table(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    page = window.measure_page
    table = page.assembly.results.panel.table

    assert [table.model().headerData(index, Qt.Horizontal) for index in range(table.model().columnCount())] == [
        "export", "name", "value", "1σ",
    ]
    assert page.stage_panes() == ("measure_browser", "measure_construct", "measure_build", "measure_timeline")
    assert window.dockset.docks["measure_construct"].isAncestorOf(page.assembly.actions.export)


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


def test_reopens_saved_sections(assembly, qtbot):
    window, _ = assembly
    actions = window.measure_page.assembly.actions
    heading = next(button for button in actions.findChildren(QToolButton) if button.text() == "MAKE AN AXIS")
    assert not heading.isChecked()
    heading.click()

    reopened = BuildActions(MacPreferences())
    qtbot.addWidget(reopened)
    heading = next(button for button in reopened.findChildren(QToolButton) if button.text() == "MAKE AN AXIS")
    assert heading.isChecked()


def test_editor_disables_other_commands(assembly):
    window, _ = assembly
    actions = window.measure_page.assembly.actions
    actions.constructions["offset"].click()

    assert actions.editor.isVisible()
    assert all(not button.isEnabled() for button in actions.constructions.values())


def _open_clearance(window, qtbot):
    page = window.measure_page
    table = page.timeline.table
    index = table.model().index(0, 0)
    table.doubleClicked.emit(index)
    qtbot.waitUntil(lambda: page.assembly.editing_history and not window.job_queue.sequence.busy)
    return page


def test_edit_opens_the_original_worksheet(recorded_steps, qtbot):
    window, _ = recorded_steps
    page = _open_clearance(window, qtbot)
    actions = page.assembly.actions

    assert actions.name.text() == "Clearance"
    assert actions.title.text() == "Edit 1 · Offset plane · Clearance"
    assert actions.parameters_values() == {"distance_mm": 12.0}
    assert "Housing › Left" in actions.slots.itemAt(0).widget().text()
    assert "Allowance (follows)" in actions.effects.text()
    assert "Not affected: Right flange" in actions.effects.text()
    assert not page.timeline.preview.record.body["assembly"]["planes"]
    assert page.timeline.table.currentIndex().row() == 0



def test_edit_keeps_saved_results(recorded_steps, qtbot):
    window, _ = recorded_steps
    page = _open_clearance(window, qtbot)

    assert [row.name for row in table_records(page.assembly.results.panel.table)] == ["Clearance", "Allowance", "Right flange"]
    assert page.assembly.results.panel.heading.text() == "Saved results · editing an earlier operation"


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
