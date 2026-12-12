"""Exercise the Build controls through the shared survey entry point."""

import json

import pytest
import numpy as np

from cloudet.cli import main
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.common.viewport import PointerRay
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from register_testbed import open_window
from survey_testbed import opposing_faces_project


pytestmark = pytest.mark.rendering


@pytest.fixture
def assembly(tmp_path, qtbot):
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: ("object", "housing") in page.browser.items)
        page.browser.tree.setCurrentItem(page.browser.items["object", "housing"])
        page.choose_stage(MeasureStage.BUILD)
        qtbot.waitUntil(page.assembly.actions.commands["centre"].isEnabled)
        yield window, tmp_path


def _build(window, qtbot):
    page = window.measure_page
    page.assembly.actions.commands["centre"].click()
    page.choose_scene_item(SceneItem(SceneItemKind.FACE, "left"))
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

def test_the_shortcut_builds_the_axes_that_have_faces(assembly, qtbot):
    window, root = assembly
    _build(window, qtbot)

    build = window.measure_page.assembly.build
    assert build.table.item(0, 1).text() == "Housing centre x"
    assert load_active_survey(root).body["assembly"]["measurements"][0]["value"] == pytest.approx(30., abs=.001)


def test_dimensions_show_the_object_name_instead_of_its_internal_identity(tmp_path, qtbot):
    opposing_faces_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.objects[0].id = "internal housing"
    save_objects(tmp_path, objects)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: ("object", "internal housing") in page.browser.items)
        page.browser.tree.setCurrentItem(page.browser.items["object", "internal housing"])
        page.choose_stage(MeasureStage.BUILD)
        qtbot.waitUntil(page.assembly.actions.commands["centre"].isEnabled)

        _build(window, qtbot)

        assert page.assembly.dimensions.table.item(0, 1).text() == "Housing width x"


def test_preview_is_visible_before_the_recipe_changes(assembly, qtbot):
    window, root = assembly
    page = window.measure_page
    action, *_ = page.assembly.actions.menus["plane"].menu().actions()
    action.trigger()
    page.browser.choose_face("left")
    page.assembly.actions.name.setText("Inspection limit")
    page.assembly.actions.parameters_by_key["distance_mm"].setValue(2.5)

    assert page.assembly.preview is not None
    assert "Inspection limit" not in load_active_survey(root).body["assembly"]["planes"]
    assert any(mark.key == ("operand", 1) for mark in page.placed.content.points)
    page.assembly.actions.apply_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    assert "Inspection limit" in load_active_survey(root).body["assembly"]["planes"]


def _align(window, qtbot):
    page = window.measure_page
    page.assembly.actions.commands["align"].click()
    page.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, "centre:housing:x:axis"))
    page.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, "centre:housing:x:centre"))
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

def test_the_display_frame_keeps_the_measured_distance(assembly, qtbot):
    window, root = assembly
    _build(window, qtbot)
    before = load_active_survey(root).body["assembly"]["measurements"][0]["value"]
    _align(window, qtbot)

    record = load_active_survey(root)
    assert record.body["assembly"]["aligned"] is not None
    assert record.body["assembly"]["measurements"][0]["value"] == before


def test_picking_in_display_axes_uses_the_survey_ray(assembly, qtbot, monkeypatch):
    window, _ = assembly
    _build(window, qtbot)
    _align(window, qtbot)
    page = window.measure_page
    frame = page.coordinates.frame
    origin, direction, up = np.array([12., 20., 30.]), np.array([1., 0., 0.]), np.array([0., 0., 1.])
    displayed = PointerRay(frame.apply_points(origin), frame.apply_direction(direction), frame.apply_direction(up))
    monkeypatch.setattr(window.view3d, "pointer_ray", lambda: displayed)

    ray = page.survey_ray()

    np.testing.assert_allclose(np.stack((ray.origin, ray.direction, ray.up)), np.stack((origin, direction, up)), atol=1e-12)


def test_dimensions_exports_the_same_results_as_the_cli(assembly, qtbot, monkeypatch):
    window, root = assembly
    _build(window, qtbot)
    window.dockset.raise_("measure_dimensions")
    from_window, from_cli = root / "measure-window.json", root / "measure-cli.json"

    def choose_file(_title, default, _filters):
        assert default.name == "geometry.json"
        return str(from_window)

    monkeypatch.setattr(window.dialogs, "save_file", choose_file)
    window.measure_page.choose_scene_item(SceneItem(SceneItemKind.EXPORT_MARK, "centre:housing:x:size"))
    window.measure_page.assembly.dimensions.export.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    window.close()
    assert main(["measure", "export", str(root), str(from_cli)]) == 0
    gui, cli = (json.loads(path.read_text()) for path in (from_window, from_cli))
    for document in (gui, cli):
        document.pop("created")

    assert gui == cli


def test_dimensions_cannot_replace_reference_points(assembly, qtbot, monkeypatch):
    from cloudet.data.references import References, RefPoint, World, save_references

    window, root = assembly
    _build(window, qtbot)
    target = save_references(root, References([RefPoint("datum", World((1., 2., 3.)))]))
    original = target.read_bytes()
    window.dockset.raise_("measure_dimensions")
    monkeypatch.setattr(window.dialogs, "save_file", lambda *_: str(target))

    window.measure_page.choose_scene_item(SceneItem(SceneItemKind.EXPORT_MARK, "centre:housing:x:size"))
    window.measure_page.assembly.dimensions.export.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert target.read_bytes() == original
    assert "outside the project records" in window.status_message(workspace="measure")


def test_tables_use_qualified_face_names(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    build = window.measure_page.assembly

    for table in (build.build.table, build.dimensions.table):
        origins = [table.item(row, 2).text() for row in range(table.rowCount())]
        assert "Housing › Left, Housing › Right" in origins
        assert all("centre:" not in label and "face:" not in label for label in origins)


def test_the_width_tooltip_explains_the_scan_limit(assembly, qtbot):
    window, _ = assembly
    _build(window, qtbot)
    table = window.measure_page.assembly.dimensions.table

    assert "Limit: 100 µm (within one scan)." in table.item(0, 4).toolTip()
