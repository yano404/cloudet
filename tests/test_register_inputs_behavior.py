"""Preserve the operator's access to Register inputs."""

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QDialog, QInputDialog, QListWidget

from cloudet.data.object_storage import load_objects
from cloudet.data.markers import load_markers, save_markers
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings, save_settings
from cloudet.register import mark_assignments
from cloudet.register.assign import MarkPlane, assign_mark_planes
from cloudet.register.overlaps import edge_key, load_edges, read_index
from register_testbed import objects_root, objects_window, open_window, register, root
from test_mark_behavior import tree_row
from window_actions import button, headers, screen_point, tab, table_rows
from window_actions import wait_for_result


pytestmark = pytest.mark.rendering


def choose_text(monkeypatch, window, value):
    """Answer a text or combo box prompt through its Qt interface."""
    def answer(dialog):
        assert isinstance(dialog, QInputDialog)
        if dialog.comboBoxItems():
            assert value in dialog.comboBoxItems()
        dialog.setTextValue(value)
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", answer)


def choose_row(window, page, key):
    """Activate a Browser tab and select the row for an input."""
    tree = {"Objects": window.register_panes.objects_tab.tree, "Positions": window.register_panes.scans_tab.tree}[page]
    tab(window.register_panes.tabs, page)
    item = tree_row(tree, key)
    tree.setCurrentItem(item)
    return item


def test_object_tree_places_assigned_point_under_face(objects_window):
    """RG-001: Assigned points appear below their owning object and face."""
    window = objects_window
    item = choose_row(window, "Objects", ("photo", "P1", None))
    assert item.parent().text(0) == "Front"
    assert item.parent().parent().text(0) == "Frame"
    assert "PHOTOGRAMMETRY POINT" in window.register_panes.card.text()
    assert "on Front" in window.register_panes.card.text()


def test_creates_first_object_without_preexisting_objects(register, monkeypatch):
    """RG-002: New object can create the first object in a project."""
    assert load_objects(register.project_state.view.root) is None
    choose_text(monkeypatch, register, "Stand")
    button(tab(register.register_panes.tabs, "Objects"), "New object…").click()
    assert load_objects(register.project_state.view.root).object("Stand").name == "Stand"


def test_rename_preserves_object_id(objects_window, monkeypatch):
    """RG-004: Renaming a selected object changes its name and retains its ID."""
    window = objects_window
    choose_row(window, "Objects", ("object", "frame"))
    choose_text(monkeypatch, window, "Rack")
    button(window, "Rename…").click()
    assert load_objects(window.project_state.view.root).object("frame").name == "Rack"


def test_moves_existing_face_to_the_chosen_object(objects_window, monkeypatch):
    """RG-005: Move to object changes the face owner and preserves its assigned points."""
    window = objects_window
    choose_row(window, "Objects", ("face", "front"))

    def choose_rail(dialog):
        choices = dialog.findChild(QComboBox)
        choices.setCurrentIndex(choices.findData("rail"))
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose_rail)
    button(window, "Move to object…").click()
    saved = load_objects(window.project_state.view.root)
    assert saved.owner("front").id == "rail"
    assert saved.face("front").photo == ("P1",)


def test_moves_points_selected_in_the_viewport(qtbot, objects_window, monkeypatch):
    """RG-006: Two photogrammetry marks chosen in 3D are moved to one face."""
    window = objects_window
    choose_row(window, "Objects", ("unassigned photo",))
    button(window, "Select in 3D").click()
    plotter = window.view3d.plotter
    for name, point in (("P2", (200., 80., 30.)), ("P3", (120., 30., 60.))):
        QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, point))
        wait_for_result(qtbot, lambda: name in window.register_panes.objects_tab.photo_pick)

    def destination(dialog):
        assert set(dialog.selected()) == {"P2", "P3"}
        dialog.faces.setCurrentIndex(dialog.faces.findData("side"))
        assert dialog.move.isEnabled()
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", destination)
    window.register_panes.objects_tab.move_selected_photo()
    assert set(load_objects(window.project_state.view.root).face("side").photo) == {"P2", "P3"}


def test_mark_plane_assignment_is_explicit(objects_window, monkeypatch):
    """RG-014: The Mark faces table persists only the assignment the user chooses."""
    window = objects_window
    marks = [MarkPlane("a", 4, "side", 1, ("S12",), ("P1",)),
             MarkPlane("b", 3, "corner", 1, ("S12",), ("P1",))]
    monkeypatch.setattr(mark_assignments, "mark_planes", lambda _, **options: marks)

    def choose_face(dialog):
        assert dialog.table.item(0, 1).text() == "S12"
        assert all(combo.currentData() is None for combo in dialog.choices.values())
        combo = dialog.table.cellWidget(0, 2)
        combo.setCurrentIndex(combo.findData("front"))
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose_face)
    button(tab(window.register_panes.tabs, "Objects"), "Mark planes…").click()
    assert assign_mark_planes(load_objects(window.project_state.view.root), marks).given == {marks[0].key: "front"}


def test_position_selection_filters_cones_for_fixed_scan(register):
    """RG-019: Selecting a position with a fixed scan shows its inputs."""
    choose_row(register, "Positions", ("position", "datum"))
    assert register.register_panes.register_right.currentWidget() is register.register_panes.scans_tab.position_card
    assert register.register_panes.table.position_caption.text() == "filtered: Datum"
    assert register.placed_view.scans_shown == ("a",)
    assert {point.symbol for point in register.placed_view.content.points} == {"cross"}


@pytest.mark.parametrize(("page", "selection", "label"), [
    ("Objects", ("cone", "T1"), "T1 · a"),
    ("Positions", ("position", "datum"), "T1"),
])
def test_same_named_cones_keep_both_positions(root, qtbot, page, selection, label):
    markers = load_markers(root)
    observation = next(row for row in markers.observations if (row.scan, row.marker) == ("a", "T1"))
    unused = replace(observation, xyz=(42., 101., 81.), use=False)
    save_markers(root, replace(markers, observations=[*markers.observations, unused]))
    with open_window(qtbot, root) as window:
        choose_row(window, page, selection)
        view = window.view3d
        qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)
        labels = [actor.GetPosition() for actor in view.scene.foreground.actors.values()
                  if actor.IsA("vtkBillboardTextActor3D") and actor.GetInput() == label]
        assert sorted(labels) == sorted([observation.xyz, unused.xyz])


def test_new_position_is_saved_with_an_id(register, monkeypatch):
    """RG-022: New position records the chosen name with a durable ID."""
    choose_text(monkeypatch, register, "Other stand")
    button(tab(register.register_panes.tabs, "Positions"), "New position…").click()
    position, = (item for item in load_scans(register.project_state.view.root).positions if item.name == "Other stand")
    assert position.id
    assert position.history


def test_move_to_position_reassigns_the_selected_scan(register, monkeypatch):
    """RG-023: Move to position updates the selected scan's position ID."""
    choose_row(register, "Positions", ("scan", "b"))
    choose_text(monkeypatch, register, "Datum (datum)")
    register.register_panes.scans_tab.move_button.click()
    assert load_scans(register.project_state.view.root).get("b").position_id == "datum"


def test_change_scans_replaces_position_membership(register, monkeypatch):
    """RG-024: The position card replaces membership with the checked scan set."""
    choose_row(register, "Positions", ("position", "datum"))

    def choose_members(dialog):
        assert dialog.windowTitle() == "Scans measured at this position"
        choices = dialog.findChild(QListWidget)
        choices.item(0).setCheckState(Qt.Unchecked)
        choices.item(1).setCheckState(Qt.Checked)
        return QDialog.Accepted

    monkeypatch.setattr(register.dialogs, "run", choose_members)
    register.register_panes.scans_tab.change_scans("datum")
    scans = load_scans(register.project_state.view.root)
    assert not scans.get("a").position_id
    assert scans.get("b").position_id == "datum"


def test_compute_overlaps_stores_the_current_icp_conditions(qtbot, root):
    """RG-025: Compute overlaps writes the result with its ICP input version."""
    settings = load_settings(root)
    params = replace(settings.registration, use_edges=True, min_overlap_points=500, min_blocks=3,
                     min_inliers=400, icp_block_mm=50.0)
    save_settings(root, replace(settings, registration=params))
    with open_window(qtbot, root) as window:
        tab(window.register_panes.tabs, "Positions")
        window.register_panes.scans_tab.compute_btn.click()
        assert "Computing the overlaps" in window.statusBar().currentMessage()
        wait_for_result(qtbot, lambda: window.register_panes.scans_tab.worker is None and not window.job_queue.active)
        assert read_index(root)["params"] == edge_key(params)
        assert load_edges(root, required_for=params).records


def test_observation_filter_preserves_sortable_cone_rows(register):
    """RG-035: The Cones filter shows only cones and their targets can be sorted."""
    table = register.register_panes.table
    table.filter_buttons["cone"].click()
    target = headers(table.table).index("target · component")
    table.table.sortItems(target, Qt.DescendingOrder)
    rows = table_rows(table.table)
    assert rows
    assert {row[1] for row in rows} == {"cone"}
    assert [row[target] for row in rows] == sorted((row[target] for row in rows), reverse=True)


def test_cone_lists_scan_separately_from_position(register):
    """RG-036: Cone rows distinguish the scan from the position name."""
    panel = register.register_panes.table
    panel.filter_buttons["cone"].click()
    columns = headers(panel.table)
    rows = table_rows(panel.table)
    assert {(row[columns.index("scans")], row[columns.index("position")]) for row in rows} == {
        ("a", "Datum"), ("b", "Side"),
    }


def test_rule_editor_can_add_a_face_to_a_selected_object(register):
    """RG-064: Adding a face in Name rules puts it under the selected object rule."""
    register.rules_action.trigger()
    dialog = register.name_rules.dialog
    button(dialog, "Add object").click()
    owner = dialog.tree.currentItem()
    owner.setText(0, "Rack")
    dialog.add_face_button.click()
    assert owner.childCount() == 1
    assert dialog.tree.currentItem() is owner.child(0)
