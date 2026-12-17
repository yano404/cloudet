"""Preserve the operator's access to Register inputs."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QPersistentModelIndex, Qt
from PySide6.QtWidgets import QDialog, QInputDialog, QListWidget, QPushButton

from cloudet.data.object_storage import load_objects
from cloudet.data.markers import load_markers, save_markers
from cloudet.data.scans import DevicePosition, load_scans, save_scans
from cloudet.data.settings import load_settings, save_settings
from cloudet.gui.project_selection import FaceKey, ObjectKey, PhotoPointKey, ReferenceConeKey
from cloudet.register.overlaps import overlap_conditions, load_edges, read_index
from tests.support.register_testbed import objects_root, objects_window, open_window, register, root
from tests.support.window_actions import button, headers, tab, table_rows
from tests.support.window_actions import wait_for_result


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
    tab(window.register_panes.tabs, page)
    if page == "Objects":
        objects = window.register_panes.objects_tab
        index = objects.register_index(key)
        objects.tree.setCurrentIndex(index)
        return index
    scans = window.register_panes.scans_tab
    index = scans.nodes[key]
    scans.tree.setCurrentIndex(index)
    return index


def test_point_appears_under_its_face(objects_window):
    """RG-001: Assigned points appear below their owning object and face.

    Object tree places assigned point under face.
    """
    window = objects_window
    item = choose_row(window, "Objects", PhotoPointKey("P1"))
    assert item.parent().data() == "Front"
    assert item.parent().parent().data() == "Frame"
    assert "PHOTOGRAMMETRY POINT" in window.register_panes.card.text()
    assert "on Front" in window.register_panes.card.text()


def test_creates_first_object(register, monkeypatch, qtbot):
    """RG-002: New object can create the first object in a project.

    Creates first object without preexisting objects.
    """
    assert load_objects(register.project_state.view.root) is None
    choose_text(monkeypatch, register, "Stand")
    button(tab(register.register_panes.tabs, "Objects"), "New object…").click()
    wait_for_result(qtbot, lambda: not register.job_queue.sequence.busy)
    created, = load_objects(register.project_state.view.root).objects
    assert created.name == "Stand"


def test_rename_preserves_object_id(objects_window, monkeypatch, qtbot):
    """RG-004: Renaming a selected object changes its name and retains its ID."""
    window = objects_window
    choose_row(window, "Objects", ObjectKey("frame"))
    choose_text(monkeypatch, window, "Rack")
    button(window, "Rename…").click()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert load_objects(window.project_state.view.root).object("frame").name == "Rack"


def test_rename_reuses_the_face_row(objects_window, qtbot):
    """An updated caption keeps the existing tree item."""
    key = FaceKey("front")
    face = QPersistentModelIndex(choose_row(objects_window, "Objects", key))
    objects = objects_window.register_panes.objects_tab

    objects.actions.edit("rename face", "front", "Renamed")
    wait_for_result(qtbot, lambda: objects.register_index(key).data() == "Renamed")

    assert objects.register_index(key) == face


def test_position_filters_fixed_scan_cones(register):
    """RG-019: Selecting a position with a fixed scan shows its inputs.

    Position selection filters cones for fixed scan.
    """
    choose_row(register, "Positions", ("position", "datum"))
    assert register.register_panes.register_right.currentWidget() is register.register_panes.scans_tab.position_card
    assert register.register_panes.table.position_caption.text() == "filtered: Datum"
    assert register.placed_view.scans_shown == ("a",)
    assert {point.symbol for point in register.placed_view.content.points} == {"cross"}


@pytest.mark.parametrize(("page", "selection", "label"), [
    ("Objects", ReferenceConeKey("T1"), "T1 · a"),
    ("Positions", ("position", "datum"), "T1"),
])
def test_same_name_cones_keep_both_positions(root, qtbot, page, selection, label):
    """Same named cones keep both positions."""
    markers = load_markers(root)
    observation = next(row for row in markers.observations if (row.scan, row.marker) == ("a", "T1"))
    unused = replace(observation, xyz=(42., 101., 81.), use=False, reading_id="")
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


def test_reopening_clears_the_position_edit(root, qtbot, monkeypatch):
    """Reopening keeps the saved position and resets the window's Undo."""
    with open_window(qtbot, root) as window:
        choose_text(monkeypatch, window, "Another stand")
        button(tab(window.register_panes.tabs, "Positions"), "New position…").click()

    with open_window(qtbot, root) as window:
        assert not window.edit_history.action.isEnabled()
        assert any(position.name == "Another stand" for position in load_scans(root).positions)


@pytest.mark.parametrize(("label", "destination"), [("Datum", "datum"), ("Not in a position", "")])
def test_move_reassigns_selected_scan(register, monkeypatch, label, destination):
    """RG-023: Move to position updates the selected scan's position ID.

    Move to position reassigns the selected scan.
    """
    choose_row(register, "Positions", ("scan", "b"))
    choose_text(monkeypatch, register, label)
    register.register_panes.scans_tab.move_button.click()
    assert load_scans(register.project_state.view.root).get("b").position_id == destination


def test_moving_shows_names_in_number_order(root, qtbot, monkeypatch):
    scans = load_scans(root)
    positions = (DevicePosition("datum", "Position 10"), DevicePosition("side", "Position 2"),
                 DevicePosition("second", "Position 2"))
    save_scans(root, replace(scans, positions=positions))
    with open_window(qtbot, root) as window:
        choose_row(window, "Positions", ("scan", "a"))

        def select(dialog):
            assert dialog.comboBoxItems() == [
                "Position 2 · b", "Position 2 · no scans", "Position 10", "Not in a position",
            ]
            dialog.setTextValue("Position 2 · no scans")
            return QDialog.Accepted

        monkeypatch.setattr(window.dialogs, "run", select)
        window.register_panes.scans_tab.move_button.click()

    assert load_scans(root).get("a").position_id == "second"


def test_scan_has_one_move_button(register):
    choose_row(register, "Positions", ("scan", "b"))
    moves = [button for button in register.findChildren(QPushButton)
             if button.isVisible() and button.text() == "Move to position…"]

    assert moves == [register.register_panes.scans_tab.move_button]


def test_change_scans_replaces_membership(register, monkeypatch):
    """RG-024: The position card replaces membership with the checked scan set.

    Change scans replaces position membership.
    """
    choose_row(register, "Positions", ("position", "datum"))

    def choose_members(dialog):
        assert dialog.windowTitle() == "Scans measured at this position"
        choices = dialog.findChild(QListWidget)
        choices.item(0).setCheckState(Qt.Unchecked)
        choices.item(1).setCheckState(Qt.Checked)
        return QDialog.Accepted

    monkeypatch.setattr(register.dialogs, "run", choose_members)
    register.register_panes.scans_tab.edits.change_scans("datum")
    scans = load_scans(register.project_state.view.root)
    assert not scans.get("a").position_id
    assert scans.get("b").position_id == "datum"


def test_compute_records_icp_settings(qtbot, root):
    """RG-025: Compute overlaps writes the result with its ICP input version.

    Compute overlaps stores the current icp conditions.
    """
    settings = load_settings(root)
    params = replace(settings.registration, use_edges=True, min_overlap_points=500, min_blocks=3,
                     min_inliers=400, icp_block_mm=50.0)
    save_settings(root, replace(settings, registration=params))
    with open_window(qtbot, root) as window:
        tab(window.register_panes.tabs, "Positions")
        window.register_panes.scans_tab.compute_btn.click()
        assert "Computing the overlaps" in window.statusBar().currentMessage()
        wait_for_result(qtbot, lambda: window.register_panes.scans_tab.worker is None and not window.job_queue.active)
        assert read_index(root)["params"] == overlap_conditions(params)
        assert load_edges(root, required_for=params).records


def test_filter_keeps_cone_sorting(register):
    """RG-035: The Cones filter shows only cones and their targets can be sorted.

    Observation filter preserves sortable cone rows.
    """
    table = register.register_panes.table
    table.filter_buttons["cone"].click()
    target = headers(table.table).index("target · component")
    table.table.sortByColumn(target, Qt.DescendingOrder)
    rows = table_rows(table.table)
    assert rows
    assert {row[1] for row in rows} == {"cone"}
    assert [row[target] for row in rows] == sorted((row[target] for row in rows), reverse=True)


def test_table_names_member_scans(register):
    """RG-036: Cone rows distinguish the scan from the position name.

    Cone lists scan separately from position.
    """
    panel = register.register_panes.table
    panel.filter_buttons["cone"].click()
    columns = headers(panel.table)
    rows = table_rows(panel.table)
    assert {(row[columns.index("scans")], row[columns.index("position")]) for row in rows} == {
        ("a", "Datum"), ("b", "Side"),
    }


def test_rule_editor_adds_face_to_object(register):
    """RG-064: Adding a face in Name rules puts it under the selected object rule.

    Rule editor can add a face to a selected object.
    """
    register.rules_action.trigger()
    dialog = register.name_rules.dialog
    button(dialog, "Add object").click()
    owner = QPersistentModelIndex(dialog.tree.currentIndex())
    dialog.tree.model().setData(dialog.tree.currentIndex(), "Rack")
    dialog.add_face_button.click()
    assert dialog.tree.model().rowCount(owner) == 1
    assert dialog.tree.currentIndex().parent() == owner
