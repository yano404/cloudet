from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from cloudet.data.object_storage import load_objects
from photo_testbed import qapp
from window_actions import wait_for_result
from photo_testbed import make_photo_window
from register_view_testbed import window


def choose_object(dialog, identity):
    """Select the visible object row with the requested saved ID."""
    from PySide6.QtWidgets import QComboBox, QDialog

    combo = dialog.findChild(QComboBox)
    first = combo.findData("north")
    second = combo.findData("south")
    assert first >= 0 and second >= 0
    assert combo.itemText(first) != combo.itemText(second)
    combo.setCurrentIndex(combo.findData(identity))
    return QDialog.Accepted


@pytest.fixture
def same_named_objects(window):
    pane = window.register_panes.objects_tab
    pane.edit("new object", "north", "North")
    pane.edit("new object", "south", "South")
    pane.edit("rename object", "south", "North")
    return window


@pytest.mark.rendering
@pytest.mark.parametrize("identity", ["north", "south"])
def test_new_face_uses_the_selected_object_id(same_named_objects, identity):
    from PySide6.QtWidgets import QDialog, QInputDialog

    window = same_named_objects

    def answer(dialog):
        if isinstance(dialog, QInputDialog):
            dialog.setTextValue("End")
            return QDialog.Accepted
        return choose_object(dialog, identity)

    window.dialogs.run = answer
    face = window.register_panes.objects_tab.new_face()
    assert load_objects(window.project_state.view.root).owner(face).id == identity


@pytest.mark.rendering
@pytest.mark.parametrize("identity", ["north", "south"])
def test_move_face_uses_the_selected_object_id(same_named_objects, identity):
    window = same_named_objects
    pane = window.register_panes.objects_tab
    pane.edit("new face", None, "Start")
    face, = load_objects(window.project_state.view.root).unassigned
    window.dialogs.run = lambda dialog: choose_object(dialog, identity)

    pane.ask_move_face(face.id)

    assert load_objects(window.project_state.view.root).owner(face.id).id == identity


def accept_dialog(**values):
    """A run_dialog that fills a dialog and accepts it (QInputDialog: text / item)."""
    from PySide6.QtWidgets import QDialog, QInputDialog

    def run(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue(values.get("text", ""))
        elif "fill" in values:
            values["fill"](dlg)
        return QDialog.Accepted
    return run


@pytest.mark.rendering
def test_the_cones_are_the_last_section_of_the_objects_tree(qtbot, window, qapp):
    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    tab = w.register_panes.objects_tab
    wait_for_result(qtbot, lambda: ("cones",) in tab.items and ("cone", "T1") in tab.items, timeout=30_000)
    tab.tree.setCurrentItem(tab.items[("cones",)])
    assert "1 cones · 2 probe values" in w.register_panes.card.text()
    tab.tree.setCurrentItem(tab.items[("cone_obs", "T1", "scan_2")])
    assert "REFERENCE POINT" in w.register_panes.card.text() and "0.03 mm (file default)" in w.register_panes.card.text()
    assert w.placed_view.content is not None and len(w.placed_view.content.points) == 2  # both scans' T1, registered
    assert sorted(w.register_panes.table.selected_keys()) == [("cone", "scan_1", "T1"), ("cone", "scan_2", "T1")]
    opened = []
    w.dialogs.run = lambda dlg: opened.append((dlg.tabs.currentIndex(), dlg.cones.table.currentRow())) or 0
    w.register_panes.card_button["Edit in table…"].click()
    assert opened == [(2, 1)]  # Probe values per scan, the scan_2 row


@pytest.fixture
def objects_without_name_rules(qtbot, window, qapp):
    tab = window.register_panes.objects_tab
    window.register_panes.tabs.setCurrentWidget(tab.page)
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("photo", "ZBOXL12", None) in tab.items, timeout=30_000)
    return tab


@pytest.mark.rendering
def test_creating_from_names_requires_a_rule(window, objects_without_name_rules):
    tab = objects_without_name_rules
    assert load_objects(window.project_state.view.root) is None
    assert not tab.create_btn.isEnabled()
    assert "Name rules" in tab.create_btn.toolTip() and not tab.set_rules_btn.isHidden()


@pytest.fixture
def named_rail(window, objects_without_name_rules):
    window.dialogs.run = accept_dialog(text="Rail")
    objects_without_name_rules.new_object()
    return objects_without_name_rules


@pytest.mark.rendering
def test_the_new_object_can_be_named_manually(window, named_rail):
    assert load_objects(window.project_state.view.root).object("Rail").name == "Rail"


@pytest.fixture
def rail_in_the_name_rule_dialog(qtbot, window, named_rail):
    from PySide6.QtWidgets import QComboBox, QInputDialog

    from cloudet.gui.register.name_rules_dialog import NameRulesDialog

    def answer_face(dialog):
        if isinstance(dialog, QInputDialog):
            dialog.setTextValue("Rail bracket")
        else:
            choices = dialog.findChild(QComboBox)
            choices.setCurrentIndex(choices.findData("Rail"))
        return 1

    window.name_rules.edit()
    dialog = window.name_rules.dialog
    assert isinstance(dialog, NameRulesDialog) and not dialog.isModal()
    window.name_rules.edit()
    assert window.name_rules.dialog is dialog
    window.dialogs.run = answer_face
    named_rail.new_face()
    wait_for_result(qtbot, lambda: named_rail.reads.worker is None and ("face", "Rail_bracket") in named_rail.items,
                    timeout=30_000)
    return named_rail, dialog


@pytest.mark.rendering
def test_a_new_face_appears_in_the_open_rule_dialog(rail_in_the_name_rule_dialog):
    _, dialog = rail_in_the_name_rule_dialog
    items = (dialog.tree.topLevelItem(index) for index in range(dialog.tree.topLevelItemCount()))
    assert any(item.text(0) == "Rail" and item.child(0).text(0) == "Rail bracket" for item in items)


@pytest.fixture
def rail_with_manually_placed_photo_points(window, rail_in_the_name_rule_dialog):
    tab, dialog = rail_in_the_name_rule_dialog
    photos = ("ZBOXL12", "ZBOXL13")
    for name in photos:
        tab.items[("photo", name, None)].setSelected(True)
    window.dialogs.run = accept_dialog(fill=lambda dlg: dlg.faces.setCurrentIndex(dlg.faces.findData("Rail_bracket")))
    tab.move_selected_photo()
    return tab, dialog, photos


@pytest.mark.rendering
def test_the_rule_preview_respects_manual_photo_assignments(window, rail_with_manually_placed_photo_points):
    _, dialog, photos = rail_with_manually_placed_photo_points
    assert load_objects(window.project_state.view.root).face("Rail_bracket").photo == photos
    shown = {dialog.preview_table.item(row, 0).text(): dialog.preview_table.item(row, 1).text()
             for row in range(dialog.preview_table.rowCount())}
    assert all(shown[name] == "Rail › Rail bracket" for name in photos)


@pytest.fixture
def objects_from_rules(qtbot, window, rail_with_manually_placed_photo_points):
    from cloudet.data.settings import load_settings
    from support import sample_name_rules

    tab, dialog, photos = rail_with_manually_placed_photo_points
    root = window.project_state.view.root
    dialog.example_button.click()
    assert dialog.tree.topLevelItem(0).text(0) == "Frame"
    dialog.fill(sample_name_rules())
    dialog.apply_button.click()
    assert window.name_rules.dialog is None
    assert any(obj.name == "FRAME" and "FR" in obj.symbols for obj in load_settings(root).name_rules.objects)
    assert tab.create_btn.isEnabled()
    assert load_objects(root).face("Rail_bracket").photo == photos
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("face", "BL1_D") in tab.items, timeout=30_000)
    return tab, root


@pytest.mark.rendering
def test_applying_name_rules_places_points_on_the_proposed_faces(objects_from_rules):
    _, root = objects_from_rules
    objects = load_objects(root)
    assert {face.name for face in objects.object("BL1").faces} == {"downstream", "downstream flange"}
    assert objects.face_of_photo("ZBL1D21").name == "downstream flange"
    assert objects.face_of_photo("ZBL1D23").name == "downstream"


@pytest.mark.rendering
def test_renaming_a_proposed_face_updates_the_project(window, objects_from_rules):
    tab, root = objects_from_rules
    window.dialogs.run = accept_dialog(text="BOX inside")
    tab.ask_rename("face", "BOX_L", "left")
    assert load_objects(root).face("BOX_L").name == "BOX inside"


@pytest.mark.rendering
def test_a_point_can_be_moved_after_applying_name_rules(window, objects_from_rules):
    tab, root = objects_from_rules
    window.dialogs.run = accept_dialog(text="BOX inside")
    tab.ask_rename("face", "BOX_L", "left")
    window.dialogs.run = accept_dialog(fill=lambda dlg: dlg.faces.setCurrentIndex(dlg.faces.findData("BOX_U")))
    tab.ask_move_photo("ZBOXL11")
    assert "ZBOXL11" in load_objects(root).face("BOX_U").photo


@pytest.fixture
def manually_assigned_mark_face(window, monkeypatch):
    from cloudet.register.object_edits import edit_objects
    from cloudet.register import mark_assignments, object_inputs_view
    from cloudet.register.assign import MarkPlane, assign_mark_planes

    root = window.project_state.view.root
    edit_objects(root, "new object", "rail", "Rail")
    edit_objects(root, "new face", "rail", "Rail bracket")
    edit_objects(root, "move photo", ("ZBOXL12",), "Rail_bracket")
    marks = [MarkPlane("scan_1", 4, "side", 1, ("S12",), ("ZBOXL12",)),
             MarkPlane("scan_2", 3, "corner", 1, ("S12",), ("ZBOXL12",))]
    for owner in (mark_assignments, object_inputs_view):
        monkeypatch.setattr(owner, "mark_planes", lambda _, **kwargs: marks)
    assert assign_mark_planes(load_objects(root), marks).given == {}

    def choose(dialog):
        assert dialog.table.item(0, 1).text() == "S12"
        assert all(combo.currentText() == "—" for combo in dialog.choices.values())
        dialog.choices[marks[0].key].setCurrentIndex(1)
        return 1

    window.dialogs.run = choose
    window.register_panes.objects_tab.mark_planes()
    return root, marks


@pytest.mark.rendering
def test_selecting_a_mark_face_persists_the_assignment(manually_assigned_mark_face):
    from cloudet.data.objects import Objects
    from cloudet.register.assign import assign_mark_planes
    from cloudet.register.object_inputs_view import object_report_inputs

    root, marks = manually_assigned_mark_face
    saved = load_objects(root) or Objects()
    assert assign_mark_planes(saved, marks).given == {marks[0].key: "Rail_bracket"}
    view = object_report_inputs(root)
    assert [source.mark_key for source in view.mark_sources["Rail_bracket"]] == [marks[0].key]


@pytest.mark.rendering
def test_clearing_a_saved_mark_face_removes_its_assignment(window, manually_assigned_mark_face):
    from cloudet.register.assign import assign_mark_planes

    root, marks = manually_assigned_mark_face

    def clear(dialog):
        assert dialog.choices[marks[0].key].currentData() == "Rail_bracket"
        assert dialog.choices[marks[1].key].currentText() == "—"
        dialog.choices[marks[0].key].setCurrentIndex(0)
        return 1

    window.dialogs.run = clear
    window.register_panes.objects_tab.mark_planes()
    assert assign_mark_planes(load_objects(root), marks).given == {}


@pytest.fixture
def name_pattern_dialog(qapp):
    from cloudet.gui.register.name_rules_dialog import NameRulesDialog
    from support import sample_name_rules
    from cloudet.data.settings import CloudetSettings

    return NameRulesDialog(None, CloudetSettings(name_rules=sample_name_rules()),
                           ["ZBL1D21", "ZBL1-D21"])


@pytest.fixture
def pattern_with_an_inserted_symbol(name_pattern_dialog):
    dialog = name_pattern_dialog
    assert dialog.preview_table.item(0, 1).text() == "Block One › downstream flange"
    dialog.pattern.setPlainText("Z-{face}{num}")
    cursor = dialog.pattern.textCursor()
    cursor.setPosition(1)
    dialog.pattern.setTextCursor(cursor)
    dialog.token_buttons["sym"].click()
    return dialog


def test_name_pattern_token_is_inserted_at_the_cursor(pattern_with_an_inserted_symbol):
    assert pattern_with_an_inserted_symbol.pattern.toPlainText() == "Z{sym}-{face}{num}"


def test_preview_updates_to_match_the_edited_pattern(qtbot, pattern_with_an_inserted_symbol):
    dialog = pattern_with_an_inserted_symbol
    wait_for_result(qtbot, lambda: dialog.preview_table.item(1, 1).text() == "Block One › downstream flange",
                    timeout=30_000)
    assert dialog.preview_table.item(1, 2).text() == "21"
    assert dialog.preview_table.item(1, 3).text() == "rule"


@pytest.fixture
def pattern_with_a_repeated_symbol(pattern_with_an_inserted_symbol):
    dialog = pattern_with_an_inserted_symbol
    assert dialog.token_buttons["sym"].isEnabled()
    dialog.token_buttons["sym"].click()
    dialog.accept()
    return dialog


def test_a_repeated_symbol_is_refused(pattern_with_a_repeated_symbol):
    from PySide6.QtWidgets import QDialog

    dialog = pattern_with_a_repeated_symbol
    assert dialog.result() != QDialog.Accepted
    assert "more than once" in dialog.pattern_error.text()


@pytest.mark.parametrize(("pattern", "error"), [("Z{symbol}", "Unknown"), ("Z{face}{num}", "must include")])
def test_a_bad_pattern_cannot_be_saved(pattern_with_a_repeated_symbol, pattern, error):
    from PySide6.QtWidgets import QDialog

    dialog = pattern_with_a_repeated_symbol
    dialog.pattern.setPlainText(pattern)
    dialog.accept()
    assert dialog.result() != QDialog.Accepted and error in dialog.pattern_error.text()


def test_corrected_pattern_saves_without_changing_measure_rules(pattern_with_a_repeated_symbol):
    from PySide6.QtWidgets import QDialog

    dialog = pattern_with_a_repeated_symbol
    dialog.pattern.setPlainText("Z{sym}-{face}{num}")
    dialog.accept()
    assert dialog.result() == QDialog.Accepted and not dialog.pattern_error.text()
    assert dialog.settings.name_rules.pattern == "Z{sym}-{face}{num}"
    assert dialog.settings.rules.pick_angle_mrad == 2.0
    assert dialog.settings.rules.same_plane_deg == dialog.settings.rules.circle_plane_deg == 10
