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


@pytest.mark.rendering
def test_objects_are_created_from_the_names_and_edited_in_the_tab(qtbot, window, qapp):
    from PySide6.QtWidgets import QComboBox, QInputDialog

    from cloudet.gui.register.name_rules_dialog import NameRulesDialog
    from cloudet.data.settings import load_settings

    w = window
    tab = w.register_panes.objects_tab
    w.register_panes.tabs.setCurrentWidget(tab.page)
    assert load_objects(w.project_state.view.root) is None
    assert not tab.create_btn.isEnabled()
    assert "Name rules" in tab.create_btn.toolTip() and not tab.set_rules_btn.isHidden()
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("photo", "ZBOXL12", None) in tab.items, timeout=30_000)
    w.dialogs.run = accept_dialog(text="Rail")
    tab.new_object()
    assert load_objects(w.project_state.view.root).object("Rail").name == "Rail"

    def answer_face(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue("Rail bracket")
        else:
            choices = dlg.findChild(QComboBox)
            choices.setCurrentIndex(choices.findData("Rail"))
        return 1

    w.name_rules.edit()
    dlg = w.name_rules.dialog
    assert isinstance(dlg, NameRulesDialog) and not dlg.isModal()
    w.name_rules.edit()
    assert w.name_rules.dialog is dlg
    w.dialogs.run = answer_face
    tab.new_face()
    assert any(item.text(0) == "Rail" and item.child(0).text(0) == "Rail bracket"
               for item in (dlg.tree.topLevelItem(index) for index in range(dlg.tree.topLevelItemCount())))
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("face", "Rail_bracket") in tab.items, timeout=30_000)
    photos = ("ZBOXL12", "ZBOXL13")
    for name in photos:
        tab.items[("photo", name, None)].setSelected(True)
    w.dialogs.run = accept_dialog(fill=lambda dlg: dlg.faces.setCurrentIndex(dlg.faces.findData("Rail_bracket")))
    tab.move_selected_photo()
    assert load_objects(w.project_state.view.root).face("Rail_bracket").photo == photos

    shown = {dlg.preview_table.item(i, 0).text(): dlg.preview_table.item(i, 1).text()
             for i in range(dlg.preview_table.rowCount())}
    assert all(shown[name] == "Rail › Rail bracket" for name in photos)
    from support import sample_name_rules

    dlg.example_button.click()
    assert dlg.tree.topLevelItem(0).text(0) == "Frame"
    dlg.fill(sample_name_rules())
    dlg.apply_button.click()
    assert w.name_rules.dialog is None
    assert any(o.name == "FRAME" and "FR" in o.symbols for o in load_settings(w.project_state.view.root).name_rules.objects)
    assert tab.create_btn.isEnabled()
    assert load_objects(w.project_state.view.root).face("Rail_bracket").photo == photos
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("face", "BL1_D") in tab.items, timeout=30_000)
    objs = load_objects(w.project_state.view.root)
    assert {f.name for f in objs.object("BL1").faces} == {"downstream", "downstream flange"}
    assert objs.face_of_photo("ZBL1D21").name == "downstream flange"
    assert objs.face_of_photo("ZBL1D23").name == "downstream"
    w.dialogs.run = accept_dialog(text="BOX inside")
    tab.ask_rename("face", "BOX_L", "left")
    assert load_objects(w.project_state.view.root).face("BOX_L").name == "BOX inside"
    w.dialogs.run = accept_dialog(fill=lambda dlg: dlg.faces.setCurrentIndex(dlg.faces.findData("BOX_U")))
    tab.ask_move_photo("ZBOXL11")
    assert "ZBOXL11" in load_objects(w.project_state.view.root).face("BOX_U").photo


@pytest.mark.rendering
def test_mark_faces_are_selected_by_hand_and_reload(window, monkeypatch):
    from cloudet.register.object_edits import edit_objects
    from cloudet.register import mark_assignments, object_inputs_view
    from cloudet.register.assign import MarkFace, assign_mark_faces
    from cloudet.data.objects import Objects

    root = window.project_state.view.root
    edit_objects(root, "new object", "rail", "Rail")
    edit_objects(root, "new face", "rail", "Rail bracket")
    edit_objects(root, "move photo", ("ZBOXL12",), "Rail_bracket")
    marks = [MarkFace("scan_1", 4, 0, "side", 1, ("S12",), ("ZBOXL12",)),
             MarkFace("scan_2", 3, 1, "corner", 1, ("S12",), ("ZBOXL12",))]
    for owner in (mark_assignments, object_inputs_view):
        monkeypatch.setattr(owner, "mark_faces", lambda _, **kwargs: marks)
    assert assign_mark_faces(load_objects(root), marks).given == {}

    def choose(dlg):
        assert dlg.table.item(0, 1).text() == "S12"
        assert all(combo.currentText() == "—" for combo in dlg.choices.values())
        dlg.choices[marks[0].key].setCurrentIndex(1)
        return 1

    window.dialogs.run = choose
    window.register_panes.objects_tab.mark_faces()
    saved = load_objects(root) or Objects()
    assert assign_mark_faces(saved, marks).given == {marks[0].key: "Rail_bracket"}
    view = object_inputs_view.object_report_inputs(root)
    assert [source.mark_key for source in view.mark_sources["Rail_bracket"]] == [marks[0].key]

    def clear(dlg):
        assert dlg.choices[marks[0].key].currentData() == "Rail_bracket"
        assert dlg.choices[marks[1].key].currentText() == "—"
        dlg.choices[marks[0].key].setCurrentIndex(0)
        return 1

    window.dialogs.run = clear
    window.register_panes.objects_tab.mark_faces()
    assert assign_mark_faces(load_objects(root), marks).given == {}


def test_name_pattern_field_inserts_at_the_cursor_and_updates_the_preview(qtbot, qapp):
    from PySide6.QtWidgets import QDialog

    from cloudet.gui.register.name_rules_dialog import NameRulesDialog
    from support import sample_name_rules
    from cloudet.data.settings import CloudetSettings

    dlg = NameRulesDialog(None, CloudetSettings(name_rules=sample_name_rules()),
                          ["ZBL1D21", "ZBL1-D21"])
    assert dlg.preview_table.item(0, 1).text() == "Block One › downstream flange"
    dlg.pattern.setPlainText("Z-{face}{num}")
    cursor = dlg.pattern.textCursor()
    cursor.setPosition(1)
    dlg.pattern.setTextCursor(cursor)
    dlg.token_buttons["sym"].click()
    assert dlg.pattern.toPlainText() == "Z{sym}-{face}{num}"
    wait_for_result(qtbot, lambda: dlg.preview_table.item(1, 1).text() == "Block One › downstream flange", timeout=30_000)
    assert dlg.preview_table.item(1, 2).text() == "21"
    assert dlg.preview_table.item(1, 3).text() == "rule"
    assert dlg.token_buttons["sym"].isEnabled()
    dlg.token_buttons["sym"].click()
    dlg.accept()
    assert dlg.result() != QDialog.Accepted
    assert "more than once" in dlg.pattern_error.text()
    for pattern, error in (("Z{symbol}", "Unknown"), ("Z{face}{num}", "must include")):
        dlg.pattern.setPlainText(pattern)
        dlg.accept()
        assert dlg.result() != QDialog.Accepted and error in dlg.pattern_error.text()
    dlg.pattern.setPlainText("Z{sym}-{face}{num}")
    dlg.accept()
    assert dlg.result() == QDialog.Accepted and not dlg.pattern_error.text()
    assert dlg.settings.name_rules.pattern == "Z{sym}-{face}{num}"
    assert dlg.settings.rules.pick_angle_mrad == 2.0
    assert dlg.settings.rules.same_plane_deg == dlg.settings.rules.circle_plane_deg == 10
