from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QDialog, QInputDialog

from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.settings import CloudetSettings, load_settings
from cloudet.gui.common.objects_model import ObjectsModel
from cloudet.gui.project_selection import FaceKey, ObjectKey, PhotoPointKey, ReferenceConeKey
from cloudet.gui.project_state import ProjectState
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from tests.support.photo_testbed import make_photo_window
from tests.support.project_records import sample_name_rules
from tests.support.register_view_testbed import window
from tests.support.window_actions import table_rows, wait_for_result


def accept_dialog(**values):
    """A run_dialog that fills a dialog and accepts it (QInputDialog: text / item)."""

    def run(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue(values.get("text", ""))
        elif "fill" in values:
            values["fill"](dlg)
        return QDialog.Accepted
    return run


@pytest.mark.rendering
def test_cones_end_objects_tree(qtbot, window, qapp):
    """The cones are the last section of the objects tree."""
    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    tab = w.register_panes.objects_tab
    wait_for_result(qtbot, lambda: tab.register_index(ReferenceConeKey()).isValid() and tab.register_index(ReferenceConeKey("T1")).isValid(), timeout=30_000)
    tab.tree.setCurrentIndex(tab.register_index(ReferenceConeKey()))
    assert "1 cones · 2 probe values" in w.register_panes.card.text()
    tab.tree.setCurrentIndex(tab.register_index(ReferenceConeKey("T1", "scan_2")))
    assert "REFERENCE POINT" in w.register_panes.card.text() and "0.03 mm (file default)" in w.register_panes.card.text()
    assert w.placed_view.content is not None and len(w.placed_view.content.points) == 2  # both scans' T1, registered
    assert sorted(w.register_panes.table.selected_keys()) == [("cone", "scan_1", "T1"), ("cone", "scan_2", "T1")]
    opened = []
    w.dialogs.run = lambda dlg: opened.append((dlg.tabs.currentIndex(), dlg.cones.table.currentIndex().row())) or 0
    w.register_panes.card_button["Edit in table…"].click()
    assert opened == [(2, 1)]  # Probe values per scan, the scan_2 row


@pytest.fixture
def objects_without_name_rules(qtbot, window, qapp):
    tab = window.register_panes.objects_tab
    window.register_panes.tabs.setCurrentWidget(tab.page)
    wait_for_result(qtbot, lambda: tab.reads.worker is None and tab.register_index(PhotoPointKey("ZBOXL12")).isValid(), timeout=30_000)
    return tab


@pytest.mark.rendering
def test_creating_from_names_requires_a_rule(window, objects_without_name_rules):
    tab = objects_without_name_rules
    assert load_objects(window.project_state.view.root) is None
    assert not tab.create_btn.isEnabled()
    assert "Name rules" in tab.create_btn.toolTip() and not tab.set_rules_btn.isHidden()


@pytest.fixture
def named_rail(qtbot, window, objects_without_name_rules):
    window.dialogs.run = accept_dialog(text="Rail")
    objects_without_name_rules.add_object_command.trigger()
    root = window.project_state.view.root
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_objects(root) is not None)
    return objects_without_name_rules


@pytest.mark.rendering
def test_new_object_accepts_manual_name(window, named_rail):
    """The new object can be named manually."""
    rail, = load_objects(window.project_state.view.root).objects
    assert rail.name == "Rail"


@pytest.mark.rendering
def test_created_rail_replays(window, named_rail):
    root = window.project_state.view.root
    operation = read_operation_history(root).operations[-1]
    rail, = load_objects(root).objects
    assert operation.creates == (f"object:{rail.id}",)
    objects_path(root).unlink()
    assert load_objects(root).object(rail.id).name == "Rail"


@pytest.fixture
def rail_in_the_name_rule_dialog(qtbot, window, named_rail):
    window.name_rules.edit()
    dialog = window.name_rules.dialog
    assert isinstance(dialog, NameRulesDialog) and not dialog.isModal()
    window.name_rules.edit()
    assert window.name_rules.dialog is dialog
    rail, = load_objects(window.project_state.view.root).objects
    row_key = ObjectKey(rail.id)
    wait_for_result(qtbot, lambda: named_rail.reads.worker is None and named_rail.register_index(row_key).isValid())
    named_rail.tree.setCurrentIndex(named_rail.register_index(row_key))
    window.dialogs.run = accept_dialog(text="Rail bracket")
    window.register_panes.card_button["New face here…"].click()
    def bracket_id():
        return next((face.id for face in load_objects(window.project_state.view.root).object(rail.id).faces), None)

    wait_for_result(qtbot, lambda: named_rail.reads.worker is None and bracket_id() is not None
                    and named_rail.register_index(FaceKey(bracket_id())).isValid(), timeout=30_000)
    return named_rail, dialog, bracket_id()


@pytest.mark.rendering
def test_open_rules_show_new_face(rail_in_the_name_rule_dialog):
    """A new face appears in the open rule dialog."""
    _, dialog, _ = rail_in_the_name_rule_dialog
    model = dialog.tree.model()
    owners = (model.index(index, 0) for index in range(model.rowCount()))
    assert any(owner.data() == "Rail" and model.index(0, 0, owner).data() == "Rail bracket" for owner in owners)


@pytest.fixture
def rail_with_manually_placed_photo_points(qtbot, window, rail_in_the_name_rule_dialog):
    tab, dialog, face_id = rail_in_the_name_rule_dialog
    photos = ("ZBOXL12", "ZBOXL13")
    tab.actions.edit("move photo", photos, face_id)
    root = window.project_state.view.root
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_objects(root).face(face_id).photo == photos)
    return tab, dialog, photos, face_id


@pytest.mark.rendering
def test_preview_respects_manual_assignments(window, rail_with_manually_placed_photo_points):
    """The rule preview respects manual photo assignments."""
    _, dialog, photos, face_id = rail_with_manually_placed_photo_points
    assert load_objects(window.project_state.view.root).face(face_id).photo == photos
    shown = {marker: face for marker, face, *_ in table_rows(dialog.preview_table)}
    assert all(shown[name] == "Rail › Rail bracket" for name in photos)


@pytest.fixture
def objects_from_rules(qtbot, window, rail_with_manually_placed_photo_points):
    tab, dialog, photos, face_id = rail_with_manually_placed_photo_points
    root = window.project_state.view.root
    dialog.example_button.click()
    assert dialog.tree.model().index(0, 0).data() == "Frame"
    dialog.fill(sample_name_rules())
    dialog.apply_button.click()
    wait_for_result(qtbot, lambda: window.name_rules.dialog is None and not window.job_queue.sequence.busy)
    assert any(obj.name == "FRAME" and "FR" in obj.symbols for obj in load_settings(root).name_rules.objects)
    assert tab.create_btn.isEnabled()
    objects = load_objects(root)
    assert objects.face(face_id).photo == photos
    rule_face = objects.face_of_photo("ZBL1D21")
    wait_for_result(qtbot, lambda: tab.reads.worker is None and tab.register_index(FaceKey(rule_face.id)).isValid(), timeout=30_000)
    return tab, root


@pytest.mark.rendering
def test_apply_places_points_on_rule_faces(objects_from_rules):
    """Applying name rules places points on the proposed faces."""
    _, root = objects_from_rules
    objects = load_objects(root)
    block = next(obj for obj in objects.objects if obj.symbol == "BL1")
    assert {face.name for face in block.faces} == {"downstream", "downstream flange"}
    assert objects.face_of_photo("ZBL1D21").name == "downstream flange"
    assert objects.face_of_photo("ZBL1D23").name == "downstream"


@pytest.mark.rendering
def test_renamed_proposal_updates_project(qtbot, window, objects_from_rules):
    """Renaming a proposed face updates the project."""
    tab, root = objects_from_rules
    window.dialogs.run = accept_dialog(text="BOX inside")
    face = load_objects(root).face_of_photo("ZBOXL11")
    tab.actions.ask_rename("face", face.id, "left")
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_objects(root).face(face.id).name == "BOX inside")


@pytest.fixture
def name_pattern_dialog(qapp):
    catalogue = ObjectsModel(ProjectState(), lambda _scan: "#000000")
    return NameRulesDialog(None, CloudetSettings(name_rules=sample_name_rules()), catalogue,
                           ["ZBL1D21", "ZBL1-D21"])


@pytest.fixture
def pattern_with_an_inserted_symbol(name_pattern_dialog):
    dialog = name_pattern_dialog
    assert dialog.preview_table.model().index(0, 1).data() == "Block One › downstream flange"
    dialog.pattern.setPlainText("Z-{face}{num}")
    cursor = dialog.pattern.textCursor()
    cursor.setPosition(1)
    dialog.pattern.setTextCursor(cursor)
    dialog.token_buttons["sym"].click()
    return dialog


def test_pattern_inserts_token_at_cursor(pattern_with_an_inserted_symbol):
    """Name pattern token is inserted at the cursor."""
    assert pattern_with_an_inserted_symbol.pattern.toPlainText() == "Z{sym}-{face}{num}"


def test_preview_follows_edited_pattern(qtbot, pattern_with_an_inserted_symbol):
    """Preview updates to match the edited pattern."""
    dialog = pattern_with_an_inserted_symbol
    wait_for_result(qtbot, lambda: dialog.preview_table.model().index(1, 1).data() == "Block One › downstream flange",
                    timeout=30_000)
    assert dialog.preview_table.model().index(1, 2).data() == 21
    assert dialog.preview_table.model().index(1, 3).data() == "rule"


@pytest.fixture
def pattern_with_a_repeated_symbol(pattern_with_an_inserted_symbol):
    dialog = pattern_with_an_inserted_symbol
    assert dialog.token_buttons["sym"].isEnabled()
    dialog.token_buttons["sym"].click()
    dialog.accept()
    return dialog


def test_a_repeated_symbol_is_refused(pattern_with_a_repeated_symbol):
    dialog = pattern_with_a_repeated_symbol
    assert dialog.result() != QDialog.Accepted
    assert "more than once" in dialog.pattern_error.text()


@pytest.mark.parametrize(("pattern", "error"), [("Z{symbol}", "Unknown"), ("Z{face}{num}", "must include")])
def test_a_bad_pattern_cannot_be_saved(pattern_with_a_repeated_symbol, pattern, error):
    dialog = pattern_with_a_repeated_symbol
    dialog.pattern.setPlainText(pattern)
    dialog.accept()
    assert dialog.result() != QDialog.Accepted and error in dialog.pattern_error.text()


def test_pattern_save_keeps_measure_rules(pattern_with_a_repeated_symbol):
    """Corrected pattern saves without changing measure rules."""
    dialog = pattern_with_a_repeated_symbol
    dialog.pattern.setPlainText("Z{sym}-{face}{num}")
    dialog.accept()
    assert dialog.result() == QDialog.Accepted and not dialog.pattern_error.text()
    assert dialog.settings.name_rules.pattern == "Z{sym}-{face}{num}"
    assert dialog.settings.rules.pick_angle_mrad == 2.0
    assert dialog.settings.rules.same_plane_deg == dialog.settings.rules.circle_plane_deg == 10


@pytest.mark.rendering
def test_undo_clears_on_reopening(window, named_rail, make_photo_window):
    before = window.edit_history.action.text()
    window.close()

    reopened = make_photo_window()

    assert before == "Undo New object"
    assert not reopened.edit_history.action.isEnabled()


@pytest.mark.rendering
def test_rail_can_be_created_after_undo(qtbot, window, named_rail):
    root = window.project_state.view.root
    rail, = load_objects(root).objects
    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_objects(root) is None)
    named_rail.add_object_command.trigger()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_objects(root) is not None)

    recreated, = load_objects(root).objects
    assert recreated.name == rail.name
    assert recreated.id != rail.id


@pytest.mark.rendering
def test_rule_can_recreate_owner_after_undo(qtbot, window, objects_from_rules):
    _, root = objects_from_rules
    catalogue = load_objects(root)
    marker = "ZBL1D21"
    owner = catalogue.owner(catalogue.face_of_photo(marker).id)
    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: window.project_state.view.catalogue.objects.face_of_photo(marker) is None)
    window.name_rules.edit()
    window.name_rules.dialog.fill(sample_name_rules())
    window.name_rules.dialog.apply_button.click()
    wait_for_result(qtbot, lambda: window.name_rules.dialog is None and not window.job_queue.sequence.busy)

    catalogue = load_objects(root)
    recreated = catalogue.owner(catalogue.face_of_photo(marker).id)
    assert recreated.symbol == owner.symbol
    assert recreated.id != owner.id
