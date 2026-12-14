"""Keep editable rules and the preview attached to their identities."""

import pytest
from PySide6.QtCore import QPersistentModelIndex, Qt
from PySide6.QtWidgets import QLineEdit

from cloudet.data.settings import CloudetSettings
from cloudet.gui.common.objects_model import ObjectsModel
from cloudet.gui.project_state import ProjectState
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from tests.support.project_records import sample_name_rules
from tests.support.window_actions import click_column


@pytest.fixture
def dialog(qtbot):
    names = ["ZBOXL2", "ZBOXL10", "ZBOXL1", "ZBL1D25"]
    catalogue = ObjectsModel(ProjectState(), lambda _scan: "#000000")
    widget = NameRulesDialog(None, CloudetSettings(name_rules=sample_name_rules()), catalogue, names)
    qtbot.addWidget(widget)
    widget.show()
    return widget


def test_numbers_sort_numerically(dialog):
    table = dialog.preview_table
    header = table.horizontalHeader()
    model = table.model()

    click_column(header, 2)

    assert [model.index(row, 2).data() for row in range(model.rowCount())] == [1, 2, 10, 25]

    click_column(header, 2)
    assert model.index(0, 2).data() == 25


def test_sort_preserves_selected_point(dialog):
    table = dialog.preview_table
    table.setCurrentIndex(table.model().index(1, 0))
    selected = table.currentIndex().data()

    click_column(table.horizontalHeader(), 2)

    assert table.currentIndex().data() == selected
    assert {index.data() for index in table.selectionModel().selectedRows()} == {selected}


def test_sort_keeps_current_editor(qtbot, dialog):
    tree = dialog.tree
    child = tree.model().index(0, 0, tree.model().index(0, 0))
    tree.setCurrentIndex(child)
    tree.edit(child)
    saved = QPersistentModelIndex(child)
    editor = tree.findChild(QLineEdit)
    editor.setText("edited face")
    header = tree.header()

    click_column(header, 0)

    assert header.isSortIndicatorShown()
    assert tree.currentIndex() == saved
    assert editor.isVisible()
    assert editor.text() == "edited face"


def test_sort_preserves_saved_order(dialog):
    before = dialog.read_names()

    click_column(dialog.tree.header(), 0)

    assert dialog.read_names() == before


def test_add_face_names_object_in_tip(dialog):
    obj = dialog.tree.model().index(0, 0)
    dialog.tree.setCurrentIndex(obj)

    assert dialog.add_face_button.text() == "Add face to selected object"
    assert dialog.add_face_button.toolTip() == f"Add a face to {obj.data()}"
