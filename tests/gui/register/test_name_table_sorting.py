"""Keep editable rules and the preview attached to their identities."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QLineEdit

from cloudet.data.settings import CloudetSettings
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from tests.support.project_records import sample_name_rules


@pytest.fixture
def dialog(qtbot):
    names = ["ZBOXL2", "ZBOXL10", "ZBOXL1", "ZBL1D25"]
    widget = NameRulesDialog(None, CloudetSettings(name_rules=sample_name_rules()), names)
    qtbot.addWidget(widget)
    widget.show()
    return widget


def test_numbers_sort_numerically(dialog):
    table = dialog.preview_table
    header = table.horizontalHeader()

    header.sectionClicked.emit(2)

    assert [table.item(row, 2).data(Qt.DisplayRole) for row in range(table.rowCount())] == [1, 2, 10, 25]

    header.sectionClicked.emit(2)
    assert table.item(0, 2).data(Qt.DisplayRole) == 25


def test_sort_preserves_selected_point(dialog):
    table = dialog.preview_table
    table.setCurrentCell(1, 0)
    selected = table.currentItem().text()

    table.horizontalHeader().sectionClicked.emit(2)

    assert table.currentItem().text() == selected
    assert {item.text() for item in table.selectedItems() if item.column() == 0} == {selected}


def test_sort_keeps_current_editor(qtbot, dialog):
    tree = dialog.tree
    child = tree.topLevelItem(0).child(0)
    tree.setCurrentItem(child)
    tree.editItem(child, 0)
    editor = tree.findChild(QLineEdit)
    editor.setText("edited face")
    header = tree.header()

    qtbot.mouseClick(header.viewport(), Qt.LeftButton,
                    pos=QPoint(header.sectionSize(0) // 2, header.height() // 2))

    assert header.isSortIndicatorShown()
    assert tree.currentItem() is child
    assert editor.isVisible()
    assert editor.text() == "edited face"


def test_sort_preserves_saved_order(dialog):
    before = dialog.read_names()

    dialog.tree.header().sectionClicked.emit(0)

    assert dialog.read_names() == before


def test_add_face_names_object_in_tip(dialog):
    obj = dialog.tree.topLevelItem(0)
    dialog.tree.setCurrentItem(obj)

    assert dialog.add_face_button.text() == "Add face to selected object"
    assert dialog.add_face_button.toolTip() == f"Add a face to {obj.text(0)}"
