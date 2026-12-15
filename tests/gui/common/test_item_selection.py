from unittest.mock import Mock

from PySide6.QtCore import QCoreApplication, QEvent, QModelIndex
from PySide6.QtWidgets import QTreeView

from cloudet.gui.common.item_selection import ItemSelectionBinding
from cloudet.gui.common.objects_model import ObjectsModel
from cloudet.gui.project_selection import FaceKey
from cloudet.gui.project_state import ProjectState


def test_disconnects_when_table_is_deleted(qtbot):
    state = ProjectState()
    model = ObjectsModel(state, lambda _scan: "#000000")
    view = QTreeView()
    view.setModel(model)
    lookup = Mock(return_value=QModelIndex())
    binding = ItemSelectionBinding(state, view, key_types=FaceKey, index_for=lookup)
    model.rows_reconciled.connect(binding.present_rows)
    model.show_build_rows(())
    lookup.assert_called_once_with(None)
    lookup.reset_mock()

    view.deleteLater()
    QCoreApplication.sendPostedEvents(view, QEvent.DeferredDelete)
    model.show_build_rows(())

    lookup.assert_not_called()
