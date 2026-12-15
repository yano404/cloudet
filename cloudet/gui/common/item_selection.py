"""Project stable selection keys into an item view in one Qt selection change."""

from PySide6.QtCore import QItemSelection, QItemSelectionModel, QModelIndex, QObject, Qt, Slot
from PySide6.QtWidgets import QAbstractItemView, QTreeView


def select_rows(model, indexes):
    """Apply a whole row selection without clearing and reselecting each row."""
    selection = QItemSelection()
    for index in indexes:
        selection.select(index, index)
    model.select(selection, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)


class ItemSelectionBinding(QObject):
    """Map Qt indexes to shared selection while the view receives signals."""

    def __init__(self, state, view, *, key_types, index_for, key_for=None):
        super().__init__(view)
        self.state = state
        self.view = view
        self.key_types = key_types
        self.index_for = index_for
        self.key_for = key_for or (lambda index: index.data(Qt.UserRole))

    def _projection(self):
        selection = self.state.selection
        primary = self.index_for(selection.first(self.key_types))
        rows = tuple(index for key in selection.of_type(self.key_types)
                     if (index := self.index_for(key)).isValid())
        if not primary.isValid():
            primary = next(iter(rows), QModelIndex())
        if primary.isValid() and self.view.selectionMode() == QAbstractItemView.SingleSelection:
            return (primary,), primary
        return rows, primary

    def displayed_key(self):
        """Identify the item currently visible at the focus index."""
        return self.key_for(self.view.currentIndex())

    def take_from_view(self):
        """Publish the selected keys if the rows differ from the projection."""
        rows = self.view.selectionModel().selectedRows()
        current = self.view.currentIndex().siblingAtColumn(0)
        primary = current if current in rows else next(iter(rows), QModelIndex())
        projected, preferred = self._projection()
        if set(rows) == set(projected) and primary == preferred:
            return False
        keys = tuple(key for row in rows if (key := self.key_for(row)) is not None)
        self.state.update_selection(self.key_types, keys, current=self.key_for(primary))
        return True

    @Slot()
    def present_rows(self, *, scroll=False):
        """Expose the shared keys in the view and return its current index."""
        rows, primary = self._projection()
        model = self.view.selectionModel()
        if isinstance(self.view, QTreeView):
            for row in rows:
                parent = row.parent()
                while parent.isValid():
                    self.view.expand(parent)
                    parent = parent.parent()
        if self.view.currentIndex().siblingAtColumn(0) != primary:
            model.setCurrentIndex(primary, QItemSelectionModel.NoUpdate)
        if set(rows) != set(model.selectedRows()):
            select_rows(model, rows)
        if scroll and primary.isValid():
            self.view.scrollTo(primary)
        return primary
