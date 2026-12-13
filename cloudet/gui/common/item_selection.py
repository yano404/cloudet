"""Project stable selection keys into an item view in one Qt selection change."""

from PySide6.QtCore import QItemSelection, QItemSelectionModel


def select_rows(model, indexes):
    """Apply a whole row selection without clearing and reselecting each row."""
    selection = QItemSelection()
    for index in indexes:
        selection.select(index, index)
    model.select(selection, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
