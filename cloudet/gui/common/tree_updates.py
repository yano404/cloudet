"""Rebuild Qt tree items and restore their selection by stable keys."""

from contextlib import contextmanager

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem


def clear_tree(tree: QTreeWidget) -> None:
    """Empty a tree without leaving macOS accessibility on a deleted row.

    ``QTreeWidget.clear()`` can make Qt log
    ``qt.accessibility.table: Cell requested for row N is out of bounds
    for table with 0 rows`` (and occasionally crash) because Cocoa still
    holds a ``QAccessibleTableCell`` for the old current index.
    """
    tree.clearSelection()
    tree.setCurrentItem(None)
    while tree.topLevelItemCount():
        tree.takeTopLevelItem(0)


@contextmanager
def rebuild_tree(tree):
    """Remove the old rows and suppress selection signals while adding new ones."""
    with QSignalBlocker(tree):
        clear_tree(tree)
        yield


def append_tree_row(tree, columns, key, *, parent=None):
    """Insert a row with a stable key, under its parent or at the root."""
    item = QTreeWidgetItem(columns)
    item.setData(0, Qt.UserRole, key)
    if parent is None:
        tree.addTopLevelItem(item)
    else:
        parent.addChild(item)
    return item


def expand_tree_parents(item):
    """Reveal an item by opening its enclosing rows."""
    while item is not None and item.parent() is not None:
        item = item.parent()
        item.setExpanded(True)
