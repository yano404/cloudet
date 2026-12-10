"""Rebuild Qt tree items and restore their selection by stable keys."""

from contextlib import contextmanager

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QTreeWidget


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


def current_tree_key(tree):
    """Return the key in column zero of the current item, if any."""
    item = tree.currentItem()
    return item.data(0, Qt.UserRole) if item is not None else None


def select_tree_key(tree, items, key, *, flags=None):
    """Restore a current item if the new rows contain the supplied key."""
    item = items.get(key)
    if item is not None:
        if flags is None:
            tree.setCurrentItem(item)
        else:
            tree.setCurrentItem(item, 0, flags)
    return item


def restore_selected_rows(items, keys):
    """Reapply an extended row selection without changing the current item."""
    for key in keys:
        if key in items:
            items[key].setSelected(True)
