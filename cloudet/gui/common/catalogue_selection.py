"""Bind catalogue tree rows to the project's typed selection."""

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QAbstractItemView

from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.tree_updates import expand_tree_parents
from cloudet.gui.project_selection import FaceInputKey, FaceKey, MarkerKey, ObjectKey, PhotoPointKey, ReferenceConeKey


CATALOGUE_TYPES = (ObjectKey, FaceKey, FaceInputKey, PhotoPointKey, ReferenceConeKey, MarkerKey)
MEASURE_TYPES = (ObjectKey, FaceKey, FaceInputKey)


def _row_key(item):
    data = item.data(0, Qt.UserRole) if item is not None else None
    if not data:
        return None
    kind, *identity = data
    match kind:
        case "object":
            return ObjectKey(*identity)
        case "face":
            return FaceKey(*identity)
        case "source" | "photogrammetry":
            return FaceInputKey(*identity)
        case "photo" | "unassigned photo":
            return PhotoPointKey(identity[0] if identity else None)
        case "cones" | "cone" | "cone_obs":
            return ReferenceConeKey(*identity)
        case "obs":
            scan, marker = identity
            return MarkerKey(marker, scan=scan)
        case "sticker":
            face, marker = identity
            return MarkerKey(marker, face=face)
    return None


class CatalogueTreeSelection:
    """Apply the shared selection to a tree and publish deliberate row choices."""

    def __init__(self, state, tree, item_for, *, key_types):
        self.state = state
        self.tree = tree
        self.item_for = item_for
        self.key_types = key_types

    def _projected(self):
        selection = self.state.selection
        current = self.item_for(selection.first(self.key_types))
        rows = [item for key in selection.of_type(self.key_types) if (item := self.item_for(key)) is not None]
        current = current if current is not None else next(iter(rows), None)
        if current is not None and self.tree.selectionMode() == QAbstractItemView.SingleSelection:
            return [current], current
        return rows, current

    def displayed_key(self):
        """Identify the current visible row before the next projection."""
        return _row_key(self.tree.currentItem())

    def take_from_view(self):
        """Adopt row changes unless they already show the selected keys."""
        rows = self.tree.selectedItems()
        current = self.tree.currentItem()
        primary = current if current in rows else next(iter(rows), None)
        projected, preferred = self._projected()
        if set(rows) == set(projected) and primary is preferred:
            return False
        keys = tuple(key for row in rows if (key := _row_key(row)) is not None)
        self.state.update_selection(self.key_types, keys, current=_row_key(primary))
        return True

    def present_rows(self, *, scroll=False):
        """Reveal selected rows in one change and return the displayed primary row."""
        rows, primary = self._projected()
        for item in rows:
            expand_tree_parents(item)
        if self.tree.currentItem() is not primary:
            self.tree.setCurrentItem(primary, 0, QItemSelectionModel.NoUpdate)
        if set(rows) != set(self.tree.selectedItems()):
            select_rows(self.tree.selectionModel(), (self.tree.indexFromItem(item) for item in rows))
        if scroll and primary is not None:
            self.tree.scrollToItem(primary)
        return primary


def catalogue_row_key(key):
    """Find the Qt row data for a stable catalogue selection key."""
    match key:
        case ObjectKey(identity):
            return "object", identity
        case FaceKey(identity):
            return "face", identity
        case FaceInputKey(face, None):
            return "photogrammetry", face
        case FaceInputKey(face, source):
            return "source", face, source
        case PhotoPointKey(None):
            return "unassigned photo",
        case PhotoPointKey(name):
            return "photo", name
        case ReferenceConeKey(None, _):
            return "cones",
        case ReferenceConeKey(name, None):
            return "cone", name
        case ReferenceConeKey(name, scan):
            return "cone_obs", name, scan
        case MarkerKey(name, scan, None):
            return "obs", scan, name
        case MarkerKey(name, _, face):
            return "sticker", face, name
    return None
