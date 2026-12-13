"""Expose the project's saved catalogue as one Qt item model."""

from dataclasses import dataclass, field

from PySide6.QtCore import QAbstractItemModel, QModelIndex, Qt, Signal

from cloudet.data.object_faces import SourceIdentity
from cloudet.data.objects import Objects
from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.scan_row import scan_dot
from cloudet.gui.project_selection import FaceInputKey, FaceKey, ObjectKey


KEY_ROLE = Qt.UserRole
SORT_ROLE = Qt.UserRole + 1


@dataclass(frozen=True)
class CatalogueNote:
    """The value and explanation shown beside a catalogue item."""

    text: str | int = ""
    tooltip: str = ""
    colour: object = None
    sort_value: int | float | str | None = None


@dataclass(frozen=True)
class _Entry:
    key: object
    name: str
    colour: str | None = None
    children: tuple = ()


@dataclass(eq=False)
class _Row:
    entry: _Entry | None = None
    parent: "_Row | None" = None
    children: list["_Row"] = field(default_factory=list)
    note: CatalogueNote = field(default_factory=CatalogueNote)


class ObjectsModel(QAbstractItemModel):
    """Publish saved objects, their faces and their existing measurement sources."""

    rows_reconciled = Signal()

    def __init__(self, state, scan_colour, parent=None):
        super().__init__(parent)
        self._state = state
        self._scan_colour = scan_colour
        self._root = _Row()
        self._rows = {}
        self._icons = {}
        self._scan_order = {}
        self._empty = Objects()
        self._reconciling = False
        state.subscribe(self._records_changed)
        self._records_changed({"project"})

    def _records_changed(self, fields):
        if fields & {"project", "catalogue_objects", "scans"}:
            view = self._state.view
            objects = view.catalogue.objects or self._empty
            self._scan_order = {scan.id: rank for rank, scan in enumerate(view.scans.scans)}
            identities = tuple(owner.id for owner in objects.objects)
            entries = tuple(self._scope_entry(scope, identities) for scope in objects.scopes(include_empty=True))
            self._publish_rows(entries)

    @property
    def reconciling(self):
        """Whether Qt is adjusting rows to a new set of project records."""
        return self._reconciling

    def _publish_rows(self, entries):
        self._reconciling = True
        try:
            self._reconcile(self._root, entries)
            self._remove_absent(self._root, self._entry_keys(entries))
            self.rows_reconciled.emit()
        finally:
            self._reconciling = False

    def _scope_entry(self, scope, identities):
        identity = scope.identity
        colour = object_colour(identity, identities) if identity is not None else None
        return _Entry(ObjectKey(identity), scope.name, colour, tuple(self._face_entry(face) for face in scope.faces))

    def source_order(self, scan, label):
        """Put scan sources in project order and photogrammetry last."""
        return scan is None, self._scan_order.get(scan, len(self._scan_order)), scan or "", label

    def _face_entry(self, face):
        sources = tuple(_Entry(FaceInputKey(face.id, SourceIdentity.attached(source)), source.label(),
                               self._scan_colour(source.scan) if source.scan is not None else None)
                        for source in sorted(face.sources, key=lambda item: self.source_order(item.scan, item.label())))
        if face.photo:
            sources += (_Entry(FaceInputKey(face.id), f"photogrammetry · {len(face.photo)} points"),)
        return _Entry(FaceKey(face.id), face.name, children=sources)

    @classmethod
    def _entry_keys(cls, entries):
        keys = set()
        for entry in entries:
            keys.add(entry.key)
            keys.update(cls._entry_keys(entry.children))
        return keys

    def _reconcile(self, parent, entries):
        index = self._row_index(parent)
        for offset, entry in enumerate(entries):
            row = self._rows.get(entry.key)
            if row is None:
                self.beginInsertRows(index, offset, offset)
                row = _Row(entry=entry, parent=parent)
                parent.children.insert(offset, row)
                self._rows[entry.key] = row
                self.endInsertRows()
            else:
                self._move_to(row, parent, offset)
                show_changed = (entry.name, entry.colour) != (row.entry.name, row.entry.colour)
                row.entry = entry
                if show_changed:
                    changed = self._row_index(row)
                    self.dataChanged.emit(changed, changed, [Qt.DisplayRole, Qt.ToolTipRole, Qt.DecorationRole, SORT_ROLE])
            self._reconcile(row, entry.children)

    def _move_to(self, row, parent, offset):
        origin = row.parent
        previous = origin.children.index(row)
        if origin is parent and previous == offset:
            return
        destination = offset + int(origin is parent and previous < offset)
        self.beginMoveRows(self._row_index(origin), previous, previous, self._row_index(parent), destination)
        origin.children.pop(previous)
        parent.children.insert(offset, row)
        row.parent = parent
        self.endMoveRows()

    def _remove_absent(self, parent, keys):
        index = self._row_index(parent)
        for offset in reversed(range(len(parent.children))):
            row = parent.children[offset]
            if row.entry.key in keys:
                self._remove_absent(row, keys)
            else:
                self.beginRemoveRows(index, offset, offset)
                parent.children.pop(offset)
                self._forget_subtree(row)
                self.endRemoveRows()

    def _forget_subtree(self, row):
        self._rows.pop(row.entry.key)
        for child in row.children:
            self._forget_subtree(child)

    def _row_index(self, row, column=0):
        if row is None or row.parent is None:
            return QModelIndex()
        return self.createIndex(row.parent.children.index(row), column, row)

    def source_index(self, key):
        """Locate a saved object, face or source by its stable selection key."""
        return self._row_index(self._rows.get(key))

    def set_catalogue_note(self, key, note):
        """Update the display beside an existing catalogue row."""
        row = self._rows.get(key)
        if row is None or row.note == note:
            return
        row.note = note
        index = self._row_index(row, 1)
        self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.ToolTipRole, Qt.ForegroundRole, SORT_ROLE])

    def rowCount(self, parent=QModelIndex()):
        """Count the rows directly below the supplied item."""
        if parent.isValid() and parent.column() != 0:
            return 0
        row = parent.internalPointer() if parent.isValid() else self._root
        return len(row.children)

    def columnCount(self, parent=QModelIndex()):
        """Provide the item name and its current measurement note."""
        return 2

    def index(self, row, column, parent=QModelIndex()):
        """Create the requested item index with a stable row identity."""
        if not self.hasIndex(row, column, parent):
            return QModelIndex()
        branch = parent.internalPointer() if parent.isValid() else self._root
        return self.createIndex(row, column, branch.children[row])

    def parent(self, index):
        """Return the parent row of an object, face or source."""
        return self._row_index(index.internalPointer().parent) if index.isValid() else QModelIndex()

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        """Name the catalogue columns."""
        if orientation == Qt.Horizontal and role == Qt.DisplayRole and 0 <= section < 2:
            return ("object › face", "found")[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.DisplayRole):
        """Read the visible value or its stable identity directly from the row."""
        if not index.isValid():
            return None
        row = index.internalPointer()
        entry = row.entry
        if role == KEY_ROLE:
            return entry.key
        if index.column() == 0:
            if role == Qt.DecorationRole and entry.colour is not None:
                if entry.colour not in self._icons:
                    self._icons[entry.colour] = scan_dot(entry.colour)
                return self._icons[entry.colour]
            return entry.name if role in (Qt.DisplayRole, Qt.ToolTipRole, SORT_ROLE) else None
        return {
            Qt.DisplayRole: row.note.text,
            Qt.ToolTipRole: row.note.tooltip,
            Qt.ForegroundRole: row.note.colour,
            SORT_ROLE: row.note.text if row.note.sort_value is None else row.note.sort_value,
        }.get(role)
