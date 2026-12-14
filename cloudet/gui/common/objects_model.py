"""Expose the project's saved catalogue as one Qt item model."""

from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, auto

from PySide6.QtCore import QAbstractItemModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QBrush

from cloudet.data.object_faces import SourceIdentity
from cloudet.data.objects import Objects
from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.record_items import KEY_ROLE, SORT_ROLE, RowFilter
from cloudet.gui.common.scan_row import scan_dot
from cloudet.gui.project_selection import FaceInputKey, FaceKey, ObjectKey


REGISTER_ROW_ROLE = Qt.UserRole + 2
_REGISTER_PRESENTATION = Qt.UserRole + 3
_MEASURE_ROW = Qt.UserRole + 4
_REGISTER_SORT = Qt.UserRole + 5
_RULE_ROW = Qt.UserRole + 6
_RULE_SORT = Qt.UserRole + 7
_RULE_ORDER = Qt.UserRole + 8


class CatalogueView(Enum):
    """The evidence or editable rules shown with the saved object tree."""

    MEASURE = auto()
    REGISTER = auto()
    RULES = auto()


_VIEW_ROLES = {
    CatalogueView.MEASURE: (_MEASURE_ROW, SORT_ROLE),
    CatalogueView.REGISTER: (_REGISTER_PRESENTATION, _REGISTER_SORT),
    CatalogueView.RULES: (_RULE_ROW, _RULE_SORT),
}
_VIEW_HEADERS = {
    CatalogueView.MEASURE: ("object › face", "found"),
    CatalogueView.REGISTER: ("object › face › sticker › observation", "flag"),
    CatalogueView.RULES: ("object › face", "{sym}/{face}", "{num} numbers", "markers"),
}


@dataclass(frozen=True)
class CatalogueNote:
    """The value and explanation shown beside a catalogue item."""

    text: str | int = ""
    tooltip: str = ""
    colour: object = None
    sort_value: int | float | str | None = None

    def for_role(self, role):
        """Return the display, tooltip, colour or native sort value."""
        if role == Qt.ForegroundRole and self.colour is not None:
            return QBrush(self.colour)
        return {
            Qt.DisplayRole: self.text,
            Qt.ToolTipRole: self.tooltip,
            SORT_ROLE: self.text if self.sort_value is None else self.sort_value,
        }.get(role)


@dataclass(frozen=True)
class RegisteredRow:
    """The measurement details shown with one registration catalogue row."""

    identity: object
    selection: object
    record: tuple | None
    name: CatalogueNote
    detail: CatalogueNote = CatalogueNote()
    scan_colour: str | None = None
    children: tuple["RegisteredRow", ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class RuleRow:
    """The draft rule fields attached to a saved object or an unsaved proposal."""

    identity: object
    key: int
    values: tuple
    colours: tuple
    children: tuple["RuleRow", ...] = field(default=(), compare=False)
    order: int = 0


@dataclass(frozen=True)
class _Entry:
    key: object
    name: str | None
    colour: str | None = None
    children: tuple = ()
    registration: RegisteredRow | None = None
    selection: object = None
    rule: RuleRow | None = None


@dataclass(frozen=True)
class _RepeatedRow:
    """Distinguish two visible rows that refer to the same saved record."""

    key: object
    occurrence: int


def _unique_entries(entries):
    occurrences = Counter()

    def identify(entry):
        ordinal = occurrences[entry.key]
        occurrences[entry.key] += 1
        children = tuple(identify(child) for child in entry.children)
        if ordinal:
            return replace(entry, key=_RepeatedRow(entry.key, ordinal), selection=entry.key, children=children)
        return replace(entry, children=children)

    return tuple(identify(entry) for entry in entries)


def _ordered_rules(rows):
    return tuple(replace(row, order=index, children=_ordered_rules(row.children)) for index, row in enumerate(rows))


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
        self._catalogue_projection = None
        self._scan_colour = scan_colour
        self._root = _Row()
        self._rows = {}
        self._icons = {}
        self._scan_order = {}
        self._empty = Objects()
        self._reconciling = False
        self._registered = ()
        self._register_by_id = {}
        self._register_key = {}
        self._rule_rows = ()
        self._rules_by_id = {}
        self._draft_keys = {}
        self._edit_rule = None
        state.subscribe(self._records_changed)
        self._records_changed({"project"})

    def _records_changed(self, fields):
        if "project" in fields:
            self._catalogue_projection = None
            self._registered = ()
            self._register_by_id.clear()
            self._register_key.clear()
        if fields & {"project", "catalogue_objects", "scans"}:
            self._refresh_rows()

    @property
    def saved_objects(self):
        """Return the open project's shared object records."""
        return self._state.view.catalogue.objects or self._empty

    def _refresh_rows(self):
        view = self._state.view
        objects = self.saved_objects if self._catalogue_projection is None else self._catalogue_projection
        self._scan_order = {scan.id: rank for rank, scan in enumerate(view.scans.scans)}
        identities = tuple(owner.id for owner in objects.objects)
        entries = tuple(self._scope_entry(scope, identities) for scope in objects.scopes(include_empty=True))
        entries = self._with_presentation(entries, self._registered, self._register_by_id, "registration")
        self._publish_rows(self._with_presentation(entries, self._rule_rows, self._rules_by_id, "rule"))

    def show_catalogue_projection(self, objects):
        """Display a historical catalogue without changing the project's saved records."""
        self._catalogue_projection = objects
        self._refresh_rows()

    def show_registration(self, rows):
        """Add registration evidence to the shared object and face rows."""
        self._registered = rows
        self._register_by_id.clear()
        self._register_key.clear()
        pending = list(reversed(rows))
        while pending:
            row = pending.pop()
            self._register_by_id[row.identity] = row
            if row.selection is not None:
                self._register_key.setdefault(row.selection, row.identity)
            pending.extend(reversed(row.children))
        self._refresh_rows()

    def show_rule_rows(self, rows, edit=None):
        """Publish draft columns while the Name rules editor is open."""
        self._rule_rows = _ordered_rules(rows)
        self._edit_rule = edit
        self._rules_by_id.clear()
        self._draft_keys.clear()
        pending = list(self._rule_rows)
        while pending:
            row = pending.pop()
            self._rules_by_id[row.identity] = row
            self._draft_keys[row.key] = row.identity
            pending.extend(row.children)
        self._refresh_rows()

    def _with_presentation(self, entries, rows, by_id, field_name):
        display = []
        for entry in entries:
            row = by_id.get(entry.key)
            children = self._with_presentation(entry.children, row.children if row else (), by_id, field_name)
            display.append(replace(entry, children=children, **{field_name: row}))
        display.extend(self._presentation_only(row, field_name) for row in rows
                       if not isinstance(row.identity, (ObjectKey, FaceKey)))
        return tuple(display)

    def _presentation_only(self, row, field_name):
        children = tuple(self._presentation_only(child, field_name) for child in row.children)
        return _Entry(row.identity, None, children=children, **{field_name: row})

    @property
    def reconciling(self):
        """Whether Qt is adjusting rows to a new set of project records."""
        return self._reconciling

    def _publish_rows(self, entries):
        entries = _unique_entries(entries)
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
                shown = (entry.name, entry.colour, entry.registration, entry.rule)
                before = (row.entry.name, row.entry.colour, row.entry.registration, row.entry.rule)
                row.entry = entry
                if shown != before:
                    self.dataChanged.emit(self._row_index(row), self._row_index(row, self.columnCount() - 1))
            self._reconcile(row, entry.children)

    def _move_to(self, row, parent, offset):
        origin = row.parent
        previous = origin.children.index(row)
        if origin is parent and previous == offset:
            return
        destination = offset + int(origin is parent and previous < offset)
        if not self.beginMoveRows(self._row_index(origin), previous, previous, self._row_index(parent), destination):
            raise RuntimeError("Qt refused to move the catalogue row")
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

    def registration_index(self, key):
        """Locate the first registration row for a selected project record."""
        return self.source_index(self._register_key.get(key))

    def draft_index(self, key):
        """Locate the record carrying an editor row."""
        return self.source_index(self._draft_keys.get(key))

    def colour_icon(self, colour):
        """Reuse the same decoration for rows showing the same scan colour."""
        if colour not in self._icons:
            self._icons[colour] = scan_dot(colour)
        return self._icons[colour]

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
        """Provide columns for the widest catalogue presentation."""
        return len(_VIEW_HEADERS[CatalogueView.RULES])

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
        if role == _RULE_ROW:
            return entry.rule
        if role == _RULE_SORT and entry.rule is not None:
            return entry.rule.values[index.column()]
        if role == _RULE_ORDER and entry.rule is not None:
            return entry.rule.order
        if role == _REGISTER_PRESENTATION:
            return entry.registration
        if role == _MEASURE_ROW:
            return entry.name is not None
        if role == _REGISTER_SORT and entry.registration is not None:
            if index.column() == 0:
                return entry.name if entry.name is not None else entry.registration.name.for_role(SORT_ROLE)
            return entry.registration.detail.for_role(SORT_ROLE)
        if role == KEY_ROLE:
            if entry.name is not None:
                return entry.key if entry.selection is None else entry.selection
            return entry.registration.selection if entry.registration is not None else None
        if index.column() == 0:
            if role == Qt.DecorationRole and entry.colour is not None:
                return self.colour_icon(entry.colour)
            return entry.name if role in (Qt.DisplayRole, Qt.ToolTipRole, SORT_ROLE) else None
        return row.note.for_role(role)

    def setData(self, index, value, role=Qt.EditRole):
        """Apply edited rule text to the active draft."""
        if not index.isValid() or role != Qt.EditRole or self._edit_rule is None:
            return False
        rule = index.internalPointer().entry.rule
        return rule is not None and self._edit_rule(rule.key, index.column(), value)


class ObjectsProxy(RowFilter):
    """Show the evidence appropriate to one view of the same object catalogue."""

    def __init__(self, objects, parent, *, view=CatalogueView.MEASURE):
        self._view = view
        row_role, sort_role = _VIEW_ROLES[view]
        super().__init__(lambda index: bool(index.data(row_role)), parent)
        self.setSourceModel(objects)
        self.setSortRole(sort_role)

    def filterAcceptsColumn(self, column, _parent):
        """Show the columns belonging to this catalogue view."""
        return column < len(_VIEW_HEADERS[self._view])

    def sort(self, column, order=Qt.AscendingOrder):
        """Keep the draft order until the user requests a sorted column."""
        if self._view is CatalogueView.RULES:
            self.setSortRole(_RULE_ORDER if column < 0 else _RULE_SORT)
            column = max(0, column)
        super().sort(column, order)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        """Name the columns shown by this presentation."""
        headers = _VIEW_HEADERS[self._view]
        if orientation == Qt.Horizontal and role == Qt.DisplayRole and 0 <= section < len(headers):
            return headers[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.DisplayRole):
        """Show the name and details appropriate to the registration view."""
        if self._view is CatalogueView.MEASURE or not index.isValid():
            return super().data(index, role)
        source = self.mapToSource(index)
        if self._view is CatalogueView.RULES:
            return self._draft_value(source, role)
        row = source.data(_REGISTER_PRESENTATION)
        if row is None:
            return None
        if role == REGISTER_ROW_ROLE:
            return row.record
        if role == KEY_ROLE:
            return row.selection
        if role == Qt.DecorationRole and index.column() == 0 and row.scan_colour is not None:
            return self.sourceModel().colour_icon(row.scan_colour)
        if index.column() == 0 and source.data(_MEASURE_ROW):
            if role in (Qt.DisplayRole, SORT_ROLE) or (role == Qt.ToolTipRole and not row.name.tooltip):
                return source.data(role)
        cell = row.name if index.column() == 0 else row.detail
        return cell.for_role(role)

    @staticmethod
    def _draft_value(index, role):
        row = index.data(_RULE_ROW)
        if row is None:
            return None
        column = index.column()
        if role == KEY_ROLE:
            return row.key
        if role == Qt.BackgroundRole and row.colours[column] is not None:
            return row.colours[column]
        return row.values[column] if role in (Qt.DisplayRole, Qt.EditRole, SORT_ROLE) else None

    def flags(self, index):
        """Allow the registration headings without a record to stay unselectable."""
        valid = super().flags(index)
        if self._view is CatalogueView.REGISTER and index.data(KEY_ROLE) is None:
            return valid & ~Qt.ItemIsSelectable
        if self._view is CatalogueView.RULES and index.isValid() and index.column() < 3:
            return valid | Qt.ItemIsEditable
        return valid
