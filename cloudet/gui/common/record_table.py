"""Present ordered project records without relying on table item identities."""

from dataclasses import dataclass

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import QTableView

KEY_ROLE = Qt.UserRole
SORT_ROLE = Qt.UserRole + 1


class RowFilter(QSortFilterProxyModel):
    """Apply a predicate to source indices without replacing the records."""

    def __init__(self, includes, parent=None):
        super().__init__(parent)
        self.includes = includes
        self.updating = False

    def refresh_filter(self):
        """Reevaluate the current predicate without writing back view selections."""
        self.updating = True
        try:
            self.invalidateFilter()
        finally:
            self.updating = False

    def filterAcceptsRow(self, row, parent):
        """Test the source row at its first column."""
        return self.includes(self.sourceModel().index(row, 0, parent))


@dataclass(frozen=True)
class RecordCell:
    """The display and editing roles of one cell."""

    text: object = ""
    tooltip: str = ""
    sort_value: object = None
    colour: object = None
    decoration: object = None
    checked: bool | None = None
    editable: bool = False
    alignment: Qt.AlignmentFlag | None = None
    enabled: bool = True
    checkable: bool = True

    def table_value(self, role):
        """Return the value for a standard role or the shared sort role."""
        if role == Qt.ForegroundRole and self.colour is not None:
            return QBrush(self.colour)
        return {
            Qt.DisplayRole: self.text,
            Qt.EditRole: self.text,
            Qt.ToolTipRole: self.tooltip,
            Qt.DecorationRole: self.decoration,
            Qt.CheckStateRole: None if self.checked is None else (Qt.Checked if self.checked else Qt.Unchecked),
            Qt.TextAlignmentRole: self.alignment,
            SORT_ROLE: self.text if self.sort_value is None else self.sort_value,
        }.get(role)


@dataclass(frozen=True)
class RecordRow:
    """An identified row with a value in each table column."""

    key: object
    cells: tuple[RecordCell, ...]
    payload: object = None


class RecordTableModel(QAbstractTableModel):
    """Expose record data, retaining Qt indices across ordinary updates."""

    edited = Signal(object, int, object, object)
    rows_presented = Signal()

    def __init__(self, headers, parent=None, *, header_help=None):
        super().__init__(parent)
        self._headers = tuple(headers)
        self._header_help = dict(header_help or {})
        self._rows = []
        self._positions = {}
        self._presenting = False

    @property
    def presenting(self):
        """Whether Qt is applying a published set of records."""
        return self._presenting

    def index_for_record(self, key, column=0):
        """Find the source index of a record after sorting or editing."""
        return self.index(self._positions.get(key, -1), column)

    def payload_for_record(self, key):
        """Read the information used by the selected row's command."""
        index = self._positions.get(key)
        return None if index is None else self._rows[index].payload

    def present_records(self, rows):
        """Apply inserts, removals, moves and changed cells to the current rows."""
        rows = tuple(rows)
        keys = {row.key for row in rows}
        if len(keys) != len(rows):
            raise ValueError("Table row keys must be unique")
        self._presenting = True
        try:
            self._remove_records(keys)
            self._place_records(rows)
            self.rows_presented.emit()
        finally:
            self._presenting = False

    def _remove_records(self, keys):
        stop = len(self._rows)
        while stop:
            first = stop - 1
            if self._rows[first].key in keys:
                stop = first
                continue
            while first and self._rows[first - 1].key not in keys:
                first -= 1
            self.beginRemoveRows(QModelIndex(), first, stop - 1)
            for row in self._rows[first:stop]:
                self._positions.pop(row.key)
            del self._rows[first:stop]
            self._reindex_records(first)
            self.endRemoveRows()
            stop = first

    def _place_records(self, rows):
        for index, row in enumerate(rows):
            previous = self._positions.get(row.key)
            if previous is None:
                self.beginInsertRows(QModelIndex(), index, index)
                self._rows.insert(index, row)
                self._reindex_records(index)
                self.endInsertRows()
                continue
            if previous != index:
                if not self.beginMoveRows(QModelIndex(), previous, previous, QModelIndex(), index):
                    raise RuntimeError("Qt refused to move the table row")
                self._rows.insert(index, self._rows.pop(previous))
                self._reindex_records(index, previous + 1)
                self.endMoveRows()
            self.update_record(row)

    def update_record(self, row):
        """Publish the changed cells of an existing record."""
        position = self._positions[row.key]
        if row != self._rows[position]:
            self._rows[position] = row
            self.dataChanged.emit(self.index(position, 0), self.index(position, len(self._headers) - 1))

    def _reindex_records(self, first, stop=None):
        for index in range(first, len(self._rows) if stop is None else stop):
            self._positions[self._rows[index].key] = index

    def rowCount(self, parent=QModelIndex()):
        """Count the published rows."""
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()):
        """Provide one column per header."""
        return 0 if parent.isValid() else len(self._headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        """Show the column labels supplied by the presentation."""
        if orientation == Qt.Horizontal and 0 <= section < len(self._headers):
            if role == Qt.DisplayRole:
                return self._headers[section]
            if role == Qt.ToolTipRole:
                return self._header_help.get(section)
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.DisplayRole):
        """Provide the record key or the indicated cell's value."""
        if not index.isValid():
            return None
        row = self._rows[index.row()]
        return row.key if role == KEY_ROLE else row.cells[index.column()].table_value(role)

    def flags(self, index):
        """Allow Qt to edit only the cells whose records support it."""
        items = super().flags(index)
        if not index.isValid():
            return items
        cell = self._rows[index.row()].cells[index.column()]
        if cell.checked is not None and cell.checkable:
            items |= Qt.ItemIsUserCheckable
        if cell.editable:
            items |= Qt.ItemIsEditable
        if not cell.enabled:
            items &= ~Qt.ItemIsEnabled
        return items

    def setData(self, index, value, role=Qt.EditRole):
        """Send an edit request by record key for the owning workspace to apply."""
        if not index.isValid() or role not in (Qt.EditRole, Qt.CheckStateRole):
            return False
        row = self._rows[index.row()]
        cell = row.cells[index.column()]
        if not cell.enabled or (role == Qt.CheckStateRole and (cell.checked is None or not cell.checkable)) or (role == Qt.EditRole and not cell.editable):
            return False
        self.edited.emit(row.key, index.column(), value, role)
        return True


class RecordTable(QTableView):
    """Connect a record model to the standard Qt table and sorting control."""

    def __init__(self, records, parent=None, *, sortable=False, proxy=None):
        super().__init__(parent)
        self.records = records
        if records.parent() is None:
            records.setParent(self)
        self.proxy = proxy
        if proxy is None and sortable:
            self.proxy = QSortFilterProxyModel(self)
        if self.proxy is not None:
            self.proxy.setSourceModel(records)
            self.proxy.setSortRole(SORT_ROLE)
        self.setModel(self.proxy if self.proxy is not None else records)
        if sortable:
            self.setSortingEnabled(True)
            self.sortByColumn(-1, Qt.AscendingOrder)

    def record_at(self, index):
        """Read the record at an index in the active view."""
        return self.records.payload_for_record(index.data(KEY_ROLE)) if index.isValid() else None

    def index_for_row(self, key, column=0):
        """Find a row by its record key in the active view."""
        index = self.records.index_for_record(key, column)
        return index if self.proxy is None else self.proxy.mapFromSource(index)
