"""Expose identified project records in Qt's standard trees and tables."""

from collections import Counter
from dataclasses import dataclass, replace
from html import escape
from math import ceil

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QSortFilterProxyModel, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QPalette, QStandardItem, QStandardItemModel, QTextDocument, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTableView, QToolTip,
)

KEY_ROLE = Qt.UserRole
SORT_ROLE = Qt.UserRole + 1
BRANCH_ROLE = Qt.UserRole + 2
UNCERTAINTY_HEADING = "uncertainty"
SURVEY_UNCERTAINTY_HELP = "1σ standard uncertainty in the survey frame"


class RecordHeader(QHeaderView):
    """Show the record model's column help over the native header."""

    def viewportEvent(self, event):
        """Resolve help from the visible section, including scrolled columns."""
        if event.type() == QEvent.ToolTip and self.model() is not None:
            section = self.logicalIndexAt(event.pos())
            if section >= 0:
                help_text = self.model().headerData(section, self.orientation(), Qt.ToolTipRole)
                if help_text:
                    QToolTip.showText(event.globalPos(), help_text, self.viewport())
                    return True
        return super().viewportEvent(event)


class WrappedTreeText(QStyledItemDelegate):
    """Give Qt's wrapped tree text enough height to show each line."""

    def __init__(self, tree, *, prefix=None):
        super().__init__(tree)
        self.prefix = prefix

    def _marked_document(self, item, index):
        text, colour = self.prefix(index)
        selected = bool(item.state & QStyle.State_Selected)
        text_colour = item.palette.color(QPalette.HighlightedText if selected else QPalette.Text).name()
        prefix = f'<span style="color:{colour}">{escape(text)}</span> ' if text else ""
        document = QTextDocument()
        document.setDocumentMargin(0)
        document.setDefaultFont(item.font)
        wrap = QTextOption()
        wrap.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        document.setDefaultTextOption(wrap)
        document.setHtml(f'<span style="color:{text_colour}">{prefix}{escape(item.text)}</span>')
        document.setTextWidth(self.parent().columnWidth(index.column()) - 6)
        return document

    def paint(self, painter, option, index):
        """Use the native row background and wrap a separately coloured prefix when supplied."""
        if self.prefix is None:
            super().paint(painter, option, index)
            return
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        document = self._marked_document(item, index)
        item.text = ""
        item.widget.style().drawControl(QStyle.CE_ItemViewItem, item, painter, item.widget)
        painter.save()
        painter.setClipRect(item.rect)
        painter.translate(item.rect.left() + 3, item.rect.top() + (item.rect.height() - document.size().height()) / 2)
        document.drawContents(painter)
        painter.restore()

    def sizeHint(self, option, index):
        """Allow all lines to be drawn within the column's available text width."""
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        if self.prefix is not None:
            document = self._marked_document(item, index)
            return QSize(self.parent().columnWidth(index.column()), ceil(document.size().height()) + 4)
        hint = super().sizeHint(option, index)
        tree = self.parent()
        if not item.text:
            return hint
        depth = int(tree.rootIsDecorated())
        parent = index.parent()
        while parent.isValid():
            depth += 1
            parent = parent.parent()
        padding = tree.style().pixelMetric(QStyle.PM_FocusFrameHMargin, None, tree) + 1
        width = max(1, tree.columnWidth(index.column()) - depth * tree.indentation() - 2 * padding)
        flags = Qt.TextWordWrap | Qt.TextWrapAnywhere
        bounds = item.fontMetrics.boundingRect(0, 0, width, 0, flags, item.text)
        hint.setHeight(max(hint.height(), bounds.height() + hint.height() - item.fontMetrics.height()))
        return hint


class RowFilter(QSortFilterProxyModel):
    """Apply a predicate to source indices without replacing the records."""

    def __init__(self, includes=None, parent=None):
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
        return self.includes is None or self.includes(self.sourceModel().index(row, 0, parent))

    def lessThan(self, left, right):
        """Compare vector components in order and use Qt's ordering for scalar cells."""
        left_value = left.data(self.sortRole())
        right_value = right.data(self.sortRole())
        if isinstance(left_value, tuple) and isinstance(right_value, tuple):
            return left_value < right_value
        return super().lessThan(left, right)


def numbered_records(records, identity):
    """Keep repeated measurements separate without changing their recorded names."""
    occurrences = Counter()
    for record in records:
        key = identity(record)
        yield (key, occurrences[key]), record
        occurrences[key] += 1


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
    selectable: bool = True
    other_roles: tuple = ()

    def table_value(self, role):
        """Return the value for a standard role or the shared sort role."""
        if role == Qt.ForegroundRole and self.colour is not None:
            return QBrush(self.colour)
        for item_role, value in self.other_roles:
            if item_role == role:
                return value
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


class _RecordEdits:
    """Forward model edits by identity through Qt's item permissions."""

    _edit_key_role = KEY_ROLE

    def setData(self, index, value, role=Qt.EditRole):
        """Send an allowed Qt edit to the owner of the saved record."""
        if not index.isValid() or self.presenting:
            return False
        flags = self.flags(index)
        required = {
            Qt.EditRole: Qt.ItemIsEditable,
            Qt.CheckStateRole: Qt.ItemIsUserCheckable,
        }.get(role, Qt.NoItemFlags)
        if not flags & Qt.ItemIsEnabled or not flags & required:
            return False
        key = index.siblingAtColumn(0).data(self._edit_key_role)
        self.edited.emit(key, index.column(), value, role)
        return True


class RecordTableModel(_RecordEdits, QAbstractTableModel):
    """Expose record data, retaining Qt indices across ordinary updates."""

    edited = Signal(object, int, object, object)
    rows_presented = Signal()

    def __init__(self, headers, parent=None, *, header_help=None, first_sort=None):
        super().__init__(parent)
        self._headers = list(headers)
        self._header_help = dict(header_help or {})
        self._first_sort = dict(first_sort or {})
        self._rows = []
        self._positions = {}
        self._presenting = False

    @property
    def presenting(self):
        """Whether Qt is applying a published set of records."""
        return self._presenting

    def current_records(self):
        """Return the records in their original order, independent of the view."""
        return tuple(self._rows)

    def adopt_draft_edit(self, key, column, value, role):
        """Apply an edit to a dialog's unsaved row."""
        record = self._rows[self._positions[key]]
        cell = record.cells[column]
        cell = (replace(cell, checked=value in (Qt.Checked, Qt.Checked.value)) if role == Qt.CheckStateRole
                else replace(cell, text=str(value)))
        amended = replace(record, cells=(*record.cells[:column], cell, *record.cells[column + 1:]))
        self.update_record(amended)
        return amended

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

    def describe_column(self, column, title, *, tooltip=None):
        """Update a result heading and its optional help."""
        if title == self._headers[column] and (tooltip is None or tooltip == self._header_help.get(column)):
            return
        self._headers[column] = title
        if tooltip is not None:
            self._header_help[column] = tooltip
        self.headerDataChanged.emit(Qt.Horizontal, column, column)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        """Show the column labels supplied by the presentation."""
        if orientation == Qt.Horizontal and 0 <= section < len(self._headers):
            if role == Qt.DisplayRole:
                return self._headers[section]
            if role == Qt.ToolTipRole:
                return self._header_help.get(section)
            if role == Qt.InitialSortOrderRole:
                return self._first_sort.get(section)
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
        if not cell.selectable:
            items &= ~Qt.ItemIsSelectable
        return items


class RecordTable(QTableView):
    """Connect a record model to the standard Qt table and sorting control."""

    def __init__(self, records, parent=None, *, sortable=False, proxy=None):
        super().__init__(parent)
        self.records = records
        if records.parent() is None:
            records.setParent(self)
        self.proxy = proxy
        if proxy is None and sortable:
            self.proxy = RowFilter(parent=self)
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


def report_table(headers, *, sortable=False, header_help=None, stretch_last=False):
    """Build a read-only results table with standard row selection."""
    table = RecordTable(RecordTableModel(headers, header_help=header_help), sortable=sortable)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    table.horizontalHeader().setStretchLastSection(stretch_last)
    return table


@dataclass(frozen=True)
class TreeRecord:
    """A branch with a stable row key and an optional shared selection key."""

    key: object
    cells: tuple
    children: tuple = ()
    selection: object = None


class RecordTreeModel(_RecordEdits, QStandardItemModel):
    """Update named branches while retaining unchanged Qt rows."""

    _edit_key_role = BRANCH_ROLE
    edited = Signal(object, int, object, object)

    def __init__(self, headers, parent=None, *, header_help=()):
        super().__init__(parent)
        self.setHorizontalHeaderLabels(headers)
        for column, tip in enumerate(header_help):
            self.setHeaderData(column, Qt.Horizontal, tip, Qt.ToolTipRole)
        self.setSortRole(SORT_ROLE)
        self._items = {}
        self.presenting = False

    def index_for_branch(self, key, column=0):
        """Find the view index for a branch by its stable identity."""
        item = self._items.get(key)
        return item.index().siblingAtColumn(column) if item is not None else QModelIndex()

    def present_branches(self, branches):
        """Publish the hierarchy and update only the rows that have changed."""
        self.presenting = True
        try:
            self._present_children(self.invisibleRootItem(), tuple(branches))
        finally:
            self.presenting = False

    def _present_children(self, parent, branches):
        wanted = {branch.key for branch in branches}
        for index in range(parent.rowCount() - 1, -1, -1):
            item = parent.child(index)
            if item.data(BRANCH_ROLE) not in wanted:
                self._forget_branch(item)
                parent.removeRow(index)
        for offset, branch in enumerate(branches):
            item = self._items.get(branch.key)
            if item is None:
                row = [QStandardItem() for _ in branch.cells]
                parent.insertRow(offset, row)
                item = row[0]
                item.setData(branch.key, BRANCH_ROLE)
                self._items[branch.key] = item
            else:
                owner = item.parent() or self.invisibleRootItem()
                if owner is not parent or item.row() != offset:
                    parent.insertRow(offset, owner.takeRow(item.row()))
            item.setData(branch.selection if branch.selection is not None else branch.key, Qt.UserRole)
            for column, cell in enumerate(branch.cells):
                self._apply_cell(parent.child(offset, column), cell)
            self._present_children(item, branch.children)

    def _forget_branch(self, item):
        key = item.data(BRANCH_ROLE)
        if self._items.get(key) is item:
            del self._items[key]
        for index in range(item.rowCount()):
            self._forget_branch(item.child(index))

    @staticmethod
    def _apply_cell(item, cell):
        for role in (Qt.DisplayRole, Qt.ToolTipRole, Qt.DecorationRole, Qt.ForegroundRole,
                     Qt.TextAlignmentRole, Qt.CheckStateRole, SORT_ROLE):
            value = cell.table_value(role)
            if item.data(role) != value:
                item.setData(value, role)
        for role, value in cell.other_roles:
            if item.data(role) != value:
                item.setData(value, role)
        item.setEditable(cell.editable)
        item.setEnabled(cell.enabled)
        item.setCheckable(cell.checkable and cell.checked is not None)

    def publish_cell(self, index, value, role):
        """Reflect a saved value without sending it through user edit handlers."""
        item = self.itemFromIndex(index)
        if item is not None:
            item.setData(value, role)
