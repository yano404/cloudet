"""Project name rules and the photogrammetry name preview."""

from collections import Counter
from dataclasses import replace
from itertools import count
import re

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QSyntaxHighlighter, QTextCharFormat, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QStyle, QStyledItemDelegate, QStyleOptionHeader, QTableWidget, QTableWidgetItem, QTextEdit, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.gui.common.appearance import CAUTION_COLOUR
from cloudet.gui.register.objects_ops import name_rule_marker_rows
from cloudet.data.objects import Objects
from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN, example_name_rules, pattern_parts
PART_COLOURS = {"{sym}": "#d8eeeb", "{face}": "#ebe0f5", "{num}": "#f9e5d0"}


def _item(text):
    item = QTableWidgetItem()
    item.setData(Qt.DisplayRole, text)
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    return item


class _HeaderSort:
    """Keep the original order until a column is chosen."""

    def __init__(self, view, header):
        self.view = view
        self.header = header
        self.column = None
        self.order = Qt.AscendingOrder
        header.setSectionsClickable(True)
        header.setFocusPolicy(Qt.NoFocus)
        header.sectionClicked.connect(self._choose)

    def _choose(self, column):
        descending = column == self.column and self.order == Qt.AscendingOrder
        self.column = column
        self.order = Qt.DescendingOrder if descending else Qt.AscendingOrder
        self.header.setSortIndicator(column, self.order)
        self.header.setSortIndicatorShown(True)
        self.apply()

    def apply(self):
        """Move the existing rows when a sort order has been chosen."""
        if self.column is not None:
            self.view.sortItems(self.column, self.order)


def _coloured(token):
    return f'<span style="background-color:{PART_COLOURS[token]}">{token}</span>'


class _PatternHighlighter(QSyntaxHighlighter):
    def highlightBlock(self, text):
        for match in re.finditer(r"\{[^{}]*\}", text):
            colour = QTextCharFormat()
            colour.setBackground(QColor(PART_COLOURS.get(match[0], "#f9d9dc")))
            offset = len(text[:match.start()].encode("utf-16-le")) // 2
            length = len(match[0].encode("utf-16-le")) // 2
            self.setFormat(offset, length, colour)


class _PatternEdit(QTextEdit):
    def __init__(self):
        super().__init__()
        self.setAcceptRichText(False)
        self.setLineWrapMode(QTextEdit.NoWrap)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFixedHeight(self.fontMetrics().height() + 14)
        self.setTabChangesFocus(True)
        self.setPlaceholderText(PATTERN)
        self.highlighter = _PatternHighlighter(self.document())

    def keyPressEvent(self, event):
        if event.key() not in (Qt.Key_Return, Qt.Key_Enter):
            super().keyPressEvent(event)

    def insertFromMimeData(self, source):
        self.insertPlainText(" ".join(source.text().splitlines()))


class _RulesHeader(QHeaderView):
    def paintSection(self, painter, rect, section):
        labels = {1: _coloured("{sym}") + "/" + _coloured("{face}"), 2: _coloured("{num}") + " numbers"}
        if section not in labels:
            super().paintSection(painter, rect, section)
            return
        option = QStyleOptionHeader()
        self.initStyleOptionForIndex(option, section)
        option.rect = rect
        option.text = ""
        self.style().drawControl(QStyle.CE_Header, option, painter, self)
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(self.font())
        doc.setHtml(labels[section])
        painter.save()
        painter.setClipRect(rect)
        painter.translate(rect.left() + 4, rect.top() + (rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()


class _RuleItemEditor(QStyledItemDelegate):
    """Keep the active editor focused if its column header is clicked."""

    def createEditor(self, parent, option, index):  # noqa: N802 (Qt)
        editor = super().createEditor(parent, option, index)
        self.parent().header().setFocusProxy(editor)
        return editor

    def destroyEditor(self, editor, index):  # noqa: N802 (Qt)
        header = self.parent().header()
        if header.focusProxy() is editor:
            header.setFocusProxy(None)
        super().destroyEditor(editor, index)


class NameRulesDialog(QDialog):
    def __init__(self, parent, settings, photo_names=(), *, objects=None, apply_rules=None):
        super().__init__(parent)
        self.setWindowTitle("Name rules")
        self.resize(1160, 650)
        self.settings = settings
        self.photo_names = photo_names
        self.objects = objects if objects is not None else Objects()
        self.rows_to_apply = ()
        self.apply_rules = apply_rules
        self._row_order = count()
        layout = QVBoxLayout(self)
        self._names(layout, settings.name_rules)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.example_button = buttons.addButton("Load example…", QDialogButtonBox.ResetRole)
        self.example_button.clicked.connect(lambda: self.fill(example_name_rules()))
        self.apply_button = buttons.addButton("Apply to objects", QDialogButtonBox.AcceptRole)
        self.apply_button.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return table

    def _names(self, box, rules):
        row = QHBoxLayout()
        row.addWidget(QLabel("Name pattern"))
        self.pattern = _PatternEdit()
        row.addWidget(self.pattern, 1)
        self.token_buttons = {}
        for token in ("sym", "face", "num"):
            button = QPushButton("＋ {" + token + "}")
            button.clicked.connect(lambda _=False, token=token: self.add_token(token))
            self.token_buttons[token] = button
            row.addWidget(button)
        box.addLayout(row)
        self.pattern_error = QLabel()
        self.pattern_error.setTextFormat(Qt.PlainText)
        self.pattern_error.setWordWrap(True)
        box.addWidget(self.pattern_error)
        box.addWidget(QLabel(_coloured("{sym}") + " picks the object, " + _coloured("{face}") +
                             " picks a face of that object, " + _coloured("{num}") +
                             " is all the digits there (the marker number)."))
        split = QSplitter(Qt.Horizontal)
        box.addWidget(split, 1)
        left = QWidget()
        tree_box = QVBoxLayout(left)
        tree_box.setContentsMargins(0, 0, 0, 0)
        tree_box.addWidget(QLabel("OBJECTS AND THEIR FACES"))
        self.tree = QTreeWidget()
        self.tree.setHeader(_RulesHeader(Qt.Horizontal, self.tree))
        self.tree.setItemDelegate(_RuleItemEditor(self.tree))
        self.tree.setHeaderLabels(["object › face", "{sym}/{face}", "{num} numbers", "markers"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 4):
            self.tree.header().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree_sort = _HeaderSort(self.tree, self.tree.header())
        tree_box.addWidget(self.tree)
        buttons = QHBoxLayout()
        add = QPushButton("Add object")
        add.clicked.connect(self._add_object)
        buttons.addWidget(add)
        self.add_face_button = QPushButton("Add face to selected object")
        self.add_face_button.clicked.connect(self._add_face)
        buttons.addWidget(self.add_face_button)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete)
        buttons.addWidget(self.delete_button)
        buttons.addStretch()
        tree_box.addLayout(buttons)
        foot = QLabel("Faces are per object. Enter numbers or ranges (12, 13, 21–29, 21...29, 21…29). "
                      "Rest takes numbers left over for the same letter. Two faces taking a number are flagged.")
        foot.setWordWrap(True)
        tree_box.addWidget(foot)
        split.addWidget(left)

        right = self._build_preview()
        split.addWidget(right)
        split.setSizes([390, 730])
        split.setStretchFactor(1, 1)
        self.name_error = QLabel()
        self.name_error.setWordWrap(True)
        box.addWidget(self.name_error)

        self.preview_timer = QTimer(self, singleShot=True, interval=50)
        self.preview_timer.timeout.connect(self.preview)
        self.pattern.textChanged.connect(self.preview_timer.start)
        self.tree.itemChanged.connect(self.preview_timer.start)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.fill(rules)

    def _build_preview(self):
        right = QWidget()
        preview_box = QVBoxLayout(right)
        preview_box.setContentsMargins(0, 0, 0, 0)
        title = QHBoxLayout()
        title.addWidget(QLabel("MARKER → OBJECT › FACE (one face per marker)"))
        title.addStretch()
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        title.addWidget(self.result_label)
        preview_box.addLayout(title)
        self.preview_table = self._table(["marker", "object › face", "number", "set by", "note"])
        self.preview_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.preview_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.preview_table.itemSelectionChanged.connect(self._preview_selection_changed)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.preview_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.preview_sort = _HeaderSort(self.preview_table, self.preview_table.horizontalHeader())
        preview_box.addWidget(self.preview_table, 1)
        note = QLabel("Rows assigned by hand are kept. Apply fills only empty rows.")
        note.setWordWrap(True)
        preview_box.addWidget(note)
        return right

    def _preview_selection_changed(self):
        item = self.preview_table.currentItem()
        if item is None or not self.preview_table.selectedItems():
            return
        target = self.preview_table.item(item.row(), 1).text()
        face = next((parent.child(i) for parent in self._object_items() for i in range(parent.childCount())
                     if f"{parent.text(0)} › {parent.child(i).text(0)}" == target), None)
        with QSignalBlocker(self.preview_table):
            self.tree.setCurrentItem(face)
        if face is not None:
            self.tree.scrollToItem(face)

    def _object_items(self):
        return (self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount()))

    def _highlight_preview(self, item):
        if self.preview_table.signalsBlocked():
            return
        target = f"{item.parent().text(0)} › {item.text(0)}" if item and item.parent() else None
        first = None
        with QSignalBlocker(self.preview_table):
            self.preview_table.clearSelection()
            for i in range(self.preview_table.rowCount()):
                cell = self.preview_table.item(i, 1)
                if cell.text() == target:
                    for col in range(self.preview_table.columnCount()):
                        self.preview_table.item(i, col).setSelected(True)
                    if first is None:
                        first = cell
            if first is not None:
                self.preview_table.scrollToItem(first)

    def _selection_changed(self):
        item = self.tree.currentItem()
        self._highlight_preview(item)
        obj = (item.parent() or item) if item else None
        self.add_face_button.setEnabled(obj is not None)
        self.delete_button.setEnabled(item is not None)
        name = obj.text(0) if obj is not None else ""
        self.add_face_button.setToolTip(f"Add a face to {name}" if name else "Choose an object to add a face.")

    def _add_object(self):
        parent = self._tree_row(self.tree, "", "", "", None)
        self.tree.setCurrentItem(parent)
        self.tree.editItem(parent, 0)
        self.preview_timer.start()

    def _add_face(self):
        item = self.tree.currentItem()
        if item is None:
            return
        parent = item.parent() or item
        child = self._tree_row(parent, "", "", "rest", "{face}")
        parent.setExpanded(True)
        self.tree.setCurrentItem(child)
        self.tree.editItem(child, 0)
        self.preview_timer.start()

    def _delete(self):
        item = self.tree.currentItem()
        if item is not None:
            if item.parent():
                item.parent().removeChild(item)
            else:
                self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(item))
        self.preview_timer.start()

    def add_token(self, token):
        self.pattern.insertPlainText("{" + token + "}")
        self.pattern.setFocus()

    def _tree_row(self, parent, name, symbol, numbers, face):
        item = QTreeWidgetItem(parent, [name, symbol, numbers, ""])
        item.setData(0, Qt.UserRole + 1, next(self._row_order))
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        item.setBackground(1, QColor(PART_COLOURS[face or "{sym}"]))
        if face:
            item.setBackground(2, QColor(PART_COLOURS["{num}"]))
        return item

    def fill(self, rules):
        self.pattern.setPlainText(rules.pattern)
        self.tree.clear()
        for obj in rules.objects:
            parent = self._tree_row(self.tree, obj.name, ", ".join(obj.symbols), "", None)
            for face in obj.faces:
                self._tree_row(parent, face.name, face.letter, face.numbers, "{face}")
            parent.setExpanded(self.tree.topLevelItemCount() <= 2)
        self.refresh_context(self.photo_names, self.objects)

    def refresh_context(self, photo_names, objects):
        self.photo_names = photo_names
        self.objects = objects if objects is not None else Objects()
        catalog = {obj.name: {face.name for face in obj.faces} for obj in self.objects.objects}
        with QSignalBlocker(self.tree):
            for parent in list(self._object_items()):
                actual = catalog.get(parent.text(0))
                for i in reversed(range(parent.childCount())):
                    face = parent.child(i)
                    if (face.data(0, Qt.UserRole) == face.text(0) and not face.text(1).strip()
                            and (actual is None or face.text(0) not in actual)):
                        parent.takeChild(i)
                if (parent.data(0, Qt.UserRole) == parent.text(0) and actual is None and not parent.text(1).strip()
                        and not parent.childCount()):
                    self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(parent))
            parents = {item.text(0): item for item in self._object_items()}
            for name, faces in catalog.items():
                parent = parents.get(name)
                if parent is None:
                    parent = self._tree_row(self.tree, name, "", "", None)
                    parent.setData(0, Qt.UserRole, name)
                listed = {parent.child(i).text(0) for i in range(parent.childCount())}
                for face_name in sorted(faces - listed):
                    row = self._tree_row(parent, face_name, "", "", "{face}")
                    row.setData(0, Qt.UserRole, face_name)
        self._selection_changed()
        self.preview()

    def read_names(self):
        pattern = self.pattern.toPlainText()
        try:
            if pattern or self.settings.name_rules.pattern or any(
                    not item.data(0, Qt.UserRole) or item.text(1).strip() for item in self._object_items()):
                pattern_parts(pattern)
        except ValueError as e:
            self.pattern_error.setText(str(e))
            raise
        self.pattern_error.clear()
        rules = []
        for obj in sorted(self._object_items(), key=_created_order):
            name = obj.text(0).strip()
            symbols = tuple(dict.fromkeys(s for s in re.split(r"[,\s]+", obj.text(1).strip()) if s))
            if obj.data(0, Qt.UserRole) and not symbols and not any(
                    obj.child(j).text(1).strip() for j in range(obj.childCount())):
                continue
            faces = tuple(FaceRule(face.text(0).strip(), face.text(1).strip(),
                                   face.text(2).strip() or "rest")
                          for face in sorted((obj.child(j) for j in range(obj.childCount())), key=_created_order)
                          if not face.data(0, Qt.UserRole) or face.text(1).strip())
            rules.append(ObjectRule(name, symbols, faces))
        return NameRules(tuple(rules), pattern)

    def preview(self):
        self.preview_table.setRowCount(0)
        try:
            rules = self.read_names()
        except ValueError as e:
            self.name_error.setText("" if self.pattern_error.text() else str(e))
            self.result_label.clear()
            return
        self.name_error.clear()
        rows = name_rule_marker_rows(rules, self.photo_names, self.objects)
        self.preview_table.setRowCount(len(rows))
        counts = Counter()
        for i, row in enumerate(rows):
            counts[row.source or row.problem] += 1
            values = row.name, row.target or "—", "" if row.number is None else row.number, row.source, row.note
            for j, value in enumerate(values):
                item = _item(value)
                if row.problem or row.source == "hand" and row.note:
                    item.setForeground(QBrush(QColor(CAUTION_COLOUR)))
                if j == 4:
                    item.setToolTip(row.note)
                self.preview_table.setItem(i, j, item)
        self.result_label.setText(f"{len(rows)} points · {counts['rule']} by rule · {counts['hand']} by hand · "
                                  f"{counts['not read']} not read · {counts['two faces']} in two faces")
        totals = Counter(row.target for row in rows)
        with QSignalBlocker(self.tree):
            for parent in self._object_items():
                total = 0
                for j in range(parent.childCount()):
                    child = parent.child(j)
                    count = totals[f"{parent.text(0).strip()} › {child.text(0).strip()}"]
                    total += count
                    child.setData(3, Qt.DisplayRole, count)
                parent.setData(3, Qt.DisplayRole, total)
        self.tree_sort.apply()
        self.preview_sort.apply()
        self._highlight_preview(self.tree.currentItem())

    def accept(self):
        try:
            names = self.read_names()
        except ValueError as e:
            self.name_error.setText("" if self.pattern_error.text() else str(e))
            return
        self.rows_to_apply = tuple(row for row in name_rule_marker_rows(names, self.photo_names, self.objects)
                                   if row.suggestion is not None)
        after = replace(self.settings, name_rules=names)
        if self.apply_rules is not None and not self.apply_rules(self.settings, after):
            return
        self.settings = after
        super().accept()


def _created_order(item):
    return item.data(0, Qt.UserRole + 1)
