"""Project name rules and the photogrammetry name preview."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QSyntaxHighlighter, QTextCharFormat, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QStyle, QStyledItemDelegate, QStyleOptionHeader, QTextEdit, QTreeView, QVBoxLayout, QWidget,
)

from cloudet.data.name_rules import PATTERN, example_name_rules, pattern_parts
from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.appearance import CAUTION_COLOUR
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.objects_model import CatalogueView, ObjectsProxy
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, RecordTable, RecordTableModel
from cloudet.gui.register.name_rule_draft import NameRuleDraft
from cloudet.gui.register.objects_ops import name_rule_marker_rows
PART_COLOURS = {"{sym}": "#d8eeeb", "{face}": "#ebe0f5", "{num}": "#f9e5d0"}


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
    def __init__(self, parent, settings, catalogue, photo_names=(), *, apply_rules=None):
        super().__init__(parent)
        self.setWindowTitle("Name rules")
        self.resize(1160, 650)
        self.settings = settings
        self.photo_names = photo_names
        self.catalogue = catalogue
        self.draft = NameRuleDraft()
        self._mirroring = False
        self._applying = False
        self.apply_rules = apply_rules
        layout = QVBoxLayout(self)
        self._names(layout, settings.name_rules)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.example_button = buttons.addButton("Load example…", QDialogButtonBox.ResetRole)
        self.example_button.clicked.connect(lambda: self.fill(example_name_rules()))
        self.apply_button = buttons.addButton("Apply to objects", QDialogButtonBox.AcceptRole)
        self.apply_button.setAutoDefault(False)
        self.finished.connect(lambda _: self.catalogue.show_rule_rows(()))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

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
        self.tree = QTreeView()
        self.tree.setHeader(_RulesHeader(Qt.Horizontal, self.tree))
        self.tree.setItemDelegate(_RuleItemEditor(self.tree))
        self.rules_view = ObjectsProxy(self.catalogue, self.tree, view=CatalogueView.RULES)
        self.tree.setModel(self.rules_view)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 4):
            self.tree.header().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setFocusPolicy(Qt.NoFocus)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(-1, Qt.AscendingOrder)
        tree_box.addWidget(self.tree)
        add = QPushButton("Add object")
        add.clicked.connect(self._add_object)
        self.add_face_button = QPushButton("Add face to selected object")
        self.add_face_button.clicked.connect(self._add_face)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete)
        tree_box.addLayout(ActionRow((add, self.add_face_button, self.delete_button), equal=True))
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

        self.pattern.textChanged.connect(self.preview)
        self.tree.selectionModel().currentChanged.connect(self._rule_selected)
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
        records = RecordTableModel(("marker", "object › face", "number", "set by", "note"))
        self.preview_table = RecordTable(records, sortable=True)
        self.preview_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.preview_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.preview_table.selectionModel().selectionChanged.connect(self._point_selected)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.preview_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.preview_table.horizontalHeader().setFocusPolicy(Qt.NoFocus)
        preview_box.addWidget(self.preview_table, 1)
        note = QLabel("Rows assigned by hand are kept. Apply fills only empty rows.")
        note.setWordWrap(True)
        preview_box.addWidget(note)
        return right

    @contextmanager
    def _reflect_choices(self):
        previous, self._mirroring = self._mirroring, True
        try:
            yield
        finally:
            self._mirroring = previous

    def _rule_row(self, key):
        return self.rules_view.mapFromSource(self.catalogue.draft_index(key))

    def _point_selected(self):
        if self._mirroring or not self.preview_table.selectionModel().hasSelection():
            return
        current = self.preview_table.currentIndex().data(KEY_ROLE)
        location = self.preview_table.records.payload_for_record(current)
        matching = next((face.identity for obj in self.draft.objects for face in obj.faces
                         if (obj.name, face.name) == location), None)
        index = self._rule_row(matching)
        with self._reflect_choices():
            self.tree.setCurrentIndex(index)
            if index.isValid():
                self.tree.expand(index.parent())
                self.tree.scrollTo(index)
        self._update_rule_buttons()

    def _rule_selected(self, _current, _previous):
        if not self._mirroring:
            self._update_rule_buttons()
            self._highlight_points()

    def _highlight_points(self):
        owner, row = self.draft.locate(self.tree.currentIndex().data(KEY_ROLE))
        table = self.preview_table
        selected = []
        records = table.records
        if owner is not None and owner is not row:
            location = (owner.name, row.name)
            for number in range(records.rowCount()):
                source = records.index(number, 0)
                if records.payload_for_record(source.data(KEY_ROLE)) == location:
                    selected.append(table.proxy.mapFromSource(source))
        with self._reflect_choices():
            select_rows(table.selectionModel(), selected)
            if selected:
                table.scrollTo(selected[0])

    def _update_rule_buttons(self):
        owner, row = self.draft.locate(self.tree.currentIndex().data(KEY_ROLE))
        self.add_face_button.setEnabled(owner is not None)
        self.delete_button.setEnabled(row is not None)
        name = owner.name if owner is not None else ""
        self.add_face_button.setToolTip(f"Add a face to {name}" if name else "Choose an object to add a face.")

    def _add_object(self):
        self._edit_added_rule(self.draft.create_object())

    def _add_face(self):
        key = self.draft.create_face(self.tree.currentIndex().data(KEY_ROLE))
        if key is not None:
            self._edit_added_rule(key)

    def _edit_added_rule(self, key):
        self.preview(preferred=key)
        index = self._rule_row(key)
        self.tree.expand(index.parent())
        self.tree.edit(index)

    def _delete(self):
        self.draft.remove_rule(self.tree.currentIndex().data(KEY_ROLE))
        self.preview()

    def add_token(self, token):
        """Insert one pattern part at the cursor."""
        self.pattern.insertPlainText("{" + token + "}")
        self.pattern.setFocus()

    def fill(self, rules):
        """Populate the editor with supplied rules and current saved names."""
        self.draft.load_rules(rules)
        self.draft.match_catalogue(self.catalogue.saved_objects)
        if self.pattern.toPlainText() == rules.pattern:
            self.preview()
        else:
            self.pattern.setPlainText(rules.pattern)
        for obj in self.draft.objects[:2]:
            self.tree.expand(self._rule_row(obj.identity))

    def refresh_context(self, photo_names):
        """Refresh the editor from the shared catalogue and current photo names."""
        self.photo_names = photo_names
        self.draft.match_catalogue(self.catalogue.saved_objects)
        self.preview()

    def read_names(self):
        """Read and validate the rules before previewing or applying them."""
        pattern = self.pattern.toPlainText()
        try:
            if pattern or self.settings.name_rules.pattern or self.draft.has_authored_rules:
                pattern_parts(pattern)
        except ValueError as error:
            self.pattern_error.setText(str(error))
            raise
        self.pattern_error.clear()
        return self.draft.read_rules(pattern)

    def _edit_rule(self, key, column, value):
        if not self.draft.edit_rule(key, column, value):
            return False
        self.preview(preferred=key)
        return True

    def preview(self, *, preferred=None):
        """Update the result cells and counts while retaining the chosen draft row."""
        key = self.tree.currentIndex().data(KEY_ROLE) if preferred is None else preferred
        try:
            rules = self.read_names()
        except ValueError as error:
            self.name_error.setText("" if self.pattern_error.text() else str(error))
            self.result_label.clear()
            rows = ()
        else:
            self.name_error.clear()
            rows = name_rule_marker_rows(rules, self.photo_names, self.catalogue.saved_objects)
            counts = Counter(row.source or row.problem for row in rows)
            self.result_label.setText(f"{len(rows)} points · {counts['rule']} by rule · {counts['hand']} by hand · "
                                      f"{counts['not read']} not read · {counts['two faces']} in two faces")
        totals = Counter(row.target_face for row in rows)
        backgrounds = {part: QBrush(QColor(colour)) for part, colour in PART_COLOURS.items()}
        draft_rows = self.draft.visible_rows(self.catalogue.saved_objects, totals, backgrounds)
        with self._reflect_choices():
            self.catalogue.show_rule_rows(draft_rows, self._edit_rule)
            self.preview_table.records.present_records(_preview_record(row) for row in rows)
            self.tree.setCurrentIndex(self._rule_row(key))
        self._update_rule_buttons()
        self._highlight_points()

    def accept(self):
        """Validate the draft and close only after applying its valid rules."""
        if self._applying:
            return
        try:
            names = self.read_names()
        except ValueError as e:
            self.name_error.setText("" if self.pattern_error.text() else str(e))
            return
        after = replace(self.settings, name_rules=names)
        if self.apply_rules is None:
            self.finish_application(after, succeeded=True)
            return
        self._applying = True
        self.apply_button.setEnabled(False)
        started = False
        try:
            started = self.apply_rules(self.settings, after)
        finally:
            if not started:
                self.finish_application(None, succeeded=False)

    def finish_application(self, settings, *, succeeded):
        """Reflect committed rules and close only after the full operation succeeds."""
        if settings is not None:
            self.settings = settings
        self._applying = False
        self.apply_button.setEnabled(True)
        if succeeded:
            super().accept()


def _preview_record(row):
    values = (row.name, row.target or "—", "" if row.number is None else row.number, row.source, row.note)
    colour = QColor(CAUTION_COLOUR) if row.problem or row.source == "hand" and row.note else None
    cells = tuple(RecordCell(value, row.note if column == 4 else "", colour=colour)
                  for column, value in enumerate(values))
    return RecordRow(row.name, cells, payload=row.target_face)
