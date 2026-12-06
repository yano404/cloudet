"""Project Rules & values and the photogrammetry name preview."""

from collections import Counter
from dataclasses import replace
import re
from math import pi

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QSyntaxHighlighter, QTextCharFormat, QTextDocument
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QHeaderView, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QStyle, QStyleOptionHeader, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.app2.objects_ops import marker_rows
from cloudet.objects.model import Objects
from cloudet.objects.names import example_name_rules
from cloudet.project.name_rules import FaceRule, NameRules, ObjectRule, PATTERN, pattern_parts
from cloudet.project.rules import RuleValues
from cloudet.project.store import RegistrationParams

PART_COLOURS = {"{sym}": "#d8eeeb", "{face}": "#ebe0f5", "{num}": "#f9e5d0"}

VALUES = (
    ("registration", "min_blocks", "ICP overlap · blocks", "Overlap acceptance", 0),
    ("registration", "min_inliers", "ICP overlap · inliers", "Overlap acceptance", 0),
    ("rules", "suspect_p", "Suspect p", "Findings and test colours", 6),
    ("rules", "strong_p", "Strong p", "Findings and test colours", 6),
    ("registration", "photogrammetry_match_mm", "Photo ↔ sticker · match (mm)", "Match to stickers", 3),
    ("rules", "photo_near_mm", "Photo ↔ sticker · near (mm)", "Objects and matching notes", 3),
    ("rules", "step_parallel_deg", "Stepped face · parallel (°)", "Split proposal", 3),
    ("rules", "step_plane_mm", "Stepped face · one plane (mm)", "Split proposal", 3),
    ("rules", "step_line_mm", "Stepped face · line (mm)", "Split proposal", 3),
    ("rules", "circle_plane_mm", "Sticker on plane (mm)", "Mark faces", 3),
    ("rules", "circle_plane_deg", "Sticker on plane (°)", "Mark faces", 3),
    ("rules", "same_plane_mm", "Same face (mm)", "Pick and Review", 3),
    ("rules", "same_plane_deg", "Same face (°)", "Review", 3),
    ("rules", "pick_angle_mrad", "Pick angle (mrad)", "Measure pick routing", 3),
)


def _item(text, *, editable=True):
    item = QTableWidgetItem(str(text))
    if not editable:
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    return item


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
        self.initStyleOption(option)
        option.rect = rect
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


class NameRulesDialog(QDialog):
    def __init__(self, parent, settings, photo_names=(), *, objects=None, names_first=False):
        super().__init__(parent)
        self.setWindowTitle("Rules & values")
        self.resize(1160, 650)
        self.settings = settings
        self.photo_names = photo_names
        self.objects = objects if objects is not None else Objects()
        self.rows_to_apply = ()
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self._values(settings)
        self._names(settings.name_rules)
        self.tabs.setCurrentIndex(int(names_first))
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.example_button = buttons.addButton("Load example…", QDialogButtonBox.ResetRole)
        self.example_button.clicked.connect(lambda: self.fill(example_name_rules()))
        self.apply_button = buttons.addButton("Apply to objects", QDialogButtonBox.AcceptRole)
        self.apply_button.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.tabs.currentChanged.connect(self._set_buttons)
        self._set_buttons()

    def _set_buttons(self):
        names = self.tabs.currentIndex() == 1
        self.example_button.setVisible(names)
        self.apply_button.setText("Apply to objects" if names else "Save")
        self.apply_button.setStyleSheet("background: #2866d8; color: white; padding: 4px 12px;" if names else "")

    def _values(self, settings):
        page = QWidget()
        box = QVBoxLayout(page)
        self.tabs.addTab(page, "Values")
        table = QTableWidget(len(VALUES) + 2, 4)
        table.setHorizontalHeaderLabels(["Rule", "Value", "Default", "Used in"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        defaults = {"registration": RegistrationParams(), "rules": RuleValues()}
        self.numbers = {}
        for i, (section, key, caption, use, decimals) in enumerate(VALUES):
            default = getattr(defaults[section], key)
            for col, text in ((0, caption), (2, f"{default:g}"), (3, use)):
                table.setItem(i, col, _item(text, editable=False))
            editor = QDoubleSpinBox()
            editor.setDecimals(decimals)
            limit = 1 if key.endswith("_p") else 180 if key.endswith("_deg") else 10**8
            editor.setRange(0, pi * 500 if key == "pick_angle_mrad" else limit)
            editor.setValue(getattr(getattr(settings, section), key))
            table.setCellWidget(i, 1, editor)
            self.numbers[section, key] = editor, default
        for i, row in enumerate((("Cone export name", "markers_位置 N.txt", "Import proposal"),
                                 ("Cone shift trial", "6 shared cones", "Eligible device positions")), len(VALUES)):
            for col, value in zip((0, 1, 3), row):
                table.setItem(i, col, _item(value, editable=False))
        box.addWidget(table)
        box.addWidget(QLabel("Rule changes apply to suggestions. Saved assignments and use choices are kept."))
        restore = QPushButton("Restore defaults")
        restore.clicked.connect(self._restore)
        box.addWidget(restore, alignment=Qt.AlignLeft)

    def _restore(self):
        for editor, default in self.numbers.values():
            editor.setValue(default)

    @staticmethod
    def _table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return table

    def _names(self, rules):
        page = QWidget()
        box = QVBoxLayout(page)
        self.tabs.addTab(page, "Name rules")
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
        self.migration = QLabel(rules.migration)
        self.migration.setWordWrap(True)
        self.migration.setVisible(bool(rules.migration))
        box.addWidget(self.migration)

        split = QSplitter(Qt.Horizontal)
        box.addWidget(split, 1)
        left = QWidget()
        tree_box = QVBoxLayout(left)
        tree_box.setContentsMargins(0, 0, 0, 0)
        tree_box.addWidget(QLabel("OBJECTS AND THEIR FACES"))
        self.tree = QTreeWidget()
        self.tree.setHeader(_RulesHeader(Qt.Horizontal, self.tree))
        self.tree.setHeaderLabels(["object › face", "{sym}/{face}", "{num} numbers", "markers"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 4):
            self.tree.header().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        tree_box.addWidget(self.tree)
        buttons = QHBoxLayout()
        add = QPushButton("Add object")
        add.clicked.connect(self._add_object)
        buttons.addWidget(add)
        self.add_face_button = QPushButton("Add face")
        self.add_face_button.clicked.connect(self._add_face)
        buttons.addWidget(self.add_face_button)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete)
        buttons.addWidget(self.delete_button)
        buttons.addStretch()
        tree_box.addLayout(buttons)
        foot = QLabel("Faces are per object. Enter numbers or ranges (12, 13, 21–29). "
                      "Rest takes numbers left over for the same letter. Two faces taking a number are flagged.")
        foot.setWordWrap(True)
        tree_box.addWidget(foot)
        split.addWidget(left)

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
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.preview_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        preview_box.addWidget(self.preview_table, 1)
        note = QLabel("Rows set by hand (Move to face…) are kept. Apply fills only empty rows.")
        note.setWordWrap(True)
        preview_box.addWidget(note)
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

    def _selection_changed(self):
        item = self.tree.currentItem()
        obj = (item.parent() or item) if item else None
        self.add_face_button.setEnabled(obj is not None)
        self.delete_button.setEnabled(item is not None)
        self.add_face_button.setText(f"Add face to {obj.text(0)}" if obj and obj.text(0) else "Add face")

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

    @staticmethod
    def _tree_row(parent, name, symbol, numbers, face):
        item = QTreeWidgetItem(parent, [name, symbol, numbers, ""])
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
            parent.setExpanded(obj.name in ("Block One", "Panel One"))
        self._selection_changed()
        self.preview()

    def read_names(self):
        pattern = self.pattern.toPlainText()
        try:
            if pattern or self.tree.topLevelItemCount() or self.settings.name_rules.pattern:
                pattern_parts(pattern)
        except ValueError as e:
            self.pattern_error.setText(str(e))
            raise
        self.pattern_error.clear()
        rules = []
        for i in range(self.tree.topLevelItemCount()):
            obj = self.tree.topLevelItem(i)
            name = obj.text(0).strip()
            symbols = tuple(dict.fromkeys(s for s in re.split(r"[,\s]+", obj.text(1).strip()) if s))
            faces = tuple(FaceRule(face.text(0).strip(), face.text(1).strip(),
                                   face.text(2).strip() or "rest")
                          for face in (obj.child(j) for j in range(obj.childCount())))
            rules.append(ObjectRule(name, symbols, faces))
        return NameRules(tuple(rules), pattern, self.settings.name_rules.migration)

    def preview(self):
        self.preview_table.setRowCount(0)
        try:
            rules = self.read_names()
        except ValueError as e:
            self.name_error.setText("" if self.pattern_error.text() else str(e))
            self.result_label.clear()
            return
        self.name_error.clear()
        rows = marker_rows(rules, self.photo_names, self.objects)
        self.preview_table.setRowCount(len(rows))
        counts = Counter()
        for i, row in enumerate(rows):
            counts[row.source or row.problem] += 1
            values = row.name, row.target or "—", "" if row.number is None else row.number, row.source, row.note
            for j, value in enumerate(values):
                item = _item(value, editable=False)
                if row.problem or row.source == "hand" and row.note:
                    item.setForeground(QBrush(QColor("#b45309")))
                if j == 4:
                    item.setToolTip(row.note)
                self.preview_table.setItem(i, j, item)
        self.result_label.setText(f"{len(rows)} points · {counts['rule']} by rule · {counts['hand']} by hand · "
                                  f"{counts['not read']} not read · {counts['two faces']} in two faces")
        totals = Counter(row.target for row in rows)
        for i, obj in enumerate(rules.objects):
            parent = self.tree.topLevelItem(i)
            total = 0
            for j, face in enumerate(obj.faces):
                count = totals[f"{obj.name} › {face.name}"]
                total += count
                parent.child(j).setText(3, str(count))
            parent.setText(3, str(total))

    def accept(self):
        try:
            names = self.read_names() if self.tabs.currentIndex() == 1 else self.settings.name_rules
            values = {section: {key: int(editor.value()) if editor.decimals() == 0 else editor.value()
                                for (s, key), (editor, _) in self.numbers.items() if s == section}
                      for section in ("registration", "rules")}
            test = values["rules"]
            if not 0 < test["strong_p"] <= test["suspect_p"] <= 1:
                raise ValueError("Enter 0 < strong p ≤ suspect p ≤ 1.")
            match_mm = values["registration"]["photogrammetry_match_mm"]
            if not 0 < match_mm or test["photo_near_mm"] > match_mm:
                raise ValueError("Enter a positive match distance and a near distance within it.")
        except ValueError as e:
            self.error.setText("" if self.pattern_error.text() and self.tabs.currentIndex() == 1 else str(e))
            return
        if self.tabs.currentIndex() == 1:
            self.rows_to_apply = tuple(row for row in marker_rows(names, self.photo_names, self.objects)
                                       if row.suggestion is not None)
        self.settings = replace(self.settings, name_rules=names,
                                registration=replace(self.settings.registration, **values["registration"]),
                                rules=replace(self.settings.rules, **test))
        super().accept()
