"""Project Rules & values and the photogrammetry name preview."""

from dataclasses import replace
from math import pi

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QHeaderView, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.objects.names import example_name_rules
from cloudet.project.name_rules import NameRules, PATTERN, SymbolRule, pattern_parts
from cloudet.project.rules import RuleValues
from cloudet.project.store import RegistrationParams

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


class NameRulesDialog(QDialog):
    def __init__(self, parent, settings, photo_names=(), *, names_first=False):
        super().__init__(parent)
        self.setWindowTitle("Rules & values")
        self.resize(900, 650)
        self.settings = settings
        self.photo_names = photo_names
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self._values(settings)
        self._names(settings.name_rules)
        self.tabs.setCurrentIndex(int(names_first))
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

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
        self.pattern = QLineEdit()
        self.pattern.setPlaceholderText(PATTERN)
        row.addWidget(self.pattern, 1)
        self.token_buttons = {}
        for token, caption in (("sym", "symbol"), ("face", "face"), ("num", "number")):
            button = QPushButton("＋ " + caption)
            button.clicked.connect(lambda _=False, token=token: self.add_token(token))
            self.token_buttons[token] = button
            row.addWidget(button)
        box.addLayout(row)
        self.pattern_error = QLabel()
        self.pattern_error.setTextFormat(Qt.PlainText)
        self.pattern_error.setWordWrap(True)
        box.addWidget(self.pattern_error)
        guide = QLabel("sym → object · face → face · num → marker number. "
                       "Set the length of face and num for each symbol below.")
        guide.setWordWrap(True)
        box.addWidget(guide)
        box.addWidget(QLabel("Symbol → object · face form · marker number"))
        self.symbols = self._table(["Symbol", "Object", "Face digits¹", "Min digits", "Max digits",
                                    "Min value", "Max value"])
        self.symbols.setToolTip("Face digits 0 means letter only. Otherwise the letter is followed by that many digits.")
        box.addWidget(self.symbols, 2)
        box.addWidget(QLabel("¹ Face digits: 0 = letter only. D2 becomes downstream 2."))
        box.addWidget(QLabel("Letter → face"))
        self.directions = self._table(["Letter", "Face"])
        box.addWidget(self.directions, 1)
        controls = QHBoxLayout()
        for table, description in ((self.symbols, "symbol"), (self.directions, "letter")):
            add = QPushButton("Add " + description)
            add.clicked.connect(lambda _=False, table=table: table.insertRow(table.rowCount()))
            controls.addWidget(add)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self._remove_rows)
        controls.addWidget(remove)
        example = QPushButton("Load example")
        example.clicked.connect(lambda: self.fill(example_name_rules()))
        controls.addWidget(example)
        box.addLayout(controls)
        self.result_label = QLabel()
        box.addWidget(self.result_label)
        self.preview_table = self._table(["Name", "Object", "Face", "Marker"])
        box.addWidget(self.preview_table, 2)
        self.preview_timer = QTimer(self, singleShot=True, interval=50)
        self.preview_timer.timeout.connect(self.preview)
        self.pattern.textChanged.connect(self.preview_timer.start)
        for table in (self.symbols, self.directions):
            table.itemChanged.connect(self.preview_timer.start)
        self.fill(rules)

    def _remove_rows(self):
        for table in (self.symbols, self.directions):
            for row in sorted({index.row() for index in table.selectedIndexes()}, reverse=True):
                table.removeRow(row)
        self.preview()

    def add_token(self, token):
        self.pattern.insert("{" + token + "}")
        self.pattern.setFocus()

    @staticmethod
    def _fill(table, rows):
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table.setItem(i, j, _item("" if value is None else value))

    def fill(self, rules):
        self.pattern.setText(rules.pattern)
        self._fill(self.symbols, [(sym, r.object_name, r.face_digits, r.num_digits_min, r.num_digits_max,
                                   r.num_min, r.num_max) for sym, r in rules.symbol_rows()])
        self._fill(self.directions, list(rules.directions.items()))
        self.preview()

    @staticmethod
    def _rows(table):
        for i in range(table.rowCount()):
            row = [(table.item(i, j).text().strip() if table.item(i, j) else "") for j in range(table.columnCount())]
            if any(row):
                yield row

    def read_names(self):
        import re

        pattern = self.pattern.text()
        symbol_rows = list(self._rows(self.symbols))
        direction_rows = list(self._rows(self.directions))
        try:
            if pattern or symbol_rows or direction_rows or self.settings.name_rules.pattern:
                pattern_parts(pattern)
        except ValueError as e:
            self.pattern_error.setText(str(e))
            raise
        self.pattern_error.clear()
        symbols, directions = {}, {}
        for symbol, label, face, lo, hi, minimum, maximum in symbol_rows:
            if not re.fullmatch(r"[A-Z][A-Z0-9]*", symbol):
                raise ValueError("Symbol codes use capitals and digits.")
            rule = SymbolRule(label, int(face or 0), int(lo or 1), int(hi or lo or 1),
                              int(minimum) if minimum else None, int(maximum) if maximum else None)
            symbols.setdefault(symbol, []).append(rule)
        for letter, label in direction_rows:
            if not re.fullmatch("[A-Z]", letter) or not label or letter in directions:
                raise ValueError("Each face letter must be a unique capital with a name.")
            directions[letter] = label
        return NameRules({key: rows[0] if len(rows) == 1 else tuple(rows) for key, rows in symbols.items()},
                         directions, pattern)

    def preview(self):
        self.preview_table.setRowCount(0)
        try:
            rules = self.read_names()
        except ValueError as e:
            self.result_label.setText(str(e))
            return
        self.preview_table.setRowCount(len(self.photo_names))
        flagged = 0
        for i, name in enumerate(self.photo_names):
            match, problem = rules.interpret(name)
            values = ((name, match.object_name, match.face_name or "—", match.marker if match.marker is not None else "—")
                      if match else (name, problem, "", ""))
            flagged += bool(problem)
            for j, value in enumerate(values):
                item = _item(value, editable=False)
                if problem:
                    item.setForeground(QBrush(QColor("#b45309")))
                self.preview_table.setItem(i, j, item)
        self.result_label.setText(f"{len(self.photo_names)} photogrammetry points · {flagged} flagged")

    def accept(self):
        try:
            names = self.read_names()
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
            self.error.setText(str(e))
            return
        self.settings = replace(self.settings, name_rules=names,
                                registration=replace(self.settings.registration, **values["registration"]),
                                rules=replace(self.settings.rules, **test))
        super().accept()
