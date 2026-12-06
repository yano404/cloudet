"""Project naming rules for Create from names."""

import re

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QLabel, QPlainTextEdit,
                               QPushButton, QVBoxLayout)

from cloudet.objects.names import example_name_rules
from cloudet.project.name_rules import NameRules


class NameRulesDialog(QDialog):
    def __init__(self, parent, rules):
        super().__init__(parent)
        self.setWindowTitle("Rules & values")
        self.resize(570, 530)
        self.rules = rules
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Create from names uses these rules. Enter one mapping per line, separated by =."))
        form = QFormLayout()
        layout.addLayout(form)
        self.tables = {}
        for field, label, example in (
            ("symbols", "Symbol → object", "ZBOX = BOX"),
            ("directions", "Letter → face", "L = left"),
            ("aliases", "Read symbol as", "SQ = FRAME"),
        ):
            edit = QPlainTextEdit()
            edit.setPlaceholderText(example)
            self.tables[field] = edit
            form.addRow(label, edit)
        self.fill(rules)
        example_button = QPushButton("Load example")
        example_button.clicked.connect(lambda: self.fill(example_name_rules()))
        layout.addWidget(example_button)
        pending = QLabel("Still in code (next task)\n"
                         "Sticker matching: 2.0 mm, near limit: 1.5 mm\n"
                         "Plane association: 3 mm and 10°\n"
                         "Stepped faces: 3 mm between levels, 1 mm per level")
        pending.setEnabled(False)
        layout.addWidget(pending)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def fill(self, rules):
        for field, edit in self.tables.items():
            prefix = "Z" if field == "symbols" else ""
            edit.setPlainText("\n".join(f"{prefix}{key} = {value}" for key, value in getattr(rules, field).items()))

    def accept(self):
        values = {}
        for field, edit in self.tables.items():
            mapping = {}
            for i, line in enumerate(edit.toPlainText().splitlines(), 1):
                if not line.strip():
                    continue
                key, _, value = (part.strip() for part in line.partition("="))
                if field == "symbols":
                    key = key.removeprefix("Z") if key.startswith("Z") and len(key) > 1 else key
                code = r"[A-Z]" if field == "directions" else r"[A-Z][A-Z0-9]*"
                if not re.fullmatch(code, key) or not value or key in mapping:
                    self.error.setText(f"{field}, line {i}: enter a unique code and a value.")
                    return
                mapping[key] = value
            values[field] = mapping
        if any(value not in values["symbols"] for value in values["aliases"].values()):
            self.error.setText("Each alias must point to a symbol in Symbol → object.")
            return
        self.rules = NameRules(**values)
        super().accept()
