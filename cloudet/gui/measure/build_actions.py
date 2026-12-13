"""Offer geometry commands and collect scalar parameters beside the object tree."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QGridLayout, QHBoxLayout, QLineEdit, QLabel, QMenu, QPushButton, QDoubleSpinBox, QVBoxLayout, QWidget,
)

from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.measure.ops import CONSTRUCTION_OPS


class BuildActions(QWidget):
    """The controls for choosing and completing one construction."""

    begin = Signal(object)
    apply = Signal()
    cancel = Signal()
    survey = Signal()
    changed = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("CONSTRUCT"))
        layout.addLayout(self._construction_grid())
        layout.addLayout(self._file_grid())
        self._add_editor(layout)
        follow_button_colours(self, writes=(self.apply_button, self.save_recipe, self.export))
        self.parameters_by_key = {}
        self.editor.hide()
        self.hide()

    def _construction_grid(self):
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.menus = {}
        for index, (title, kind) in enumerate((("Planes", "plane"), ("Lines", "line"), ("Points", "point"))):
            button = self.menus[kind] = QPushButton(title)
            menu = QMenu(button)
            for definition in CONSTRUCTION_OPS:
                if definition.result_kind == kind:
                    action = menu.addAction(definition.menu_label)
                    action.setData(definition)
                    action.triggered.connect(lambda _checked=False, entry=definition: self.begin.emit(entry))
            button.setMenu(menu)
            grid.addWidget(button, index // 2, index % 2)
        self.commands = {
            "distance": self._command("Distance", "distance"),
            "angle": self._command("Angle", "angle"),
            "centre": self._command("Centre and size", "centre"),
            "align": self._command("Align view", "align"),
            "survey": QPushButton("Survey"),
        }
        self.commands["survey"].clicked.connect(self.survey.emit)
        grid.addWidget(self.commands["centre"], 1, 1)
        grid.addWidget(self.commands["distance"], 2, 0)
        grid.addWidget(self.commands["angle"], 2, 1)
        grid.addWidget(self.commands["align"], 3, 0)
        grid.addWidget(self.commands["survey"], 3, 1)
        self.commands["survey"].hide()
        return grid

    def _file_grid(self):
        files = QGridLayout()
        self.fit = QPushButton("Measure faces")
        self.load_recipe = QPushButton("Load recipe…")
        self.save_recipe = QPushButton("Save recipe…")
        self.aligned = QCheckBox("Also write aligned coordinates")
        self.export = QPushButton("Export geometry…")
        self.export_hint = QLabel()
        self.export_hint.setWordWrap(True)
        self.export_hint.setObjectName("muted")
        files.addWidget(self.fit, 0, 0, 1, 2)
        files.addWidget(self.load_recipe, 1, 0)
        files.addWidget(self.save_recipe, 1, 1)
        files.addWidget(self.aligned, 2, 0, 1, 2)
        files.addWidget(self.export, 3, 0, 1, 2)
        files.addWidget(self.export_hint, 4, 0, 1, 2)
        files.setColumnStretch(0, 1)
        files.setColumnStretch(1, 1)
        return files

    def _add_editor(self, layout):
        self.editor = QWidget()
        form = QVBoxLayout(self.editor)
        form.setContentsMargins(0, 0, 0, 0)
        self.chosen = QLabel()
        self.chosen.setWordWrap(True)
        self.chosen.setTextFormat(Qt.PlainText)
        form.addWidget(self.chosen)
        inputs = QFormLayout()
        self.name = QLineEdit()
        self.name.textChanged.connect(lambda _text: self.changed.emit())
        inputs.addRow("Name", self.name)
        self.parameters = QFormLayout()
        form.addLayout(inputs)
        form.addLayout(self.parameters)
        buttons = QHBoxLayout()
        self.apply_button = QPushButton("Apply")
        self.apply_button.clicked.connect(self.apply.emit)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel.emit)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.cancel_button)
        form.addLayout(buttons)
        layout.addWidget(self.editor)

    def present_files(self, record, *, editable, marked, retained):
        """Offer recipe and export actions for the currently displayed measurement."""
        current = record is not None and record.is_current
        self.fit.setVisible(not current and not retained)
        self.fit.setEnabled(editable)
        self.load_recipe.setEnabled(current and editable)
        self.save_recipe.setEnabled(current and bool(record.body["assembly"]["recipe"].get("faces")))
        self.export.setEnabled(current and bool(marked))
        aligned = current and bool(record.body["assembly"].get("aligned"))
        self.aligned.setEnabled(aligned)
        if not aligned:
            self.aligned.setChecked(False)
        if retained:
            hint = "Wait for the measurements to finish."
        elif not current:
            hint = "Measure the geometry to export it."
        else:
            hint = "" if marked else "Nothing marked. Mark rows or geometry to export them."
        self.export_hint.setText(hint)
        self.export.setToolTip(hint or "Write the marked geometry.")

    def show_aligned(self, aligned):
        """Offer a return to the survey view while aligned axes are displayed."""
        self.commands["survey"].setVisible(aligned)

    def _command(self, label, command):
        button = QPushButton(label)
        button.clicked.connect(lambda: self.begin.emit(command))
        return button

    def set_available(self, choices, *, editable, can_align):
        """Disable commands whose operand kinds have not been created."""
        kinds = {choice.kind for choice in choices}
        for button in self.menus.values():
            actions = button.menu().actions()
            for action in actions:
                action.setEnabled(all(field.kind in kinds for field in action.data().operands))
            button.setEnabled(editable and any(action.isEnabled() for action in actions))
        self.commands["distance"].setEnabled(editable and "point" in kinds)
        self.commands["angle"].setEnabled(editable and bool(kinds & {"plane", "line"}))
        self.commands["centre"].setEnabled(editable and any(choice.face_id is not None for choice in choices))
        self.commands["align"].setEnabled(editable and can_align)
        self.commands["survey"].setEnabled(bool(choices))

    def start(self, definition, name, *, show_name=True):
        """Set up just the scalar fields needed by this command."""
        while self.parameters.rowCount():
            self.parameters.removeRow(0)
        self.parameters_by_key.clear()
        for field in definition.scalars if definition is not None else ():
            spin = QDoubleSpinBox()
            spin.setDecimals(field.decimals)
            spin.setRange(field.minimum, field.maximum)
            spin.setSuffix(field.suffix)
            spin.setSingleStep(field.step)
            spin.setValue(field.default)
            self.parameters.addRow(field.label, spin)
            self.parameters_by_key[field.step_key] = spin
            spin.valueChanged.connect(lambda _value: self.changed.emit())
        self.name.setVisible(show_name)
        self.name.setText(name)
        self.apply_button.setVisible(show_name)
        self.apply_button.setEnabled(False)
        self.editor.show()

    def parameters_values(self):
        """Return the current scalar settings in recipe fields and units."""
        return {key: widget.value() for key, widget in self.parameters_by_key.items()}

    def show_selection(self, operands, *, ready=False):
        """Show the ordered names selected while the view carries their positions."""
        self.chosen.setText(" · ".join(f"{number} {choice.label}" for number, choice in enumerate(operands, 1)))
        self.apply_button.setEnabled(ready)
