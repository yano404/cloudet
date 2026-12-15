"""Offer geometry commands and collect scalar parameters beside the object tree."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QFrame, QGridLayout, QLayout, QLineEdit, QLabel, QMenu,
    QPushButton, QDoubleSpinBox, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.cards import InformationCard
from cloudet.data.survey.ops import CONSTRUCTION_OPS


class BuildActions(QWidget):
    """The controls for choosing and completing one construction."""

    begin = Signal(object)
    apply = Signal()
    cancel = Signal()
    survey = Signal()
    changed = Signal()
    slot_chosen = Signal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setSizeAdjustPolicy(QScrollArea.AdjustToContents)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSizeConstraint(QLayout.SetMinimumSize)
        self._add_editor(panel_layout)
        panel_layout.addWidget(QLabel("CONSTRUCT"))
        panel_layout.addLayout(self._construction_grid())
        self.file_controls = QWidget()
        files = self._file_grid()
        files.setContentsMargins(0, 0, 0, 0)
        self.file_controls.setLayout(files)
        panel_layout.addWidget(self.file_controls)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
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
        self.editor = InformationCard(margins=(8, 8, 8, 8), active=True)
        self.editor.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        form = self.editor.layout()
        form.setSpacing(5)
        self.title = QLabel(objectName="sectionTitle")
        self.title.setWordWrap(True)
        self.description = self._editor_text()
        form.addWidget(self.title)
        form.addWidget(self.description)
        self.slots = QVBoxLayout()
        form.addLayout(self.slots)
        self.parameters = QFormLayout()
        form.addLayout(self.parameters)
        self.name_form = QFormLayout()
        self.name = QLineEdit()
        self.name.textChanged.connect(lambda _text: self.changed.emit())
        self.name_form.addRow("Name", self.name)
        form.addLayout(self.name_form)
        self.effects = self._editor_text()
        form.addWidget(self.effects)
        self.apply_button = QPushButton("Apply", default=True)
        self.apply_button.clicked.connect(self.apply.emit)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel.emit)
        form.addLayout(ActionRow((self.apply_button, self.cancel_button), equal=True))
        self.reason = self._editor_text()
        form.addWidget(self.reason)
        layout.addWidget(self.editor)

    @staticmethod
    def _editor_text():
        label = QLabel(objectName="muted")
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        label.setTextFormat(Qt.PlainText)
        return label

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
        editable = editable and self.editor.isHidden()
        for button in self.menus.values():
            actions = button.menu().actions()
            for action in actions:
                action.setEnabled(all(field.kind in kinds for field in action.data().operands))
            button.setEnabled(editable and any(action.isEnabled() for action in actions))
        self.commands["distance"].setEnabled(editable and "point" in kinds)
        self.commands["angle"].setEnabled(editable and bool(kinds & {"plane", "line"}))
        self.commands["centre"].setEnabled(editable and any(choice.face_id is not None for choice in choices))
        self.commands["align"].setEnabled(editable and can_align)
        self.commands["survey"].setEnabled(bool(choices) and self.editor.isHidden())

    def start(self, draft, name, *, show_name=True, title=None, values=None, effects=""):
        """Set up the same editor for an empty or saved construction."""
        self.title.setText(title or draft.name)
        self.description.setText(draft.description)
        self.effects.setText(effects)
        self.effects.setVisible(bool(effects))
        while self.slots.count():
            self.slots.takeAt(0).widget().deleteLater()
        for index, label in enumerate(draft.slots):
            button = QPushButton(label, objectName="choiceSlot", checkable=True)
            button.clicked.connect(lambda _checked=False, slot=index: self.slot_chosen.emit(slot))
            self.slots.addWidget(button)
        while self.parameters.rowCount():
            self.parameters.removeRow(0)
        self.parameters_by_key.clear()
        values = {} if values is None else values
        for field in draft.parameter_fields:
            spin = QDoubleSpinBox()
            spin.setDecimals(field.decimals)
            spin.setRange(field.minimum, field.maximum)
            spin.setSuffix(field.suffix)
            spin.setSingleStep(field.step)
            spin.setValue(values.get(field.step_key, field.default))
            self.parameters.addRow(field.label, spin)
            self.parameters_by_key[field.step_key] = spin
            spin.valueChanged.connect(lambda _value: self.changed.emit())
        self.name_form.setRowVisible(self.name, show_name)
        with QSignalBlocker(self.name):
            self.name.setText(name)
        self.apply_button.setEnabled(False)
        self.file_controls.hide()
        self.editor.show()

    def close_editor(self):
        """Restore the controls that cannot be used during a construction."""
        self.editor.hide()
        self.file_controls.show()

    def parameters_values(self):
        """Return the current scalar settings in recipe fields and units."""
        return {key: widget.value() for key, widget in self.parameters_by_key.items()}

    def show_selection(self, draft, *, ready, reason):
        """Show the chosen and outstanding operands without replacing the controls."""
        for index, label in enumerate(draft.slots):
            button = self.slots.itemAt(index).widget()
            choice = draft.operands[index] if index < len(draft.operands) else None
            value = f": {choice.label}" if choice is not None else " — choose in 3D or the tree"
            button.setToolTip(f"{label}{value}")
            button.setText(f"{index + 1}  {label}{value}")
            button.setChecked(index == draft.active_slot)
            button.setEnabled(index <= len(draft.operands))
        self.apply_button.setEnabled(ready)
        self.reason.setText(reason)
        self.reason.setVisible(bool(reason))
