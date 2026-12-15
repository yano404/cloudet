"""Offer geometry commands and their worksheets in the Construct pane."""

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QFrame, QLayout, QLineEdit, QLabel, QPushButton, QDoubleSpinBox,
    QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.cards import InformationCard, SectionCard
from cloudet.gui.measure.construct_icons import ICON_SIZE, construct_icon
from cloudet.data.survey.ops import CONSTRUCTION_OPS


_CONSTRUCTION_SECTIONS = (
    ("plane", "MAKE A PLANE", True),
    ("line", "MAKE AN AXIS", False),
    ("point", "MAKE A POINT", False),
)
_MEASURE_ACTIONS = (
    ("distance", "Distance"),
    ("angle", "Angle"),
    ("centre", "Centre and size"),
    ("align", "Align view"),
)


class BuildActions(QWidget):
    """The controls for choosing and completing one construction."""

    begin = Signal(object)
    apply = Signal()
    cancel = Signal()
    survey = Signal()
    changed = Signal()
    slot_chosen = Signal(int)

    def __init__(self, preferences):
        super().__init__()
        self.preferences = preferences
        self.constructions = {}
        self.commands = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel = QWidget()
        self.content = QVBoxLayout(panel)
        self.content.setContentsMargins(8, 4, 8, 6)
        self.content.setSpacing(3)
        self.content.setSizeConstraint(QLayout.SetMinimumSize)
        self._add_editor(self.content)
        self._add_constructions()
        self._add_measurements()
        self.file_controls, self.file_count = self._section("recipe", "RECIPE AND EXPORT", False, 4)
        self._add_files(self.file_controls.body_layout)
        self.help_label = QLabel("Click a button, then pick faces in 3D or in Browser.", objectName="muted")
        self.help_label.setWordWrap(True)
        self.content.addWidget(self.help_label)
        self.content.addStretch()
        self.scroll.setWidget(panel)
        layout.addWidget(self.scroll)
        self.parameters_by_key = {}
        self.editor.hide()
        self._refresh_icons()

    def _section(self, key, title, default, count):
        expanded = self.preferences.construct_section_expanded(key, default)
        number = QLabel(str(count), objectName="muted")
        number.setVisible(not expanded)
        section = SectionCard(title, expanded=expanded, header_extra=number, framed=False)
        section.expansion_changed.connect(number.setHidden)
        section.expansion_changed.connect(lambda state: self.preferences.save_construct_section(key, state))
        self.content.addWidget(section)
        return section, number

    def _add_constructions(self):
        for kind, heading, expanded in _CONSTRUCTION_SECTIONS:
            definitions = [definition for definition in CONSTRUCTION_OPS if definition.result_kind == kind]
            section, _ = self._section(kind, heading, expanded, len(definitions))
            for definition in definitions:
                button = self._command(definition.menu_label, definition)
                self.constructions[definition.recipe_op] = button
                section.body_layout.addWidget(button)

    def _add_measurements(self):
        section, self.measure_count = self._section("measure", "MEASURE", True, len(_MEASURE_ACTIONS))
        for key, label in _MEASURE_ACTIONS:
            button = self._command(label, key)
            self.commands[key] = button
            section.body_layout.addWidget(button)
        survey = self.commands["survey"] = self._diagram_button("Survey")
        survey.clicked.connect(self.survey.emit)
        section.body_layout.addWidget(survey)
        survey.hide()

    def _add_files(self, files):
        self.fit = QPushButton("Measure faces")
        self.load_recipe = QPushButton("Load recipe…")
        self.save_recipe = QPushButton("Save recipe…")
        self.aligned = QCheckBox("Also write aligned coordinates")
        self.export = QPushButton("Export geometry…")
        self.export_hint = QLabel()
        self.export_hint.setWordWrap(True)
        self.export_hint.setObjectName("muted")
        for widget in (self.fit, self.load_recipe, self.save_recipe, self.aligned, self.export, self.export_hint):
            files.addWidget(widget)

    def add_context_action(self, button):
        """Keep a context-specific action above the pane's usage hint."""
        self.content.insertWidget(self.content.indexOf(self.help_label), button)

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
        self.file_count.setText(str(4 + int(not current and not retained)))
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
        self.measure_count.setText(str(len(_MEASURE_ACTIONS) + int(aligned)))

    @staticmethod
    def _diagram_button(label):
        button = QToolButton(text=label)
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        button.setIconSize(ICON_SIZE)
        button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return button

    def _command(self, label, command):
        button = self._diagram_button(label)
        button.clicked.connect(lambda: self.begin.emit(command))
        return button

    def _refresh_icons(self):
        palette = self.palette()
        for key, button in (*self.constructions.items(), *self.commands.items()):
            button.setIcon(construct_icon(key, palette, button.devicePixelRatioF()))

    def changeEvent(self, event):
        """Redraw the small diagrams with the current widget palette."""
        super().changeEvent(event)
        if event.type() == QEvent.PaletteChange and hasattr(self, "commands"):
            self._refresh_icons()

    def set_available(self, choices, *, editable, can_align):
        """Disable commands whose operand kinds have not been created."""
        kinds = {choice.kind for choice in choices}
        editable = editable and self.editor.isHidden()
        for definition in CONSTRUCTION_OPS:
            available = all(field.kind in kinds for field in definition.operands)
            self.constructions[definition.recipe_op].setEnabled(editable and available)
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
        self.scroll.verticalScrollBar().setValue(0)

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
