"""Choose measured opposing faces and explicitly opt into any nominal dimensions."""

from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QLabel, QVBoxLayout

from cloudet.data.survey.centre_size_recipe import OppositeFaces
from cloudet.measure.centre_face_choices import named_sides
from cloudet.data.survey.dimension_recipe import OPPOSITE_SIDES


MAX_NOMINAL_OFFSET_MM = 1.0e6  # Keep a signed nominal offset editable with millimetre precision.


def _choose_face(choices, current, placeholder):
    combo = QComboBox()
    combo.addItem(placeholder, None)
    for choice in choices:
        combo.addItem(choice.label, choice)
        if choice.identity == current:
            combo.setCurrentIndex(combo.count() - 1)
    return combo


class CentreSizeDialog(QDialog):
    """Pair a selected object's fitted faces by axis."""

    def __init__(self, parent, owner, choices, previous=None):
        super().__init__(parent)
        self.setWindowTitle(f"Centre and size — {owner.name}")
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        layout.addLayout(grid)
        for column, text in enumerate(("axis", "first face", "opposite face", "use nominal", "nominal offset")):
            grid.addWidget(QLabel(text), 0, column)
        self.rows = {}
        self.fallbacks = named_sides(owner.faces)
        previous_by_axis = {axis["axis"]: axis for axis in (previous or {}).get("axes", ())}
        for index, (axis, first, second) in enumerate(OPPOSITE_SIDES, 1):
            old = previous_by_axis.get(axis, {})
            left, right = old.get("faces", (self.fallbacks.get(first), self.fallbacks.get(second)))
            near = _choose_face(choices, current=left, placeholder=f"{first} · no face")
            far = _choose_face(choices, current=right, placeholder=f"{second} · no face")
            use = QCheckBox()
            use.setChecked("nominal_offset_mm" in old)
            offset = QDoubleSpinBox()
            offset.setDecimals(3)
            offset.setRange(-MAX_NOMINAL_OFFSET_MM, MAX_NOMINAL_OFFSET_MM)
            offset.setSuffix(" mm")
            offset.setValue(old.get("nominal_offset_mm", 0))
            self.rows[axis] = near, far, use, offset
            for column, widget in enumerate((QLabel(axis), near, far, use, offset)):
                grid.addWidget(widget, index, column)
            near.currentIndexChanged.connect(self._sync)
            far.currentIndexChanged.connect(self._sync)
            use.toggled.connect(self._sync)
            offset.valueChanged.connect(self._sync)
        note = QLabel("A nominal offset supplies the missing face. A positive offset follows the measured plane’s normal; "
                      "a negative offset goes the other way.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.apply = buttons.button(QDialogButtonBox.Ok)
        self.apply.setText("Build")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sync()

    def _sync(self):
        valid = True
        for near, far, use, offset in self.rows.values():
            one_face = (near.currentData() is None) != (far.currentData() is None)
            use.setEnabled(one_face)
            offset.setEnabled(one_face and use.isChecked())
            if offset.isEnabled() and offset.value() == 0:
                valid = False
        self.apply.setEnabled(valid)

    def pairs(self):
        """Return one chosen pair for each axis, retaining missing faces."""
        return tuple(OppositeFaces(axis, near.currentData(), far.currentData(), offset.value() if offset.isEnabled() else None)
                     for axis, (near, far, _, offset) in self.rows.items())
