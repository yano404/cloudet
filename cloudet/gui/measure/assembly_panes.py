"""Present assembly values and make the common geometry operations available."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton, QTableWidget, QTableWidgetItem,
    QStackedWidget, QVBoxLayout, QWidget,
)

from cloudet.gui.measure.assembly_comparison import AssemblyComparisonPicker, AssemblyComparisonTable
from cloudet.measure.ops import MEASURE_OPS, CONSTRUCTION_OPS


COLUMNS = ("quantity", "from", "value", "1σ", "connection", "fit", "photo", "σ relative to")


def _values(values):
    return " / ".join(f"{value:,.3f}".replace("-", "−") for value in values)


def _standard_error(values, units):
    return " / ".join(f"{value:.1f} {unit}" for value, unit in zip(values, units)) if values else "—"


class AssemblyTable(QTableWidget):
    """Show a table of read-only values in their measured coordinate frame."""

    quantity_chosen = Signal(object)

    def __init__(self):
        super().__init__(0, len(COLUMNS))
        self.setHorizontalHeaderLabels(COLUMNS)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.currentCellChanged.connect(self._select)
        self.rows = ()

    def fill(self, rows, assumed_visible):
        """Show values and standard errors already expressed in physical units."""
        selected = self.rows[self.currentRow()].identity if 0 <= self.currentRow() < len(self.rows) else None
        self.rows = tuple(rows)
        self.blockSignals(True)
        self.clearContents()
        self.setRowCount(len(self.rows))
        self.setCurrentCell(-1, -1)
        for index, row in enumerate(self.rows):
            self._write_row(row, index)
            if row.identity == selected:
                self.setCurrentCell(index, 0)
        self.blockSignals(False)
        self.setToolTip("Hover a 1σ value for all retained components, including assumed error."
                        if assumed_visible else "")

    def _write_row(self, row, index):
        value = f"{_values(row.values)} {row.unit}" if row.values else "Cannot compute"
        if row.nominal:
            value += " · nominal"
        components = ("combined", "connection", "fit", "photogrammetry")
        errors = [_standard_error(row.uncertainty.get(name), row.sigma_units) for name in components]
        values = (row.name, ", ".join(row.sources), value, *errors, row.relative_to)
        tip = "\n".join(f"{name.replace('_', ' ')}: {_standard_error(part, row.sigma_units)}"
                        for name, part in row.uncertainty.items())
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignRight if 2 <= column <= 6 else Qt.AlignLeft))
            item.setToolTip((row.warning or tip) if 2 <= column <= 6 and (row.warning or tip) else text)
            self.setItem(index, column, item)

    def _select(self, row, *_):
        self.quantity_chosen.emit(self.rows[row] if 0 <= row < len(self.rows) else None)


class BuildPane(QWidget):
    """The scene's constructions and the operations that produce them."""

    operation = Signal(object, bool)
    configure_frame = Signal()
    display_frame = Signal(bool)
    centre_and_size = Signal()
    measure_faces = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.history = AssemblyComparisonPicker()
        layout.addWidget(self.history)
        actions = QHBoxLayout()
        self.construct = self._menu("Construct", CONSTRUCTION_OPS, False)
        self.measure = self._menu("Measure", MEASURE_OPS, True)
        self.fit = QPushButton("Measure faces")
        self.fit.clicked.connect(self.measure_faces)
        self.centre = QPushButton("Centre and size…")
        self.centre.clicked.connect(self.centre_and_size)
        self.frame = QPushButton("Define assembly axes…")
        self.frame.clicked.connect(self.configure_frame)
        self.axes = QPushButton("Use display axes")
        self.axes.setCheckable(True)
        self.axes.toggled.connect(self.display_frame)
        self.axes.setToolTip("Change the 3D coordinates. The measured values and their uncertainties stay in the survey frame.")
        for button in (self.fit, self.construct, self.measure, self.centre, self.frame, self.axes):
            actions.addWidget(button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.table = AssemblyTable()
        self.comparison = AssemblyComparisonTable()
        self.results = QStackedWidget()
        self.results.addWidget(self.table)
        self.results.addWidget(self.comparison)
        layout.addWidget(self.results, 1)
        self.warning = QLabel()
        self.warning.setTextFormat(Qt.PlainText)
        self.warning.setWordWrap(True)
        layout.addWidget(self.warning)

    def _menu(self, title, definitions, measurement):
        button = QPushButton(title)
        menu = QMenu(button)
        for definition in definitions:
            action = menu.addAction(definition.menu_label)
            action.setData(definition)
            action.triggered.connect(lambda _checked=False, entry=definition: self.operation.emit(entry, measurement))
        button.setMenu(menu)
        return button

    def present(self, record, rows, geometry, *, editable, object_has_faces):
        """Keep commands available only when their required operands can be used."""
        current = record is not None and record.is_current
        self.fit.setVisible(not current)
        self.fit.setEnabled(editable)
        for button in (self.construct, self.measure):
            button.setEnabled(bool(geometry) and editable)
            for action in button.menu().actions():
                required = action.data().operands
                action.setEnabled(all(any(choice.kind == field.kind for choice in geometry) for field in required))
        self.centre.setEnabled(object_has_faces and editable)
        self.axes.setEnabled(current and bool(record.body["assembly"].get("aligned")))
        self.frame.setEnabled(editable and current and (self.axes.isEnabled() or
                              {"point", "line"} <= {choice.kind for choice in geometry}))
        frame = "photogrammetry" if current and record.body["frame"] == "photogrammetry" else "laser only — for diagnosis"
        self.heading.setText(f"Built from faces · {frame}" if current else "Measure the assigned faces to start building.")
        warnings = () if not current else tuple(message for message in record.body["assembly"]["warnings"]
                                               if message != "laser only — for diagnosis")
        self.warning.setVisible(bool(warnings))
        if warnings:
            self.warning.setText(warnings[0] if len(warnings) == 1 else f"{len(warnings)} assembly warnings (hover for details)")
            self.warning.setToolTip("\n".join(warnings))
        self.table.fill(rows, any("assumed_error" in row.uncertainty for row in rows))

    def display_axes_checked(self, enabled):
        """Reflect the adopted coordinate display without triggering another operation."""
        with QSignalBlocker(self.axes):
            self.axes.setChecked(enabled)

    def show_comparison(self, active):
        """Show the chosen saved result alongside the active one."""
        self.results.setCurrentWidget(self.comparison if active else self.table)


class DimensionsPane(QWidget):
    """Show the geometry relationships from the same measured assembly."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        toolbar = QHBoxLayout()
        toolbar.addWidget(self.heading, 1)
        self.export = QPushButton("Export…")
        self.export.setEnabled(False)
        toolbar.addWidget(self.export)
        layout.addLayout(toolbar)
        self.table = AssemblyTable()
        layout.addWidget(self.table, 1)

    def present(self, record, rows):
        """Show only the measured distances and angles."""
        dimensions = [row for row in rows if row.measurement]
        self.table.fill(dimensions, any("assumed_error" in row.uncertainty for row in dimensions))
        self.heading.setText("Measured distances and angles" if dimensions else "Choose a measurement in Build.")
        self.export.setEnabled(any(row.measurement or row.geometry is not None for row in rows))
