"""Present assembly values and make the common geometry operations available."""

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
    QStackedWidget, QVBoxLayout, QWidget,
)

from cloudet.gui.measure.assembly_comparison import AssemblyComparisonPicker, AssemblyComparisonTable


COLUMNS = ("export", "name", "value", "1σ")


def _values(values):
    return " / ".join(f"{value:,.3f}".replace("-", "−") for value in values)


def _standard_error(values, units):
    return " / ".join(f"{value:.1f} {unit}" for value, unit in zip(values, units)) if values else "—"


def _requirement_note(requirement):
    scope = requirement.get("scope")
    limit = requirement.get("limit_um")
    basis = {
        "one_scan": "within one scan",
        "across_scans": "across scans",
        "scan_and_photogrammetry": "scan and photogrammetry",
    }
    if limit is not None:
        return f"Limit: {limit:g} µm ({basis[scope]})."
    if scope == "photogrammetry_only":
        return "No scan limit: this dimension uses photogrammetry only."
    return ""


class AssemblyTable(QTableWidget):
    """Show a table of read-only values in their measured coordinate frame."""

    quantity_chosen = Signal(object)
    export_changed = Signal(str)

    def __init__(self):
        super().__init__(0, len(COLUMNS))
        self.setHorizontalHeaderLabels(COLUMNS)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.currentCellChanged.connect(self._select)
        self.cellClicked.connect(self._toggle_export)
        self.rows = ()

    def fill(self, rows, assumed_visible, marked, requirements, *, retained=False):
        """Show values and standard errors already expressed in physical units."""
        selected = self.rows[self.currentRow()].identity if 0 <= self.currentRow() < len(self.rows) else None
        self.rows = tuple(rows)
        self.blockSignals(True)
        self.clearContents()
        self.setRowCount(len(self.rows))
        self.setCurrentCell(-1, -1)
        for index, row in enumerate(self.rows):
            self._write_row(row, index, row.identity in marked, requirements.get(row.identity, {}), retained)
            if row.identity == selected:
                self.setCurrentCell(index, 0)
        self.blockSignals(False)
        self.setEnabled(not retained)
        self.setToolTip("Hover a 1σ value for all retained components, including assumed error."
                        if assumed_visible else "")

    def _write_row(self, row, index, marked, requirement, retained):
        value = f"{_values(row.values)} {row.unit}" if row.values else row.warning or "Cannot compute"
        if row.nominal:
            value += " · nominal"
        error = _standard_error(row.uncertainty.get("combined"), row.sigma_units)
        if requirement.get("status") == "meets":
            value += " ✓"
        export = ("☑" if marked else "☐") if row.values else ""
        values = (export, row.name, value, error)
        components_tip = (f"{name.replace('_', ' ')}: {_standard_error(part, row.sigma_units)}"
                          for name, part in row.uncertainty.items())
        tip = "\n".join(line for line in (row.warning, *components_tip, row.relative_to,
                                          _requirement_note(requirement)) if line)
        source_tip = "From: " + ", ".join(row.sources) if row.sources else ""
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignRight if column >= 2 else Qt.AlignLeft))
            if retained:
                item.setForeground(Qt.gray)
            item.setToolTip(source_tip if column == 1 else tip if column >= 2 else "Include in geometry export")
            self.setItem(index, column, item)

    def choose(self, identity):
        """Highlight a geometry selected in the viewport."""
        with QSignalBlocker(self):
            row = next((index for index, row in enumerate(self.rows) if row.identity == identity), -1)
            self.setCurrentCell(row, 1, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
            if row >= 0:
                self.scrollToItem(self.item(row, 1))

    def _toggle_export(self, row, column):
        if column == 0 and self.rows[row].values:
            self.export_changed.emit(self.rows[row].identity)

    def _select(self, row, *_):
        self.quantity_chosen.emit(self.rows[row] if 0 <= row < len(self.rows) else None)


class BuildPane(QWidget):
    """The scene's constructions and the operations that produce them."""

    comparison_changed = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.history = AssemblyComparisonPicker()
        layout.addWidget(self.history)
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

    def present(self, record, rows, *, marked, requirements, retained=False):
        """Present the measures and constructions of the adopted result."""
        current = record is not None and record.is_current
        frame = "survey frame" if current and record.body["frame"] == "photogrammetry" else "survey frame (laser only)"
        heading = f"Built from faces · {frame}" if current else "Measure the assigned faces to start building."
        self.heading.setText("Previous solution · recalculating" if retained else heading)
        warnings = () if not current else tuple(message for message in record.body["assembly"]["warnings"]
                                               if message != "laser only — for diagnosis")
        self.warning.setVisible(bool(warnings))
        if warnings:
            self.warning.setText(warnings[0] if len(warnings) == 1 else f"{len(warnings)} assembly warnings (hover for details)")
            self.warning.setToolTip("\n".join(warnings))
        self.table.fill(rows, any("assumed_error" in row.uncertainty for row in rows), marked, requirements, retained=retained)

    def show_comparison(self, active):
        """Show the chosen saved result alongside the active one."""
        pane = self.comparison if active else self.table
        if pane is not self.results.currentWidget():
            self.results.setCurrentWidget(pane)
            self.comparison_changed.emit()

    @property
    def comparing(self):
        """Whether the table is showing a comparison to a saved result."""
        return self.results.currentWidget() is self.comparison
