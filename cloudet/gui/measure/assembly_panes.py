"""Present assembly values and make the common geometry operations available."""

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel,
    QStackedWidget, QVBoxLayout, QWidget,
)

from cloudet.gui.common.record_items import RecordCell, RecordRow, RecordTable, RecordTableModel
from cloudet.gui.measure.assembly_comparison import AssemblyComparisonPicker, AssemblyComparisonTable, measurement_values


COLUMNS = ("export", "name", "value", "1σ")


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


class AssemblyTable(RecordTable):
    """Show a table of read-only values in their measured coordinate frame."""

    quantity_chosen = Signal(object)
    export_changed = Signal(str)

    def __init__(self):
        super().__init__(RecordTableModel(COLUMNS))
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.verticalHeader().hide()
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.setTextElideMode(Qt.ElideNone)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.selectionModel().currentChanged.connect(self._select)
        self.clicked.connect(self._toggle_export)

    def fill(self, rows, assumed_visible, marked, requirements, *, retained=False):
        """Show values and standard errors already expressed in physical units."""
        self.records.present_records(self._assembly_record(row, row.identity in marked, requirements.get(row.identity, {}), retained)
                                     for row in rows)
        header = self.horizontalHeader()
        for column in range(header.count()):
            if header.sectionResizeMode(column) == QHeaderView.ResizeToContents:
                self.resizeColumnToContents(column)
        self.setEnabled(not retained)
        self.setToolTip("Hover a 1σ value for all retained components, including assumed error."
                        if assumed_visible else "")

    def _assembly_record(self, row, marked, requirement, retained):
        value = f"{measurement_values(row.values)} {row.unit}" if row.values else row.warning or "Cannot compute"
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
        cells = tuple(RecordCell(
            text, source_tip if column == 1 else tip if column >= 2 else "Include in geometry export",
            alignment=Qt.AlignVCenter | (Qt.AlignRight if column >= 2 else Qt.AlignLeft),
            colour=Qt.gray if retained else None,
        ) for column, text in enumerate(values))
        return RecordRow(row.identity, cells, row)

    def choose(self, identity):
        """Highlight a geometry selected in the viewport."""
        index = self.index_for_row(identity, 1)
        self.selectionModel().setCurrentIndex(index, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        if index.isValid():
            self.scrollTo(index)

    def _toggle_export(self, index):
        row = self.record_at(index)
        if index.column() == 0 and row is not None and row.values:
            self.export_changed.emit(row.identity)

    def _select(self, index, _previous):
        if not self.records.presenting:
            self.quantity_chosen.emit(self.record_at(index))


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

    def present(self, record, rows, *, marked, requirements, pending=""):
        """Present the measures and constructions of the adopted result."""
        current = record is not None and record.is_current
        heading = "Measure the assigned faces to start building."
        if current:
            frame = "photogrammetry" if record.body["frame"] == "photogrammetry" else "laser only"
            heading = f"Construction survey frame ({frame}) · click a row or the drawing"
        self.heading.setText(pending or heading)
        warnings = () if not current else tuple(message for message in record.body["assembly"]["warnings"]
                                               if message != "laser only — for diagnosis")
        self.warning.setVisible(bool(warnings))
        if warnings:
            self.warning.setText(warnings[0] if len(warnings) == 1 else f"{len(warnings)} construction warnings (hover for details)")
            self.warning.setToolTip("\n".join(warnings))
        self.table.fill(rows, any("assumed_error" in row.uncertainty for row in rows), marked, requirements, retained=bool(pending))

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
