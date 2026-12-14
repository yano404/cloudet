"""Show the comparison between the active assembly and one saved result."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QComboBox, QHeaderView, QHBoxLayout, QLabel, QVBoxLayout, QWidget


from cloudet.gui.common.record_items import RecordCell, RecordRow, report_table


class AssemblyComparisonPicker(QWidget):
    """Choose a result preserved under a different adjustment."""

    chosen = Signal(object)

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Compare with an earlier solution"))
        self.choices = QComboBox()
        self.choices.currentIndexChanged.connect(lambda: self.chosen.emit(self.choices.currentData()))
        layout.addWidget(self.choices, 1)
        self.hide()

    def present(self, earlier, preferred):
        """Refresh names without asking for multiple comparisons during the change."""
        with QSignalBlocker(self.choices):
            self.choices.clear()
            self.choices.addItem("Current values only", None)
            for entry in earlier:
                self.choices.addItem(f"{entry.label} (kept)", entry)
                if entry.identity == preferred:
                    self.choices.setCurrentIndex(self.choices.count() - 1)
        self.setVisible(bool(earlier))
        return self.choices.currentData()


class AssemblyComparisonTable(QWidget):
    """Show supported differences together with the two recorded values."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.table = report_table(("name", "value", "1σ", "Δ"), stretch_last=True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        layout.addWidget(self.table, 1)
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)

    def status(self, text):
        """Describe a pending or failed comparison without stale rows."""
        self.table.records.present_records(())
        self.table.hide()
        self.notice.setText(text)

    def present(self, result):
        """Fill the comparison, omitting covariance that was not measured jointly."""
        self.table.records.describe_column(3, f"Δ from {result.before.label}", tooltip="Current value minus the earlier saved value.")
        records = []
        for index, row in enumerate(result.rows):
            uncertainty = " / ".join(
                f"{value:.1f} {unit}" for value, unit in zip(row.current_uncertainty, row.uncertainty_units)
            )
            texts = (row.name, _format(row.after, row.unit), uncertainty or "—",
                     _format(row.difference, row.difference_unit, signed=True))
            previous = _format(row.before, row.unit)
            cells = tuple(RecordCell(
                text,
                (row.unavailable or f"Earlier value: {previous}") if column == 3 else text,
                alignment=Qt.AlignRight | Qt.AlignVCenter if column else None,
            ) for column, text in enumerate(texts))
            records.append(RecordRow(index, cells, row))
        self.table.records.present_records(records)
        self.table.show()
        self.notice.setText(result.notice)


def _format(values, unit, *, signed=False):
    if not values:
        return "—"
    digits = "+.1f" if signed else ".3f"
    return " / ".join(format(value, digits).replace("-", "−") for value in values) + f" {unit}"
