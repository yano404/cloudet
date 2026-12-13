"""Show the comparison between the active assembly and one saved result."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QHeaderView, QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget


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
        self.table = QTableWidget(0, 4)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)

    def status(self, text):
        """Describe a pending or failed comparison without stale rows."""
        self.table.setRowCount(0)
        self.table.hide()
        self.notice.setText(text)

    def present(self, result):
        """Fill the comparison, omitting covariance that was not measured jointly."""
        self.table.setHorizontalHeaderLabels(("name", "value", "1σ", f"Δ from {result.before.label}"))
        self.table.horizontalHeaderItem(3).setToolTip("Current value minus the earlier saved value.")
        self.table.setRowCount(len(result.rows))
        for index, row in enumerate(result.rows):
            uncertainty = " / ".join(
                f"{value:.1f} {unit}" for value, unit in zip(row.current_uncertainty, row.uncertainty_units)
            )
            texts = (row.name, _format(row.after, row.unit), uncertainty or "—",
                     _format(row.difference, row.difference_unit, signed=True))
            previous = _format(row.before, row.unit)
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setToolTip((row.unavailable or f"Earlier value: {previous}") if column == 3 else text)
                self.table.setItem(index, column, item)
        self.table.show()
        self.notice.setText(result.notice)


def _format(values, unit, *, signed=False):
    if not values:
        return "—"
    digits = "+.1f" if signed else ".3f"
    return " / ".join(format(value, digits).replace("-", "−") for value in values) + f" {unit}"
