"""Present a set of detected marker candidates for review."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from cloudet.gui.mark.marker_quality import sigma_text


def marker_review(parent, candidates, highlight, accept) -> QDialog:
    """Build the review dialog and connect its selection and acceptance controls."""
    candidates = tuple(candidates)
    dialog = QDialog(parent)
    dialog.setWindowTitle("Circular feature candidates")
    dialog.setAttribute(Qt.WA_DeleteOnClose, True)
    layout = QVBoxLayout(dialog)
    info = QLabel(
        "Checked rows are stored as circles (S001, …). Candidates without "
        "warnings are pre-checked. Select a row to highlight it on the map."
    )
    info.setWordWrap(True)
    layout.addWidget(info)
    table = _table(dialog, candidates)

    def selection_changed():
        rows = table.selectionModel().selectedRows()
        highlight(rows[0].row() if rows else None)

    table.itemSelectionChanged.connect(selection_changed)
    layout.addWidget(table)

    buttons = QHBoxLayout()
    accept_button = QPushButton("Accept checked")
    accept_button.setObjectName("primaryBtn")
    reject_button = QPushButton("Reject all")
    reject_button.setObjectName("secondaryBtn")
    buttons.addStretch(1)
    buttons.addWidget(reject_button)
    buttons.addWidget(accept_button)
    layout.addLayout(buttons)

    def accept_checked():
        checked = [fit for row, fit in enumerate(candidates) if table.item(row, 0).checkState() == Qt.Checked]
        accept(dialog, checked)

    accept_button.clicked.connect(accept_checked)
    reject_button.clicked.connect(dialog.close)
    dialog.resize(820, 360)
    return dialog


def _table(dialog, candidates):
    columns = ["", "#", "u", "v", "h µm", "σ µm", "mis %", "cov", "ring", "warnings"]
    table = QTableWidget(len(candidates), len(columns), dialog)
    table.setHorizontalHeaderLabels(columns)
    table.setSelectionBehavior(QTableWidget.SelectRows)
    table.setSelectionMode(QTableWidget.SingleSelection)
    table.verticalHeader().setVisible(False)
    for row, fit in enumerate(candidates):
        checked = QTableWidgetItem()
        checked.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        checked.setCheckState(Qt.Checked if fit.ok else Qt.Unchecked)
        table.setItem(row, 0, checked)
        values = [
            str(row + 1), f"{fit.center_uv[0]:.1f}", f"{fit.center_uv[1]:.1f}",
            "" if fit.feature_height_mm is None else f"{fit.feature_height_mm*1e3:+.0f}",
            sigma_text(fit.center_sigma_mm), f"{100*fit.mismatch:.0f}", f"{fit.feature_coverage:.2f}",
            f"{fit.ring_coverage:.2f}", "; ".join(fit.warnings),
        ]
        for column, text in enumerate(values, start=1):
            item = QTableWidgetItem(text)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            table.setItem(row, column, item)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table
