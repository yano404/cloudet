"""Present a set of detected marker candidates for review."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from cloudet.gui.mark.marker_quality import sigma_text


class MarkerReview(QDialog):
    """Review the candidates and explain when their detection inputs have changed."""

    INSTRUCTIONS = (
        "Checked candidates are fitted again before saving. If a fit fails, its circle is not saved; "
        "the status line gives the reason. Candidates without warnings are pre-checked. "
        "Select a row to highlight it on the map."
    )

    def __init__(self, parent, candidates, highlight, accept):
        super().__init__(parent)
        candidates = tuple(candidates)
        self.setWindowTitle("Circular feature candidates")
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        layout = QVBoxLayout(self)
        self.notice = QLabel(self.INSTRUCTIONS)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        table = _table(self, candidates)
        layout.addWidget(table)

        def selection_changed():
            rows = table.selectionModel().selectedRows()
            highlight(rows[0].row() if rows else None)

        def accept_checked():
            checked = [fit for row, fit in enumerate(candidates) if table.item(row, 0).checkState() == Qt.Checked]
            accept(self, checked)

        table.itemSelectionChanged.connect(selection_changed)
        buttons = QHBoxLayout()
        accept_button = QPushButton("Accept checked")
        accept_button.setObjectName("primaryBtn")
        reject_button = QPushButton("Reject all")
        reject_button.setObjectName("secondaryBtn")
        buttons.addStretch(1)
        buttons.addWidget(reject_button)
        buttons.addWidget(accept_button)
        layout.addLayout(buttons)
        accept_button.clicked.connect(accept_checked)
        reject_button.clicked.connect(self.close)
        self.resize(820, 360)

    def set_current(self, current):
        """Explain whether these candidates still match their detection inputs."""
        text = self.INSTRUCTIONS if current else "The detection inputs changed. Run Detect on face again."
        if self.notice.text() != text:
            self.notice.setText(text)


def _table(dialog, candidates):
    columns = ["", "#", "u", "v", "h µm", "σ µm", "mis %", "cov", "ring", "warnings"]
    table = QTableWidget(len(candidates), len(columns), dialog)
    table.setHorizontalHeaderLabels(columns)
    tips = {
        "h µm": "Height of the circular feature above the fitted face.",
        "σ µm": "Estimated uncertainty of the feature centre.",
        "mis %": "Percentage of sampled points whose inside or outside classification disagrees with the fit.",
        "cov": "Fraction of the expected interior covered by feature points.",
        "ring": "Fraction of the rim covered by measured points.",
    }
    for column, name in enumerate(columns):
        if name in tips:
            table.horizontalHeaderItem(column).setToolTip(tips[name])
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
