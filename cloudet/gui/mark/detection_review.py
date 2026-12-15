"""Present a set of detected marker candidates for review."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QVBoxLayout,
)

from cloudet.gui.mark.marker_quality import sigma_text
from cloudet.gui.common.record_items import KEY_ROLE, UNCERTAINTY_HEADING, RecordCell, RecordRow, report_table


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
        table = _candidate_table(candidates)
        layout.addWidget(table)

        def selection_changed():
            rows = table.selectionModel().selectedRows()
            highlight(rows[0].data(KEY_ROLE) if rows else None)

        def accept_checked():
            checked = [row.payload for row in table.records.current_records() if row.cells[0].checked]
            accept(self, checked)

        table.selectionModel().selectionChanged.connect(selection_changed)
        buttons = QHBoxLayout()
        accept_button = QPushButton("Accept checked")
        reject_button = QPushButton("Reject all")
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


def _candidate_table(candidates):
    uncertainty = f"{UNCERTAINTY_HEADING} (µm)"
    columns = ["", "#", "u", "v", "h µm", uncertainty, "mis %", "cov", "ring", "warnings"]
    tips = {
        "h µm": "Height of the circular feature above the fitted face.",
        uncertainty: "1σ standard uncertainty of the feature centre in the scan's own frame.",
        "mis %": "Percentage of sampled points whose inside or outside classification disagrees with the fit.",
        "cov": "Fraction of the expected interior covered by feature points.",
        "ring": "Fraction of the rim covered by measured points.",
    }
    table = report_table(columns, header_help={index: tips[name] for index, name in enumerate(columns) if name in tips},
                         stretch_last=True)
    table.records.edited.connect(table.records.adopt_draft_edit)
    rows = []
    for row, fit in enumerate(candidates):
        values = [
            str(row + 1), f"{fit.center_uv[0]:.1f}", f"{fit.center_uv[1]:.1f}",
            "" if fit.feature_height_mm is None else f"{fit.feature_height_mm*1e3:+.0f}",
            sigma_text(fit.center_sigma_mm), f"{100*fit.mismatch:.0f}", f"{fit.feature_coverage:.2f}",
            f"{fit.ring_coverage:.2f}", "; ".join(fit.warnings),
        ]
        cells = (RecordCell(checked=fit.ok), *(RecordCell(value) for value in values))
        rows.append(RecordRow(row, cells, fit))
    table.records.present_records(rows)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table
