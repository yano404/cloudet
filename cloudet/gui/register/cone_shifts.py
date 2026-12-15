"""The estimated shifts in the displayed registration solution."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.cards import InformationCard
from cloudet.gui.common.record_items import UNCERTAINTY_HEADING, RecordCell, RecordRow, report_table
from cloudet.gui.common.status_marks import probability_mark

__all__ = ["ConeShiftCard"]


def _shift_number(value, *, signed=False, text=None, colour=None):
    if text is None:
        text = "—" if value is None else (f"{value:+.0f}" if signed else f"{value:.0f}").replace("-", "−")
    return RecordCell(text, sort_value=float("inf") if value is None else value,
                      alignment=Qt.AlignRight | Qt.AlignVCenter, colour=colour)


class ConeShiftCard(InformationCard):
    def __init__(self):
        super().__init__(margins=(6, 6, 6, 6))
        layout = self.layout()
        layout.setSpacing(3)
        layout.addWidget(QLabel("<b>CONE SHIFTS</b>"))
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.toggle = QToolButton()
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setText("table")
        self.toggle.setCheckable(True)
        self.toggle.setAutoRaise(True)
        layout.addWidget(self.toggle, alignment=Qt.AlignLeft)

        self.details = QWidget()
        detail = QVBoxLayout(self.details)
        detail.setContentsMargins(0, 0, 0, 0)
        axes = QLabel("µm · in each scan's own axes (as exported)")
        axes.setWordWrap(True)
        detail.addWidget(axes)
        self.table = report_table(("position", "shift µm", "x", "y", "z", UNCERTAINTY_HEADING, "p"), sortable=True,
                                  header_help={5: "1σ standard uncertainty along the shift direction, in µm."})
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setMinimumSectionSize(22)
        self.table.sortByColumn(1, Qt.DescendingOrder)
        detail.addWidget(self.table)
        layout.addWidget(self.details)
        self.toggle.toggled.connect(self._show_table)
        self._show_table(False)
        self._estimates = None

    def _show_table(self, expanded):
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.details.setVisible(expanded)

    def fill(self, doc, rules):
        """Present this solution's cone shifts using the project's test thresholds."""
        estimates = doc.get("cone_shifts") or {}
        self.setVisible(bool(estimates))
        if not estimates:
            self.toggle.setChecked(False)
            self._estimates = None
            return
        if estimates is not self._estimates:
            self.toggle.setChecked(False)
        self._estimates = estimates
        bindings = doc.get("device_positions") or {}
        scans = (doc.get("scans") or {}).keys() | bindings.keys() | estimates.keys()
        positions = {bindings.get(scan, scan) for scan in scans}
        largest = max(estimates.values(), key=lambda b: b["magnitude_mm"])
        self.summary.setText(f"Cones shifted at {len(estimates)} of {len(positions)} positions — "
                             f"up to {largest['magnitude_mm'] * 1000:.0f} µm ({largest['position']})")

        table = self.table
        table.records.describe_column(6, "p", tooltip=
            "Is the shift real? The chance of a shift this large or larger if the true shift were 0 "
            "(χ², 3 degrees of freedom).\n"
            f"Red: p < {rules.strong_p:g}. Orange: {rules.strong_p:g} ≤ p < {rules.suspect_p:g}. "
            f"Grey: within the error (p ≥ {rules.suspect_p:g})."
        )
        records = []
        for identity, estimate in estimates.items():
            probability = estimate["p"]
            sigma = estimate["direction_sigma_mm"]
            mark = probability_mark(probability, rules.test_level(probability))
            cells = (RecordCell(estimate["position"]), _shift_number(estimate["magnitude_mm"] * 1000),
                     *(_shift_number(value * 1000, signed=True) for value in estimate["b_mm"]),
                     _shift_number(None if sigma is None else sigma * 1000),
                     _shift_number(probability, text=mark.text, colour=mark.colour))
            records.append(RecordRow(identity, cells))
        table.records.present_records(records)
        header = table.horizontalHeader()
        table.setFixedHeight(header.sizeHint().height() + min(4, len(estimates)) *
                             table.verticalHeader().defaultSectionSize() + table.frameWidth() * 2 +
                             self.style().pixelMetric(QStyle.PM_ScrollBarExtent))
