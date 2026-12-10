"""The estimated shifts in the displayed registration solution."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.register.probability_marks import test_colour, test_probability_text

__all__ = ["ConeShiftCard"]


class _Number(QTableWidgetItem):
    def __init__(self, value, *, signed=False, text=None):
        if text is None:
            if value is None:
                text = "—"
            else:
                text = (f"{value:+.0f}" if signed else f"{value:.0f}").replace("-", "−")
        super().__init__(text)
        self.value = float("inf") if value is None else value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        return self.value < other.value


class ConeShiftCard(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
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
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["position", "shift µm", "x", "y", "z", "±1σ µm", "p"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setMinimumSectionSize(22)
        self.table.setSortingEnabled(True)
        self.table.sortItems(1, Qt.DescendingOrder)
        detail.addWidget(self.table)
        layout.addWidget(self.details)
        self.toggle.toggled.connect(self._show_table)
        self._show_table(False)
        self._estimates = None

    def _show_table(self, expanded):
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.details.setVisible(expanded)

    def fill(self, doc, rules):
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
        table.horizontalHeaderItem(6).setToolTip(
            "Is the shift real? The chance of a shift this large or larger if the true shift were 0 "
            "(χ², 3 degrees of freedom).\n"
            f"Red: p < {rules.strong_p:g}. Orange: {rules.strong_p:g} ≤ p < {rules.suspect_p:g}. "
            f"Grey: within the error (p ≥ {rules.suspect_p:g})."
        )
        table.setSortingEnabled(False)
        table.setRowCount(len(estimates))
        for row, estimate in enumerate(estimates.values()):
            p = estimate["p"]
            sigma = estimate["direction_sigma_mm"]
            status = _Number(p, text=test_probability_text(p))
            status.setForeground(QBrush(test_colour(rules.test_level(p))))
            cells = [QTableWidgetItem(estimate["position"]), _Number(estimate["magnitude_mm"] * 1000),
                     *(_Number(v * 1000, signed=True) for v in estimate["b_mm"]),
                     _Number(None if sigma is None else sigma * 1000), status]
            for column, item in enumerate(cells):
                table.setItem(row, column, item)
        table.setSortingEnabled(True)
        header = table.horizontalHeader()
        table.setFixedHeight(header.sizeHint().height() + min(4, len(estimates)) *
                             table.verticalHeader().defaultSectionSize() + table.frameWidth() * 2 +
                             self.style().pixelMetric(QStyle.PM_ScrollBarExtent))
