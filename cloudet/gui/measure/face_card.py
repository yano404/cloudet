"""Present the saved face's uncertainty and source warnings."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QPushButton

from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.cards import InformationCard, make_collapsible_card
from cloudet.gui.common.record_items import SURVEY_UNCERTAINTY_HELP, UNCERTAINTY_HEADING
from cloudet.gui.common.notices import Notice
from cloudet.measure.source_comparison import SIGNIFICANCE

FACE_ROWS = (
    ("combined", "combined"),
    ("connection", "connection"),
    ("fit", "fit (residuals)"),
    ("photogrammetry", "photogrammetry"),
    ("assumed_error", "assumed error"),
)


class FaceCard(InformationCard):
    """The selected face's height and two tangent tilt uncertainties."""

    def __init__(self):
        super().__init__()
        layout = self.layout()
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        self.title.setTextFormat(Qt.PlainText)
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.details, details_layout = make_collapsible_card(UNCERTAINTY_HEADING.capitalize(), expanded=False)
        self.details.setToolTip(SURVEY_UNCERTAINTY_HELP)
        layout.addWidget(self.details)
        self.table = QFrame()
        grid = QGridLayout(self.table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.addWidget(QLabel("component"), 0, 0)
        grid.addWidget(QLabel("position\n(µm)"), 0, 1, Qt.AlignRight)
        grid.addWidget(QLabel("tilt u / v\n(µrad)"), 0, 2, Qt.AlignRight)
        self.values = {}
        for row, (component, label) in enumerate(FACE_ROWS, 1):
            height, tilt = QLabel(), QLabel()
            tilt.setWordWrap(True)
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(height, row, 1, Qt.AlignRight)
            grid.addWidget(tilt, row, 2, Qt.AlignRight)
            self.values[component] = height, tilt
        details_layout.addWidget(self.table)
        self.warning = Notice()
        details_layout.addWidget(self.warning)
        self.review = QPushButton("Review")
        self.assume = QPushButton("Assume an error…")
        details_layout.addLayout(ActionRow((self.review, self.assume), alignment=Qt.AlignLeft))
        self.hide()

    def present(self, title, face, *, can_edit, sources="", excluded=(), disagreeing=(),
                unavailable="No fit for this face in the solution shown.", retained=False):
        """Display a validated saved result, waiting for a fit when unavailable."""
        self.title.setText(title)
        self.show()
        self.table.setVisible(face is not None)
        self.review.setEnabled(face is not None and bool(face.sources) and not retained)
        self.table.setEnabled(not retained)
        self.assume.setEnabled(can_edit)
        lines = [sources] if sources else []
        if excluded:
            lines.append(f"Excluded: {', '.join(excluded)}")
        if face is None:
            self.summary.setText("\n".join((*lines, unavailable)))
            self.warning.setText(unavailable)
            self.warning.hide()
            self.summary.setToolTip(unavailable)
            return
        self._set_errors(face)
        errors = face.standard_errors("combined")
        if errors is not None:
            lines.append(f"position 1σ {errors[0]:.0f} µm · tilt u / v {errors[1]:.0f} / {errors[2]:.0f} µrad")
        if retained:
            lines.append("Previous solution · recalculating")
        self.summary.setText("\n".join(lines))
        warnings = ("Previous solution · recalculating",) if retained else face.warnings
        if disagreeing:
            warnings += (f"⚠ Sources disagree (p < {SIGNIFICANCE:g}): " + ", ".join(disagreeing),)
        if len(face.sources) == 1:
            warnings += ("Tilt not checked against another source.",)
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        self.summary.setToolTip(self.warning.text())

    def _set_errors(self, face):
        for component, (height, tilt) in self.values.items():
            errors = face.standard_errors(component)
            if component == "assumed_error" and face.assumed_error_mm is None:
                position, orientation = "none", "none"
            elif errors is None:
                position, orientation = "—", "—"
            else:
                position = f"{errors[0]:.3f}"
                orientation = f"{errors[1]:.3f} / {errors[2]:.3f}"
            height.setText(position)
            tilt.setText(orientation)
