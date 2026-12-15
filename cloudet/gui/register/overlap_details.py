"""Display the selected overlap's diagnostics and available Review faces."""

from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QHeaderView, QLabel, QStyle, QVBoxLayout, QWidget

from cloudet.gui.common.cards import InformationCard
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, report_table
from cloudet.gui.project_selection import OverlapKey


class OverlapDetails(QWidget):
    """Keep the overlap's single use decision next to its face table."""

    def __init__(self, window, choose_face):
        super().__init__()
        self.window = window
        self.choose_face = choose_face
        self._change_use = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        card = InformationCard(margins=(8, 6, 8, 6))
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.use = QCheckBox("use in Adjust")
        self.use.setToolTip("Use this overlap in the next Adjust. Its reason can be edited in Observations.")
        self.use.toggled.connect(self._use_changed)
        card.layout().addWidget(self.summary)
        card.layout().addWidget(self.use)
        layout.addWidget(card)
        self.table = report_table(("face", "direction", "points", "diff ·\nsolution", "ICP\nonly"), header_help={
            0: "Choose a face to open Review.",
            1: "Direction in the registered axes.",
            2: "Share of the ICP's points.",
            3: "Difference over the ICP's points when placed by the solution.",
            4: "Difference over the ICP's points when placed by this overlap alone.",
        })
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.selectionModel().selectionChanged.connect(self._face_chosen)
        layout.addWidget(self.table, stretch=1)
        layout.addStretch()

    def show_summary(self, text, tooltip, check):
        """Show the diagnostics and the overlap-wide decision."""
        self.summary.setText(text)
        self.summary.setToolTip(tooltip)
        self.use.setVisible(check is not None)
        self.use.setEnabled(not self.window.files.read_only)
        self._change_use = None if check is None else check[1]
        with QSignalBlocker(self.use):
            self.use.setChecked(check is not None and bool(check[0]))

    def show_faces(self, rows, selected=None):
        """Display all named faces and keep the active row when values arrive."""
        selection = self.table.selectionModel()
        with QSignalBlocker(selection):
            self.table.records.present_records(tuple(self._overlap_face_row(index, row) for index, row in enumerate(rows)))
            self.select_review_row(selected)
        self.table.setVisible(bool(rows))
        header_height = self.table.horizontalHeader().sizeHint().height()
        row_height = self.table.verticalHeader().defaultSectionSize()
        scroll_height = self.table.style().pixelMetric(QStyle.PM_ScrollBarExtent)
        self.table.setMaximumHeight(header_height + len(rows) * row_height + 2 * self.table.frameWidth()
                                    + scroll_height)

    @staticmethod
    def _overlap_face_row(index, row):
        heading, direction, points, joint, independent, colour, tooltip = row
        return RecordRow(index, (RecordCell(heading, colour=QColor(colour)), RecordCell(direction, tooltip),
                                 RecordCell(points), RecordCell(joint), RecordCell(independent)))

    def select_review_row(self, index):
        """Select in the table without starting a second Review request."""
        with QSignalBlocker(self.table.selectionModel()):
            if index is None:
                self.table.clearSelection()
            else:
                self.table.selectRow(index)

    def _use_changed(self, use):
        if self._change_use is not None:
            self.window.guard(lambda: self._change_use(use))

    def _face_chosen(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.table.records.presenting:
            return
        index = rows[0].data(KEY_ROLE)
        overlap = self.window.project_state.selection.first(OverlapKey)
        if overlap is None or overlap.face != index:
            self.window.guard(lambda: self.choose_face(index))
