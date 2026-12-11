"""Show where the saved source estimates agree or disagree on a face."""

from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE, MICRORADIANS_PER_MILLIRADIAN
from cloudet.gui.common.probability_marks import test_colour, test_probability_text
from cloudet.measure.source_comparison import Investigation, PhotoPointComparison, SIGNIFICANCE
from cloudet.measure.review_sources import ReviewSource


SOURCE_COLUMNS = ("source", "points", "position Δ", "±1σ", "tilt Δ", "±1σ", "p", "where to look")
INVESTIGATION_LABELS = {Investigation.REGISTER: "Its alignment → Register", Investigation.REGIONS: "Check the region",
                        Investigation.PHOTO_POINTS: "Check photo points", Investigation.PHOTO_ASSIGNMENTS: "Check assignments"}


def _numbers(value, *, signed=False, scale=MICROMETRES_PER_MILLIMETRE):
    if value is None:
        return "—"
    values = value if isinstance(value, (tuple, list)) else (value,)
    spec = "+.1f" if signed else ".1f"
    return " / ".join(format(part * scale, spec).replace("-", "−") for part in values)


def _probability_mark(item, probabilities, rules):
    tests = [(label, probability) for label, probability in probabilities if probability is not None]
    if tests:
        probability = min(value for _, value in tests)
        item.setText(test_probability_text(probability))
        item.setForeground(test_colour(rules.test_level(probability)))
        item.setToolTip("\n".join(f"{label}: p {value:.6g}" for label, value in tests))


@dataclass(frozen=True)
class _ReviewRow:
    source: ReviewSource | None
    name: str = ""
    point: PhotoPointComparison | None = None
    excluded: str | None = None

    @property
    def photo_name(self):
        return self.excluded if self.point is None else self.point.name

    @property
    def identity(self):
        if self.photo_name is not None:
            return "point", self.photo_name
        return "source", self.source.comparison.label

    def cells(self):
        if self.excluded is not None:
            return (f"    {self.excluded}", "", "—", "—", "—", "—", "—", "Excluded from the face fit")
        if self.point is not None:
            point = self.point
            note = "Check this photo point" if point.disagrees else ""
            return (f"    {point.name}", "", _numbers(point.difference_mm, signed=True), _numbers(point.sigma_mm),
                    "—", "—", "—", note)
        result = self.source.comparison
        advice = INVESTIGATION_LABELS.get(self.source.investigation, self.source.advice)
        return (self.name, str(len(result.points)) if self.source.scan is None else "—",
                _numbers(result.difference_mm, signed=True), _numbers(result.sigma_mm),
                _numbers(result.tilt_mrad, signed=True, scale=MICRORADIANS_PER_MILLIRADIAN),
                _numbers(result.tilt_sigma_mrad, scale=MICRORADIANS_PER_MILLIRADIAN), "—", advice)

    def probabilities(self):
        if self.excluded is not None:
            return ()
        if self.point is not None:
            return (("position", self.point.p),)
        result = self.source.comparison
        return (("position", result.position_p), ("tilt", result.tilt_p))


def _review_rows(sources, excluded):
    photo = None
    counts = Counter(source.scan for source in sources)
    indices = Counter()
    for source in sources:
        name = source.scan or source.comparison.label
        if counts[source.scan] > 1:
            indices[name] += 1
            name = f"{name} · {indices[name]}"
        yield _ReviewRow(source, name)
        for point in source.comparison.points:
            yield _ReviewRow(source, point=point)
        if source.scan is None:
            photo = source
    for name in excluded:
        yield _ReviewRow(photo, excluded=name)


class FaceReview(QWidget):
    """Compare face sources and keep the actions specific to the selected row."""

    selection_changed = Signal(object, object)
    open_scan = Signal(str)
    set_photo_use = Signal(str, bool)

    def __init__(self):
        super().__init__()
        self.rows = ()
        self._face = None
        self._chosen_row = None
        self.can_edit = False
        layout = QVBoxLayout(self)
        self.heading = QLabel("Choose a face in Objects.")
        self.heading.setTextFormat(Qt.PlainText)
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.table = self._make_table()
        layout.addWidget(self.table, 1)
        actions = QHBoxLayout()
        self.scan_button = QPushButton("Open scan in Register")
        self.scan_button.clicked.connect(self._visit_scan)
        actions.addWidget(self.scan_button)
        self.photo_button = QPushButton("Exclude from face")
        self.photo_button.clicked.connect(self._change_photo_use)
        actions.addWidget(self.photo_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.present("", (), (), rules=None, can_edit=False)

    def _make_table(self):
        table = QTableWidget(0, len(SOURCE_COLUMNS))
        table.setHorizontalHeaderLabels(SOURCE_COLUMNS)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        # The advice remains readable on hover even in a narrow window.
        header.setSectionResizeMode(len(SOURCE_COLUMNS) - 1, QHeaderView.Stretch)
        table.horizontalHeaderItem(2).setToolTip("Signed distance along the fitted face's chart normal.")
        table.horizontalHeaderItem(4).setToolTip("Change of slope along the face's u and v axes.")
        table.currentCellChanged.connect(self._selection_changed)
        return table

    def present(self, title, sources, excluded, *, rules, can_edit, face_id=None):
        """Show only results belonging to the currently selected face."""
        if face_id != self._face:
            self._face, self._chosen_row = face_id, None
        self.rows = tuple(_review_rows(sources, excluded))
        self.can_edit = can_edit
        if rules is not None:
            self.table.horizontalHeaderItem(6).setToolTip(
                f"Smaller of the position and tilt p values. Source review uses p < {SIGNIFICANCE:g}. "
                f"Colours follow the project: red below {rules.strong_p:g}, orange below {rules.suspect_p:g}."
            )
        if title:
            message = "each source against the combined plane" if sources else "no saved source comparisons"
            units = " · µm along the face normal, µrad along u / v" if sources else ""
            self.heading.setText(f"{title} · {message}{units}")
        else:
            self.heading.setText("Choose a face in Objects.")
        previous = self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(self.rows))
        self.table.setCurrentCell(-1, -1)
        for index, row in enumerate(self.rows):
            for column, content in enumerate(row.cells()):
                item = QTableWidgetItem(content)
                if 1 <= column <= 6:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setToolTip(content if content != "—" else "")
                self.table.setItem(index, column, item)
            if row.source is not None and row.photo_name is None:
                self.table.item(index, 0).setToolTip(row.source.comparison.label)
                self.table.item(index, 7).setToolTip(row.source.advice)
            _probability_mark(self.table.item(index, 6), row.probabilities(), rules)
        selected = next((index for index, row in enumerate(self.rows) if row.identity == self._chosen_row), None)
        if selected is not None:
            self.table.selectRow(selected)
        elif self.rows:
            self._chosen_row = None
        self.table.blockSignals(previous)
        self.table.setVisible(bool(self.rows))
        self._publish_selection()

    def set_scan_counts(self, counts):
        """Show how many input points backed each scan source."""
        for index, row in enumerate(self.rows):
            source = row.source
            if source is not None and source.index in counts:
                self.table.item(index, 1).setText(f"{counts[source.index]:,}")

    def _selected(self):
        index = self.table.currentRow()
        return self.rows[index] if 0 <= index < len(self.rows) else None

    def highlighted(self):
        """Return the current source row and selected photo point, if any."""
        row = self._selected()
        return (row.source, row.photo_name) if row is not None else (None, None)

    def _selection_changed(self, *_):
        row = self._selected()
        self._chosen_row = None if row is None else row.identity
        self._publish_selection()

    def _publish_selection(self):
        row = self._selected()
        source, point = self.highlighted()
        scan = None if source is None else source.scan
        self.scan_button.setVisible(scan is not None)
        if scan is not None:
            self.scan_button.setText(f"Open {scan} in Register")
        self.photo_button.setVisible(point is not None)
        self.photo_button.setEnabled(self.can_edit)
        if point is not None:
            self.photo_button.setText("Include in face" if row.excluded is not None else "Exclude from face")
        self.selection_changed.emit(source, point)

    def _visit_scan(self):
        source, _ = self.highlighted()
        if source is not None and source.scan is not None:
            self.open_scan.emit(source.scan)

    def _change_photo_use(self):
        row = self._selected()
        if row is not None and row.photo_name is not None:
            self.set_photo_use.emit(row.photo_name, row.excluded is not None)
