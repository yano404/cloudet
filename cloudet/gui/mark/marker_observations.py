"""Present the sticker export preview and the other observed markers."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem

from cloudet.gui.mark.marker_quality import sigma_text


MARKER_COLUMNS = ("Class", "Scan", "Name", "Export as", "Scans", "Use", "x", "y", "z", "dot h µm", "dot n",
                  "print h µm", "σ µm", "mis %", "res n µm", "res t µm", "|res| µm", "Status", "Note")
ALL_CLASSES = "All"


def _format(value, pattern):
    return "" if value is None else pattern.format(value)


def _micrometres(value, pattern):
    return "" if value is None else pattern.format(value * 1e3)


def _row_cells(marker):
    sticker = marker.sticker
    if sticker is not None:
        status = sticker.status or ""
        if sticker.warnings:
            status = f"{status}: " + "; ".join(sticker.warnings)
        name = (sticker.name or "") + (" (auto)" if sticker.name_auto else "")
        sticker_cells = (
            _micrometres(sticker.dot_height_mm, "{:+.0f}"), _format(sticker.dot_n, "{:d}"),
            _micrometres(sticker.height_mm, "{:+.0f}"), sigma_text(sticker.sigma_mm),
            _format(None if sticker.mismatch is None else sticker.mismatch * 100, "{:.0f}"),
        )
        export = sticker.export_name or ("—" if not sticker.used else "")
        scans = str(marker.n_scans) if sticker.used else ""
        tip = f"{sticker.scan} {sticker.source}"
    else:
        status, name, sticker_cells, export, scans = "", marker.name, ("",) * 5, "", str(marker.n_scans)
        tip = f"{marker.scan} {marker.name} ({marker.kind}, markers.json)"
    coordinates = ("", "", "") if marker.xyz is None else tuple(f"{value:.2f}" for value in marker.xyz)
    return tip, (
        marker.kind, marker.scan, name, export, scans, "yes" if marker.use else "no", *coordinates, *sticker_cells,
        _micrometres(marker.residual_normal_mm, "{:+.0f}"),
        _micrometres(marker.residual_tangent_mm, "{:.0f}"),
        _micrometres(marker.residual_mm, "{:.0f}"), status, marker.note,
    )


class MarkerObservations(QTableWidget):
    """A read-only table whose rows keep the identity of the displayed observations."""

    def __init__(self, *, on_open, tooltip):
        super().__init__(0, len(MARKER_COLUMNS))
        self.setHorizontalHeaderLabels(list(MARKER_COLUMNS))
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setSortingEnabled(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.setToolTip(tooltip)
        self.cellDoubleClicked.connect(lambda row, _column: on_open(row))

    def set_observations(self, rows, classes):
        """Show matching rows and update the available marker classes."""
        filters = [ALL_CLASSES, *sorted({row.kind for row in rows})]
        if filters != [classes.itemText(index) for index in range(classes.count())]:
            previous = classes.currentText() or ALL_CLASSES
            with QSignalBlocker(classes):
                classes.clear()
                classes.addItems(filters)
                classes.setCurrentText(previous if previous in filters else ALL_CLASSES)
        current = classes.currentText()
        visible = [row for row in rows if current == ALL_CLASSES or row.kind == current]
        self._fill(visible)

    def _fill(self, rows):
        header = self.horizontalHeader()
        # Measure column widths once after the refill rather than for every cell.
        header.setSectionResizeMode(QHeaderView.Interactive)
        self.setUpdatesEnabled(False)
        try:
            self.setSortingEnabled(False)
            self.setRowCount(len(rows))
            for index, row in enumerate(rows):
                tip, cells = _row_cells(row)
                for column, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    item.setToolTip(tip)
                    if column == 0:
                        item.setData(Qt.UserRole, row)
                    if not row.use:
                        item.setForeground(QBrush(QColor(140, 140, 140)))
                    self.setItem(index, column, item)
        finally:
            self.setSortingEnabled(True)
            header.setSectionResizeMode(QHeaderView.ResizeToContents)
            self.setUpdatesEnabled(True)

    def show_scan(self, scan):
        """Keep only one scan's observations visible, or all if requested."""
        column = MARKER_COLUMNS.index("Scan")
        for index in range(self.rowCount()):
            item = self.item(index, column)
            self.setRowHidden(index, scan is not None and (item is None or item.text() != scan))
