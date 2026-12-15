"""Present the sticker export preview and the other observed markers."""

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView

from cloudet.gui.common.record_items import (
    KEY_ROLE, UNCERTAINTY_HEADING, RecordCell, RecordRow, RecordTable, RecordTableModel, RowFilter, numbered_records,
)

from cloudet.gui.mark.marker_quality import sigma_text


_CENTRE_UNCERTAINTY = f"{UNCERTAINTY_HEADING} (µm)"
MARKER_COLUMNS = ("Class", "Scan", "Name", "Export as", "Scans", "Use", "x", "y", "z", "dot h µm", "dot n",
                  "print h µm", _CENTRE_UNCERTAINTY, "mis %", "res n µm", "res t µm", "|res| µm", "Status", "Note")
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
        tip = f"{marker.scan} {marker.name} ({marker.kind})"
    coordinates = ("", "", "") if marker.xyz is None else tuple(f"{value:.2f}" for value in marker.xyz)
    return tip, (
        marker.kind, marker.scan, name, export, scans, "yes" if marker.use else "no", *coordinates, *sticker_cells,
        _micrometres(marker.residual_normal_mm, "{:+.0f}"),
        _micrometres(marker.residual_tangent_mm, "{:.0f}"),
        _micrometres(marker.residual_mm, "{:.0f}"), status, marker.note,
    )


def _marker_identity(observation):
    if observation.sticker is not None:
        return observation.kind, observation.sticker.circle_key
    return observation.kind, observation.scan, observation.name


def _marker_record(identity, observation):
    tip, displayed = _row_cells(observation)
    sticker = observation.sticker
    coordinates = observation.xyz or (None, None, None)
    values = {
        "Scans": observation.n_scans, "Use": observation.use,
        **dict(zip(("x", "y", "z"), coordinates)),
        "res n µm": observation.residual_normal_mm, "res t µm": observation.residual_tangent_mm,
        "|res| µm": observation.residual_mm,
    }
    if sticker is not None:
        values.update({"dot h µm": sticker.dot_height_mm, "dot n": sticker.dot_n,
                       "print h µm": sticker.height_mm, _CENTRE_UNCERTAINTY: sticker.sigma_mm, "mis %": sticker.mismatch})
    colour = None if observation.use else QColor(140, 140, 140)
    cells = tuple(RecordCell(text, tip, sort_value=values.get(column), colour=colour)
                  for column, text in zip(MARKER_COLUMNS, displayed))
    return RecordRow(identity, cells, observation)


class MarkerObservations(RecordTable):
    """Present marker records and filter them by kind or measuring scan."""

    def __init__(self, *, on_open, tooltip):
        self.kind = ALL_CLASSES
        self.scan = None
        help_text = {MARKER_COLUMNS.index(_CENTRE_UNCERTAINTY): "1σ standard uncertainty of the measured sticker centre."}
        super().__init__(RecordTableModel(MARKER_COLUMNS, header_help=help_text),
                         sortable=True, proxy=RowFilter(self._includes_marker))
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.setToolTip(tooltip)
        self.doubleClicked.connect(lambda index: on_open(self.record_at(index)))

    def set_observations(self, rows, classes):
        """Update the available marker records and the kinds that can be selected."""
        filters = [ALL_CLASSES, *sorted({row.kind for row in rows})]
        if filters != [classes.itemText(index) for index in range(classes.count())]:
            previous = classes.currentText() or ALL_CLASSES
            classes.clear()
            classes.addItems(filters)
            classes.setCurrentText(previous if previous in filters else ALL_CLASSES)
        self.records.present_records(_marker_record(identity, row) for identity, row in numbered_records(rows, _marker_identity))

    def show_kind(self, kind):
        """Filter the stored rows by class."""
        if kind and kind != self.kind:
            self.kind = kind
            self.proxy.refresh_filter()

    def show_scan(self, scan):
        """Keep only one scan visible, or all if requested."""
        if scan != self.scan:
            self.scan = scan
            self.proxy.refresh_filter()

    def _includes_marker(self, index):
        marker = index.model().payload_for_record(index.data(KEY_ROLE))
        return ((self.kind == ALL_CLASSES or marker.kind == self.kind)
                and (self.scan is None or marker.scan == self.scan))
