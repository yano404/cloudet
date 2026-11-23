"""Dialog to enter marker observations by hand (contact-probe cones, …).

It edits every observation of ``registration/markers.json`` that is not a
sticker (stickers come from the fitted circles) as one table: type rows,
paste rows copied from a spreadsheet, or read a CSV / TSV file. Coordinates
are in the frame of that scan's point cloud file, as for every observation.

Save hands the rows to ``on_save(observations) -> bool``; the dialog closes
only when it returns True (the caller checks and writes, see
:func:`cloudet.registration.multiscan.write_manual_markers`). ``on_save``
only checks and writes: anything after a write (redrawing) belongs after
the dialog closes, so a failure there cannot leave a saved dialog open.
"""

from __future__ import annotations

import traceback
from dataclasses import replace
from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from cloudet.registration.markers import COLUMN_ORDER, DEFAULT_CLASS, Observation, parse_markers_text, read_markers_csv

COLUMNS = ("Scan", "Marker", "x", "y", "z", "Use", "σ mm", "Class", "Note")
_SCAN, _MARKER, _X, _Y, _Z, _USE, _SIGMA, _CLASS, _NOTE = range(len(COLUMNS))


class ManualMarkersDialog(QDialog):
    def __init__(self, parent, scan_ids: Sequence[str], observations: Sequence[Observation],
                 on_save: Callable[[list[Observation]], bool]):
        super().__init__(parent)
        self.setWindowTitle("Markers entered by hand")
        self.resize(820, 480)
        self._on_save = on_save
        lay = QVBoxLayout(self)
        hint = QLabel(
            "Marker observations measured outside the point clouds (e.g. a contact probe in a "
            "cone), in the frame of that scan's point cloud file. Scans: "
            + (", ".join(scan_ids) or "none")
            + f". Paste rows ({', '.join(COLUMN_ORDER[:5])}[, {', '.join(COLUMN_ORDER[5:])}], or with a "
            "header row naming the columns) from a spreadsheet with Paste or Cmd/Ctrl+V. "
            "Stickers come from the fitted circles."
        )
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        lay.addWidget(hint)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, stretch=1)
        QShortcut(QKeySequence.Paste, self.table, self._paste_clipboard, context=Qt.WidgetShortcut)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b00020;")
        lay.addWidget(self.error_label)

        row = QHBoxLayout()
        for text, slot in (
            ("Add row", self.add_row),
            ("Delete rows", self.delete_selected_rows),
            ("Paste", self._paste_clipboard),
            ("Read CSV…", self._read_csv),
        ):
            b = QPushButton(text)
            b.setObjectName("secondaryBtn")
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setObjectName("secondaryBtn")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        save = QPushButton("Save")
        save.setObjectName("primaryBtn")
        save.clicked.connect(self.save)
        row.addWidget(save)
        lay.addLayout(row)

        self.append_observations(observations)

    # --- rows ------------------------------------------------------------

    def add_row(self, obs: Observation | None = None) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        values = ("",) * len(COLUMNS) if obs is None else (
            obs.scan, obs.marker, *(repr(float(v)) for v in obs.xyz), "",
            "" if obs.sigma_mm is None else repr(float(obs.sigma_mm)), obs.kind, obs.note,
        )
        for j, text in enumerate(values):
            item = QTableWidgetItem(text)
            if j == _USE:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if obs is None or obs.use else Qt.Unchecked)
            self.table.setItem(r, j, item)
        # Fields the table does not show (normal, offset_mm, …) ride with the
        # row, so saving an unchanged row gives back the same observation.
        self.table.item(r, _SCAN).setData(Qt.UserRole, obs)
        if obs is None:
            self.table.item(r, _CLASS).setText(DEFAULT_CLASS)

    def append_observations(self, observations: Sequence[Observation]) -> None:
        for o in observations:
            self.add_row(o)
        self.table.resizeColumnsToContents()

    def delete_selected_rows(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)

    def paste_text(self, text: str) -> None:
        """Append the rows of ``text`` (spreadsheet / CSV); a bad row names itself."""
        try:
            self.append_observations(parse_markers_text(text))
            self.error_label.setText("")
        except ValueError as e:
            self.error_label.setText(f"Paste: {e}")

    def _paste_clipboard(self) -> None:
        self.paste_text(QApplication.clipboard().text())

    def _read_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Read markers", "", "CSV / TSV (*.csv *.tsv *.txt);;All files (*)")
        if not path:
            return
        try:
            self.append_observations(read_markers_csv(path))
            self.error_label.setText("")
        except ValueError as e:
            self.error_label.setText(str(e))

    # --- result ------------------------------------------------------------

    def observations(self) -> list[Observation]:
        """The table as observations; empty rows are skipped. ValueError names the row."""
        out = []
        for r in range(self.table.rowCount()):
            cell = [(self.table.item(r, j).text().strip() if self.table.item(r, j) else "") for j in range(len(COLUMNS))]
            if not any(cell[j] for j in (_SCAN, _MARKER, _X, _Y, _Z, _SIGMA, _NOTE)):
                continue
            try:
                xyz = tuple(float(cell[j]) for j in (_X, _Y, _Z))
                sigma = float(cell[_SIGMA]) if cell[_SIGMA] else None
                use_item = self.table.item(r, _USE)
                shown = dict(
                    scan=cell[_SCAN], marker=cell[_MARKER], xyz=xyz,
                    use=use_item is None or use_item.checkState() == Qt.Checked,
                    sigma_mm=sigma, note=cell[_NOTE], kind=cell[_CLASS] or DEFAULT_CLASS,
                )
                base = self.table.item(r, _SCAN).data(Qt.UserRole) if self.table.item(r, _SCAN) else None
                out.append(replace(base, **shown) if isinstance(base, Observation) else Observation(**shown))
            except ValueError as e:
                raise ValueError(f"row {r + 1}: {e}") from None
        return out

    def save(self) -> None:
        try:
            obs = self.observations()
        except ValueError as e:
            self.error_label.setText(str(e))
            return
        # The dialog's own event loop: an exception here would reach no
        # _guard, so it is shown here and the dialog stays open, unsaved.
        try:
            saved = self._on_save(obs)
        except Exception as e:
            traceback.print_exc()
            self.error_label.setText(f"Not saved: {e}")
            return
        if saved:
            self.accept()
