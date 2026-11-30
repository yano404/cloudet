"""Dialog to enter marker observations by hand (contact-probe cones, …).

It edits every observation of ``registration/markers.json`` that is not a
sticker (stickers come from the fitted circles) as one table: type rows,
paste rows copied from a spreadsheet, or read a CSV / TSV file. Coordinates
are in the frame of that scan's point cloud file, as for every observation.

OK hands the rows to ``on_save(observations) -> bool``; the dialog closes
only when it returns True. The Markers dock checks them and puts them in its
table; Export markers… writes them to markers.json with the stickers.
``on_save`` only checks and keeps: anything after (redrawing) belongs after
the dialog closes, so a failure there cannot leave a closed dialog half done.
"""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from cloudet.ui.errors import UserError, report_exception
from cloudet.registration.markers import COLUMN_ORDER, DEFAULT_CLASS, Observation, parse_markers_text, read_markers_csv

COLUMNS = ("Use", "Scan", "Marker", "x", "y", "z", "σ mm", "Class", "Note")
_USE, _SCAN, _MARKER, _X, _Y, _Z, _SIGMA, _CLASS, _NOTE = range(len(COLUMNS))
_UNKNOWN = QColor("#b00020")


class _ListDelegate(QStyledItemDelegate):
    """Edits a cell with a list (``editable``: a new value can be typed too)."""

    def __init__(self, parent, items: Callable[[], list[str]], *, editable: bool):
        super().__init__(parent)
        self._items = items
        self._editable = editable

    def createEditor(self, parent, option, index):
        box = QComboBox(parent)
        box.addItems(self._items())
        box.setEditable(self._editable)
        # Picking an item is the edit: commit and close at once.
        box.activated.connect(lambda _i, box=box: (self.commitData.emit(box), self.closeEditor.emit(box)))
        return box

    def setEditorData(self, box, index):
        text = index.data() or ""
        i = box.findText(text)
        if i >= 0:
            box.setCurrentIndex(i)
        elif self._editable:
            box.setEditText(text)
        else:
            box.setCurrentIndex(-1)
        box.showPopup()

    def setModelData(self, box, model, index):
        if box.currentText():
            model.setData(index, box.currentText())


class ManualMarkersDialog(QDialog):
    def __init__(self, parent, scan_ids: Sequence[str], observations: Sequence[Observation],
                 on_save: Callable[[list[Observation]], bool]):
        super().__init__(parent)
        self.setWindowTitle("Markers entered by hand")
        self.resize(820, 480)
        self._on_save = on_save
        self._scan_ids = list(scan_ids)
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
        self.table.setEditTriggers(self.table.editTriggers() | QAbstractItemView.SelectedClicked)
        # Scan from this project's scans; class from the classes in use (or a new one typed).
        self.table.setItemDelegateForColumn(_SCAN, _ListDelegate(self.table, lambda: list(self._scan_ids), editable=False))
        self.table.setItemDelegateForColumn(_CLASS, _ListDelegate(self.table, self._classes, editable=True))
        self.table.itemChanged.connect(self._mark_scan)
        lay.addWidget(self.table, stretch=1)
        QShortcut(QKeySequence.Paste, self.table, self._action(self._paste_clipboard), context=Qt.WidgetShortcut)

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
            b.clicked.connect(self._action(slot))
            row.addWidget(b)
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setObjectName("secondaryBtn")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        save = QPushButton("OK")
        save.setObjectName("primaryBtn")
        save.setToolTip("Check the rows and put them in the Markers table; Save (Ctrl+S) or Export markers… writes them.")
        save.clicked.connect(self._action(self.save))
        row.addWidget(save)
        lay.addLayout(row)

        self.append_observations(observations)

    # --- rows ------------------------------------------------------------

    def _action(self, fn: Callable[[], object]) -> Callable[..., None]:
        """A slot for a button / shortcut: ``fn()`` with no arguments (``clicked``
        passes ``checked``), its error shown in the dialog. The dialog runs its
        own event loop, so an error would otherwise reach no ``guard`` and the
        button would just seem to do nothing."""

        def run(*_signal_args) -> None:
            try:
                fn()
            except UserError as e:
                self.error_label.setText(str(e))
            except Exception as e:
                report_exception(e, "markers dialog")
                self.error_label.setText(f"error: {e}")

        return run

    def add_row(self) -> None:
        """Append an empty row (the scan of the row above if it is one of the
        project's, class cone)."""
        self._append_row(None)

    def _append_row(self, obs: Observation | None) -> None:
        """Append ``obs`` as a row (``None``: an empty one, see :meth:`add_row`)."""
        r = self.table.rowCount()
        above = self.table.item(r - 1, _SCAN).text().strip() if r and self.table.item(r - 1, _SCAN) else ""
        above = above if above in self._scan_ids else ""
        texts = {_SCAN: above, _CLASS: DEFAULT_CLASS} if obs is None else {
            _SCAN: obs.scan, _MARKER: obs.marker, _X: repr(float(obs.xyz[0])), _Y: repr(float(obs.xyz[1])),
            _Z: repr(float(obs.xyz[2])), _SIGMA: "" if obs.sigma_mm is None else repr(float(obs.sigma_mm)),
            _CLASS: obs.kind, _NOTE: obs.note,
        }
        self.table.insertRow(r)
        for j in range(len(COLUMNS)):
            item = QTableWidgetItem(texts.get(j, ""))
            if j == _USE:  # a check box only
                item.setFlags((item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
                item.setCheckState(Qt.Checked if obs is None or obs.use else Qt.Unchecked)
            if j == _SCAN:
                # Fields the table does not show (normal, offset_mm, …) ride with
                # the row, so saving an unchanged row gives back the same observation.
                item.setData(Qt.UserRole, obs)
            self.table.setItem(r, j, item)

    def select_observation(self, scan: str, marker: str, kind: str) -> bool:
        """Select the row of that observation (False: no such row)."""
        for r in range(self.table.rowCount()):
            texts = [self.table.item(r, j).text().strip() if self.table.item(r, j) else "" for j in (_SCAN, _MARKER, _CLASS)]
            if texts == [scan, marker, kind]:
                self.table.selectRow(r)
                self.table.setCurrentCell(r, _MARKER)
                self.table.scrollToItem(self.table.item(r, _MARKER))
                return True
        return False

    def _classes(self) -> list[str]:
        used = {self.table.item(r, _CLASS).text().strip() for r in range(self.table.rowCount())
                if self.table.item(r, _CLASS)}
        return [DEFAULT_CLASS, *sorted(used - {DEFAULT_CLASS, ""})]

    def _mark_scan(self, item) -> None:
        """A scan this project does not have (pasted or read) shows in red; OK refuses it."""
        if item.column() != _SCAN:
            return
        unknown = bool(item.text().strip()) and item.text().strip() not in self._scan_ids
        brush = QBrush(_UNKNOWN) if unknown else QBrush()
        if item.foreground() != brush:
            item.setForeground(brush)
            item.setToolTip("not a scan of this project" if unknown else "")

    def append_observations(self, observations: Sequence[Observation]) -> None:
        for o in observations:
            self._append_row(o)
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
        """The table as observations; empty rows (a scan or class alone, as a new row
        has) are skipped. ValueError names the row."""
        out = []
        for r in range(self.table.rowCount()):
            cell = [(self.table.item(r, j).text().strip() if self.table.item(r, j) else "") for j in range(len(COLUMNS))]
            if not any(cell[j] for j in (_MARKER, _X, _Y, _Z, _SIGMA, _NOTE)):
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
        # guard, so it is shown here and the dialog stays open, unsaved.
        try:
            saved = self._on_save(obs)
        except Exception as e:
            report_exception(e, "markers dialog save")
            self.error_label.setText(f"Not saved: {e}")
            return
        if saved:
            self.accept()
