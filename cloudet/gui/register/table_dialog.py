"""Edit and validate rows of the photogrammetry, cone and probe tables.

Unsaved edits can be reverted. Saving checks that the project record did not change while it was open.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import count
from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.appearance import CAUTION_COLOUR, PROBLEM_COLOUR
from cloudet.data import photo_edits, photogrammetry
from cloudet.data.reference_tables import import_table
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, RecordTable, RecordTableModel, report_table
from cloudet.register import reference_points

__all__ = ["KINDS", "TableDialog"]

KINDS = ("photogrammetry", "world", "cones")  # the tabs, in order
RED, ORANGE, GREY = QColor(PROBLEM_COLOUR), QColor(CAUTION_COLOUR), QColor(120, 120, 120)
# Show use as the first checkbox column; the order of pasted rows and of files without a header is not this one: it is
# parse_rows's (scan, ID, x, y, z, σ, use, class, note), unchanged
PHOTO_HEADERS = ("use", "name", "X", "Y", "Z", "σX", "σY", "σZ", "note", "source", "check")
PHOTO_KEYS = ("use", "name", "x", "y", "z", "sx", "sy", "sz", "note")
CONE_HEADERS = ("use", "scan", "ID", "x", "y", "z", "σ", "class", "note", "source", "check")
CONE_KEYS = ("use", "scan", "id", "x", "y", "z", "sigma", "class", "note")
WORLD_HEADERS = ("use", "ID", "X", "Y", "Z", "σX", "σY", "σZ")


class _Grid:
    """One editable tab: rows of text, a source column (kept per row) and a check column."""

    def __init__(self, keys, headers, on_change):
        self.keys = keys
        self._identities = count()
        self.table = RecordTable(RecordTableModel(headers))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.records.edited.connect(self._edited)
        self._on_change = on_change

    def _draft_row(self, values):
        extra = {key: value for key, value in values.items() if key not in self.keys}
        extra.setdefault("source", "typed")
        cells = []
        for key in self.keys:
            if key == "use":
                use = str(values.get(key, "true")).strip().lower() not in ("false", "0", "no", "n", "f", "off")
                cells.append(RecordCell(checked=use))
            else:
                cells.append(RecordCell(str(values.get(key, "")), editable=True))
        cells.extend((_source_cell(extra["source"]), RecordCell()))
        return RecordRow(next(self._identities), tuple(cells), extra)

    def _draft_fields(self, record):
        fields = {}
        for key, cell in zip(self.keys, record.cells):
            fields[key] = ("true" if cell.checked else "false") if key == "use" else str(cell.text).strip()
        return {**fields, **record.payload}

    def rows(self) -> list[dict]:
        """Read the editable fields and provenance of each draft row."""
        return [self._draft_fields(record) for record in self.table.records.current_records()]

    def set_rows(self, rows: list[dict]) -> None:
        """Replace all draft rows with the supplied values."""
        self.table.records.present_records(self._draft_row(values) for values in rows)
        self.table.resizeColumnsToContents()

    def append_values(self, rows, *, replace_names=()):
        """Append input rows, replacing named photo points when requested."""
        kept = [record for record in self.table.records.current_records()
                if self._draft_fields(record).get("name") not in replace_names]
        self.table.records.present_records((*kept, *(self._draft_row(values) for values in rows)))
        self.table.resizeColumnsToContents()

    def drop_selected_rows(self):
        """Remove the selected draft rows without replacing the others."""
        keys = {index.data(KEY_ROLE) for index in self.table.selectionModel().selectedRows()}
        self.table.records.present_records(record for record in self.table.records.current_records() if record.key not in keys)

    def _edited(self, identity, column, value, role):
        records = self.table.records
        record = records.adopt_draft_edit(identity, column, value, role)
        extra = record.payload
        if not extra["source"].startswith("typed"):
            source = f"typed (was {extra['source']})"
            cells = (*record.cells[:len(self.keys)], _source_cell(source), record.cells[-1])
            records.update_record(replace(record, cells=cells, payload={**extra, "source": source}))
        self._on_change()

    def show_checks(self, checks) -> tuple[int, int, int]:
        """Each row's checks in its check column; returns (errors, notices, infos)."""
        checks_by_row: dict[int, list] = {}
        for check in checks:
            checks_by_row.setdefault(check.row, []).append(check)
        for row, record in enumerate(self.table.records.current_records()):
            findings = checks_by_row.get(row, [])
            levels = {check.level for check in findings}
            colour = RED if "error" in levels else ORANGE if "notice" in levels else GREY
            text = "; ".join(check.text for check in findings) if findings else "✓"
            self.table.records.update_record(replace(record, cells=(*record.cells[:-1], RecordCell(text, colour=colour))))
        return (sum(c.level == "error" for c in checks), sum(c.level == "notice" for c in checks),
                sum(c.level == "info" for c in checks))

    def select(self, match) -> bool:
        """Select and reveal the first draft row that satisfies the predicate."""
        for record in self.table.records.current_records():
            if match(self._draft_fields(record)):
                index = self.table.index_for_row(record.key)
                self.table.selectRow(index.row())
                self.table.scrollTo(index)
                return True
        return False


def _source_cell(source):
    return RecordCell(source, colour=ORANGE if source.startswith("typed") else None)


class TableDialog(QDialog):
    """Edit draft observation rows and save them through the project inputs."""

    def __init__(self, parent, inputs, kind: str = "cones"):
        super().__init__(parent)
        self.inputs = inputs
        self.setWindowTitle("Observations · table")
        lay = QVBoxLayout(self)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.photo = _Grid(PHOTO_KEYS, PHOTO_HEADERS, self.recheck)
        self.cones = _Grid(CONE_KEYS, CONE_HEADERS, self.recheck)
        self.tabs.addTab(self._page(self.photo, "photogrammetry", "photogrammetry frame · mm · σ per axis · saved to "
                                    "registration/photogrammetry.json"), "Photogrammetry")
        world = QWidget()
        wl = QVBoxLayout(world)
        note = QLabel("cone world coordinates: none now")
        note.setToolTip("When a cone has a world position. Filled by Read file… of a table without a scan column in "
                        "Probe values per scan; used as none (estimated) for now.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        wl.addWidget(note)
        self.world_table = report_table(WORLD_HEADERS)
        self.world_table.verticalHeader().show()
        wl.addWidget(self.world_table, 1)
        self.tabs.addTab(world, "Cone world coordinates")
        self.tabs.addTab(self._page(self.cones, "cones", "each scan's own frame · mm · σ one per observation (empty: "
                                    "the file's default)"), "Probe values per scan")
        btns = QHBoxLayout()
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        btns.addWidget(self.summary, 1)
        for text, fn in (("Revert edits", self.revert), ("Cancel", self.reject)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: self._act(f))
            btns.addWidget(b)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(lambda: self._act(self.save))
        btns.addWidget(self.save_btn)
        lay.addLayout(btns)
        self.load()
        self.tabs.setCurrentIndex(KINDS.index(kind) if kind in KINDS else 2)
        self.resize(980, 480)

    def _page(self, grid: _Grid, kind: str, hint: str) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        for text, fn in (("Add row", lambda: self.add_row(kind)), ("Delete rows", lambda: self.delete_rows(kind)),
                         ("Paste", lambda: self.paste(kind)), ("Read file…", lambda: self.read_file(kind))):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: self._act(f))
            bar.addWidget(b)
        bar.addStretch()
        h = QLabel(hint)
        h.setObjectName("muted")
        bar.addWidget(h)
        lay.addLayout(bar)
        lay.addWidget(grid.table, 1)
        return w

    def _act(self, action) -> None:
        try:
            action()
        except UserError as e:
            self.summary.setText(str(e))
        except (OSError, ValueError) as e:
            self.summary.setText(f"error: {e}")

    # ------------------------------------------------------------------ state

    def load(self) -> None:
        """Populate the edit tables from the window's saved records."""
        self._adopt_photo()
        self.state = self.inputs.saved_references()
        self.world = self.state.references
        self.cones_loaded = reference_points.reference_observation_rows(self.state.references)
        self.cones.set_rows(self.cones_loaded)
        self._fill_world()
        self.recheck()

    def _adopt_photo(self):
        catalogue = self.inputs.window.project_state.view.catalogue
        self.photo_digest = catalogue.photo_digest
        self.photo_base = catalogue.photo
        self.photo_loaded = photo_edits.point_rows(self.photo_base)
        self.photo.set_rows(self.photo_loaded)

    def _fill_world(self) -> None:
        rows = []
        for record in reference_points.world_rows(self.world):
            use = RecordCell(tooltip=f"world position used as {record['use']}", checked=record["use"] != "none",
                             checkable=False, selectable=False)
            coordinates = tuple(RecordCell(str(record[key])) for key in ("id", "x", "y", "z", "sx", "sy", "sz"))
            rows.append(RecordRow(record["id"], (use, *coordinates)))
        self.world_table.records.present_records(rows)

    def grid(self, kind: str) -> _Grid:
        """Return the editable grid for the requested kind of observation."""
        return self.photo if kind == "photogrammetry" else self.cones

    def recheck(self) -> None:
        """Validate both draft tables and show the resulting errors and notices."""
        params = self.inputs.params()
        self.photo_points, photo_checks = photo_edits.validate_photo_rows(
            self.photo.rows(), default_sigma_mm=params.photogrammetry_sigma_mm,
            file_sigma_mm=None if self.photo_base is None else self.photo_base.sigma_mm)
        self.cones_parsed, cone_checks = reference_points.validate_cone_rows(
            self.cones.rows(), self.inputs.scan_ids(), world=self.world,
            sticker_names=self.state.sticker_names, default_sigma_mm=self.state.default_sigma_mm,
        )
        self.cone_checks = cone_checks
        photo_errors, photo_notices, _ = self.photo.show_checks(photo_checks)
        cone_errors, cone_notices, cone_infos = self.cones.show_checks(cone_checks)
        self.errors = {"photogrammetry": photo_errors, "cones": cone_errors}
        self.notices = {
            "photogrammetry": [check for check in photo_checks if check.level == "notice"],
            "cones": [check for check in cone_checks if check.level == "notice"],
        }
        error_count = photo_errors + cone_errors
        self.save_btn.setText(f"Save ({error_count} to fix)" if error_count else "Save")
        default_sigma = self.state.default_sigma_mm
        self.summary.setText(f"photogrammetry: {self.photo.table.model().rowCount()} rows · {photo_errors} error(s) · {photo_notices} notice(s)   "
                             f"probe values: {self.cones.table.model().rowCount()} rows · {cone_errors} error(s) · {cone_notices} notice(s)"
                             + (f" · {cone_infos} take the file's σ {default_sigma:g} mm" if cone_infos and default_sigma is not None else ""))

    # ------------------------------------------------------------------ actions

    def add_row(self, kind: str) -> None:
        """Add an enabled, blank draft of the selected observation kind."""
        grid = self.grid(kind)
        empty = {k: "" for k in grid.keys}
        if kind == "cones":
            empty.update(use="true", **{"class": "cone"})
        else:
            empty.update(use="true")
        grid.append_values([{**empty, "source": "typed"}])
        self.recheck()

    def delete_rows(self, kind: str) -> None:
        """Remove selected drafts from the grid and refresh its checks."""
        grid = self.grid(kind)
        grid.drop_selected_rows()
        self.recheck()

    def add_text(self, kind: str, text: str, *, source: str) -> str:
        """Rows of pasted text or a file put in the tab (checked there; nothing saved yet)."""
        if kind == "photogrammetry":
            points = photo_edits.read_points_text(text, units=self.inputs.params().photogrammetry_units)
            photo_rows = photo_edits.point_rows(photogrammetry.PhotoSet(points), source=source)
            names = {r["name"] for r in photo_rows}
            self.photo.append_values(photo_rows, replace_names=names)
            self.recheck()
            return f"{len(photo_rows)} point(s) from {source} (the same names replaced; checked below)"
        if not text.strip():
            raise UserError("The table contains no rows.")
        rows, per_scan = reference_points.parse_rows(text, source=source if source == "pasted" else "file")
        for r in rows:
            r["source"] = r["source"].replace("file", source, 1)
        if per_scan:
            self.cones.append_values(rows)
            self.recheck()
            return f"{len(rows)} probe value(s) added (checked below)"
        world_points, checks = import_table(text, source=source)
        self.world = reference_points.import_world(self.world, world_points)
        self._fill_world()
        self.tabs.setCurrentIndex(1)
        bad = [c for c in checks if c.level == "error"]
        return f"{len(world_points.points)} world position(s) read" + (f"; {len(bad)} row(s) not taken" if bad else "")

    def paste(self, kind: str) -> None:
        """Read observations from the clipboard into the draft table."""
        text = QApplication.clipboard().text()
        self.summary.setText(self.add_text(kind, text, source="pasted"))

    def read_file(self, kind: str) -> None:
        """Read a selected file into the draft table."""
        path = self.inputs.window.dialogs.open_file("Read a table", "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.summary.setText(self.add_text(kind, Path(path).read_text(encoding="utf-8-sig"),
                                               source=Path(path).name))

    def revert(self) -> None:
        """Replace drafts with the rows last read or saved in the dialog."""
        self.world = self.state.references
        self.photo.set_rows(self.photo_loaded)
        self.cones.set_rows(self.cones_loaded)
        self._fill_world()
        self.recheck()

    def select(self, key: tuple) -> None:
        """Edit in table… of a card: the row of ``key`` (("photo", name) / ("cone", scan, name)) selected."""
        if key[0] == "photo":
            self.tabs.setCurrentIndex(0)
            self.photo.select(lambda r: r["name"] == key[1])
        else:
            self.tabs.setCurrentIndex(2)
            self.cones.select(lambda r: r.get("reading_id") == key[3] if len(key) > 3 else
                              (r["scan"], r["id"]) == (key[1], key[2]))

    # ------------------------------------------------------------------ save

    def _changed(self) -> dict:
        def same(rows, loaded, keys):
            return [{k: r.get(k, "") for k in keys} for r in rows] == [{k: str(r.get(k, "")) for k in keys}
                                                                        for r in loaded]

        return {"photogrammetry": not same(self.photo.rows(), photo_edits.point_rows(self.photo_base), PHOTO_KEYS),
                "cones": not same(self.cones.rows(), self.cones_loaded, CONE_KEYS)
                or self.world is not self.state.references}

    def save(self) -> None:
        """Check the edited tabs, confirm notices and save the changed records."""
        self.recheck()
        changed = self._changed()
        if not any(changed.values()):
            self.accept()
            return
        errors = [k for k, v in changed.items() if v and self.errors[k]]
        if errors:
            raise UserError(f"not saved: fix the rows with an error first ({', '.join(errors)})")
        notes = [c.text for k, v in changed.items() if v for c in self.notices[k]]
        if notes and self.inputs.window.dialogs.run(LongMessage(self, "Save the table?", f"{len(notes)} notice(s). "
                                                            "Save anyway?", "\n".join(notes), ok="Save")) != QDialog.Accepted:
            return
        saved_notices = []
        if changed["photogrammetry"]:
            saved_notices.append(self.inputs.save_points(self.photo_base, self.photo.rows(), self.photo_points,
                                                based_on=self.photo_digest))
        if changed["cones"]:
            try:
                saved_notices.append(self.inputs.save_cones(self.state, self.world, self.cones.rows(), self.cones_parsed))
            except UserError as e:
                if saved_notices:  # the photogrammetry is saved: its tab now shows the file as written
                    self._adopt_photo()
                    self.recheck()
                    raise UserError(f"{saved_notices[0]}; probe values not saved: {e}") from e
                raise
        self.inputs.window.status("; ".join(saved_notices), workspace="register")
        self.accept()
