"""R1b: the observations' table, three tabs (layout design 12-01 evening): Photogrammetry (name · X · Y · Z · σX · σY ·
σZ · use · note, the photogrammetry frame, saved to registration/photogrammetry.json), Cone world coordinates (ID ·
X · Y · Z · σX · σY · σZ; none now) and Probe values per scan (scan · ID · x · y · z · σ · use · class · note, each
scan's frame; σ one per observation, empty = markers.json's default, said and not counted as a notice).

Each row is checked as it is typed, pasted or read; rows typed or changed keep where they came from and the value
before (the data layer records it when saved); Revert edits drops what is not saved. Save writes what changed,
each file only over the one it was read from (another window's save is not overwritten: refused, read again)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.errors import UserError

__all__ = ["KINDS", "TableDialog"]

KINDS = ("photogrammetry", "world", "cones")  # the tabs, in order
RED, ORANGE, GREY = QColor("#b00020"), QColor("#b45309"), QColor(120, 120, 120)
# use first, a check box (12-02); the order of pasted rows and of files without a header is not this one: it is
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
        self.table = t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.itemChanged.connect(self._edited)
        self._on_change = on_change
        self._extra: list[dict] = []  # per row: what is kept beside the text (the source, the point, …)

    def _cell(self, i: int, j: int, k: str) -> str:
        it = self.table.item(i, j)
        if it is None:
            return ""
        if k == "use":
            return "true" if it.checkState() == Qt.Checked else "false"
        return it.text().strip()

    def rows(self) -> list[dict]:
        out = []
        for i in range(self.table.rowCount()):
            r = {k: self._cell(i, j, k) for j, k in enumerate(self.keys)}
            r.update(self._extra[i])
            out.append(r)
        return out

    def set_rows(self, rows: list[dict]) -> None:
        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        self._extra = []
        n = len(self.keys)
        for r in rows:
            i = t.rowCount()
            t.insertRow(i)
            for j, k in enumerate(self.keys):
                if k == "use":  # a check box
                    it = QTableWidgetItem("")
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    on = str(r.get(k, "true")).strip().lower() not in ("false", "0", "no", "n", "f", "off")
                    it.setCheckState(Qt.Checked if on else Qt.Unchecked)
                    t.setItem(i, j, it)
                else:
                    t.setItem(i, j, QTableWidgetItem(str(r.get(k, ""))))
            extra = {k: v for k, v in r.items() if k not in self.keys}
            extra.setdefault("source", "typed")
            self._extra.append(extra)
            src = QTableWidgetItem(extra["source"])
            src.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            if extra["source"].startswith("typed"):
                src.setForeground(QBrush(ORANGE))
            t.setItem(i, n, src)
            chk = QTableWidgetItem("")
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            t.setItem(i, n + 1, chk)
        t.blockSignals(False)
        t.resizeColumnsToContents()

    def _edited(self, item) -> None:
        n = len(self.keys)
        if item.column() >= n:
            return
        i = item.row()
        if not self._extra[i]["source"].startswith("typed"):
            self._extra[i]["source"] = f"typed (was {self._extra[i]['source']})"
            src = self.table.item(i, n)
            self.table.blockSignals(True)
            src.setText(self._extra[i]["source"])
            src.setForeground(QBrush(ORANGE))
            self.table.blockSignals(False)
        self._on_change()

    def show_checks(self, checks) -> tuple[int, int, int]:
        """Each row's checks in its check column; returns (errors, notices, infos)."""
        by_row: dict[int, list] = {}
        for c in checks:
            by_row.setdefault(c.row, []).append(c)
        n = len(self.keys)
        self.table.blockSignals(True)
        for i in range(self.table.rowCount()):
            cs = by_row.get(i, [])
            item = self.table.item(i, n + 1)
            item.setText("; ".join(c.text for c in cs) if cs else "✓")
            lv = {c.level for c in cs}
            item.setForeground(QBrush(RED if "error" in lv else ORANGE if "notice" in lv else GREY))
        self.table.blockSignals(False)
        return (sum(c.level == "error" for c in checks), sum(c.level == "notice" for c in checks),
                sum(c.level == "info" for c in checks))

    def select(self, match) -> bool:
        for i, r in enumerate(self.rows()):
            if match(r):
                self.table.selectRow(i)
                self.table.scrollToItem(self.table.item(i, 0))
                return True
        return False


class TableDialog(QDialog):
    """``inputs``: the window's :class:`cloudet.gui.register.inputs.Inputs` (reads the project, saves)."""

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
        self.world_table = QTableWidget(0, len(WORLD_HEADERS))
        self.world_table.setHorizontalHeaderLabels(WORLD_HEADERS)
        self.world_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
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
        self.save_btn.setObjectName("primaryBtn")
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

    def _act(self, fn) -> None:
        try:
            fn()
        except UserError as e:
            self.summary.setText(str(e))
        except (OSError, ValueError) as e:
            self.summary.setText(f"error: {e}")

    # ------------------------------------------------------------------ state

    def load(self) -> None:
        """Both files read again (what Save compares with)."""
        from cloudet.data.photo_edits import file_digest, point_rows
        from cloudet.register.reference_points import load_reference_points, observation_rows
        from cloudet.data.photogrammetry import load_photogrammetry

        root = self.inputs.root
        while True:  # the points and the fingerprint of one version of the file (another writer between: again)
            digest = file_digest(root)
            self.photo_base = load_photogrammetry(root)
            if file_digest(root) == digest:
                break
        self.photo_digest = digest
        self.photo_loaded = point_rows(self.photo_base)
        self.state = load_reference_points(root)
        self.world = self.state.references
        self.cones_loaded = observation_rows(self.state.references)
        self.photo.set_rows(self.photo_loaded)
        self.cones.set_rows(self.cones_loaded)
        self._fill_world()
        self.recheck()

    def _reload_photo(self) -> None:
        """The photogrammetry tab from the file as it is now (after its save), the other tabs as they are."""
        from cloudet.data.photo_edits import file_digest, point_rows
        from cloudet.data.photogrammetry import load_photogrammetry

        self.photo_digest = file_digest(self.inputs.root)
        self.photo_base = load_photogrammetry(self.inputs.root)
        self.photo_loaded = point_rows(self.photo_base)
        self.photo.set_rows(self.photo_loaded)
        self.recheck()

    def _fill_world(self) -> None:
        from cloudet.register.reference_points import world_rows

        rows = world_rows(self.world)
        self.world_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            use = QTableWidgetItem("")  # used (fixed / with σ / start only) or not (none: estimated); shown only
            use.setFlags(Qt.ItemIsEnabled)  # shown only: not switched here
            use.setCheckState(Qt.Unchecked if r["use"] == "none" else Qt.Checked)
            use.setToolTip(f"world position used as {r['use']}")
            self.world_table.setItem(i, 0, use)
            for j, k in enumerate(("id", "x", "y", "z", "sx", "sy", "sz"), start=1):
                self.world_table.setItem(i, j, QTableWidgetItem(str(r[k])))

    def grid(self, kind: str) -> _Grid:
        return self.photo if kind == "photogrammetry" else self.cones

    def recheck(self) -> None:
        from cloudet.data.photo_edits import check_rows as check_photo_rows
        from cloudet.register.reference_points import check_rows

        params = self.inputs.params()
        self.photo_points, pchecks = check_photo_rows(
            self.photo.rows(), default_sigma_mm=params.photogrammetry_sigma_mm,
            file_sigma_mm=None if self.photo_base is None else self.photo_base.sigma_mm)
        self.cones_parsed, cchecks = check_rows(self.cones.rows(), self.inputs.scan_ids(), world=self.world,
                                                sticker_names=self.state.sticker_names,
                                                default_sigma_mm=self.state.default_sigma_mm)
        self.cone_checks = cchecks
        pe, pn, _pi = self.photo.show_checks(pchecks)
        ce, cn, ci = self.cones.show_checks(cchecks)
        self.errors = {"photogrammetry": pe, "cones": ce}
        self.notices = {"photogrammetry": [c for c in pchecks if c.level == "notice"],
                        "cones": [c for c in cchecks if c.level == "notice"]}
        n_err = pe + ce
        self.save_btn.setText(f"Save ({n_err} to fix)" if n_err else "Save")
        dflt = self.state.default_sigma_mm
        self.summary.setText(f"photogrammetry: {self.photo.table.rowCount()} rows · {pe} error(s) · {pn} notice(s)   "
                             f"probe values: {self.cones.table.rowCount()} rows · {ce} error(s) · {cn} notice(s)"
                             + (f" · {ci} take the file's σ {dflt:g} mm" if ci and dflt is not None else ""))

    # ------------------------------------------------------------------ actions

    def add_row(self, kind: str) -> None:
        g = self.grid(kind)
        empty = {k: "" for k in g.keys}
        if kind == "cones":
            empty.update(use="true", **{"class": "cone"})
        else:
            empty.update(use="true")
        g.set_rows(g.rows() + [{**empty, "source": "typed"}])
        self.recheck()

    def delete_rows(self, kind: str) -> None:
        g = self.grid(kind)
        drop = {ix.row() for ix in g.table.selectionModel().selectedRows()}
        g.set_rows([r for i, r in enumerate(g.rows()) if i not in drop])
        self.recheck()

    def add_text(self, kind: str, text: str, *, source: str) -> str:
        """Rows of pasted text or a file put in the tab (checked there; nothing saved yet)."""
        if kind == "photogrammetry":
            from cloudet.data.photo_edits import point_rows, read_points_text
            from cloudet.data.photogrammetry import PhotoSet

            pts = read_points_text(text, units=self.inputs.params().photogrammetry_units)
            new = point_rows(PhotoSet(pts), source=source)
            names = {r["name"] for r in new}
            kept = [r for r in self.photo.rows() if r["name"] not in names]
            self.photo.set_rows(kept + new)
            self.recheck()
            return f"{len(new)} point(s) from {source} (the same names replaced; checked below)"
        if not text.strip():
            raise UserError("The table contains no rows.")
        from cloudet.register.reference_points import import_world, parse_rows
        from cloudet.data.reference_tables import import_table

        rows, per_scan = parse_rows(text, source=source if source == "pasted" else "file")
        for r in rows:
            r["source"] = r["source"].replace("file", source, 1)
        if per_scan:
            self.cones.set_rows(self.cones.rows() + rows)
            self.recheck()
            return f"{len(rows)} probe value(s) added (checked below)"
        w, checks = import_table(text, source=source)
        self.world = import_world(self.world, w)
        self._fill_world()
        self.tabs.setCurrentIndex(1)
        bad = [c for c in checks if c.level == "error"]
        return f"{len(w.points)} world position(s) read" + (f"; {len(bad)} row(s) not taken" if bad else "")

    def paste(self, kind: str) -> None:
        text = QApplication.clipboard().text()
        self.summary.setText(self.add_text(kind, text, source="pasted"))

    def read_file(self, kind: str) -> None:
        path = self.inputs.win.ask_open_file("Read a table", "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.summary.setText(self.add_text(kind, Path(path).read_text(encoding="utf-8-sig"),
                                               source=Path(path).name))

    def revert(self) -> None:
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
            self.cones.select(lambda r: (r["scan"], r["id"]) == (key[1], key[2]))

    # ------------------------------------------------------------------ save

    def _changed(self) -> dict:
        from cloudet.data.photo_edits import point_rows

        def same(rows, loaded, keys):
            return [{k: r.get(k, "") for k in keys} for r in rows] == [{k: str(r.get(k, "")) for k in keys}
                                                                        for r in loaded]

        return {"photogrammetry": not same(self.photo.rows(), point_rows(self.photo_base), PHOTO_KEYS),
                "cones": not same(self.cones.rows(), self.cones_loaded, CONE_KEYS)
                or self.world is not self.state.references}

    def save(self) -> None:
        from cloudet.gui.common.long_message import LongMessage

        self.recheck()
        changed = self._changed()
        if not any(changed.values()):
            self.accept()
            return
        errors = [k for k, v in changed.items() if v and self.errors[k]]
        if errors:
            raise UserError(f"not saved: fix the rows with an error first ({', '.join(errors)})")
        notes = [c.text for k, v in changed.items() if v for c in self.notices[k]]
        if notes and self.inputs.win.run_dialog(LongMessage(self, "Save the table?", f"{len(notes)} notice(s). "
                                                            "Save anyway?", "\n".join(notes), ok="Save")) != QDialog.Accepted:
            return
        said = []
        if changed["photogrammetry"]:
            said.append(self.inputs.save_points(self.photo_base, self.photo.rows(), self.photo_points,
                                                based_on=self.photo_digest))
        if changed["cones"]:
            try:
                said.append(self.inputs.save_cones(self.state, self.world, self.cones.rows(), self.cones_parsed))
            except UserError as e:
                if said:  # the photogrammetry is saved: its tab now shows the file as written
                    from cloudet.data.markers import ChangedMeanwhile

                    if isinstance(e.__cause__, ChangedMeanwhile):
                        self.load()  # the cones changed meanwhile: read again (the edit is made again)
                    else:  # the probe values typed are kept in their tab, to save again
                        self._reload_photo()
                    raise UserError(f"{said[0]}; probe values not saved: {e}") from e
                raise
        self.inputs.win.status("; ".join(said))
        self.accept()
