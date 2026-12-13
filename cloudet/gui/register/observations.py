"""The table below the 3D view (every observation of the inputs, with which solution and which test its residual
and test are of) and the solution's state and weights lines the right-hand summary shows."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.project_selection import ObservationKey, OverlapKey
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.status_marks import test_colour
from cloudet.gui.register.observation_rows import TEST_NOTE, load_observation_rows
from cloudet.register.use_switch import set_note, set_use

__all__ = ["CLASS_WORDS", "ObservationsTable", "summary_lines"]

CLASS_WORDS = {"markers": "cones", "markers:sticker": "stickers", "markers:sticker:normal": "sticker normal",
               "markers:sticker:tangent": "sticker in-plane", "edges": "ICP overlaps",
               "photogrammetry": "photogrammetry"}
GREY = QColor(140, 140, 140)


def summary_lines(doc: dict | None) -> tuple[list[str], list[str]]:
    """Convergence and weight details for the Registration tooltips."""
    if not doc:
        return ["not adjusted yet"], []
    vce = (doc.get("params") or {}).get("variance_components")
    out = [f"converged: {'yes' if doc.get('converged') else 'NO'} · weights: {'estimated (VCE)' if vce else 'as given'}",
           f"{doc.get('iterations', '?')} iterations"]
    w = [f"{CLASS_WORDS.get(k, k)} {c['weight_scale']:.3f}" for k, c in (doc.get("classes") or {}).items()]
    return out, w


class ObservationsTable:
    """Display one row per observation, including before an adjustment
    (the residual and test columns empty then); choosing a kind shows that kind's input buttons above the table
    (Cones: Edit table… · Import…; Photogrammetry: Edit table… · Read file…; Stickers: none, Mark makes them)."""

    HEADERS = ("use", "type", "scans", "target · component", "residual", "σ obs", "p", "status", "note", "position", "photogrammetry")
    USE, P, STATUS, NOTE, POSITION, PHOTO = 0, 6, 7, 8, 9, 10
    FILTERS = (("All", None), ("Cones", "cone"), ("Stickers", "sticker"), ("ICP overlaps", "ICP overlap"),
               ("Photogrammetry", "photogrammetry"))

    def __init__(self, window):
        self.window = window
        self.kind = None
        self.position_filter = None
        self.rows = []
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.group = QButtonGroup(self.widget)
        self.filter_buttons = {}
        for text, kind in self.FILTERS:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(kind is None)
            b.clicked.connect(lambda _=False, k=kind: self.window.guard(lambda: self.set_kind(k)))
            self.group.addButton(b)
            self.filter_buttons[kind] = b
            row.addWidget(b)
        row.addStretch()
        self.position_caption = QLabel("")
        self.position_caption.setObjectName("muted")
        row.addWidget(self.position_caption)
        self.input_buttons = {}
        for label, kinds, fn, tip in (
                ("Edit table…", ("cone", "photogrammetry"), self.edit_table,
                 "Type, paste or read rows; each row checked before saving"),
                ("Import…", ("cone",), lambda: self.window.register_panes.inputs.import_cones(),
                 "A CSV / TSV of cones: with a scan column, probe values per scan (cones_import.csv as it is); "
                 "without, world coordinates (ID, X, Y, Z, σ)"),
                ("Read file…", ("photogrammetry",), lambda: self.window.register_panes.inputs.read_photogrammetry(),
                 "The vendor's CSV, checked as 'cloudet photogrammetry import' checks it; saved to "
                 "registration/photogrammetry.json")):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.window.guard(f))
            row.addWidget(b)
            self.input_buttons[label] = (b, kinds)
        lay.addLayout(row)
        t = QTableWidget(0, len(self.HEADERS))
        t.setHorizontalHeaderLabels(self.HEADERS)
        t.horizontalHeaderItem(self.HEADERS.index("photogrammetry")).setToolTip(
            "Paired photo point and the distance recorded when the pair was made.")
        t.horizontalHeaderItem(self.P).setToolTip(
            "Baarda's test compares this observation against all the others. Degrees of freedom: "
            "cone 3, ICP overlap 6, sticker normal 1, sticker in face 2. "
            "Check can show approximate p values from the fixed-weight test. "
            "Hover a value to see how it was calculated.")
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.setSortingEnabled(True)
        lay.addWidget(t, 1)
        self.table = t
        self.notes: dict = {}  # a note typed for a row whose note is saved with its use change (kept till then)
        t.itemChanged.connect(lambda it: self.window.guard(lambda: self._changed(it)))
        t.itemSelectionChanged.connect(self._remember_selection)
        t.itemClicked.connect(self._choose_overlap)
        t.itemActivated.connect(self._choose_overlap)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        for b, kinds in self.input_buttons.values():
            b.setEnabled(not self.window.files.read_only)
            b.setVisible(self.kind in kinds)

    def edit_table(self) -> None:
        self.window.register_panes.inputs.edit_table("photogrammetry" if self.kind == "photogrammetry" else "cones")

    def set_kind(self, kind) -> None:
        self.kind = kind
        self.filter_buttons[kind].setChecked(True)
        self._sync_buttons()
        self.fill()

    def set_position(self, pid):
        if pid != self.position_filter:
            self.position_filter = pid
            self.fill()

    def fill(self) -> None:
        window = self.window
        view = window.project_state.view
        if view.root is None or view.settings is None:
            return
        doc, label = window.files.shown_doc()
        try:
            rows = load_observation_rows(view.root, view.settings.registration, doc, scans=view.scans,
                                         read=window.files.read_for_view, catalogue=view.catalogue)
        except (OSError, ValueError) as e:
            rows = []
            window.files.note_read_problem("Observations", e)
        else:
            window.files.note_read_problem("Observations", None)
        pid = self.position_filter
        label_text = (window.project_state.view.scans.position_name(pid) or "Not in a position") if pid is not None else ""
        self.position_caption.setText(f"filtered: {label_text}" if label_text else "")
        self.rows = [r for r in rows if (self.kind is None or r.kind == self.kind)
                     and (pid is None or pid in r.position_ids or not pid and not r.position_ids)]
        what = (f"{label} · residuals of the fit" if doc else
                "not adjusted: the inputs only")
        n_use = sum(1 for r in self.rows if r.status == "use")
        t = self.table
        t.blockSignals(True)
        t.setSortingEnabled(False)
        t.setRowCount(len(self.rows))
        t.setColumnHidden(self.POSITION, self.kind not in (None, "cone", "sticker", "photogrammetry"))
        t.setColumnHidden(self.PHOTO, self.kind not in (None, "sticker"))
        header = t.horizontalHeader()
        header.setToolTip(f"{what} · {len(self.rows)} rows · {n_use} used\n{TEST_NOTE}")
        header.moveSection(header.visualIndex(self.POSITION), 2 if self.kind == "sticker" else self.POSITION)
        header.moveSection(header.visualIndex(self.PHOTO), 5 if self.kind == "sticker" else self.PHOTO)
        for i, r in enumerate(self.rows):
            use = QTableWidgetItem("")
            use.setData(Qt.UserRole + 1, r.key)
            use.setData(Qt.UserRole, 1 if r.use else 0)  # sorts by the check
            flags = Qt.ItemIsSelectable | (Qt.ItemIsEnabled | Qt.ItemIsUserCheckable if r.switchable and not self.window.files.read_only else Qt.NoItemFlags)
            use.setFlags(flags)
            use.setCheckState(Qt.Checked if r.use else Qt.Unchecked)
            use.setToolTip("used by the next Adjust" if r.use else "left out of the next Adjust" if r.switchable
                           else f"not switched here: {r.status}")
            t.setItem(i, self.USE, use)
            status = ("* " if r.differs else "") + r.status
            if r.kind == "sticker" and r.photogrammetry == "—":
                status += " · no photogrammetry point"
            vals = (r.kind, r.scans, r.target, r.residual, r.sigma,
                    "" if r.p is None else f"{r.p:.2g}", status, self.notes.get(r.key, r.note),
                    " · ".join(window.project_state.view.scans.position_name(p) or "—" for p in r.position_ids), r.photogrammetry)
            for c, v in enumerate(vals, start=1):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole + 1, r.key)
                it.setToolTip(v if c != self.STATUS or not r.differs else
                              f"{v} — * the solution shown and the next Adjust treat it differently")
                if c == 3 and r.source:
                    it.setToolTip(f"{v}\nSource: {r.source}")
                if c == self.NOTE and r.switchable and not self.window.files.read_only:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
                    it.setToolTip("note (optional): why it is left out")
                else:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if c == self.P and r.p is not None:
                    it.setToolTip(f"p = {r.p:g} · {r.test}")
                    it.setData(Qt.UserRole, r.p)
                    level = window.project_state.view.settings.rules.test_level(r.p)
                    if level != "ok" and not r.approximate_check:
                        it.setForeground(QBrush(test_colour(level)))
                if r.status != "use" and c != self.P:
                    it.setForeground(QBrush(GREY))
                t.setItem(i, c, it)
        t.setSortingEnabled(True)
        t.blockSignals(False)
        t.resizeColumnsToContents()
        self.reflect_selection()

    def row_of(self, key):
        return next((r for r in self.rows if r.key == key), None)

    def _changed(self, item) -> None:
        if self.window.files.read_only:
            return
        """The use check or the note of a row changed by hand: saved where its kind keeps it (next Adjust)."""
        key = item.data(Qt.UserRole + 1)
        r = self.row_of(key)
        if r is None:
            return
        window = self.window
        records = {"cone": ("markers",), "sticker": ("markers",), "photogrammetry": ("matches",)}.get(r.kind, ())
        if item.column() == self.USE:
            use = item.checkState() == Qt.Checked
            if use == r.use:
                return
            note = self.notes.pop(key, "" if use else r.note)
            try:
                said = set_use(window.project_state.view.root, key, use, note)
            except (OSError, ValueError) as e:
                window.files.inputs_changed(records=records)  # the table as the files say
                raise UserError(f"not changed: {e}") from e
            window.status(said + " — applies at the next Adjust; Pre-check runs again", workspace="register")
            window.files.inputs_changed(records=records)
        elif item.column() == self.NOTE:
            text = item.text().strip()
            if r.note_editable:
                try:
                    window.status(set_note(window.project_state.view.root, key, text), workspace="register")
                except (OSError, ValueError) as e:
                    window.files.inputs_changed(records=records)
                    raise UserError(f"note not saved: {e}") from e
                window.files.inputs_changed(records=records)
            else:  # saved with the use change (an overlap or a pair left out takes it as its reason)
                self.notes[key] = text
                window.status("note kept: it is saved as the reason when the use is unticked", workspace="register")

    def select_keys(self, keys) -> int:
        """The rows of ``keys`` selected (the tree's choice shown in the table); returns how many."""
        keys = set(keys)
        table = self.table
        indexes = [table.model().index(row, 0) for row in range(table.rowCount())
                   if table.item(row, 0).data(Qt.UserRole + 1) in keys]
        select_rows(table.selectionModel(), indexes)
        if indexes:
            table.scrollTo(indexes[0])
        return len(indexes)

    def selected_keys(self) -> list:
        return [self.table.item(ix.row(), 0).data(Qt.UserRole + 1)
                for ix in self.table.selectionModel().selectedRows() if self.table.item(ix.row(), 0) is not None]

    def _remember_selection(self) -> None:
        selected = self.selected_keys()
        if set(selected) == self._projected_keys() or any(key[0] == "overlap" for key in selected):
            return
        state = self.window.project_state
        visible = {row.key for row in self.rows}
        hidden = tuple(key for key in state.selection.of_type(ObservationKey) if key.record not in visible)
        chosen = tuple(ObservationKey(key) for key in selected)
        state.update_selection((ObservationKey, OverlapKey), chosen + hidden, current=next(iter(chosen), None))

    def _choose_overlap(self, item):
        key = item.data(Qt.UserRole + 1)
        if key and key[0] == "overlap":
            self.window.guard(lambda: self.window.register_panes.select_overlap(key[1:], switch_filter=False))

    def reflect_selection(self, *, reveal_overlap=False):
        """Show the shared observation or overlap wherever it passes the filter."""
        overlap = self.window.project_state.selection.first(OverlapKey)
        if reveal_overlap and overlap is not None:
            self.set_position(None)
            if self.kind not in (None, "ICP overlap"):
                self.set_kind("ICP overlap")
        keys = self._projected_keys()
        if keys != set(self.selected_keys()):
            self.select_keys(keys)

    def _projected_keys(self):
        selection = self.window.project_state.selection
        overlap = selection.first(OverlapKey)
        records = {key.record for key in selection.of_type(ObservationKey)}
        return {row.key for row in self.rows if row.key in records
                or (overlap is not None and row.key[0] == "overlap" and overlap.matches(row.key[1:]))}
