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

__all__ = ["CLASS_WORDS", "ObservationsTable", "SummaryPanel", "summary_lines"]

CLASS_WORDS = {"markers": "cones", "markers:sticker": "stickers", "markers:sticker:normal": "sticker normal",
               "markers:sticker:tangent": "sticker in-plane", "edges": "ICP overlaps",
               "photogrammetry": "photogrammetry"}
RED = QColor("#b00020")
GREY = QColor(140, 140, 140)


def summary_lines(doc: dict | None, n_excluded_recorded: int = 0) -> tuple[list[str], list[str]]:
    """(① solution, ④ weights) lines of the registration in use."""
    from cloudet.registration.inputs import kinds_text, reference_text

    if not doc:
        return ["not adjusted yet"], []
    sol = [("✓ converged" if doc.get("converged") else "✗ not converged") + f" · {doc.get('iterations', '?')} iterations",
           f"observations: {kinds_text(doc)}",
           f"reference: {reference_text(doc)}"]
    left = doc.get("excluded_edges") or []
    sol.append(f"overlaps left out: {len(left)}" + (f" ({', '.join('–'.join(e['scans']) for e in left)})" if left else "")
               + (f"; recorded now: {n_excluded_recorded}" if n_excluded_recorded != len(left) else ""))
    if doc.get("excluded_scans"):
        sol.append(f"scans left out: {', '.join(doc['excluded_scans'])}")
    vce = (doc.get("params") or {}).get("variance_components")
    sol.append("weights: variance components estimated" if vce else "weights: as given")
    w = [f"{CLASS_WORDS.get(k, k)} {c['weight_scale']:.3f}" for k, c in (doc.get("classes") or {}).items()]
    return sol, w


class SummaryPanel:
    def __init__(self, win):
        self.win = win
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        lay.setContentsMargins(4, 0, 0, 0)
        head = QLabel("<b>REGISTRATION</b>")
        lay.addWidget(head)
        row = QHBoxLayout()
        for text in ("Pre-check", "Adjust", "Check", "Compare…"):
            b = QPushButton(text)
            b.setEnabled(False)
            b.setToolTip("A later stage of the new window (use the current window's Registration dock for now)")
            row.addWidget(b)
        lay.addLayout(row)
        self.solution = QLabel("")
        self.solution.setObjectName("card")
        self.solution.setWordWrap(True)
        lay.addWidget(self.solution)
        self.weights = QLabel("")
        self.weights.setObjectName("card")
        self.weights.setWordWrap(True)
        lay.addWidget(self.weights)
        later = QLabel("② network and ③ findings: a later stage")
        later.setObjectName("muted")
        lay.addWidget(later)
        lay.addStretch()

    def fill(self) -> None:
        from cloudet.registration.edge_exclusions import load_edge_exclusions

        try:
            n = len(load_edge_exclusions(self.win.project_root))
        except (OSError, ValueError):
            n = 0
        sol, w = summary_lines(self.win.registration_doc, n)
        self.solution.setText("<b>1 · SOLUTION</b><br>" + "<br>".join(sol))
        self.weights.setText("<b>4 · WEIGHTS</b> (detail)<br>weight scale per type (= 1 / variance factor)<br>"
                             + " · ".join(w) if w else "<b>4 · WEIGHTS</b><br>—")


class ObservationsTable:
    """The observations below the 3D view (layout design R1, R1a, R5): every input as a row, before any adjustment too
    (the residual and test columns empty then); choosing a kind shows that kind's input buttons above the table
    (Cones: Edit table… · Import…; Photogrammetry: Edit table… · Read file…; Stickers: none, Mark makes them)."""

    HEADERS = ("type", "scans", "target · component", "residual", "σ obs", "test", "p", "status")
    FILTERS = (("All", None), ("Cones", "cone"), ("Stickers", "sticker"), ("ICP overlaps", "ICP overlap"),
               ("Photogrammetry", "photogrammetry"))

    def __init__(self, win):
        self.win = win
        self.kind = None
        self.rows = []
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("<b>OBSERVATIONS</b>"))
        self.group = QButtonGroup(self.widget)
        self.filter_buttons = {}
        for text, kind in self.FILTERS:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(kind is None)
            b.clicked.connect(lambda _=False, k=kind: self.win.guard(lambda: self.set_kind(k)))
            self.group.addButton(b)
            self.filter_buttons[kind] = b
            row.addWidget(b)
        row.addStretch()
        self.input_buttons = {}
        for label, kinds, fn, tip in (
                ("Edit table…", ("cone", "photogrammetry"), self.edit_table,
                 "The table of this kind (R1b): type, paste or read rows; each row checked before saving"),
                ("Import…", ("cone",), lambda: self.win.inputs.import_cones(),
                 "A CSV / TSV of cones: with a scan column, probe values per scan (cones_import.csv as it is); "
                 "without, world coordinates (ID, X, Y, Z, σ)"),
                ("Read file…", ("photogrammetry",), lambda: self.win.inputs.read_photogrammetry(),
                 "The vendor's CSV, checked as 'cloudet photogrammetry import' checks it; saved to "
                 "registration/photogrammetry.json")):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.win.guard(f))
            row.addWidget(b)
            self.input_buttons[label] = (b, kinds)
        lay.addLayout(row)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        lay.addWidget(self.caption)
        t = QTableWidget(0, len(self.HEADERS))
        t.setHorizontalHeaderLabels(self.HEADERS)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.setSortingEnabled(True)
        lay.addWidget(t, 1)
        self.table = t
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        for b, kinds in self.input_buttons.values():
            b.setVisible(self.kind in kinds)

    def edit_table(self) -> None:
        self.win.inputs.edit_table("photogrammetry" if self.kind == "photogrammetry" else "cones")

    def set_kind(self, kind) -> None:
        self.kind = kind
        self.filter_buttons[kind].setChecked(True)
        self._sync_buttons()
        self.fill()

    def fill(self) -> None:
        from cloudet.app2.observations import TEST_NOTE, observation_rows

        win = self.win
        doc = win.registration_doc
        if win.project_root is None or win.settings is None:
            return
        try:
            rows = observation_rows(win.project_root, win.settings.registration, doc, scans=win.scans)
        except (OSError, ValueError) as e:
            rows = []
            win.status(f"the observations cannot be read: {e}")
        self.rows = [r for r in rows if self.kind is None or r.kind == self.kind]
        what = (f"run {win.run_name()} · residuals of the fit · test: Baarda, weights kept" if doc else
                "not adjusted: the inputs only (residual and test empty)")
        n_use = sum(1 for r in self.rows if r.status == "use")
        self.caption.setText(f"{what} · {len(self.rows)} rows, {n_use} used · {TEST_NOTE}")
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            vals = (r.kind, r.scans, r.target, r.residual, r.sigma, r.test,
                    "" if r.p is None else f"{r.p:.2g}", r.status)
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole + 1, r.key)
                it.setToolTip(v)
                if c == 6 and r.p is not None:
                    it.setData(Qt.UserRole, r.p)
                    if r.p < 0.01:
                        it.setForeground(QBrush(RED))
                if r.status != "use":
                    it.setForeground(QBrush(GREY))
                t.setItem(i, c, it)
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()

    def select_keys(self, keys) -> int:
        """The rows of ``keys`` selected (the tree's choice shown in the table); returns how many."""
        keys = set(keys)
        t = self.table
        t.clearSelection()
        n, first = 0, None
        mode = t.selectionMode()
        t.setSelectionMode(QAbstractItemView.MultiSelection)
        for i in range(t.rowCount()):
            it = t.item(i, 0)
            if it is not None and it.data(Qt.UserRole + 1) in keys:
                t.selectRow(i)
                n += 1
                first = first if first is not None else it
        t.setSelectionMode(mode)
        if first is not None:
            t.scrollToItem(first)
        return n

    def selected_keys(self) -> list:
        return [self.table.item(ix.row(), 0).data(Qt.UserRole + 1)
                for ix in self.table.selectionModel().selectedRows()]
