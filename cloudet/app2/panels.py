"""The right-hand summary (stage 1: the solution's state and the weights; layout design R5's ① and ④) and the table
below the 3D view (the observations of the registration in use, with which solution and which test they are)."""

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

__all__ = ["CLASS_WORDS", "ObservationsTable", "SummaryPanel", "observation_rows", "summary_lines"]

CLASS_WORDS = {"markers": "cones", "markers:sticker": "stickers", "markers:sticker:normal": "sticker normal",
               "markers:sticker:tangent": "sticker in-plane", "edges": "ICP overlaps",
               "photogrammetry": "photogrammetry"}
RED = QColor("#b00020")
GREY = QColor(140, 140, 140)


def summary_lines(doc: dict | None, n_excluded_recorded: int = 0) -> tuple[list[str], list[str]]:
    """(① solution, ④ weights) lines of the registration in use."""
    from cloudet.registration.inputs import kinds_text, reference_text

    if not doc:
        return ["not adjusted yet (Adjust: in the current window for now)"], []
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


def _norm_um(v) -> float | None:
    if v is None:
        return None
    return float(sum(x * x for x in v) ** 0.5) * 1e3


def observation_rows(doc: dict | None) -> list[dict]:
    """The rows of the table: kind, scans, target, residual, σ, test, p, status."""
    rows = []
    if not doc:
        return rows
    for o in doc.get("observations", []):
        t = o.get("test")
        kind = "sticker" if o.get("kind") == "sticker" else "cone"
        r = _norm_um(o.get("residual_mm"))
        rows.append({"kind": kind, "scans": o["scan"], "target": f"{o['marker']} · xyz",
                     "residual": "" if r is None else f"{r:.0f} µm", "sigma": f"{o.get('sigma_mm', 0) * 1e3:.0f} µm",
                     "test": "" if not t else f"Baarda, {t['dof']} dof", "p": None if not t else t["p"],
                     "status": "use" if o.get("use", True) else "not used"})
    for p in (doc.get("photogrammetry") or {}).get("points", []):
        t = p.get("test")
        r = _norm_um(p.get("residual_mm"))
        rows.append({"kind": "photogrammetry", "scans": "—", "target": f"{p['name']} ↔ {p['marker']}",
                     "residual": "" if r is None else f"{r:.0f} µm", "sigma": f"{p.get('sigma_mm', 0) * 1e3:.0f} µm",
                     "test": "" if not t else f"Baarda, {t['dof']} dof", "p": None if not t else t["p"], "status": "use"})
    for e in doc.get("edges", []):
        if not e.get("used") and not str(e.get("reason", "")).startswith("excluded"):
            continue
        t = e.get("test")
        chi = f"χ²/dof {e['chi2'] / e['dof']:.2f}" if e.get("dof") else ""
        rows.append({"kind": "ICP overlap", "scans": f"{e['source']} ↔ {e['target']}", "target": "6 dof",
                     "residual": chi, "sigma": "", "test": "" if not t else f"Baarda, {t['dof']} dof",
                     "p": None if not t else t["p"], "status": "use" if e.get("used") else e.get("reason", "")})
    return rows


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
    HEADERS = ("type", "scans", "target · component", "residual", "σ obs", "test", "p", "status")
    FILTERS = (("All", None), ("Cones", "cone"), ("Stickers", "sticker"), ("ICP overlaps", "ICP overlap"),
               ("Photogrammetry", "photogrammetry"))

    def __init__(self, win):
        self.win = win
        self.kind = None
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("<b>OBSERVATIONS</b>"))
        self.group = QButtonGroup(self.widget)
        for text, kind in self.FILTERS:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(kind is None)
            b.clicked.connect(lambda _=False, k=kind: self.set_kind(k))
            self.group.addButton(b)
            row.addWidget(b)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        row.addWidget(self.caption, 1)
        lay.addLayout(row)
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

    def set_kind(self, kind) -> None:
        self.kind = kind
        self.fill()

    def fill(self) -> None:
        doc = self.win.registration_doc
        rows = [r for r in observation_rows(doc) if self.kind is None or r["kind"] == self.kind]
        self.caption.setText(f"run {self.win.run_name()} · residuals of the fit · test: Baarda, weights kept "
                             f"(the quick test; Check's exact one is a later stage) · {len(rows)} rows")
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = (r["kind"], r["scans"], r["target"], r["residual"], r["sigma"], r["test"],
                    "" if r["p"] is None else f"{r['p']:.2g}", r["status"])
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c == 6 and r["p"] is not None:
                    it.setData(Qt.UserRole, r["p"])
                    if r["p"] < 0.01:
                        it.setForeground(QBrush(RED))
                if r["status"] not in ("use",):
                    it.setForeground(QBrush(GREY))
                t.setItem(i, c, it)
        t.setSortingEnabled(True)
