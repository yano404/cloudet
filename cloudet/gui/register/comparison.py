"""Show the differences between two registration solutions."""

from __future__ import annotations

from html import escape

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.gui.common.scene_content import Arrow, CameraFit, LabelledPoint, PickTarget, SceneContent, Stroke
from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, aligned_moves

from .comparison_marks import comparison_marks

ORANGE, RED = QColor("#b45309"), QColor("#b00020")
_COMPARE_BLUE = "#193b78"
_COMPARE_ORANGE = "#c45a12"


class CompareView(QWidget):
    """Show how two saved solutions differ, in a table and in 3D."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        self.head = QLabel("Choose two solutions in the Solutions tab.")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        row = QHBoxLayout()
        row.addWidget(QLabel("align by"))
        self.align = QComboBox()
        self.align.addItems([ALIGN_ALL, ALIGN_FIXED])
        self.align_tip = ("How the two solutions are put on each other before each scan's difference: "
                          "least squares over each scan's box corners and centre, or the fixed scan's pose.")
        self.align.setToolTip(self.align_tip)
        self.align.currentTextChanged.connect(lambda _t: self.win.guard(self.realign))
        row.addWidget(self.align)
        self.common = QLabel("")
        self.common.setWordWrap(True)
        self.common.setToolTip("The overall translation and rotation removed before comparing individual scans.")
        row.addWidget(self.common, 1)
        lay.addLayout(row)
        self.tabs = QTabWidget()
        self.moved = self._table(("scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"),
                                 sortable=True)
        self.moved.horizontalHeader().setStretchLastSection(False)
        self.moved.itemSelectionChanged.connect(lambda: self.win.guard(self._row_chosen))
        self.moved_head = QLabel("")
        self.moved_head.setObjectName("muted")
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.moved_head)
        pl.addWidget(self.moved, 1)
        self.tabs.addTab(page, "Scans moved")
        self.left = self._table(("observation", "χ² / dof", "p"))
        self.tabs.addTab(self.left, "Left out")
        self.weights = self._table(("type", "σ", "σ"))
        self.tabs.addTab(self.weights, "Weights")
        lay.addWidget(self.tabs, 1)
        self.table = self.moved  # (tests and older callers)
        self.res = None
        self.scene_revision = 0

    @staticmethod
    def _table(headers, sortable=False) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(list(headers))
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.setSortingEnabled(sortable)
        return t

    def realign(self) -> None:
        if self.res is not None:
            self.res["moves"] = aligned_moves(**{**self.res["align"], "mode": self.align.currentText()})
            self.show_result(self.res, *self.labels, keep_tab=True)

    # ---------------------------------------------------------------- the tables

    def show_result(self, res: dict, la: str, lb: str, keep_tab: bool = False) -> None:
        """The two solutions' comparison shown; the scan chosen before chosen again by its name (its row moves),
        none when it is not in the result. A new comparison opens Scans moved; another alignment keeps the tab."""
        chosen = self.chosen()
        self.res, self.labels = res, (la, lb)
        self.scene_revision += 1
        what = "; ".join(f"{w} {b}" + (f" (was {a})" if a else "") for w, a, b in res["differs"]) or "nothing"
        inputs = (" · inputs read: another version of " + ", ".join(res["inputs"])) if res.get("inputs") else ""
        self.head.setText(f"{escape(lb)}: {escape(what + inputs)}")
        self.head.setToolTip(f"what differs: {lb} against {la}\nNot yet: the comparison with one solution's weights "
                             "held, and the final quantities")
        mv = res["moves"]
        self.common.setText(mv.common_text())
        self.moved_head.setText(f"{lb} − {la} · axes of {la} · translation µm, rotation µrad (right-handed)")
        t = self.moved
        t.blockSignals(True)
        t.clearSelection()
        t.setSortingEnabled(False)
        rows = [(s_, d, r) for s_, d, r in mv.moves]
        t.setRowCount(len(rows))
        for i, (sid, d, r) in enumerate(rows):
            vals = [(sid.replace("scan_", ""), _natural(sid))]
            if d is None:
                vals.append(("not in both", float("-inf")))
                vals.extend([("", float("-inf"))] * (t.columnCount() - 2))
            else:
                for vector in (d, r):
                    size = float(np.linalg.norm(vector))
                    vals.append((f"{size:.0f}", size))
                    vals.extend((f"{value:+.0f}".replace("-", "−"), float(value)) for value in vector)
            for j, (text, key) in enumerate(vals):
                it = _SortItem(text, key)
                if j:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                it.setData(Qt.UserRole, sid)
                t.setItem(i, j, it)
        t.setSortingEnabled(True)
        t.sortItems(1, Qt.DescendingOrder)
        t.resizeColumnsToContents()
        t.setColumnWidth(0, max(48, min(t.columnWidth(0), 70)))
        for i in range(t.rowCount()):
            if t.item(i, 0).data(Qt.UserRole) == chosen:
                t.selectRow(i)
        t.blockSignals(False)
        self._fill(self.left, self._left_rows(res, la, lb))
        self.weights.setHorizontalHeaderLabels(["type", f"σ · {la}", f"σ · {lb}"])
        self._fill(self.weights, [(w, a, b, "") for w, (a, b) in res["sigmas"].items()])
        if not keep_tab:
            self.tabs.setCurrentIndex(0)
        self.show_arrows(keep_camera=keep_tab)

    def _left_rows(self, res, la, lb) -> list:
        rows = []
        for block in res["left_out"]:
            leaver = la if block["leaver"] == res["a"] else lb
            rows.append((f"left out by {leaver}", "", "", "head"))
            if block["note"]:
                rows.append((block["note"], "", "", ""))
            if block["total"] is not None:
                c2, dof, p = block["total"]
                n = sum(1 for _w, t_, _y in block["rows"] if t_ is not None)
                rows.append((f"the {n} together", f"{c2:.1f} / {dof}", f"{p:.2g}", ""))
            for what, t_, why in block["rows"]:
                if t_ is None:
                    rows.append((what, "—", why, ""))
                else:
                    rows.append((what, f"{t_.chi2:.1f} / {t_.dof}", f"{t_.p:.2g}",
                                 {"strong": "red", "suspect": "orange", "ok": ""}[self.win.settings.rules.test_level(t_.p)]))
        return rows or [("nothing left out by one and used by the other", "", "", "")]

    @staticmethod
    def _fill(t, rows) -> None:
        t.setRowCount(len(rows))
        for i, (a, b, c, tag) in enumerate(rows):
            for j, v in enumerate((a, b, c)):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if tag == "head":
                    f = QFont()
                    f.setBold(True)
                    it.setFont(f)
                elif tag == "red" and j > 0:
                    it.setForeground(QBrush(RED))
                elif tag == "orange" and j > 0:
                    it.setForeground(QBrush(ORANGE))
                t.setItem(i, j, it)
        t.resizeColumnsToContents()

    # ---------------------------------------------------------------- table ↔ 3D

    def chosen(self) -> str | None:
        """The scan of the row chosen in Scans moved (the one the 3D view colours: one place holds it)."""
        rows = self.moved.selectionModel().selectedRows() if self.moved.selectionModel() else []
        return self.moved.item(rows[0].row(), 0).data(Qt.UserRole) if rows else None

    def _row_chosen(self) -> None:
        self.show_arrows(keep_camera=True)

    def picked(self, sid) -> None:
        """Select the table row for the mark hit in the 3D view."""
        for i in range(self.moved.rowCount()):
            if self.moved.item(i, 0).data(Qt.UserRole) == sid:
                self.moved.selectRow(i)
                return

    # ---------------------------------------------------------------- the 3D view

    def marks(self):
        """Return the geometry and scales used to draw this comparison."""
        return comparison_marks(self.res)

    def show_arrows(self, keep_camera: bool = False) -> None:
        """The 3D view: light grey scans, dark blue movement marks and the chosen scan in orange. Drawn while the
        Solutions tab is shown (the 3D view is another tab's otherwise)."""
        if self.res is None or self.win.tabs.currentWidget() is not self.win.solutions_tab.page:
            return
        marks, k, per90, radius = self.marks()
        if not marks:
            return
        chosen = self.chosen()
        arrows, strokes, tips, points, targets = [], [], [], [], []
        for sid, centre, end, axis, arc, _, _ in marks:
            bold = sid == chosen
            colour = _COMPARE_ORANGE if bold else _COMPARE_BLUE
            arrows.append(Arrow(sid, centre, end, colour, 2.2 if bold else 1.0))
            targets.append(PickTarget(sid, np.array([centre, end]), True))
            for index, (start, stop) in enumerate(axis):
                dash = np.array([start, stop])
                strokes.append(Stroke((sid, "axis", index), dash, colour, 3.0 if bold else 2.0, front=True))
                targets.append(PickTarget(sid, dash, True))
            if len(arc) >= 2:
                needle = np.array([centre, arc[0]])
                strokes.append(Stroke((sid, "needle"), needle, colour, 1.75 if bold else 1.0, front=True))
                strokes.append(Stroke((sid, "arc"), arc, colour, 3.25 if bold else 2.0, front=True))
                targets.extend((PickTarget(sid, needle, True), PickTarget(sid, arc, True)))
                tangent = arc[-1] - arc[-2]
                if (segment := np.linalg.norm(tangent)) > 0:
                    radial = (arc[-1] - centre) / radius
                    tip_length = min(radius * (0.23 if bold else 0.17), 2 * np.linalg.norm(arc[-1] - arc[0]))
                    base = arc[-1] - tangent * (tip_length / segment)
                    wing = radial * tip_length * 0.32
                    tips.append(Stroke(sid, np.array([arc[-1], base + wing, base - wing]), colour,
                                       2.25 if bold else 1.25, front=True, closed=True))
            points.append(LabelledPoint(sid, centre, colour, sid.removeprefix("scan_"), 9 if bold else 6,
                                        front=True, bare_label=True))
        align = self.res["align"]
        scene = SceneContent(
            scans=tuple(align["Ta"]), transforms=align["Ta"], uniform_scan_colour="#f0f0f0",
            selected_scan=chosen, selected_scan_colour="#f8e4d2", on_pick=self.picked,
            scan_opacity=1.0, scan_stride=4, comparison=self.res, comparison_revision=self.scene_revision,
            display_result=f"Compared {self.labels[0]} and {self.labels[1]}", targets=tuple(targets),
            points=tuple(points), arrows=tuple(arrows), strokes=tuple(strokes), tips=tuple(tips),
            fit=CameraFit.KEEP if keep_camera else CameraFit.SCANS,
            label=f"arrow: translation ×{k:g} · arc: rotation, {per90:g} µrad = 90° · "
                  f"orange: the scan chosen · axes of {self.labels[0]}",
        )
        view = self.win.view3d
        previous = view.content
        if (previous is not None and previous.comparison is not None
                and previous.comparison_revision == self.scene_revision):
            view.restyle(scene)
        else:
            view.show_focus(scene)
        self.arrow_scale = k


class _SortItem(QTableWidgetItem):
    """A cell sorted by its number (or its text), not by its words."""

    def __init__(self, text, key):
        super().__init__(text)
        self.key = key

    def __lt__(self, other):
        a, b = self.key, getattr(other, "key", None)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        if isinstance(a, tuple) and isinstance(b, tuple):
            return a < b
        return str(self.text()) < str(other.text())


def _natural(sid: str) -> tuple:
    """A scan's name sorted by its number: scan_2 before scan_10, scan_1 before scan_1a."""
    import re

    m = re.match(r"(?:scan_)?(\d+)(.*)", sid)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 9, sid)
