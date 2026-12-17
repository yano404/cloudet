"""Show the differences between two registration solutions."""

from __future__ import annotations

from html import escape

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget,
)

from cloudet.data.scans import natural_key
from cloudet.gui.common.appearance import CAUTION_COLOUR, PROBLEM_COLOUR
from cloudet.gui.common.input_names import solution_input_names
from cloudet.gui.common.notices import Notice
from cloudet.gui.common.scene_content import CameraFit
from cloudet.gui.common.record_items import KEY_ROLE, UNCERTAINTY_HEADING, RecordCell, RecordRow, report_table
from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, AlignmentLimit, aligned_moves, alignment_reference

from .comparison_marks import comparison_geometry

ORANGE, RED = QColor(CAUTION_COLOUR), QColor(PROBLEM_COLOUR)
ALIGNMENT_NOTICES = {
    AlignmentLimit.TOO_FEW_CENTRES: "Not aligned by all scans: fewer than three scan centres are available.",
    AlignmentLimit.RANK_DEFICIENT: "Not aligned by all scans: the scan centres lie on a line, so its rotation is undetermined.",
    AlignmentLimit.NO_COMMON_SCAN: "The solutions have no scan in common.",
}


class CompareView(QWidget):
    """Show how two saved solutions differ, in a table and in 3D."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        lay = QVBoxLayout(self)
        self.head = QLabel("Choose two solutions in the Solutions tab.")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        row = QHBoxLayout()
        row.addWidget(QLabel("align by"))
        self.align = QComboBox()
        self.align.addItem(ALIGN_ALL, ALIGN_ALL)
        self.align.addItem(ALIGN_FIXED, ALIGN_FIXED)
        self.align_tip = ("How the two solutions are put on each other before each scan's difference: "
                          "least squares over each scan's box corners and centre, or the fixed scan's pose.")
        self.align.setToolTip(self.align_tip)
        self.align.currentTextChanged.connect(lambda _t: self.window.guard(self.realign))
        row.addWidget(self.align)
        self.common = QLabel("")
        self.common.setWordWrap(True)
        self.common.setToolTip("The overall translation and rotation removed before comparing individual scans.")
        row.addWidget(self.common, 1)
        lay.addLayout(row)
        self.alignment_notice = Notice(role="caution")
        self.alignment_notice.hide()
        lay.addWidget(self.alignment_notice)
        self.tabs = QTabWidget()
        self.moved = report_table(("scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"),
                                 sortable=True)
        self.moved.horizontalHeader().setStretchLastSection(False)
        self.moved.selectionModel().selectionChanged.connect(lambda: self.window.guard(self._row_chosen))
        self.moved_head = QLabel("")
        self.moved_head.setObjectName("muted")
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.moved_head)
        pl.addWidget(self.moved, 1)
        self.tabs.addTab(page, "Scans moved")
        self.left = report_table(("observation", "χ² / dof", "p"), stretch_last=True)
        self.tabs.addTab(self.left, "Left out")
        help_text = "1σ standard uncertainty for this observation type in the solution."
        self.weights = report_table(("type", UNCERTAINTY_HEADING, UNCERTAINTY_HEADING), stretch_last=True,
                                    header_help={1: help_text, 2: help_text})
        self.tabs.addTab(self.weights, "Weights")
        lay.addWidget(self.tabs, 1)
        self.res = None
        self.pair: tuple[str, str] | None = None
        self.labels: tuple[str, str] | None = None
        self._geometry = None
        self._shown_scene = None

    def realign(self) -> None:
        """Recompute the displayed scan moves using the selected alignment basis."""
        if self.res is not None and self.labels is not None and self.pair is not None:
            self.res["moves"] = aligned_moves(**{**self.res["align"], "mode": self.align.currentData()})
            self.show_result(self.res, *self.labels, pair=self.pair, keep_tab=True)

    # ---------------------------------------------------------------- the tables

    def show_result(self, res: dict, la: str, lb: str, *, pair: tuple[str, str], keep_tab: bool = False) -> None:
        """The two solutions' comparison shown; the scan chosen before chosen again by its name (its row moves),
        none when it is not in the result. A new comparison opens Scans moved; another alignment keeps the tab."""
        chosen = self.chosen()
        self.res, self.pair, self.labels = res, pair, (la, lb)
        self._geometry = comparison_geometry(res, self.labels, self.picked)
        self._shown_scene = None
        what = "; ".join(f"{name} {after}" + (f" (was {before})" if before else "")
                         for name, before, after in res["differs"]) or "Same registration choices"
        details = solution_input_names(res.get("inputs", ()))
        inputs = f" · different inputs: {details}" if details else ""
        self.head.setText(f"{escape(lb)}: {escape(what + inputs)}")
        self.head.setToolTip(f"what differs: {lb} against {la}\nNot yet: the comparison with one solution's weights "
                             "held, and the final quantities")
        mv = res["moves"]
        self._show_alignment(res["align"], mv.mode)
        self.alignment_notice.set_notice(ALIGNMENT_NOTICES.get(mv.limit, ""))
        self.common.setText(mv.common_text() if mv.limit is None else "")
        relative = f" · relative to {mv.anchor}" if mv.anchor else ""
        if mv.anchor and mv.anchor == res["align"]["fixed"]:
            relative += " (the fixed scan)"
        self.moved_head.setText(f"{lb} − {la}{relative} · axes of {la} · translation µm, rotation µrad (right-handed)")
        table = self.moved
        table.records.present_records(_scan_move(scan, delta, rotation, reference=scan == mv.anchor)
                                       for scan, delta, rotation in mv.moves)
        table.sortByColumn(1, Qt.DescendingOrder)
        table.resizeColumnsToContents()
        if chosen is not None and self.chosen() != chosen:
            self.picked(chosen)
        self._fill_comparison(self.left, self._left_rows(res, la, lb))
        self.weights.records.describe_column(1, f"{UNCERTAINTY_HEADING} · {la}")
        self.weights.records.describe_column(2, f"{UNCERTAINTY_HEADING} · {lb}")
        self._fill_comparison(self.weights, [(kind, first, second, "") for kind, (first, second) in res["sigmas"].items()])
        if not keep_tab:
            self.tabs.setCurrentIndex(0)
        self.show_arrows(keep_camera=keep_tab)

    def _show_alignment(self, alignment, mode):
        shared = alignment["Ta"].keys() & alignment["Tb"].keys()
        fixed = alignment["fixed"]
        anchor = alignment_reference(shared, fixed)
        label, tip = ALIGN_FIXED, self.align_tip
        if fixed not in shared and anchor is not None:
            label = f"{anchor} (reference)"
            tip += f"\nThere is no shared fixed scan. {anchor} is the first shared scan by name."
        with QSignalBlocker(self.align):
            self.align.setItemText(self.align.findData(ALIGN_FIXED), label)
            self.align.setCurrentIndex(self.align.findData(mode))
        self.align.setToolTip(tip)

    def _left_rows(self, res, la, lb) -> list:
        rows = []
        for block in res["left_out"]:
            leaver = la if block["leaver"] == res["a"] else lb
            rows.append((f"left out by {leaver}", "", "", "head"))
            if block["note"]:
                rows.append((block["note"], "", "", ""))
            for what, t_, why in block["rows"]:
                if t_ is None:
                    rows.append((what, "—", why, ""))
                else:
                    rows.append((what, f"{t_.chi2:.1f} / {t_.dof}", f"{t_.p:.2g}",
                                 {"strong": "red", "suspect": "orange", "ok": ""}[self.window.project_state.view.settings.rules.test_level(t_.p)]))
        return rows or [("nothing left out by one and used by the other", "", "", "")]

    @staticmethod
    def _fill_comparison(table, rows):
        font = QFont()
        font.setBold(True)
        records = []
        for index, (label, first, second, tag) in enumerate(rows):
            colour = {"red": RED, "orange": ORANGE}.get(tag)
            roles = ((Qt.FontRole, font),) if tag == "head" else ()
            cells = tuple(RecordCell(text, text, colour=colour if column else None, other_roles=roles)
                          for column, text in enumerate((label, first, second)))
            records.append(RecordRow(index, cells))
        table.records.present_records(records)
        table.resizeColumnsToContents()

    # ---------------------------------------------------------------- table ↔ 3D

    def chosen(self) -> str | None:
        """The scan of the row chosen in Scans moved (the one the 3D view colours: one place holds it)."""
        rows = self.moved.selectionModel().selectedRows() if self.moved.selectionModel() else []
        return rows[0].data(KEY_ROLE) if rows else None

    def _row_chosen(self) -> None:
        if not self.moved.records.presenting:
            self.show_arrows(keep_camera=True)

    def picked(self, sid, _modifiers=None) -> None:
        """Select the table row for the mark hit in the 3D view."""
        index = self.moved.index_for_row(sid)
        if index.isValid():
            self.moved.selectRow(index.row())

    # ---------------------------------------------------------------- the 3D view

    def show_arrows(self, keep_camera: bool = False) -> None:
        """Show the comparison on Solutions and restyle its selection in place."""
        if self._geometry is None or self.window.register_panes.tabs.currentWidget() is not self.window.register_panes.solutions_tab.page:
            return
        fit = CameraFit.KEEP if keep_camera else CameraFit.SCANS
        scene = self._geometry.highlight(self.chosen(), fit)
        view = self.window.placed_view
        if self._shown_scene is not None and view.content is self._shown_scene:
            view.restyle(scene)
        else:
            view.show_focus(scene)
        self._shown_scene = scene


def _scan_move(scan, delta, rotation, *, reference):
    label = f"{scan} (reference)" if reference else scan
    cells = [RecordCell(label, sort_value=tuple(natural_key(scan.removeprefix("scan_"))))]
    alignment = Qt.AlignRight | Qt.AlignVCenter
    if delta is None:
        cells += [RecordCell("not in both", sort_value=float("-inf"), alignment=alignment)]
        cells += [RecordCell(sort_value=float("-inf"), alignment=alignment) for _ in range(7)]
    else:
        for vector in (delta, rotation):
            size = float(np.linalg.norm(vector))
            cells.append(RecordCell(f"{size:.0f}", sort_value=size, alignment=alignment))
            cells.extend(RecordCell(_signed_component(value), sort_value=float(value), alignment=alignment)
                         for value in vector)
    return RecordRow(scan, tuple(cells))


def _signed_component(value):
    digits = f"{abs(value):.0f}"
    if digits == "0":
        return digits
    return ("−" if value < 0 else "+") + digits
