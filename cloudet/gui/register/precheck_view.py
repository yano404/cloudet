"""Show the network ties, weakest directions, and readiness to Adjust."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from cloudet.gui.common.appearance import PROBLEM_COLOUR
from cloudet.register.adjustment_inputs import kinds_text, observation_kinds
from cloudet.register.precheck import changes

__all__ = ["PrecheckView"]

RED = QColor(PROBLEM_COLOUR)


class PrecheckView(QWidget):
    overlap_chosen = Signal(object)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        self.head = QLabel("Run Pre-check to see how the scans are linked.")
        lay.addWidget(self.head)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["scan", "1σ µm (prior σ)", "change", "to the world", "linked to other scans by"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemClicked.connect(self._select_row)
        self.table.itemActivated.connect(self._select_row)
        self.overlap_rows = {}
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        self.foot = QLabel("")
        self.foot.setWordWrap(True)
        lay.addWidget(self.foot)

    def show_result(self, pc, previous, params) -> None:
        t = self.table
        moved = changes(previous, pc)
        positions = any(r.position for r in pc.scans)
        t.horizontalHeaderItem(0).setText("device position" if positions else "scan")
        rows = [((f"{r.position} · {', '.join(r.members)}" if r.position else r.scan),
                 "" if r.t_std_um is None else f"{r.t_std_um:.0f}", moved.get(r.scan, ""), r.world,
                 r.links_text(), False) for r in pc.scans]
        self.overlap_rows = {}
        pairs = {}
        if pc.overlaps:
            rows.append(("overlaps", "which directions they hold (by the faces they share)", "", "", "", True))
            for hold in pc.overlaps:
                pair = hold.source, hold.target
                self.overlap_rows[frozenset(pair)] = len(rows)
                pairs[len(rows)] = pair
                rows.append((f"{hold.source.replace('scan_', '')}–{hold.target.replace('scan_', '')}",
                             "", "", "", hold.text(), False))
        with QSignalBlocker(t):
            t.clearSelection()
            t.setRowCount(len(rows))
            for i, (*cells, head) in enumerate(rows):
                for j, value in enumerate(cells):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    item.setData(Qt.UserRole, pairs.get(i))
                    if head:
                        item.setForeground(QBrush(QColor(120, 120, 120)))
                    elif cells[3] == "not tied":
                        item.setForeground(QBrush(RED))
                    t.setItem(i, j, item)
        t.resizeColumnsToContents()
        used = kinds_text({"used_observations": observation_kinds(params)})
        unit = "device positions" if positions else "scans"
        verdict = (f"✓ {len(pc.scans)} {unit} determined, Adjust can run" if pc.ok else
                   f"<span style='color:{PROBLEM_COLOUR}'>✗ Adjust stopped: {pc.reason}</span>")
        self.head.setText(verdict)
        self.foot.setText("Positions whose cones may shift: " + (", ".join(pc.cone_shift_positions) or "none")
                          if pc.ok and params.cone_position_shifts else "")
        self.head.setToolTip(f"1σ with the prior σ (before VCE)\nUses: {used} · frame: {pc.reference}\n" + "1σ: the largest translation at the scan's centre, from solving the next Adjust's inputs "
                          "and settings with the prior σ (every weight scale 1, before VCE; nothing saved): it does not "
                          "depend on any solution, and leaving an observation out never makes it smaller. The 1σ after "
                          "Adjust (weights estimated) is in Registration. Largest "
                          "first; no mark of \"weak\": the goal is judged on the measured quantities in Measure. Change: since the "
                          "Pre-check before (for other settings or inputs; empty: no change). "
                          "Overlaps: faces found in the downsampled points used by ICP, the 1σ along each face's "
                          "normal and the weakest direction, as the adjustment weighs the overlap (including the shared overlap error). Stickers "
                          "shared are not listed. Runs again when a setting or an input changes.")
        self.foot.setVisible(bool(self.foot.text()))


    def _select_row(self, item):
        pair = item.data(Qt.UserRole)
        if pair is not None:
            self.overlap_chosen.emit(pair)

    def choose_overlap(self, selection):
        """Show the same selected overlap as in the connections diagram."""
        with QSignalBlocker(self.table):
            row = self.overlap_rows.get(frozenset(selection.pair)) if selection is not None else None
            if row is None:
                self.table.clearSelection()
            else:
                self.table.selectRow(row)
