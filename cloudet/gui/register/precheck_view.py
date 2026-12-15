"""Show the network ties, weakest directions, and readiness to Adjust."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.gui.common.appearance import PROBLEM_COLOUR
from cloudet.gui.common.notices import Notice
from cloudet.gui.common.record_items import UNCERTAINTY_HEADING, RecordCell, RecordRow, report_table
from cloudet.register.adjustment_inputs import kinds_text, observation_kinds
from cloudet.register.precheck import changes

__all__ = ["PrecheckView"]

RED = QColor(PROBLEM_COLOUR)


class PrecheckView(QWidget):
    overlap_chosen = Signal(object)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        self.head = Notice("Run Pre-check to see how the scans are linked.")
        lay.addWidget(self.head)
        self.overlap_notice = QLabel("Compute overlaps to see the shapes of the overlaps marked —.")
        self.overlap_notice.setWordWrap(True)
        self.overlap_notice.hide()
        lay.addWidget(self.overlap_notice)
        headers = ("scan", f"{UNCERTAINTY_HEADING} (µm)", "change", "to the world", "linked to other scans by")
        help_text = {1: "1σ standard uncertainty for translation at the scan's centre, using the prior weights."}
        self.table = report_table(headers, header_help=help_text, stretch_last=True)
        self.table.clicked.connect(self._select_row)
        self.table.activated.connect(self._select_row)
        lay.addWidget(self.table, 1)
        self.foot = QLabel("")
        self.foot.setWordWrap(True)
        lay.addWidget(self.foot)

    def show_empty(self):
        """Clear the diagnostics when there are no scans to check."""
        self.head.set_notice("No scans yet.", role="muted")
        self.table.records.present_records(())
        self.overlap_notice.hide()
        self.foot.hide()

    def show_result(self, pc, previous, params) -> None:
        """Show which poses the inputs determine and the change from the last check."""
        t = self.table
        moved = changes(previous, pc)
        positions = any(r.position for r in pc.scans)
        t.records.describe_column(0, "device position" if positions else "scan")
        self.overlap_notice.setVisible(any(hold.needs_compute for hold in pc.overlaps))
        rows = []
        for scan in pc.scans:
            name = f"{scan.position} · {', '.join(scan.members)}" if scan.position else scan.scan
            sigma = "" if scan.t_std_um is None else f"{scan.t_std_um:.0f}"
            values = (name, sigma, moved.get(scan.scan, ""), scan.world, scan.links_text())
            colour = RED if scan.world == "not tied" else None
            rows.append(RecordRow(("scan", scan.scan), tuple(RecordCell(text, text, colour=colour) for text in values)))
        if pc.overlaps:
            title = ("overlaps", "which directions they hold (by the faces they share)", "", "", "")
            rows.append(RecordRow("overlaps", tuple(RecordCell(text, text, colour=QColor(120, 120, 120)) for text in title)))
            for hold in pc.overlaps:
                pair = hold.source, hold.target
                label = f"{hold.source.replace('scan_', '')}–{hold.target.replace('scan_', '')}"
                details = hold.text()
                explanation = RecordCell("—" if hold.needs_compute else details, details)
                cells = (RecordCell(label, label), RecordCell(), RecordCell(), RecordCell(), explanation)
                rows.append(RecordRow(frozenset(pair), cells, pair))
        t.records.present_records(rows)
        t.resizeColumnsToContents()
        used = kinds_text({"used_observations": observation_kinds(params)})
        unit = "device positions" if positions else "scans"
        verdict = (f"✓ {len(pc.scans)} {unit} determined, Adjust can run" if pc.ok else
                   f"✗ Adjust stopped: {pc.reason}")
        self.head.set_notice(verdict, role="information" if pc.ok else "problem")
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


    def _select_row(self, index):
        pair = self.table.record_at(index)
        if pair is not None:
            self.overlap_chosen.emit(pair)

    def choose_overlap(self, selection):
        """Show the same selected overlap as in the connections diagram."""
        key = frozenset(selection.pair) if selection is not None else None
        index = self.table.index_for_row(key)
        self.table.selectionModel().setCurrentIndex(index, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        if not index.isValid():
            self.table.clearSelection()
