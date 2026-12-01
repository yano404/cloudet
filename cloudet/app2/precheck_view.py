"""R4 in the middle: the Pre-check's table — per scan, how it is tied to the world, what links it to other scans,
its weakest direction (1σ); per ICP overlap used, which translation directions it holds; and whether Adjust may
run (an undetermined unknown stops it, with why)."""

from __future__ import annotations

from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

__all__ = ["PrecheckView"]

ORANGE, RED = QColor("#b45309"), QColor("#b00020")


class PrecheckView(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        self.head = QLabel("<b>Pre-check — before adjusting</b>")
        lay.addWidget(self.head)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["scan", "tied to world by", "linked to other scans by", "weak (1σ)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        self.foot = QLabel("")
        self.foot.setWordWrap(True)
        lay.addWidget(self.foot)

    def show_result(self, pc, params) -> None:
        from cloudet.registration.inputs import kinds_text, observation_kinds
        from cloudet.registration.precheck import HELD_RATIO, WEAK_UM

        t = self.table
        rows = [(r.scan, r.world, r.links_text(),
                 "" if r.t_std_um is None else f"{r.t_dir} {r.t_std_um:.0f} µm · rot {r.r_std_urad:.0f} µrad",
                 r.weak or r.world == "not tied") for r in pc.scans]
        if pc.overlaps:
            rows.append(("overlaps", "which directions they hold", "", "", None))
            rows += [(f"{o.source.replace('scan_', '')}–{o.target.replace('scan_', '')}", o.text(), "", "",
                      o.held() < 3) for o in pc.overlaps]
        t.setRowCount(len(rows))
        for i, (a, b, c, d, flag) in enumerate(rows):
            for j, v in enumerate((a, b, c, d)):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if flag is None:
                    it.setForeground(QBrush(QColor(120, 120, 120)))
                elif flag and j in (0, 3) or (flag and a.count("–") == 1 and j == 1):
                    it.setForeground(QBrush(RED if b == "not tied" else ORANGE))
                t.setItem(i, j, it)
        t.resizeColumnsToContents()
        used = kinds_text({"used_observations": observation_kinds(params)})
        verdict = ("✓ no undetermined unknowns — Adjust may run" if pc.ok else
                   f"<span style='color:#b00020'>✗ Adjust stopped: {pc.reason}</span>")
        self.head.setText(f"<b>Pre-check — before adjusting</b> · {used} · frame: {pc.reference}")
        self.foot.setText(f"{verdict}<br>1σ: from solving the next Adjust's inputs and settings as Adjust would "
                          f"(nothing saved; weights as it would estimate them). Weak: 1σ above {WEAK_UM:.0f} µm. An "
                          f"overlap's direction is not held when its 1σ is above {HELD_RATIO:g}× its best one (δ "
                          "included). Runs again when a setting or an input changes.")
