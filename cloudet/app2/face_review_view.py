"""R3's Review of one face, below the 3D view: as the current window's Review shows it — the heights of each scan's
points from the scans' common plane along a section across the face (u, through the face's middle), each scan's
moving median, and the legend (each scan's d: its height minus the other's, the median over the bins, with the
predicted 1σ). The two scans' placement: the joint solution, or this overlap's ICP alone."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

__all__ = ["FaceReviewView"]


class FaceReviewView(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        self.head = QLabel("<b>REVIEW</b>")
        self.head.setWordWrap(True)
        left.addWidget(self.head)
        row = QHBoxLayout()
        self.place = {}
        for key, text in (("joint", "joint solution"), ("alone", "this overlap alone")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self.win.guard(lambda: self.win.scans_tab.review_face(
                self.face_index, k, self.look)))  # the overlap shown here, not the one chosen since
            row.addWidget(b)
            self.place[key] = b
        row.addStretch()
        left.addLayout(row)
        self.plot = None
        try:
            import pyqtgraph as pg

            self.plot = pg.PlotWidget(background="w")
            self.plot.setLabel("left", "height from the common plane", units="µm")
            self.plot.setLabel("bottom", "along the section (u)", units="mm")
            left.addWidget(self.plot, 1)
        except Exception as e:  # noqa: BLE001 - said, the legend still shows
            left.addWidget(QLabel(f"plots not available: {e}"), 1)
        lay.addLayout(left, 3)
        self.legend = QLabel("")
        self.legend.setWordWrap(True)
        self.legend.setObjectName("card")
        lay.addWidget(self.legend, 2)
        self.face_index = 0
        self.placement = "joint"
        self.look = None

    def show_review(self, look, face_index: int, placement: str, face, gaps, label: str) -> None:
        from cloudet.registration.face_gap import legend_entries, point_section

        self.face_index, self.placement, self.look = face_index, placement, look
        for k, b in self.place.items():
            b.setChecked(k == placement)
        f = look.found.faces[face_index]
        self.head.setText(f"<b>REVIEW · face {'ABCDEF'[face_index]} of {look.source.replace('scan_', '')} ↔ "
                          f"{look.target.replace('scan_', '')}</b> (as in the current window) · heights from the common "
                          f"plane of the face · placed by: <b>{'joint solution' if placement == 'joint' else 'this overlap alone'}"
                          f"</b> ({label}) · {f.n_points:,} of the ICP's points on it")
        gaps = list(gaps.values()) if isinstance(gaps, dict) else list(gaps)
        mid = 0.5 * (face.bins_j.min() + face.bins_j.max() + 1) * face.bin_mm if len(face.bins_j) else 0.0
        sec = point_section(face, gaps, along="u", at_mm=mid)
        colours = {look.source: self.win.view3d.colour(look.source), look.target: self.win.view3d.colour(look.target)}
        if self.plot is not None:
            import pyqtgraph as pg

            self.plot.clear()
            for scan, (ss, hh) in sec.points.items():
                if len(ss):
                    k = np.linspace(0, len(ss) - 1, min(len(ss), 4000)).astype(int)
                    self.plot.plot(ss[k], hh[k], pen=None, symbol="o", symbolSize=3, symbolPen=None,
                                   symbolBrush=pg.mkBrush(colours.get(scan, "#888") + "60"))
                gs, gm = sec.smooth.get(scan, (np.zeros(0), np.zeros(0)))
                if len(gs):
                    self.plot.plot(gs, gm, pen=pg.mkPen(colours.get(scan, "#444"), width=2), connect="finite")
        rows, unseen = legend_entries(face, gaps)
        self.legend.setText("<b>legend</b><br>" + "<br>".join(
            f"<span style='color:{colours.get(r.scan, '#444')}'>■</span> {r.scan} · d {r.short}" for r in rows)
            + (f"<br>not on the face: {', '.join(unseen)}" if unseen else "")
            + f"<br><span style='color:#777'>section across the face (u) through its middle, ±{sec.band_mm:g} mm; "
              f"moving median over {sec.smooth_mm:g} mm</span>")
        self.rows = rows
