"""R3's two maps per common face of an overlap: at the joint solution (left) and with this overlap alone (right).
Each face is seen from the front (u, v in its plane); a square per cube (block_mm) coloured by the source's
median distance from the target's surface along the face normal (blue −, red +, ±400 µm)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QGridLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

__all__ = ["RANGE_UM", "ReviewWidget", "colour_of"]

RANGE_UM = 400.0


def colour_of(um: float) -> tuple[int, int, int]:
    """Blue (−RANGE) – white (0) – red (+RANGE)."""
    t = float(np.clip(um / RANGE_UM, -1.0, 1.0))
    if t < 0:
        return int(255 * (1 + t) + 37 * -t), int(255 * (1 + t) + 99 * -t), 235
    return 220, int(255 * (1 - t) + 38 * t), int(255 * (1 - t) + 38 * t)


class ReviewWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.caption = QLabel("")
        self.caption.setWordWrap(True)
        self.caption.setObjectName("muted")
        lay.addWidget(self.caption)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        lay.addWidget(self.scroll, 1)
        self.plots = []  # (face index, which, plot) for the tests

    def show_review(self, rv, run_name: str) -> None:
        import pyqtgraph as pg

        self.caption.setText(f"{rv.source} − {rv.target} along each face normal · blue −, red + · ±{RANGE_UM:.0f} µm · "
                             f"left: the joint solution ({run_name}); right: this overlap alone (its ICP transform)")
        inner = QWidget()
        grid = QGridLayout(inner)
        for c, text in enumerate(("<b>at the joint solution</b> (run)", "<b>this overlap alone</b> (ICP only)")):
            grid.addWidget(QLabel(text), 0, c)
        self.plots = []
        for k, f in enumerate(rv.faces):
            u, v = f.axes()
            for c, which in enumerate(("joint", "alone")):
                cells = getattr(f, which)
                med = f.median(which)
                n = tuple(round(x, 2) for x in f.normal)
                label = QLabel(f"face {k + 1} {n} · " + ("—" if med is None else f"{med:+.0f} µm · {len(cells)} cubes"))
                pw = pg.PlotWidget()
                pw.setBackground("w")
                pw.setAspectLocked(True)
                pw.setMinimumHeight(150)
                if cells:
                    X = np.array([x[0] for x in cells], float)
                    spots = [{"pos": (float(p @ u), float(p @ v)), "brush": pg.mkBrush(*colour_of(x[1])),
                              "size": 14, "symbol": "s", "pen": None} for p, x in zip(X, cells)]
                    pw.addItem(pg.ScatterPlotItem(spots=spots))
                box = QWidget()
                bl = QVBoxLayout(box)
                bl.setContentsMargins(0, 0, 0, 0)
                bl.addWidget(pw)
                bl.addWidget(label)
                grid.addWidget(box, 1 + k, c)
                self.plots.append((k, which, pw))
        foot = QLabel(f"all cubes — joint: {_s(rv.joint_summary)} · alone: {_s(rv.alone_summary)}")
        grid.addWidget(foot, 1 + len(rv.faces), 0, 1, 2)
        self.scroll.setWidget(inner)


def _s(d: dict) -> str:
    if not d.get("n_cells"):
        return "none"
    return f"median {d['median_um']:+.0f} µm, RMS {d['rms_um']:.0f} µm ({d['n_cells']} cubes)"
