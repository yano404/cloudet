"""Display a single face-on map for the residuals of its saved scan sources."""

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from cloudet.measure.face_covariance import MICRO_UNITS_PER_MILLI_UNIT


COLOUR_PERCENTILE = 95  # A few large points should not flatten the residual colour range.
MIN_COLOUR_SPAN_UM = 1.0  # Keep zero residuals in the middle of a visible scale.


class ResidualView(QWidget):
    """Plot signed distances and outline the cells used to describe face uncertainty."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.headline = QLabel()
        self.headline.setWordWrap(True)
        layout.addWidget(self.headline)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMinimumSize(0, 0)
        self.plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "u", units="mm")
        self.plot.setLabel("left", "v", units="mm")
        self.image = pg.ImageItem(axisOrder="col-major")
        self.plot.addItem(self.image)
        self.highlight = pg.ScatterPlotItem(pxMode=True)
        self.plot.addItem(self.highlight, ignoreBounds=True)
        self.bar = pg.ColorBarItem(label="µm", colorMap=pg.colormap.get("CET-D1"), interactive=False)
        self.bar.setImageItem(self.image, insert_in=self.plot.getPlotItem())
        self.grid_lines = []
        layout.addWidget(self.plot, 1)
        self.clear()

    def clear(self, message="Choose a face in Objects."):
        """Describe why there is no residual map for the current choice."""
        self.headline.setText(message)
        self.highlight.clear()
        self.plot.hide()

    def present(self, title, residuals):
        """Use the same plane and sign as the saved surface fit."""
        values = residuals.mean_mm * MICRO_UNITS_PER_MILLI_UNIT
        magnitudes = np.abs(values[np.isfinite(values)])
        limit = MIN_COLOUR_SPAN_UM
        if magnitudes.size:
            limit = max(limit, float(np.percentile(magnitudes, COLOUR_PERCENTILE)))
        u_edges, v_edges = residuals.u_edges_mm, residuals.v_edges_mm
        self.image.setImage(values, autoLevels=False)
        self.image.setRect(QRectF(u_edges[0], v_edges[0], u_edges[-1] - u_edges[0], v_edges[-1] - v_edges[0]))
        self.bar.setLevels((-limit, limit))
        self.bar.setVisible(residuals.has_scan_residuals)
        self._outline_blocks(u_edges, v_edges, residuals.block_mm)
        description = (f"distance from the fitted plane · {residuals.block_mm:g} mm grid"
                       if residuals.has_scan_residuals else "photo points · no scan residuals")
        self.headline.setText(f"{title} · {description}")
        self.plot.show()
        self.plot.autoRange()

    def highlight_points(self, region, photos):
        """Mark the selected region and photo points in the residual chart."""
        if region is None and not photos:
            self.highlight.clear()
        elif region is not None:
            points, colour = region
            self.highlight.setData(pos=points.uv, size=4, brush=pg.mkBrush(colour), pen=None)
        else:
            self.highlight.setData(spots=[{"pos": tuple(uv), "symbol": "o", "size": 9,
                                          "brush": pg.mkBrush(colour), "pen": pg.mkPen("w", width=1)}
                                         for uv, colour in photos])

    def _outline_blocks(self, u_edges, v_edges, block_mm):
        for line in self.grid_lines:
            self.plot.removeItem(line)
        self.grid_lines.clear()
        for edges, angle in ((u_edges, 90), (v_edges, 0)):
            first = math.ceil(edges[0] / block_mm)
            last = math.floor(edges[-1] / block_mm)
            for index in range(first, last + 1):
                line = pg.InfiniteLine(index * block_mm, angle=angle, pen=pg.mkPen((75, 75, 75, 100)))
                self.plot.addItem(line, ignoreBounds=True)
                self.grid_lines.append(line)
