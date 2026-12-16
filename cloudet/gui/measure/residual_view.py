"""Use the shared residual map and rectangle to refine a measured face."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE
from cloudet.core.residual_histogram import residual_histogram
from cloudet.gui.common.commands import REGION_GESTURE
from cloudet.gui.common.action_row import ActionRow
from cloudet.data.operations.catalogue_inspection import FIT_SCOPE_LABEL
from cloudet.gui.common.residual_plots import REGION_TIP, RegionOverlay, ResidualPlots


COLOUR_PERCENTILE = 95  # Keep a few extreme residuals from flattening the colour scale.
MIN_COLOUR_SPAN_MM = 0.001  # Give even an exact fit a visible symmetric scale.


class ResidualView(QWidget):
    """Show the current fit and return a rectangle without editing a project."""

    fit_requested = Signal(tuple)

    def __init__(self, preferences):
        super().__init__()
        layout = QVBoxLayout(self)
        self.headline = QLabel()
        self.headline.setWordWrap(True)
        self.headline.setTextFormat(Qt.PlainText)
        layout.addWidget(self.headline)
        self.plots = ResidualPlots(self.select_region, None, MIN_COLOUR_SPAN_MM,
                                   histogram_beside=True, preferences=preferences)
        self.plot = self.plots.widget
        self.regions = RegionOverlay(self.plots.map, self.select_region)
        self.highlight = pg.ScatterPlotItem(pxMode=True)
        self.plots.map.addItem(self.highlight, ignoreBounds=True)
        layout.addWidget(self.plot, 1)

        self.bounds = None
        self.fit_region = QPushButton(FIT_SCOPE_LABEL)
        self.fit_region.setToolTip(REGION_TIP)
        self.fit_region.clicked.connect(self._request_fit)
        self.clear_region = QPushButton("Clear region")
        self.clear_region.clicked.connect(self.reset_region)
        controls = ActionRow((self.fit_region, self.clear_region), equal=True)
        hint = QLabel(REGION_GESTURE)
        hint.setObjectName("muted")
        hint.setToolTip(REGION_TIP)
        controls.addWidget(hint, 0, 2)
        controls.setColumnStretch(2, 1)
        layout.addLayout(controls)
        self._editable = False
        self.clear()

    def clear(self, message="Choose a face to inspect."):
        """Describe why there is no residual map for the selected face."""
        self.headline.setText(message)
        self.headline.show()
        self.plots.clear()
        self.plot.setToolTip("")
        self.highlight.clear()
        self._editable = False
        self.reset_region()

    def present(self, title, residuals, *, can_edit=True):
        """Use the same map, histogram and units as a Mark plane."""
        values = residuals.mean_mm
        magnitudes = np.abs(values[np.isfinite(values)])
        span = max(MIN_COLOUR_SPAN_MM, float(np.percentile(magnitudes, COLOUR_PERCENTILE))) if len(magnitudes) else MIN_COLOUR_SPAN_MM
        self.plots.draw_map({"mean": values, "u_edges": residuals.u_edges_mm, "v_edges": residuals.v_edges_mm,
                             "vlim_mm": span}, title, keep_zoom=False)
        histogram = residual_histogram(residuals.point_residuals_mm, threshold_mm=span) if residuals.has_scan_residuals else None
        units = MICROMETRES_PER_MILLIMETRE
        self.plots.draw_histogram(histogram, vlim_um=span * units, mad_um=0 if histogram is None else histogram["mad_mm"] * units,
                                  scope="fit")
        self.headline.hide()
        self.plot.setToolTip(f"{title} · distance from the fitted plane")
        self._editable = can_edit and residuals.has_scan_residuals
        self.fit_region.setEnabled(self._editable and self.bounds is not None)
        self.clear_region.setEnabled(self.bounds is not None)

    def select_region(self, u_start, u_end, v_start, v_end):
        """Keep the selected rectangle in the map until it is applied."""
        if self._editable:
            self.bounds = (u_start, u_end, v_start, v_end)
            self.regions.sync(self.bounds)
            self.fit_region.setEnabled(True)
            self.clear_region.setEnabled(True)

    def reset_region(self):
        """Discard the previous face's rectangle."""
        self.bounds = None
        self.regions.sync(None)
        self.fit_region.setEnabled(False)
        self.clear_region.setEnabled(False)

    def _request_fit(self):
        if self.bounds is not None:
            self.fit_requested.emit(self.bounds)

    def highlight_points(self, region, photos):
        """Mark the selected source on the residual map."""
        if region is not None:
            points, colour = region
            self.highlight.setData(pos=points.uv, size=4, brush=pg.mkBrush(colour), pen=None)
        elif photos:
            self.highlight.setData(spots=[{"pos": tuple(uv), "symbol": "o", "size": 9,
                                          "brush": pg.mkBrush(colour), "pen": pg.mkPen("w", width=1)}
                                         for uv, colour in photos])
        else:
            self.highlight.clear()
