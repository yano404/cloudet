"""Draw a residual map, its histogram, and the editable selection rectangle."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRectF, QSignalBlocker, Qt, Slot

from .appearance import difference_colormap
from .commands import REGION_GESTURE
from .uv_plot import UVSelectViewBox


REGION_TIP = f"{REGION_GESTURE} on the map"
STACKED_PLOT_HEIGHT_PX = 220  # Room for the two separately labelled plots.
SIDE_BY_SIDE_HEIGHT_PX = 144  # Room for the plot axes in a short dock.
COMPACT_COUNT_AXIS_PX = 34  # Leave room for the histogram bars alongside the map.
MIN_TICK_LABEL_GAP_PX = 4  # Keep neighboring horizontal tick labels distinct.


def _compact_title(plot):
    plot.titleLabel.item.document().setDocumentMargin(0)
    plot.titleLabel.setText(plot.titleLabel.text, size="9pt")
    plot.layout.setRowFixedHeight(0, 18)


class _SpacedResidualAxis(pg.AxisItem):
    """Keep the horizontal tick labels from colliding in a narrow panel."""

    def drawPicture(self, painter, axis, ticks, labels):
        visible = []
        for label in labels:
            bounds = label[0].adjusted(-MIN_TICK_LABEL_GAP_PX, 0, MIN_TICK_LABEL_GAP_PX, 0)
            if not any(bounds.intersects(previous[0]) for previous in visible):
                visible.append(label)
        super().drawPicture(painter, axis, ticks, visible)


class ResidualPlots(QObject):
    """Present a map and a histogram without reading the Mark edit model."""

    def __init__(self, apply_region, click_map, half_range_mm, *, preferences, histogram_beside=False):
        super().__init__()
        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
        palette = difference_colormap(preferences.difference_colours)
        self.histogram_beside = histogram_beside
        self.widget = pg.GraphicsLayoutWidget()
        self.setParent(self.widget)
        self.widget.setBackground("#f7f7f5")
        self.widget.setMinimumHeight(SIDE_BY_SIDE_HEIGHT_PX if histogram_beside else STACKED_PLOT_HEIGHT_PX)
        view = UVSelectViewBox.create(apply_region, click_map)
        map_axes = {"bottom": _SpacedResidualAxis("bottom")} if histogram_beside else None
        self.map = self.widget.addPlot(row=0, col=0, viewBox=view, axisItems=map_axes, title="u–v map")
        self.map.setLabel("bottom", "u (mm)")
        self.map.setLabel("left", "v (mm)")
        self.map.showGrid(x=True, y=True, alpha=0.15)
        self._image = pg.ImageItem(axisOrder="row-major")
        self.map.addItem(self._image)
        half_range_um = half_range_mm * 1e3
        self._scale = pg.ColorBarItem(
            values=(-half_range_um, half_range_um), colorMap=palette,
            label="µm", interactive=False, width=14,
        )
        self.widget.addItem(self._scale, row=0, col=1)
        self._scale.setImageItem(self._image)
        if histogram_beside:
            self.histogram = self.widget.addPlot(row=0, col=2, axisItems={"bottom": _SpacedResidualAxis("bottom")})
            self.histogram.getAxis("left").setWidth(COMPACT_COUNT_AXIS_PX)
            self.widget.ci.layout.setColumnStretchFactor(2, 8)
        else:
            self.histogram = self.widget.addPlot(row=1, col=0, colspan=2)
            self.widget.ci.layout.setRowStretchFactor(0, 3)
            self.widget.ci.layout.setRowStretchFactor(1, 2)
        self.histogram.setLabel("bottom", "µm" if histogram_beside else "residual",
                                units=None if histogram_beside else "µm")
        if not histogram_beside:
            self.histogram.setLabel("left", "count")
        self.histogram.showGrid(x=True, y=True, alpha=0.15)
        self.widget.ci.layout.setColumnStretchFactor(0, 10)
        self.widget.ci.layout.setColumnStretchFactor(1, 1)
        self._hist_bar = None
        self._hist_lines = []
        self.clear()
        preferences.difference_colours_changed.connect(self._recolour_residuals)

    @Slot(str)
    def _recolour_residuals(self, name):
        palette = difference_colormap(name)
        self._scale.setColorMap(palette)
        self._image.setLookupTable(palette.getLookupTable(nPts=256))
        if self._hist_bar is not None:
            centers, _ = self._hist_bar.getData()
            self._hist_bar.setOpts(brushes=self._histogram_brushes(centers, self._histogram_span_um))

    def _histogram_brushes(self, centers, span_um):
        palette = self._scale.colorMap()
        limit = max(span_um, 1e-9)
        positions = 0.5 + 0.5 * np.clip(centers / limit, -1.0, 1.0)
        return [pg.mkBrush(colour) for colour in palette.map(positions, mode="qcolor")]

    def clear(self):
        """Empty both plots until a fitted face has a current residual map."""
        self._image.clear()
        self.map.setTitle("residual map")
        self.map.setLabel("bottom", "u / s (mm)")
        self.map.setLabel("left", "v / z (mm)")
        self._clear_hist_items()
        self.histogram.setTitle("no data")
        _compact_title(self.map)
        _compact_title(self.histogram)

    def set_range(self, half_range_mm):
        """Update the colour scale immediately as the display range changes."""
        limit = half_range_mm * 1e3
        levels = (-limit, limit)
        self._image.setLevels(levels)
        self._scale.setLevels(levels)

    def clear_histogram(self, message):
        """Remove bars that no longer describe the selected region."""
        self._clear_hist_items()
        self.histogram.setTitle(message)
        _compact_title(self.histogram)

    def draw_map(self, map_data, title, *, keep_zoom):
        """Paint the map, keeping the camera when the face and its axes are unchanged."""
        residuals = np.asarray(map_data["mean"], dtype=np.float64) * 1e3
        image = np.array(residuals.T, copy=True)
        image[~np.isfinite(image)] = np.nan
        u_edges = np.asarray(map_data["u_edges"], dtype=np.float64)
        v_edges = np.asarray(map_data["v_edges"], dtype=np.float64)
        self._image.setImage(image, autoLevels=False)
        self._image.setLookupTable(self._scale.colorMap().getLookupTable(nPts=256))
        self._image.setRect(QRectF(u_edges[0], v_edges[0], u_edges[-1] - u_edges[0], v_edges[-1] - v_edges[0]))
        self.set_range(float(map_data["vlim_mm"]))
        self.map.setLabel("bottom", "u (mm)")
        self.map.setLabel("left", "v (mm)")
        self.map.setTitle("u–v map" if self.histogram_beside else f"{title}  ·  u–v map", size="9pt")
        if not keep_zoom:
            self.map.getViewBox().autoRange()
        _compact_title(self.map)

    def _clear_hist_items(self):
        if self.histogram is None:
            return
        self.histogram.setToolTip("")
        if self._hist_bar is not None:
            try:
                self.histogram.removeItem(self._hist_bar)
            except Exception:
                pass
            self._hist_bar = None
        for line in self._hist_lines:
            try:
                self.histogram.removeItem(line)
            except Exception:
                pass
        self._hist_lines = []

    def draw_histogram(self, hist: dict | None, *, vlim_um: float, mad_um: float, scope: str):
        """Render the current face or region histogram."""
        if self.histogram is None:
            return
        self._clear_hist_items()
        if hist is not None and hist.get("counts") is not None and hist["n_used"] > 0:
            edges_um = np.asarray(hist["edges_mm"], dtype=np.float64) * 1e3
            counts = np.asarray(hist["counts"], dtype=np.float64)
            centers = 0.5 * (edges_um[:-1] + edges_um[1:])
            width = float(edges_um[1] - edges_um[0]) if len(edges_um) > 1 else 1.0
            self._histogram_span_um = vlim_um
            brushes = self._histogram_brushes(centers, vlim_um)
            pens = [pg.mkPen("#4a4a4a", width=0.5)] * len(centers)
            self._hist_bar = pg.BarGraphItem(
                x=centers,
                height=counts,
                width=width * 0.92,
                brushes=brushes,
                pens=pens,
            )
            self.histogram.addItem(self._hist_bar)
            mad = float(hist.get("mad_mm", mad_um / 1e3)) * 1e3
            for x, style in (
                (0.0, Qt.SolidLine),
                (+mad, Qt.DashLine),
                (-mad, Qt.DashLine),
            ):
                line = pg.InfiniteLine(
                    pos=x,
                    angle=90,
                    pen=pg.mkPen("#333333" if x == 0.0 else "#666666", width=1, style=style),
                )
                self.histogram.addItem(line)
                self._hist_lines.append(line)
            n_out = int(hist.get("n_outside", 0))
            out_note = f"  ·  {n_out} outside" if n_out else ""
            threshold_um = float(hist.get("threshold_mm", vlim_um / 1e3)) * 1e3
            title = f"{scope}  ·  ±{threshold_um:.0f} µm  ·  mad {mad:.0f} µm{out_note}"
            self.histogram.setTitle("histogram" if self.histogram_beside else title, size="9pt")
            if self.histogram_beside:
                self.histogram.setToolTip(title)
            self.histogram.setXRange(-vlim_um, vlim_um, padding=0.02)
            ymax = float(counts.max()) if counts.size else 1.0
            self.histogram.setYRange(0.0, ymax * 1.05, padding=0.0)
        else:
            self.histogram.setTitle("no points in selection", size="9pt")
        _compact_title(self.histogram)


class RegionOverlay:
    """Keep an editable rectangle aligned with a region on the plotted face."""

    def __init__(self, plot, on_edit):
        self.plot = plot
        self.on_edit = on_edit
        self._item = None

    def sync(self, bounds):
        """Show the selected bounds or remove the rectangle."""
        if bounds is None:
            if self._item is not None:
                self.plot.removeItem(self._item)
                self._item.sigRegionChangeFinished.disconnect(self._edited)
                self._item = None
            return
        u0, u1, v0, v1 = bounds
        position = [u0, v0]
        size = [max(u1 - u0, 1e-6), max(v1 - v0, 1e-6)]
        if self._item is None:
            self._item = pg.RectROI(
                position, size, pen=pg.mkPen("#1a4a9a", width=1.5),
                hoverPen=pg.mkPen("#2a6fdb", width=2.0), handlePen=pg.mkPen("#1a4a9a"),
                invertible=True,
            )
            for handle, anchor in (([1, 1], [0, 0]), ([0, 0], [1, 1]), ([1, 0], [0, 1]), ([0, 1], [1, 0])):
                self._item.addScaleHandle(handle, anchor)
            self.plot.addItem(self._item)
            self._item.sigRegionChangeFinished.connect(self._edited)
        else:
            with QSignalBlocker(self._item):
                self._item.setPos(position, update=False)
                self._item.setSize(size)

    def _edited(self):
        position, size = self._item.pos(), self._item.size()
        u0, u1 = sorted((float(position.x()), float(position.x() + size.x())))
        v0, v1 = sorted((float(position.y()), float(position.y() + size.y())))
        if u1 > u0 and v1 > v0:
            self.on_edit(u0, u1, v0, v1)
