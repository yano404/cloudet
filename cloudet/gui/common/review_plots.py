"""Draw the overlap's map, perpendicular sections and legend."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRectF, Qt, Slot
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import QFrame, QListWidget, QListWidgetItem

from cloudet.gui.common.appearance import CAUTION_COLOUR, difference_colormap
from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE
from cloudet.core.surface_sections import bin_spread, height_range, thin

from .action_menu import action_menu
from .review_splitter import ReviewSplitter

SECTION_DRAWN = 20_000  # Maximum scatter points per scan in a section.
MAP_SHARE = (2, 1)  # Map size relative to a section on each axis.
STRIP_SECTION_HEIGHT_PX = 66  # Keep both sections visible in a shallow dock.
STRIP_AXIS_HEIGHT_PX = 24  # Leave space for tick labels and the section itself.


def _swatch(colour: str) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(colour))
    return QIcon(pix)



def _thin_ticks(plot, px: float = 46.0) -> None:
    """The bottom axis's labels at a round step leaving about ``px`` pixels for each (pyqtgraph's own choice
    crowds four-digit labels on a narrow plot)."""
    vb = plot.getViewBox()
    (x0, x1), _ = vb.viewRange()
    w = float(vb.width())
    if w <= 0 or not np.isfinite(x1 - x0) or x1 <= x0:
        return
    raw = (x1 - x0) / max(2.0, w / px)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1.0, 2.0, 5.0, 10.0) if m * mag >= raw)
    plot.getAxis("bottom").setTickSpacing(major=step, minor=step / 2)

class ReviewPlots(QObject):
    """Render the local face in linked Qt plots."""

    def __init__(self, data, colour, click, choose, actions=None, *, strip=False):
        super().__init__()
        self.data = data
        self.colour = colour
        self.strip = strip
        self.map_drawn = ()
        self._proj_bar = None
        self._difference_palette = difference_colormap()
        self._section_marks = {}
        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
        self.proj_plot = pg.PlotWidget()
        self.proj_plot.setBackground("w")
        self.proj_plot.setAspectLocked(True)  # Keep the shape of the face.
        self.proj_plot.setLabel("bottom", "u (mm), right in the view")
        self.proj_plot.setLabel("left", "v (mm), up")
        self.proj_plot.setMinimumSize(160, 110)
        self.proj_plot.scene().sigMouseClicked.connect(
            lambda event: self._map_click(event, click))
        self.section_plot = pg.PlotWidget()  # horizontal: below the projection, sharing u
        self.section_plot.setBackground("w")
        self.section_plot.showGrid(x=True, y=True, alpha=0.3)
        self.section_plot.setMinimumSize(160, 80)
        self.section_plot.getViewBox().disableAutoRange(pg.ViewBox.XAxis)  # u: the projection's, not its points'
        self.vsection_plot = pg.PlotWidget()  # vertical: right of the projection, sharing v (turned 90°)
        self.vsection_plot.setBackground("w")
        self.vsection_plot.showGrid(x=True, y=True, alpha=0.3)
        self.vsection_plot.setMinimumSize(100, 110)
        self.vsection_plot.getViewBox().disableAutoRange(pg.ViewBox.YAxis)  # v: the projection's
        # The shared axes follow the projection's range in values (pyqtgraph's links align pixels, which the
        # projection's one scale breaks); equal axis sizes keep them in line on the screen too.
        self.proj_plot.getViewBox().sigRangeChanged.connect(lambda *_: self._share_ranges())
        for plot in (self.proj_plot, self.section_plot):
            plot.getAxis("left").setWidth(56)
        for plot in (self.proj_plot, self.vsection_plot):
            plot.getAxis("bottom").setHeight(42)
        vb = self.vsection_plot.getViewBox()  # Keep the height labels apart in a narrow pane.
        vb.sigRangeChanged.connect(lambda *_: _thin_ticks(self.vsection_plot))
        vb.sigResized.connect(lambda *_: _thin_ticks(self.vsection_plot))
        self.legend_list = QListWidget()
        self.legend_list.setMinimumSize(100, 60)
        self.legend_list.setWordWrap(True)  # Keep all of a source's comparison readable in a narrow pane.
        self.legend_list.setTextElideMode(Qt.ElideNone)
        self.legend_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.legend_list.setResizeMode(QListWidget.Adjust)
        self.legend_list.setFrameShape(QFrame.NoFrame)
        self.legend_list.setObjectName("reviewLegend")
        self.legend_list.setToolTip("")
        self.legend_list.itemClicked.connect(lambda item: choose(item.data(Qt.UserRole)))
        if actions is not None:
            self.legend_list.setContextMenuPolicy(Qt.CustomContextMenu)
            self.legend_list.customContextMenuRequested.connect(lambda pos: self._legend_menu(pos, actions))
        self.widget = self._strip() if strip else self._grid()
        self.setParent(self.widget)

    def follow_difference_colours(self, preferences):
        """Keep the open difference plot in sync with local display settings."""
        self._recolour_comparison(preferences.difference_colours)
        preferences.difference_colours_changed.connect(self._recolour_comparison)

    @Slot(str)
    def _recolour_comparison(self, name):
        self._difference_palette = difference_colormap(name)
        if self.data.face is not None and self.map_drawn[:1] == ("gaps",) and self.map_drawn[1] is not None:
            self._proj_bar.setColorMap(self._difference_palette)

    def _strip(self):
        self.proj_plot.setLabel("bottom", "u (mm)")
        self.proj_plot.setLabel("left", "v (mm)")
        sections = ReviewSplitter(Qt.Vertical)
        for plot, direction in ((self.section_plot, "u"), (self.vsection_plot, "v")):
            plot.setMinimumHeight(STRIP_SECTION_HEIGHT_PX)
            plot.getAxis("bottom").setHeight(STRIP_AXIS_HEIGHT_PX)
            plot.getViewBox().disableAutoRange(pg.ViewBox.XAxis)
            plot.setTitle(f"section {direction}", size="9pt")
            sections.addWidget(plot)
        strip = ReviewSplitter(Qt.Horizontal)
        for index, (plot, share) in enumerate(((self.legend_list, 1), (self.proj_plot, 2), (sections, 3))):
            strip.addWidget(plot)
            strip.setStretchFactor(index, share)
        return strip

    def _grid(self):
        self.map_split_top = ReviewSplitter(Qt.Horizontal, linked=True)
        self.map_split_top.addWidget(self.proj_plot)
        self.map_split_top.addWidget(self.vsection_plot)
        self.map_split_bottom = ReviewSplitter(Qt.Horizontal, linked=True)
        self.map_split_bottom.addWidget(self.section_plot)
        self.map_split_bottom.addWidget(self.legend_list)
        self.map_split_top.partner, self.map_split_bottom.partner = self.map_split_bottom, self.map_split_top
        self.map_split_top.leads = True
        self.map_split_v = ReviewSplitter(Qt.Vertical)
        self.map_split_v.addWidget(self.map_split_top)
        self.map_split_v.addWidget(self.map_split_bottom)
        for sp in (self.map_split_top, self.map_split_bottom, self.map_split_v):
            sp.setStretchFactor(0, MAP_SHARE[0])
            sp.setStretchFactor(1, MAP_SHARE[1])
        return self.map_split_v

    def _legend_menu(self, position, actions):
        item = self.legend_list.itemAt(position)
        target = None if item is None else item.data(Qt.UserRole)
        choices = () if target is None else actions(target)
        action_menu(self.legend_list, self.legend_list.viewport().mapToGlobal(position), choices)

    def _map_click(self, event, click) -> None:
        if self.data.face is None:
            return
        vb = self.proj_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(event.scenePos()):
            return
        p = vb.mapSceneToView(event.scenePos())
        click(float(p.x()), float(p.y()))

    def draw_map(self) -> None:
        """Replace the displayed face map using the selected scan or gap mode."""
        plot = self.proj_plot
        if plot is None:
            return
        plot.clear()
        self._section_marks.clear()
        face = self.data.face
        if face is None:
            return
        i, j, b = face.bins_i, face.bins_j, face.bin_mm
        ni, nj = i.max() - i.min() + 1, j.max() - j.min() + 1
        rect = QRectF(i.min() * b, j.min() * b, ni * b, nj * b)

        def image(mask, colour, alpha):
            rgba = np.zeros((ni, nj, 4), dtype=np.uint8)
            c = QColor(colour)
            rgba[i[mask] - i.min(), j[mask] - j.min()] = (c.red(), c.green(), c.blue(), int(255 * alpha))
            img = pg.ImageItem(rgba, axisOrder="col-major")  # [u, v]: u right, v up
            img.setRect(rect)
            plot.addItem(img)
            return img

        self._proj_items = [image(np.ones(len(i), dtype=bool), "#e3e3e3", 1.0)]  # the range
        if self.data.map_mode == "scans":
            self._draw_map_scans(image)
        else:
            self._draw_map_gaps(plot, ni, nj, rect)
        for axis, orientation, angle in (("v", "horizontal", 0), ("u", "vertical", 90)):
            region = pg.LinearRegionItem(orientation=orientation, movable=False,
                                         brush=pg.mkBrush(0, 0, 0, 50), pen=pg.mkPen((0, 0, 0, 140), width=1))
            line = pg.InfiniteLine(angle=angle, pen=pg.mkPen("k", width=1))
            self._section_marks[axis] = region, line
            plot.addItem(region)
            plot.addItem(line)
        plot.addItem(pg.ScatterPlotItem([0.0], [0.0], symbol="+", size=12, pen=pg.mkPen("k", width=1.5)))
        grid = pg.GridItem(textPen=None)
        grid.setTickSpacing(x=[50.0, 5.0], y=[50.0, 5.0])
        grid.setPen(pg.mkPen((0, 0, 0, 40)))
        plot.addItem(grid)
        self.update_map_sections()

    def update_map_sections(self):
        """Move the guides on the current map while retaining its coverage images."""
        face = self.data.face
        if face is None or not self._section_marks:
            return
        band = self.data.band_mm
        for axis, position in (("u", self.data.cross_u), ("v", self.data.cross_v)):
            region, line = self._section_marks[axis]
            region.setRegion((position - band, position + band))
            line.setValue(position)
        # Match the range used when the current section was drawn from scratch.
        horizontal, vertical, size = face.bins_i, face.bins_j, face.bin_mm
        self.proj_plot.setRange(xRange=(horizontal.min() * size - 10, (horizontal.max() + 1) * size + 10),
                               yRange=(vertical.min() * size - 10, (vertical.max() + 1) * size + 10), padding=0)

    def _draw_map_scans(self, image) -> None:
        """Where each scan's points are, in its colour, pale and laid over each other (overlaps darker);
        the chosen scan strong, the others fainter."""
        if self._proj_bar is not None:
            self._proj_bar.setVisible(False)
        painted = {}
        for source in self.data.drawn_sources():
            if not source.covered.any():
                continue
            alpha = 0.25 if self.data.focus is None else (0.65 if source.key == self.data.focus else 0.07)
            self._proj_items.append(image(source.covered, self.colour(source.key), alpha))
            painted[source.key] = int(source.covered.sum())
        self.map_drawn = ("scans", painted)

    def _draw_map_gaps(self, plot, ni: int, nj: int, rect) -> None:
        """How far the scans lie apart in each bin (max − min, µm), or the chosen scan's d (µm, 0 in the
        middle), with a colour scale."""


        face = self.data.face
        i, j = face.bins_i, face.bins_j
        source = self.data.sources.get(self.data.focus)
        labels = self.data.surface.labels
        if source is not None:
            values = source.comparison_mm * MICROMETRES_PER_MILLIMETRE
            title = f"{self.data.source_label(source.key)}: {labels.comparison} ({labels.units})"
            cmap = self._difference_palette
            limit = float(np.nanpercentile(np.abs(values), 98)) if np.isfinite(values).any() else 1.0
            levels = (-max(limit, 1.0), max(limit, 1.0))
        else:
            values = bin_spread(item.height_mm for item in self.data.drawn_sources()) * MICROMETRES_PER_MILLIMETRE
            title = f"max − min ({labels.units})"
            cmap = pg.colormap.get("viridis")
            levels = (0.0, max(float(np.nanpercentile(values, 98)), 1.0) if np.isfinite(values).any() else 1.0)
        arr = np.full((ni, nj), np.nan)
        arr[i - i.min(), j - j.min()] = values
        img = pg.ImageItem(arr, axisOrder="col-major")
        img.setRect(rect)
        plot.addItem(img)
        self._proj_items.append(img)
        if self._proj_bar is None:
            self._proj_bar = pg.ColorBarItem(values=levels, colorMap=cmap, label=title, interactive=False, width=12)
            self._proj_bar.setImageItem(img, insert_in=plot.getPlotItem())
        else:
            self._proj_bar.setImageItem(img)
            self._proj_bar.setColorMap(cmap)
            self._proj_bar.setLevels(levels)
            self._proj_bar.axis.setLabel(title)
        self._proj_bar.axis.setLabel(title)
        self._proj_bar.setVisible(True)
        self.map_drawn = ("gaps", None if source is None else source.key, values)

    def _share_ranges(self) -> None:
        """The horizontal section's u and the vertical one's v: the projection's."""
        (x0, x1), (y0, y1) = self.proj_plot.getViewBox().viewRange()
        self.section_plot.setXRange(x0, x1, padding=0)
        if self.strip:
            self.vsection_plot.setXRange(y0, y1, padding=0)
        else:
            self.vsection_plot.setYRange(y0, y1, padding=0)

    def draw_sections(self) -> None:
        """Both sections: every scan's points within ±band of the cross's lines, against their height
        from P (µm, + nearer) in the scan's colour, with each scan's moving median as a line. The
        horizontal one below the projection (u across, height up), the vertical one right of it (height
        across, v up)."""
        for along, plot in (("u", self.section_plot), ("v", self.vsection_plot)):
            if plot is not None:
                self._draw_one_section(plot, along)

    def _draw_one_section(self, plot, along: str) -> None:


        plot.clear()

        sec = self.data.current_section(along)
        if sec is None:
            plot.setTitle("")
            return
        row = along == "u"
        horizontal = row or self.strip
        for source in self.data.drawn_sources():
            ss, hh = sec.points.get(source.key, (np.zeros(0), np.zeros(0)))
            if not len(ss):
                continue
            k = thin(len(ss), SECTION_DRAWN, source.key)
            c = pg.mkColor(self.colour(source.key))
            dots = pg.mkColor(self.colour(source.key))
            dots.setAlpha(70)
            x, y = (ss[k], hh[k]) if horizontal else (hh[k], ss[k])
            plot.addItem(pg.ScatterPlotItem(x, y, size=2.5, pen=None, brush=dots, pxMode=True))
            gs, gm = sec.smooth[source.key]
            plot.plot(*((gs, gm) if horizontal else (gm, gs)), pen=pg.mkPen(c, width=2.5), connect="finite")
        labels = self.data.surface.labels
        if self.strip:
            opposite = "v" if row else "u"
            plot.setTitle(f"section {along} · {opposite} = {sec.at_mm:.0f} mm", size="8pt")
        elif row:
            plot.setTitle(f"line v = {sec.at_mm:.0f} mm", size="8pt")  # short: a title sets the plot's least width
        else:
            plot.setTitle("")  # its top in line with the projection's
            plot.getAxis("bottom").setLabel(f"{labels.units} → {labels.positive_direction}"
                                            f" · line u = {sec.at_mm:.0f} mm")
        plot.setToolTip(f"Every scan's points within ±{sec.band_mm:g} mm of the {'horizontal' if row else 'vertical'} "
                        f"line ({'v' if row else 'u'} = {sec.at_mm:.0f} mm), {labels.reference_height}; "
                        f"the lines: each scan's moving median over {sec.smooth_mm:g} mm.")
        hr = height_range(sec)  # a few stray points do not squash the rest
        if horizontal:
            plot.setLabel("left", labels.units if self.strip else f"{labels.units} ↑ {labels.positive_direction}")
            if hr is not None:
                plot.setYRange(*hr, padding=0)
        elif hr is not None:
            plot.setXRange(*hr, padding=0)
        self._share_ranges()

    def draw_legend(self) -> None:
        """One row per scan that sees the face (click: draw it strong and its gaps on the 2D map, again:
        every scan alike; hover: the details and its one-to-one gaps); the others counted in one line."""

        lst = self.legend_list
        if lst is None:
            return
        lst.clear()
        surface = self.data.surface
        if surface is None:
            return
        legend = surface.legend
        bold = QFont(lst.font())
        bold.setBold(True)
        lst.setToolTip(legend.detail)
        if not self.strip:
            head = QListWidgetItem(legend.title)
            head.setFlags(Qt.ItemIsEnabled)
            head.setForeground(QColor("#333333"))
            head.setToolTip(legend.detail)
            lst.addItem(head)
        for entry in legend.entries:
            pairs = f"\n    {entry.pairs} {surface.labels.units}" if entry.pairs else ""
            label = entry.label or entry.key
            text = label if self.strip else f"{label}  {entry.short}{pairs}"
            item = QListWidgetItem(_swatch(self.colour(entry.key)), text)
            item.setData(Qt.UserRole, entry.key)
            selected = entry.key == self.data.focus
            detail = f"{entry.short}{pairs}\n{entry.detail}" if self.strip else entry.detail
            item.setToolTip(detail + ("\nClick again: every scan alike." if selected else
                                      "\nClick: draw it strong (the others faint) and its gaps on the 2D map."))
            if entry.warn:
                item.setForeground(QColor(CAUTION_COLOUR))
            if selected:
                item.setFont(bold)
                item.setBackground(QColor(0, 0, 0, 22))
            lst.addItem(item)
        for title, reasons in legend.notices:
            item = QListWidgetItem(title)
            item.setToolTip("\n".join(reasons))
            item.setForeground(QColor("#777777"))
            item.setFlags(Qt.ItemIsEnabled)
            lst.addItem(item)
