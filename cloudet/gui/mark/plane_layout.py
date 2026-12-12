"""Give the plane map the remaining dock space in either orientation."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QVBoxLayout, QWidget


class PlanePane(QWidget):
    """Give remaining space to the plots after placing the plane controls."""

    _PLOTS_MIN_HEIGHT = 250
    _MAP_PREFERRED_HEIGHT = 220  # includes the title and x axis
    _HISTOGRAM_MIN_HEIGHT = 64
    _HISTOGRAM_PREFERRED_HEIGHT = 155
    _PLOT_MARGINS = 6

    def __init__(self, dock, plot, map_plot, histogram, caption, controls, table):
        super().__init__()
        plots = QWidget(self)
        plot_layout = QVBoxLayout(plots)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(2)
        plot_layout.addWidget(plot, 1)
        caption.setWordWrap(False)
        caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        plot_layout.addWidget(caption)
        plots.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        controls.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        plot.setMinimumHeight(self._PLOTS_MIN_HEIGHT)
        plot.setMinimumWidth(230)
        map_plot.getViewBox().setMinimumHeight(120)
        histogram.getViewBox().setMinimumHeight(15)
        tick_font = QFont(plot.font())
        tick_font.setPixelSize(11)
        for item in (map_plot, histogram):
            axis = item.getAxis("bottom")
            axis.label.document().setDocumentMargin(0)
            axis.setStyle(tickFont=tick_font, tickTextHeight=13, autoExpandTextSpace=False,
                          tickTextOffset=2)
        plot.ci.layout.setContentsMargins(2, 2, 2, 2)
        plot.ci.layout.setSpacing(2)
        self.plot = plot
        self.plot_caption = caption
        self.table = table
        plot.installEventFilter(self)

        self.controls = controls
        self.dock = dock
        self.wide = False
        self.body = QGridLayout(self)
        self.body.setContentsMargins(6, 2, 6, 2)
        self.body.setSpacing(2)
        self.body.addWidget(plots, 0, 0)
        self.body.addWidget(controls, 1, 0)
        self.body.setRowStretch(0, 1)
        self.body.setColumnStretch(0, 1)
        self.dock.topLevelChanged.connect(self.orient_plots)
        self.dock.dockLocationChanged.connect(self.orient_plots)

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        self.orient_plots()
        super().resizeEvent(event)

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if watched is self.plot and event.type() == QEvent.Resize:
            extra = event.size().height() - self._MAP_PREFERRED_HEIGHT - self._PLOT_MARGINS
            histogram_height = min(max(extra, self._HISTOGRAM_MIN_HEIGHT), self._HISTOGRAM_PREFERRED_HEIGHT)
            self.plot.ci.layout.setRowFixedHeight(1, histogram_height)
        return super().eventFilter(watched, event)

    def _size_table(self):
        if self.wide:
            self.table.set_height_budget(None)
            return
        margins = self.body.contentsMargins()
        other_controls = self.controls.layout().minimumSize().height() - self.table.minimumHeight()
        caption_height = self.plot_caption.sizeHint().height() + self.plot_caption.parentWidget().layout().spacing()
        available = (self.height() - margins.top() - margins.bottom() - self.body.spacing()
                     - other_controls - caption_height)
        # Preserve the map's preferred height and the compact histogram while
        # the table gives up rows. Once it has three rows, the map can shrink.
        reserved = self._MAP_PREFERRED_HEIGHT + self._HISTOGRAM_MIN_HEIGHT + self._PLOT_MARGINS
        self.table.set_height_budget(available - reserved)

    def orient_plots(self):
        """Place controls under or beside the map according to the dock's shape."""
        area = self.dock.parentWidget().dockWidgetArea(self.dock)
        across = self.dock.isFloating() or area in (Qt.TopDockWidgetArea, Qt.BottomDockWidgetArea)
        wide = across and self.width() >= max(700, self.height())
        if wide != self.wide:
            self.wide = wide
            self.body.removeWidget(self.controls)
            row, column = (0, 1) if wide else (1, 0)
            self.body.addWidget(self.controls, row, column, Qt.AlignTop if wide else Qt.Alignment())
            self.updateGeometry()
            # Floating QDockWidget's layout can install a minimum size on
            # the dock itself. Its old width would outlive the wide pane.
            self.dock.setMinimumSize(0, 0)
            self.dock.updateGeometry()
        self._size_table()
