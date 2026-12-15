"""Show the local maps, sections and zoomed view of one overlap face."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QToolButton, QVBoxLayout, QWidget

from .review_controls import ReviewControls
from .review_data import ReviewData
from .review_plots import ReviewPlots
from .review_splitter import ReviewSplitter
from .review_zoom import ReviewZoom


class ReviewView:
    """Coordinate local display choices and publish the registered sections."""

    def __init__(self, guard, colour, point_size, sections_changed, *, own_canvas, preferences, actions=None,
                 focus_changed=None, strip=False):
        self.data = ReviewData()
        self.sections_changed = sections_changed
        self.focus_changed = focus_changed
        self.plots = ReviewPlots(self.data, colour,
                                 lambda u, v: guard(lambda: self.select_at(u, v)),
                                 lambda scan: guard(lambda: self.choose(scan)), actions, strip=strip)
        self.plots.follow_difference_colours(preferences)
        self.zoom_view = ReviewZoom(self.data, colour, point_size)
        own_canvas(self.close)
        self.controls = ReviewControls(self, self.plots, self.data, guard)
        self.controls.zoom_settings.setEnabled(self.zoom is not None)
        if strip:
            self._build_strip(self.zoom_view.widget)
        else:
            self._build_widget(self.zoom_view.widget)
        self.proj_plot = self.plots.proj_plot
        self.section_plot = self.plots.section_plot
        self.vsection_plot = self.plots.vsection_plot
        self.legend_list = self.plots.legend_list
        self.map_combo = self.controls.map_combo
        self.k_combo = self.controls.k_combo
        self.band_spin = self.controls.band_spin
        self.smooth_spin = self.controls.smooth_spin
        self.map_settings = self.controls.map_settings
        self.section_settings = self.controls.section_settings
        self.zoom_settings = self.controls.zoom_settings

    def _build_widget(self, zoom_host):
        self.widget = QWidget()
        review_layout = QVBoxLayout(self.widget)
        review_layout.setContentsMargins(4, 2, 4, 2)
        review_layout.setSpacing(1)
        self.body_split = ReviewSplitter(Qt.Horizontal)
        left = QWidget()
        right = QWidget()
        left_layout, right_layout = QVBoxLayout(left), QVBoxLayout(right)
        for layout in (left_layout, right_layout):
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(1)
        left_layout.addWidget(self.controls.zoom_header)
        left_layout.addWidget(zoom_host, 1)
        right_layout.addWidget(self.controls.map_header)
        right_layout.addWidget(self.plots.widget, 1)
        self.body_split.addWidget(left)
        self.body_split.addWidget(right)
        self.body_split.setStretchFactor(0, 2)
        self.body_split.setStretchFactor(1, 3)
        review_layout.addWidget(self.body_split, 1)

    def _build_strip(self, zoom_host):
        self.body_split = None
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(2)
        controls = QHBoxLayout()
        zoom = QToolButton()
        zoom.setText("Zoom 3D")
        zoom.setCheckable(True)
        zoom.setEnabled(self.zoom is not None)
        controls.addWidget(zoom)
        controls.addWidget(self.controls.zoom_header)
        controls.addWidget(self.controls.map_header, 1)
        self.controls.zoom_header.hide()
        layout.addLayout(controls)
        plots = QStackedWidget()
        plots.addWidget(self.plots.widget)
        plots.addWidget(zoom_host)
        layout.addWidget(plots, 1)
        zoom.toggled.connect(lambda enabled: plots.setCurrentWidget(zoom_host if enabled else self.plots.widget))
        zoom.toggled.connect(self.controls.zoom_header.setVisible)
        zoom.toggled.connect(self.controls.map_header.setHidden)
        zoom.toggled.connect(lambda enabled: self.zoom_view.draw() if enabled else None)

    @property
    def zoom(self):
        """Return the canvas while the Review view owns it."""
        return self.zoom_view.zoom

    @property
    def face(self):
        """Return the surface shown in the local plots."""
        return self.data.face

    @property
    def map_mode(self):
        """Return the quantity currently shown on the map."""
        return self.data.map_mode

    @property
    def band_mm(self):
        """Return the half-width of the cross-section band in millimetres."""
        return self.data.band_mm

    @property
    def smooth_mm(self):
        """Return the moving median length in millimetres."""
        return self.data.smooth_mm

    @property
    def k(self):
        """Return the vertical scale factor for Zoom 3D."""
        return self.data.k

    def arrange(self, side):
        """Stack the plots in a tall dock and use columns in a wide dock."""
        orientation = Qt.Vertical if side else Qt.Horizontal
        if self.body_split is not None and self.body_split.orientation() != orientation:
            self.body_split.setOrientation(orientation)

    def close(self):
        """Release the local 3D canvas if it was created."""
        self.zoom_view.close()

    def dismiss_settings(self, *_):
        """Close the settings popups when the dock moves."""
        self.controls.dismiss()

    def show(self, surface, *, focus=None):
        """Display one surface comparison and its local frame."""
        self.data.show(surface, focus=focus)
        if surface is not None:
            self.controls.map_combo.setItemText(0, surface.labels.coverage)
            self.controls.map_combo.setToolTip(surface.labels.map_hint)
        self.zoom_view.reset_camera()
        self._draw_plots()

    def _draw_plots(self):
        self.plots.draw_map()
        self.plots.draw_sections()
        self.zoom_view.draw()
        self.plots.draw_legend()

    def _redraw(self):
        self._draw_plots()
        self.sections_changed()

    def _move_sections(self):
        self.plots.update_map_sections()
        self.plots.draw_sections()
        self.zoom_view.update_sections()
        self.sections_changed()

    def set_height_scale(self, scale):
        """Redraw the local scene with the new height exaggeration."""
        self.data.k = int(scale)
        self.zoom_view.refit_scale()

    def set_bin_medians(self, enabled):
        """Toggle the plotted median of each bin."""
        self.data.show_bins = enabled
        self.zoom_view.draw()

    def set_height_grid(self, enabled):
        """Toggle the height reference planes."""
        self.data.show_planes = enabled
        self.zoom_view.draw()

    def set_grid_step(self, step):
        """Choose the spacing of the height reference planes."""
        self.data.plane_step_um = step
        self.zoom_view.draw()

    def set_section_band(self, width):
        """Redraw after changing the half-width of the section band."""
        self.data.band_mm = width
        self._move_sections()

    def set_median_length(self, length):
        """Change the length of the sections' moving median."""
        self.data.smooth_mm = length
        self.plots.draw_sections()

    def set_map_mode(self, mode):
        """Switch between scan coverage and gaps while keeping the sections."""
        self.data.map_mode = mode
        if self.map_combo.currentData() != mode:
            with QSignalBlocker(self.map_combo):
                self.map_combo.setCurrentIndex(self.map_combo.findData(mode))
        self.plots.draw_map()

    def choose(self, scan):
        """Toggle emphasis on one scan in all the local plots."""
        if scan is not None and self.face is not None:
            self.data.focus = None if self.data.focus == scan else scan
            self._redraw()
            if self.focus_changed is not None:
                self.focus_changed(self.data.focus)

    def show_only(self, source):
        """Toggle whether the other sources are drawn in the local plots."""
        self.data.only = None if self.data.only == source else source
        self._redraw()

    def clear(self):
        """Clear the comparison and all associated drawings."""
        self.show(None)

    def select_at(self, u, v):
        """Move the sections to the point selected on the map."""
        self.data.cross_u, self.data.cross_v = float(u), float(v)
        self._move_sections()

    def step(self, axis, delta):
        """Move a section one bin along the specified axis."""
        if self.face is not None:
            self.data.step(axis, delta)
            self._move_sections()

    def current_section(self, along="u"):
        """Return the section currently plotted along the chosen axis."""
        return self.data.current_section(along)

    def section_lines(self):
        """Return the sections traced on the registered face."""
        return self.data.section_lines()
