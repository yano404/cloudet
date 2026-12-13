"""Bind the displayed residuals and plane actions to the project's Mark state."""

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QDockWidget, QLabel

from cloudet.gui.common.widgets import UI_STYLE
from cloudet.gui.mark.plane_controls import PlaneControls, MapDisplay
from cloudet.gui.mark.plane_edits import PlaneEdits
from cloudet.gui.mark.plane_layout import PlanePane
from cloudet.gui.mark.plane_map_cache import PlaneMapSettings
from cloudet.gui.mark.plane_region import PlaneRegion
from cloudet.gui.mark.plane_residual_map import PlaneResidualMap
from cloudet.gui.common.residual_plots import ResidualPlots
from cloudet.gui.mark.marker_tools import MarkerTools


class PlaneView(QObject):
    """Coordinate the residual plots and editing commands for the current Mark plane."""

    _display_requested = Signal()

    def __init__(self, page, execute_steps):
        super().__init__(page)
        self.page = page
        self.execute_steps = execute_steps
        self.edits = PlaneEdits(self, page)
        self.display = None
        self.residual_map = PlaneResidualMap(self)
        self.region_selection = PlaneRegion(self)
        self._display_pending = False
        self._display_requested.connect(self._update_display, Qt.QueuedConnection)
        page.window().job_queue.sequence.finished.connect(self._update_display)
        self.features = MarkerTools(page, execute_steps, self)
        self.dock = self._build_dock()

    def _build_dock(self):
        """Build the plane plots and cards inside one dock."""
        dock = QDockWidget("Plane", self.page.window())
        dock.setObjectName("dockFace")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        self.plots = ResidualPlots(self.apply_map_region, self.click_map, PlaneMapSettings().range_mm)
        self.region_selection.attach(self.map_plot)
        self.uv_meta_label = QLabel("Fit a plane to see residuals.")
        self.uv_meta_label.setObjectName("muted")
        self.display = MapDisplay(self.plot_widget, self.request_display, self._change_range)
        self.uv_bin_mm_spin = self.display.bin_mm
        self.uv_range_spin = self.display.range_um
        self.display_settings = self.display.gear
        self.controls = PlaneControls(self, dock, self.features)
        self.face_markers = self.controls.markers
        self.uv_fit_circle_btn = self.controls.fit_marker
        self.uv_refit_btn = self.controls.fit_plane
        self.uv_clear_refit_btn = self.controls.undo
        self.uv_clear_rect_btn = self.controls.clear
        self.fit_region_btn = self.controls.fit_region
        pane = PlanePane(dock, self.plot_widget, self.map_plot, self.histogram_plot,
                        self.uv_meta_label, self.controls.widget, self.face_markers)
        dock.setWidget(pane)
        dock.setMinimumWidth(360)
        dock.dockLocationChanged.connect(self.display.gear.popup.hide)
        dock.topLevelChanged.connect(self.display.gear.popup.hide)
        self.controls.widget.show()
        self.sync_controls()
        return dock

    @property
    def plot_widget(self):
        """Widget containing the map and histogram."""
        return self.plots.widget

    @property
    def map_plot(self):
        """Plot used by the marker overlays and the map."""
        return self.plots.map

    @property
    def histogram_plot(self):
        """Plot that adapts to the dock's shape."""
        return self.plots.histogram

    @property
    def cache(self):
        """Derived map cache used by plane edits and marker fits."""
        return self.residual_map.cache

    @property
    def displayed_map(self):
        """The grid currently drawn in the residual plots."""
        return self.residual_map.displayed

    @property
    def has_current_map(self):
        """Whether map positions refer to the current face and display settings."""
        return self.residual_map.has_current_map

    @property
    def region_bounds(self):
        """Return the fitted entity's selected map bounds, if present."""
        return self.region_selection.bounds

    def display_values(self):
        """Read the current range and committed bin size."""
        return self.display.settings()

    def current_target(self):
        """Return the selected region and fitted geometry, or the empty-map message."""
        region = self.page.edits.active_plane()
        geometry = None if region is None else (region.get("fit") or {}).get("plane")
        return "Fit a plane to see residuals." if geometry is None else (region, geometry)

    def active_plane_entry(self):
        """Return the active plane's fitted geometry."""
        target = self.current_target()
        return None if isinstance(target, str) else target[1]

    def show_uv_for_selection(self):
        """Show or request the map for the selected plane."""
        self.residual_map.show_uv_for_selection()

    def stop_background(self):
        """Drop map and marker view computations when the workspace is closed."""
        self.residual_map.cancel()
        self.region_selection.cancel()
        self.face_markers.stop_views()

    def sync_controls(self):
        """Synchronize the edit controls with the current plots."""
        undo = self.edits.can_undo_region_plane()
        histogram = self.region_selection.histogram
        count = histogram["n_used"] if histogram is not None else None
        self.controls.sync(current=self.has_current_map, region=self.region_bounds,
                           count=count, error=self.region_selection.error, can_undo=undo)
        self.features.sync_feature_buttons()

    def map_drawn(self, displayed, *, redrawn):
        """Adopt the map in the region tool and refresh its annotations."""
        self.region_selection.map_drawn(displayed, redrawn=redrawn)
        self.features.draw_feature_overlay()
        self.refresh_markers()
        self.page.state.view_inputs_changed()

    def map_cleared(self):
        """Remove plots, selections and annotations for the previous map."""
        self.region_selection.clear_map()
        self.features.remove_feature_overlay()
        self.plots.clear()
        self.sync_controls()
        self.refresh_markers()
        self.page.state.view_inputs_changed()

    @property
    def region_fit_pending(self):
        """Whether a requested fit is waiting for its selected points."""
        return self.region_selection.fit_pending

    def region_indices(self):
        """Return the point indices shared by the current histogram and region fits."""
        return self.region_selection.indices()

    def refresh_markers(self):
        """Refresh the rows and highlight of the active face."""
        self.face_markers.refresh()

    def display_key(self, watched, event):
        """Route Return in the map display editor to its commit action."""
        return self.display is not None and self.display.handle_key(watched, event)

    def request_display(self):
        """Coalesce edits to the display controls into a map request."""
        if not self._display_pending:
            self._display_pending = True
            self._display_requested.emit()

    def _change_range(self, display):
        if self.displayed_map is not None:
            self.plots.set_range(display.range_mm)
        self.request_display()

    @Slot()
    def _update_display(self):
        if not self._display_pending or self.page.closed or self.page.window().job_queue.sequence.busy:
            return
        self._display_pending = False
        if not isinstance(self.current_target(), str):
            self.page.window().guard(lambda: self.execute_steps(self._rebuild_display()), workspace="mark")

    def _rebuild_display(self):
        region, geometry = self.current_target()
        display = self.display_values()
        self.page.window().status(f"rebuilding residual display ({display.bin_mm:g} mm, ±{display.range_mm * 1e3:.0f} µm) ...", workspace="mark")
        self.page.edits.aux(geometry).pop("uv_key", None)
        uv = yield from self.cache.prepare(region, geometry)
        self.show_uv_for_selection()
        if uv is None:
            self.page.window().status(str(self.page.edits.aux_peek(geometry).get("uv_none") or "no residual map"), workspace="mark")
            return
        bins_u, bins_v = uv["bins_uv"]
        self.page.window().status(f"display updated: {display.bin_mm:g} mm (~{bins_u}×{bins_v}), ±{display.range_mm * 1e3:.0f} µm", workspace="mark")

    def apply_map_region(self, u0, u1, v0, v1):
        """Apply a selection made on the residual map."""
        self.region_selection.select(u0, u1, v0, v1)

    def show_region(self, bounds):
        """Keep the selected bounds on the newest completed plane."""
        self.region_selection.show(bounds)

    def clear_region(self):
        """Forget this plane's selected region."""
        self.region_selection.clear()

    def clear_region_command(self):
        """Clear the region in an ordinary Mark command."""
        self.page.window().guard(self.clear_region, workspace="mark")

    def toggle_marker_fit(self):
        """Arm one click near a marker, or cancel that request."""
        message = ("Fit marker: click a sticker on the u–v map (Esc to cancel)"
                   if self.uv_fit_circle_btn.isChecked() else "Fit marker cancelled")
        self.page.window().status(message, workspace="mark")

    def click_map(self, u, v):
        """Route a map click to the armed marker fit or the marker table."""
        if not self.has_current_map or self.page.window().job_queue.sequence.busy:
            return False
        control = self.uv_fit_circle_btn
        if control.isChecked() and control.isEnabled():
            control.setChecked(False)
            self.page.window().guard(lambda: self.execute_steps(self.edits.fit_clicked_marker(u, v)), workspace="mark")
            return True
        return self.face_markers.choose_at(u, v)

    def fit_region_marker(self):
        """Fit a marker rim using the current region."""
        self.region_selection.run_fit(self.edits.fit_region_marker)

    def fit_region_plane(self):
        """Add a plane fitted to the current region."""
        self.region_selection.run_fit(self.edits.fit_region_plane)

    def undo_region_plane(self):
        """Undo the last plane fitted in a region."""
        self.page.window().guard(self.edits.undo_region_plane, workspace="mark")
