"""Bind the displayed residuals and Face actions to the project's Mark state."""

from dataclasses import dataclass, field
from typing import Callable

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QDockWidget, QLabel

from cloudet.gui.common.errors import report_exception
from cloudet.gui.common.jobs import Job
from cloudet.gui.common.one_at_a_time import OneAtATime
from cloudet.gui.common.widgets import UI_STYLE
from cloudet.gui.mark.entity_labels import plane_label
from cloudet.gui.mark.face_controls import FaceControls, MapDisplay
from cloudet.gui.mark.face_edits import FaceEdits
from cloudet.gui.mark.face_layout import FacePane
from cloudet.gui.mark.face_map_cache import FaceMapCache, FaceMapRequest, FaceMapSettings, NO_CLOUD, PLANE_NO_MAP
from cloudet.gui.mark.face_plots import FacePlots, RegionOverlay


_READING_MAP = "Building the residual map …"


@dataclass(frozen=True)
class _MapWork:
    selection: tuple
    request: FaceMapRequest


@dataclass
class _RegionWork:
    selection: tuple
    cache_key: tuple
    bounds: tuple
    threshold: float
    compute: Callable[[], tuple] = field(compare=False, repr=False)
    fit: Callable | None = field(default=None, compare=False, repr=False)


class Face(QObject):
    """Coordinate the plots, current plane, and editing commands for a Mark face."""

    _display_requested = Signal()

    def __init__(self, win, execute_steps):
        super().__init__(win)
        self.win = win
        self.execute_steps = execute_steps
        self.edits = FaceEdits(self, win)
        self.cache = FaceMapCache(win, self.display_values)
        self.display = None
        self.data = None
        self._last_drawn = None
        self._map_worker = None
        self._map_jobs = OneAtATime(self._start_map)
        self._region_jobs = OneAtATime(self._start_region)
        self._region_worker = None
        self._display_pending = False
        self._display_requested.connect(self._update_display, Qt.QueuedConnection)
        win.operations.finished.connect(self._update_display)

    def build_uv_dock(self):
        """Build the Face plots and cards inside one dock."""
        dock = QDockWidget("Face", self.win)
        dock.setObjectName("dockFace")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        self.plots = FacePlots(self.apply_map_region, self.click_map, FaceMapSettings().range_mm)
        self.regions = RegionOverlay(self.map_plot, self.apply_map_region)
        self.uv_meta_label = QLabel("Fit a plane to see residuals.")
        self.uv_meta_label.setObjectName("muted")
        self.display = MapDisplay(self.plot_widget, self.request_display, self._change_range)
        self.display.bin_mm.installEventFilter(self.win)
        self.display.bin_mm.lineEdit().installEventFilter(self.win)
        self.uv_bin_mm_spin = self.display.bin_mm
        self.uv_range_spin = self.display.range_um
        self.display_settings = self.display.gear
        self.controls = FaceControls(self, dock, self.win.feature_panel, self._set_diameter)
        self.face_markers = self.controls.markers
        self.uv_fit_circle_btn = self.controls.fit_marker
        self.uv_refit_btn = self.controls.fit_plane
        self.uv_clear_refit_btn = self.controls.undo
        self.uv_clear_rect_btn = self.controls.clear
        self.fit_region_btn = self.controls.fit_region
        pane = FacePane(dock, self.plot_widget, self.map_plot, self.histogram_plot,
                        self.uv_meta_label, self.controls.widget, self.face_markers)
        dock.setWidget(pane)
        dock.setMinimumWidth(360)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.uv_dock = dock
        dock.dockLocationChanged.connect(self.display.gear.popup.hide)
        dock.topLevelChanged.connect(self.display.gear.popup.hide)
        self.controls.widget.show()
        self._sync_controls()

    def _set_diameter(self, editor):
        self.win.uv_diameter_mm_spin = editor
        editor.valueChanged.connect(self.win.feature_panel.detection_inputs_changed)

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
    def has_current_map(self):
        """Whether map positions refer to the current face and display settings."""
        target = self.current_target()
        if self.data is None or isinstance(target, str):
            return False
        group, plane, _ = target
        slot = self.cache.lookup(group, plane)
        return slot is not None and slot.get("uv") is self.data["uv"]

    @property
    def region_bounds(self):
        """Return the fitted entity's selected map bounds, if present."""
        plane = self.active_plane_entry()
        return None if plane is None else self.win.aux_peek(plane).get("uv_rect")

    def display_values(self):
        """Read the current range and committed bin size."""
        return self.display.settings()

    def current_target(self):
        """Return the group and plane to show, or the message for an empty map."""
        group = self.win.active_group()
        if group is None or group.get("fit") is None:
            return "Fit a plane to see residuals."
        plane = self._active_plane(group)
        return "No planes in fit." if plane is None else (group, plane, "plane")

    @staticmethod
    def find_plane(group, plane_index):
        """Find the requested fitted plane in a group."""
        if group is None or not group.get("fit"):
            return None
        return next((plane for plane in group["fit"].get("planes") or ()
                     if int(plane.get("plane_index", 0)) == int(plane_index)), None)

    def _active_plane(self, group):
        planes = group["fit"].get("planes") or ()
        if not planes:
            return None
        return self.find_plane(group, self.win.model.view().plane_index) or planes[0]

    def active_plane_entry(self):
        """Return the active plane, falling back to the first in its group."""
        target = self.current_target()
        return None if isinstance(target, str) else target[1]

    def uv_steps(self, group, entry, kind):
        """Yield the map computation needed by a Pick, Fit, or Detect."""
        return (yield from self.cache.prepare(group, entry))

    def show_uv_for_selection(self):
        """Show the current plane's map or request one without blocking the edit."""
        target = self.current_target()
        if isinstance(target, str):
            self._map_jobs.cancel()
            self._clear_plots(target)
            return
        group, plane, _ = target
        slot = self.cache.lookup(group, plane)
        title = f"{group['name']} / {plane_label(plane)}"
        selection = self._selection(group, plane)
        if slot is None:
            self._clear_plots(f"computing the residual map of {title} ...", keep_zoom=selection == self._last_drawn)
            request = self.cache.request(group, plane)
            if request.compute is None:
                self.cache.publish(plane, request, reason=NO_CLOUD)
                self._clear_plots(NO_CLOUD)
            else:
                self._map_jobs.request(_MapWork(selection, request))
            return
        self._map_jobs.cancel()
        if slot.get("uv_none"):
            self._clear_plots(slot["uv_none"])
            return
        uv = slot["uv"]
        uv["vlim_mm"] = self.display_values().range_mm
        mad = float(plane["mad_sigma_mm"]) * 1e3
        previous = self.data
        keep_zoom = selection == self._last_drawn or self.region_bounds is not None
        self._last_drawn = selection
        if previous is None or previous["uv"] is not uv or previous["title"] != title:
            self.data = {"uv": uv, "hist": slot["residual_hist"], "title": title, "mad_um": mad,
                         "status": str(plane.get("status", "")), "plane_entry": plane, "kind": "plane"}
            self.plots.draw_map(uv, title, keep_zoom=keep_zoom)
            self.regions.sync(self.region_bounds)
        else:
            previous["plane_entry"] = plane
            if previous.get("displayed_region") != self.region_bounds:
                self.regions.sync(self.region_bounds)
        self._update_histogram()
        self.win.feature_panel.draw_feature_overlay()
        self.refresh_markers()
        self.win.view_inputs_changed()

    def run_pending_uv(self):
        """Request a refresh; the worker's completion publishes the map."""
        self.show_uv_for_selection()

    def _selection(self, group, plane):
        # This is the geometry identity used by the model's derived data cache.
        return self.win.open_scan, group["id"], self.win.face_entity_key(plane)

    def _start_map(self, work):
        self.win.status(_READING_MAP)
        worker = Job(lambda _cancelled: work.request.compute(), self.win)
        self._map_worker = worker
        worker.finished.connect(self._map_completed, Qt.QueuedConnection)
        worker.start()

    @Slot()
    def _map_completed(self):
        worker = self._map_worker
        work = self._map_jobs.running
        self.win.outer.job_queue.finish(worker, lambda: self._apply_map(work, worker))

    def _apply_map(self, work, worker):
        self._map_worker = None
        if not self._map_jobs.done(work):
            if self._map_jobs.running is None and self.win.statusBar().currentMessage() == _READING_MAP:
                self.win.status("Residual map cancelled")
            return
        target = self.current_target()
        if isinstance(target, str):
            return
        group, plane, _ = target
        if self._selection(group, plane) != work.selection or self.cache.key(group, plane) != work.request.key:
            return
        if self.cache.lookup(group, plane) is not None:
            return
        error = worker.error
        if error is None:
            self.cache.publish(plane, work.request, worker.result)
            message = "Residual map ready"
        else:
            if not isinstance(error, ValueError):
                report_exception(error, "residual map")
            message = PLANE_NO_MAP if isinstance(error, ValueError) else f"Residual map failed: {error}"
            self.cache.publish(plane, work.request, reason=message)
        if self.win.statusBar().currentMessage() == _READING_MAP:
            self.win.status(message)
        self.show_uv_for_selection()

    def stop_background(self):
        """Drop map and marker view computations when the workspace is closed."""
        self._map_jobs.cancel()
        self._region_jobs.cancel()
        self.face_markers.stop_views()

    def _clear_plots(self, message, *, keep_zoom=False):
        if not keep_zoom:
            self._last_drawn = None
        self._region_jobs.cancel()
        self.data = None
        self.uv_meta_label.setText(message)
        self.regions.sync(None)
        self.win.feature_panel.remove_feature_overlay()
        self.plots.clear()
        self._sync_controls()
        self.refresh_markers()
        self.win.view_inputs_changed()

    def _sync_controls(self):
        group = self.win.active_group()
        planes = () if not group or not group.get("fit") else group["fit"].get("planes") or ()
        undo = any("selection_refit" in (plane.get("reasons") or ()) for plane in planes)
        view = self.data or {}
        histogram = view.get("hist")
        count = histogram["n_used"] if histogram is not None else None
        self.controls.sync(current=self.has_current_map, region=self.region_bounds,
                           count=count, error=view.get("region_error"), can_undo=undo)
        self.win.feature_panel.sync_feature_buttons()

    def _update_histogram(self):
        view = self.data
        if view is None:
            self._sync_controls()
            return
        group, plane, _ = self.current_target()
        bounds = self.region_bounds
        if "displayed_region" in view and view["displayed_region"] == bounds:
            self._sync_controls()
            return
        threshold = view["uv"]["vlim_mm"]
        if bounds is None:
            self._region_jobs.cancel()
            self._publish_histogram(self.win.aux_peek(plane)["residual_hist"], bounds, threshold)
            return
        request = _RegionWork(self._selection(group, plane), self.cache.key(group, plane), bounds, threshold,
                              self.cache.region_request(group, plane, bounds, threshold))
        if self._region_jobs.wanted != request:
            view.pop("displayed_region", None)
            view.pop("selected_region_indices", None)
            view.pop("region_error", None)
            view["hist"] = None
            self.plots.clear_histogram("Counting region points …")
            self._region_jobs.request(request)
        self._sync_controls()

    def _start_region(self, request):
        worker = Job(lambda _cancelled: request.compute(), self.win)
        self._region_worker = worker
        worker.finished.connect(self._region_completed, Qt.QueuedConnection)
        worker.start()

    @Slot()
    def _region_completed(self):
        worker, request = self._region_worker, self._region_jobs.running
        self.win.outer.job_queue.finish(worker, lambda: self._apply_region(request, worker))

    def _apply_region(self, request, worker):
        self._region_worker = None
        if not self._region_jobs.done(request) or self.data is None:
            return
        target = self.current_target()
        if isinstance(target, str) or self.region_bounds != request.bounds:
            return
        group, plane, _ = target
        if self._selection(group, plane) != request.selection or self.cache.key(group, plane) != request.cache_key:
            return
        if worker.error is not None:
            report_exception(worker.error, "face region")
            self.data["displayed_region"] = request.bounds
            self.data["region_error"] = str(worker.error) or type(worker.error).__name__
            self.plots.clear_histogram("Region calculation failed")
            self._sync_controls()
            self.win.status(f"Cannot read face region: {worker.error}")
            return
        samples, indices, histogram = worker.result
        self.win.aux(plane)["uv_samples"] = samples
        self.data["selected_region_indices"] = indices
        self._publish_histogram(histogram, request.bounds, request.threshold)
        if request.fit is not None:
            self._run_region_fit(request.fit)

    @property
    def region_fit_pending(self):
        """Whether a requested fit is waiting for its selected points."""
        request = self._region_jobs.wanted
        return request is not None and request.fit is not None

    def region_indices(self):
        """Return the point indices shared by the current histogram and region fits."""
        if self.data is None or self.data.get("displayed_region") != self.region_bounds:
            return None
        return self.data.get("selected_region_indices")

    def _publish_histogram(self, histogram, bounds, threshold):
        view = self.data
        view.pop("region_error", None)
        if bounds is None:
            view.pop("selected_region_indices", None)
        view["hist"] = histogram
        view["displayed_region"] = bounds
        self.plots.draw_histogram(histogram, vlim_um=threshold * 1e3, mad_um=view["mad_um"],
                                  scope="full face" if bounds is None else "selection")
        self.uv_meta_label.setText(f"{view['uv']['n_used']:,} pts · base MAD {view['mad_um']:.0f} µm · {view['status']}")
        self._sync_controls()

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
        if self.data is not None:
            self.plots.set_range(display.range_mm)
        self.request_display()

    @Slot()
    def _update_display(self):
        if not self._display_pending or self.win.closed or self.win.background_operation_pending():
            return
        self._display_pending = False
        if not isinstance(self.current_target(), str):
            self.win.guard(lambda: self.execute_steps(self._rebuild_display()))

    def _rebuild_display(self):
        group, plane, kind = self.current_target()
        display = self.display_values()
        self.win.status(f"rebuilding residual display ({display.bin_mm:g} mm, ±{display.range_mm * 1e3:.0f} µm) ...")
        self.win.aux(plane).pop("uv_key", None)
        uv = yield from self.uv_steps(group, plane, kind)
        self.show_uv_for_selection()
        if uv is None:
            self.win.status(str(self.win.aux_peek(plane).get("uv_none") or "no residual map"))
            return
        bins_u, bins_v = uv["bins_uv"]
        self.win.status(f"display updated: {display.bin_mm:g} mm (~{bins_u}×{bins_v}), ±{display.range_mm * 1e3:.0f} µm")

    def apply_map_region(self, u0, u1, v0, v1):
        """Store selected plot bounds on the current face and refresh its histogram."""
        if not self.has_current_map or self.win.background_operation_pending():
            return
        self.show_region((float(u0), float(u1), float(v0), float(v1)))

    def show_region(self, bounds):
        """Keep the selected bounds on the newest completed plane."""
        plane = self.active_plane_entry()
        self.win.aux(plane)["uv_rect"] = bounds
        self.regions.sync(bounds)
        self._update_histogram()

    def clear_region(self):
        """Forget this face's selected region and the matching source region."""
        plane = self.active_plane_entry()
        if plane is not None:
            current = self.region_bounds
            if "selection_refit" in (plane.get("reasons") or ()):
                source = self.find_plane(self.win.active_group(), plane.get("source_plane_index", 0))
                if source is not None and self.win.aux_peek(source).get("uv_rect") == current:
                    self.win.aux(source)["uv_rect"] = None
            self.win.aux(plane)["uv_rect"] = None
        self.regions.sync(None)
        self._update_histogram()

    def clear_region_command(self):
        """Clear the region in an ordinary Mark command."""
        self.win.guard(self.clear_region, busy=False)

    def toggle_marker_fit(self):
        """Arm one click near a marker, or cancel that request."""
        message = ("Fit marker: click a sticker on the u–v map (Esc to cancel)"
                   if self.uv_fit_circle_btn.isChecked() else "Fit marker cancelled")
        self.win.status(message)

    def click_map(self, u, v):
        """Route a map click to the armed marker fit or the marker table."""
        if not self.has_current_map or self.win.background_operation_pending():
            return False
        control = self.uv_fit_circle_btn
        if control.isChecked() and control.isEnabled():
            control.setChecked(False)
            self.win.guard(lambda: self.execute_steps(self.edits.fit_clicked_marker(u, v)))
            return True
        return self.face_markers.choose_at(u, v)

    def fit_region_marker(self):
        """Fit a marker rim using the current region."""
        self._run_region_fit(self.edits.fit_region_marker)

    def fit_region_plane(self):
        """Add a plane fitted to the current region."""
        self._run_region_fit(self.edits.fit_region_plane)

    def _run_region_fit(self, fit):
        pending = self._region_jobs.wanted
        if pending is not None:
            if pending.fit is None:
                pending.fit = fit
                self.win.status("Fitting after the region points are ready …")
            return
        self.win.guard(lambda: self.execute_steps(fit()))

    def undo_region_plane(self):
        """Undo the last plane fitted in a region."""
        self.win.guard(self.edits.undo_region_plane, busy=False)
