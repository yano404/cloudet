"""Manage the selected map region and its asynchronous point calculation."""

from dataclasses import dataclass, field
from typing import Callable

from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.common.residual_plots import RegionOverlay


@dataclass
class _RegionWork:
    selection: tuple
    cache_key: tuple
    bounds: tuple
    threshold: float
    compute: Callable[[], tuple] = field(compare=False, repr=False)
    fit: Callable | None = field(default=None, compare=False, repr=False)


class PlaneRegion:
    """Keep the drawn rectangle, histogram and fit on the same set of points."""

    def __init__(self, face):
        self.face = face
        self.page = face.page
        self._region_jobs = self.page.window().job_queue.latest(
            JobPurpose.FACE_REGION, lambda request: lambda _job: request.compute(), self._apply_region,
            options=RequestOptions(current=self._region_current, report_as="face region"),
        )

    def attach(self, plot):
        """Connect the draggable rectangle to the residual map."""
        self.overlay = RegionOverlay(plot, self.select)

    def sync(self, bounds):
        """Draw the rectangle belonging to the displayed plane."""
        self.overlay.sync(bounds)

    def cancel(self):
        """Discard pending histogram and fit work."""
        self._region_jobs.cancel()

    @property
    def bounds(self):
        """Return the fitted entity's selected map bounds, if present."""
        plane = self.face.active_plane_entry()
        return None if plane is None else self.page.edits.aux_peek(plane).get("uv_rect")

    def update_histogram(self):
        """Show the full-face histogram or request the selected region."""
        view = self.face.data
        if view is None:
            self.face.sync_controls()
            return
        region, geometry = self.face.current_target()
        bounds = self.bounds
        if "displayed_region" in view and view["displayed_region"] == bounds:
            self.face.sync_controls()
            return
        threshold = view["uv"]["vlim_mm"]
        if bounds is None:
            self._region_jobs.cancel()
            self._publish_histogram(self.page.edits.aux_peek(geometry)["residual_hist"], bounds, threshold)
            return
        request = _RegionWork(self.face.residual_map.selection_key(region, geometry), self.face.cache.key(region, geometry), bounds, threshold,
                              self.face.cache.region_request(region, geometry, bounds, threshold))
        if self._region_jobs.wanted != request:
            view.pop("displayed_region", None)
            view.pop("selected_region_indices", None)
            view.pop("region_error", None)
            view["hist"] = None
            self.face.plots.clear_histogram("Counting region points …")
            self._region_jobs.request(request)
        self.face.sync_controls()

    def _region_current(self, request):
        target = self.face.current_target()
        if self.face.data is None or isinstance(target, str) or self.bounds != request.bounds:
            return False
        region, geometry = target
        return self.face.residual_map.selection_key(region, geometry) == request.selection and self.face.cache.key(region, geometry) == request.cache_key

    def _apply_region(self, request, worker):
        _, plane = self.face.current_target()
        if worker.error is not None:
            self.face.data["displayed_region"] = request.bounds
            self.face.data["region_error"] = str(worker.error) or type(worker.error).__name__
            self.face.plots.clear_histogram("Region calculation failed")
            self.face.sync_controls()
            self.page.window().status(f"Cannot read face region: {worker.error}", workspace="mark")
            return
        samples, indices, histogram = worker.result
        self.page.edits.aux(plane)["uv_samples"] = samples
        self.face.data["selected_region_indices"] = indices
        self._publish_histogram(histogram, request.bounds, request.threshold)
        if request.fit is not None:
            self.run_fit(request.fit)

    @property
    def fit_pending(self):
        """Whether a requested fit is waiting for its selected points."""
        request = self._region_jobs.wanted
        return request is not None and request.fit is not None

    def indices(self):
        """Return the point indices shared by the current histogram and region fits."""
        if self.face.data is None or self.face.data.get("displayed_region") != self.bounds:
            return None
        return self.face.data.get("selected_region_indices")

    def _publish_histogram(self, histogram, bounds, threshold):
        view = self.face.data
        view.pop("region_error", None)
        if bounds is None:
            view.pop("selected_region_indices", None)
        view["hist"] = histogram
        view["displayed_region"] = bounds
        self.face.plots.draw_histogram(histogram, vlim_um=threshold * 1e3, mad_um=view["mad_um"],
                                  scope="full face" if bounds is None else "selection")
        self.face.sync_controls()

    def select(self, u0, u1, v0, v1):
        """Store selected plot bounds on the current face and refresh its histogram."""
        if not self.face.has_current_map or self.page.window().job_queue.sequence.busy:
            return
        self.show((float(u0), float(u1), float(v0), float(v1)))

    def show(self, bounds):
        """Keep the selected bounds on the newest completed plane."""
        plane = self.face.active_plane_entry()
        self.page.edits.aux(plane)["uv_rect"] = bounds
        self.overlay.sync(bounds)
        self.update_histogram()

    def clear(self):
        """Forget this plane's selected region."""
        geometry = self.face.active_plane_entry()
        if geometry is not None:
            self.page.edits.aux(geometry)["uv_rect"] = None
        self.overlay.sync(None)
        self.update_histogram()

    def run_fit(self, fit):
        """Fit now or attach the command to the current region request."""
        pending = self._region_jobs.wanted
        if pending is not None:
            if pending.fit is None:
                pending.fit = fit
                self.page.window().status("Fitting after the region points are ready …", workspace="mark")
            return
        self.page.window().guard(lambda: self.face.execute_steps(fit()), workspace="mark")
