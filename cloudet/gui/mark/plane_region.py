"""Manage the selected map region and its asynchronous point calculation."""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.common.residual_plots import RegionOverlay


@dataclass
class _RegionWork:
    map_version: tuple
    bounds: tuple
    threshold: float
    compute: Callable[[], tuple] = field(compare=False, repr=False)
    fit: Callable | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, eq=False)
class _RegionResult:
    bounds: tuple | None
    histogram: dict | None
    indices: np.ndarray | None = None
    error: str | None = None


class PlaneRegion:
    """Keep the drawn rectangle, histogram and fit on the same set of points."""

    def __init__(self, face):
        self.face = face
        self.page = face.page
        self._map = None
        self._result = None
        self._region_jobs = self.page.window().job_queue.latest(
            JobPurpose.FACE_REGION, lambda request: lambda _job: request.compute(), self._apply_region,
            options=RequestOptions(current=self._region_current, report_as="face region"),
        )

    def attach(self, plot):
        """Connect the draggable rectangle to the residual map."""
        self.overlay = RegionOverlay(plot, self.select)

    def map_drawn(self, displayed, *, redrawn):
        """Use the map version whose points can be selected."""
        changed = self._map is None or self._map.version != displayed.version
        self._map = displayed
        fresh = redrawn or changed
        if fresh:
            self._result = None
        bounds = self.bounds
        if fresh or (self._result.bounds if self._result else None) != bounds:
            self.overlay.sync(bounds)
        self._update_histogram()

    def clear_map(self):
        """Release the map and any region result belonging to it."""
        self.cancel()
        self._map = None
        self._result = None
        self.overlay.sync(None)

    def cancel(self):
        """Discard pending histogram and fit work."""
        self._region_jobs.cancel()

    @property
    def bounds(self):
        """Return the fitted entity's selected map bounds, if present."""
        plane = self.face.active_plane_entry()
        return None if plane is None else self.page.edits.aux_peek(plane).get("uv_rect")

    @property
    def histogram(self):
        """The current histogram, if its samples are ready."""
        return self._result.histogram if self._result else None

    @property
    def error(self):
        """The error for the currently shown region, if any."""
        return self._result.error if self._result else None

    def _update_histogram(self):
        displayed = self._map
        if displayed is None:
            self.face.sync_controls()
            return
        region, geometry = self.face.current_target()
        bounds = self.bounds
        if self._result is not None and self._result.bounds == bounds:
            self.face.sync_controls()
            return
        threshold = displayed.uv["vlim_mm"]
        if bounds is None:
            self._region_jobs.cancel()
            self._publish_histogram(self.page.edits.aux_peek(geometry)["residual_hist"], bounds, threshold)
            return
        request = _RegionWork(displayed.version, bounds, threshold,
                              self.face.residual_map.cache.region_request(region, geometry, bounds, threshold))
        if self._region_jobs.wanted != request:
            self._result = None
            self.face.plots.clear_histogram("Counting region points …")
            self._region_jobs.request(request)
        self.face.sync_controls()

    def _region_current(self, request):
        target = self.face.current_target()
        if self._map is None or isinstance(target, str) or self.bounds != request.bounds:
            return False
        region, geometry = target
        return self._map.version == request.map_version == self.face.residual_map.version(region, geometry)

    def _apply_region(self, request, worker):
        _, plane = self.face.current_target()
        if worker.error is not None:
            error = str(worker.error) or type(worker.error).__name__
            self._result = _RegionResult(request.bounds, None, error=error)
            self.face.plots.clear_histogram("Region calculation failed")
            self.face.sync_controls()
            self.page.window().status(f"Cannot read face region: {worker.error}", workspace="mark")
            return
        samples, indices, histogram = worker.result
        self.page.edits.aux(plane)["uv_samples"] = samples
        self._publish_histogram(histogram, request.bounds, request.threshold, indices=indices)
        if request.fit is not None:
            self.run_fit(request.fit)

    @property
    def fit_pending(self):
        """Whether a requested fit is waiting for its selected points."""
        request = self._region_jobs.wanted
        return request is not None and request.fit is not None

    def indices(self):
        """Return the point indices shared by the current histogram and region fits."""
        if self._result is None or self._result.bounds != self.bounds:
            return None
        return self._result.indices

    def _publish_histogram(self, histogram, bounds, threshold, *, indices=None):
        self._result = _RegionResult(bounds, histogram, indices)
        self.face.plots.draw_histogram(histogram, vlim_um=threshold * 1e3, mad_um=self._map.mad_um,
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
        self._update_histogram()

    def clear(self):
        """Forget this plane's selected region."""
        geometry = self.face.active_plane_entry()
        if geometry is not None:
            self.page.edits.aux(geometry)["uv_rect"] = None
        self.overlay.sync(None)
        self._update_histogram()

    def run_fit(self, fit):
        """Fit now or attach the command to the current region request."""
        pending = self._region_jobs.wanted
        if pending is not None:
            if pending.fit is None:
                pending.fit = fit
                self.page.window().status("Fitting after the region points are ready …", workspace="mark")
            return
        self.page.window().guard(lambda: self.face.execute_steps(fit()), workspace="mark")
