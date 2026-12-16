"""Load and present the residual map for the selected plane."""

from dataclasses import dataclass, field
from time import monotonic

from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.mark.edit_state import entity_signature
from cloudet.gui.mark.entity_labels import fit_point_count
from cloudet.gui.mark.plane_map_cache import (
    PlaneMapCache, PlaneMapRequest, NO_CLOUD, PLANE_NO_MAP, ResidualMapUnavailable,
)


_READING_MAP = "Building the residual map …"


@dataclass(frozen=True)
class _MapWork:
    selection: tuple
    request: PlaneMapRequest
    started: float = field(default_factory=monotonic, compare=False)


@dataclass(frozen=True, eq=False)
class DisplayedPlaneMap:
    """The drawn grid and the version of the plane it describes."""

    version: tuple
    uv: dict
    title: str
    mad_um: float
    plane_entry: dict


class PlaneResidualMap:
    """Own the drawn map and discard results from an earlier plane or display."""

    def __init__(self, face):
        self.face = face
        self.page = face.page
        self.cache = PlaneMapCache(self.page, face.display_values)
        self.displayed = None
        self._last_drawn = None
        jobs = self.page.window().job_queue
        self._map_jobs = jobs.latest(
            JobPurpose.FACE_MAP, lambda work: lambda _job: work.request.compute(), self._apply_map,
            options=RequestOptions(
                current=self._map_current,
                began=self._map_began,
                report_as="residual map",
            ),
        )
    def cancel(self):
        """Discard the pending map result."""
        self._map_jobs.cancel()

    @property
    def has_current_map(self):
        """Whether map positions refer to the current face and display settings."""
        target = self.face.current_target()
        if self.displayed is None or isinstance(target, str):
            return False
        region, geometry = target
        slot = self.cache.lookup(region, geometry)
        return slot is not None and slot.get("uv") is self.displayed.uv

    def show_uv_for_selection(self):
        """Show the current plane's map or request one without blocking the edit."""
        target = self.face.current_target()
        if isinstance(target, str):
            self._map_jobs.cancel()
            self._clear_plots(target)
            return
        region, geometry = target
        slot = self.cache.lookup(region, geometry)
        title = region["name"]
        selection, cache_key = self.version(region, geometry)
        if slot is None:
            self._clear_plots(f"computing the residual map of {title} ...", keep_zoom=selection == self._last_drawn)
            request = self.cache.request(region, geometry)
            if request.compute is None:
                self.cache.publish(geometry, request, reason=NO_CLOUD)
                self._clear_plots(NO_CLOUD)
            else:
                self._map_jobs.request(_MapWork(selection, request))
            return
        self._map_jobs.cancel()
        if slot.get("uv_none"):
            self._clear_plots(slot["uv_none"])
            return
        uv = slot["uv"]
        uv["vlim_mm"] = self.face.display_values().range_mm
        mad = float(geometry["mad_sigma_mm"]) * 1e3
        previous = self.displayed
        keep_zoom = selection == self._last_drawn or self.face.region_bounds is not None
        self._last_drawn = selection
        redrawn = previous is None or previous.uv is not uv or previous.title != title
        self.displayed = DisplayedPlaneMap((selection, cache_key), uv, title, mad, geometry)
        if redrawn:
            self.face.plots.draw_map(uv, title, keep_zoom=keep_zoom)
        self._show_fit_summary(geometry, uv)
        self.face.map_drawn(self.displayed, redrawn=redrawn)

    def _show_fit_summary(self, geometry, uv):
        count = geometry.get("n_points")
        if count is None:
            count = uv["n_used"]
        fit = "region" if "selection_refit" in (geometry.get("reasons") or ()) else "base"
        mad = float(geometry["mad_sigma_mm"]) * 1e3
        points = fit_point_count(geometry, count)
        self.face.uv_meta_label.setText(f"{points} · {fit} MAD {mad:.0f} µm · {geometry.get('status', '')}")

    def version(self, region, geometry):
        """Identify the selected plane geometry and its grid settings."""
        selection = self.page.state.open_scan, region["id"], entity_signature(geometry)
        return selection, self.cache.key(region, geometry)

    def _map_began(self, work):
        self.page.window().status(_READING_MAP, workspace="mark", started=work.started)

    def _map_current(self, work):
        target = self.face.current_target()
        if isinstance(target, str):
            return False
        region, geometry = target
        return (self.version(region, geometry) == (work.selection, work.request.key)
                and self.cache.lookup(region, geometry) is None)

    def _apply_map(self, work, worker):
        _, plane = self.face.current_target()
        error = worker.error
        if error is None:
            self.cache.publish(plane, work.request, worker.result)
            message = "Residual map ready"
        else:
            message = PLANE_NO_MAP if isinstance(error, ResidualMapUnavailable) else f"Residual map failed: {error}"
            self.cache.publish(plane, work.request, reason=message)
        self.page.window().status(message, workspace="mark", started=work.started)
        self.show_uv_for_selection()

    def _clear_plots(self, message, *, keep_zoom=False):
        if not keep_zoom:
            self._last_drawn = None
        self.displayed = None
        self.face.uv_meta_label.setText(message)
        self.face.map_cleared()
