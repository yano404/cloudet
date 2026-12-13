"""Load and present the residual map for the selected plane."""

from dataclasses import dataclass

from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.mark.edit_state import entity_signature
from cloudet.gui.mark.plane_map_cache import (
    PlaneMapCache, PlaneMapRequest, NO_CLOUD, PLANE_NO_MAP, ResidualMapUnavailable,
)


_READING_MAP = "Building the residual map …"


@dataclass(frozen=True)
class _MapWork:
    selection: tuple
    request: PlaneMapRequest


class PlaneResidualMap:
    """Own the drawn map and discard results from an earlier plane or display."""

    def __init__(self, face):
        self.face = face
        self.page = face.page
        self.cache = PlaneMapCache(self.page, face.display_values)
        self.data = None
        self._last_drawn = None
        jobs = self.page.window().job_queue
        self._map_jobs = jobs.latest(
            JobPurpose.FACE_MAP, lambda work: lambda _job: work.request.compute(), self._apply_map,
            options=RequestOptions(
                current=self._map_current,
                began=self._map_began,
                discarded=self._map_discarded,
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
        if self.data is None or isinstance(target, str):
            return False
        region, geometry = target
        slot = self.cache.lookup(region, geometry)
        return slot is not None and slot.get("uv") is self.data["uv"]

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
        selection = self.selection_key(region, geometry)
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
        previous = self.data
        keep_zoom = selection == self._last_drawn or self.face.region_bounds is not None
        self._last_drawn = selection
        if previous is None or previous["uv"] is not uv or previous["title"] != title:
            self.data = {"uv": uv, "hist": slot["residual_hist"], "title": title, "mad_um": mad,
                         "plane_entry": geometry, "kind": "plane"}
            self.face.plots.draw_map(uv, title, keep_zoom=keep_zoom)
            self.face.region_selection.sync(self.face.region_bounds)
        else:
            previous["plane_entry"] = geometry
            if previous.get("displayed_region") != self.face.region_bounds:
                self.face.region_selection.sync(self.face.region_bounds)
        self._show_fit_summary(geometry, uv)
        self.face.region_selection.update_histogram()
        self.face.features.draw_feature_overlay()
        self.face.refresh_markers()
        self.page.state.view_inputs_changed()

    def _show_fit_summary(self, geometry, uv):
        count = geometry.get("n_points")
        if count is None:
            count = uv["n_used"]
        fit = "region" if "selection_refit" in (geometry.get("reasons") or ()) else "base"
        mad = float(geometry["mad_sigma_mm"]) * 1e3
        self.face.uv_meta_label.setText(f"{count:,} pts · {fit} MAD {mad:.0f} µm · {geometry.get('status', '')}")

    def selection_key(self, region, geometry):
        """Identify the plane geometry whose points these plots display."""
        return self.page.state.open_scan, region["id"], entity_signature(geometry)

    def _map_began(self, work):
        self.page.window().status(_READING_MAP, workspace="mark", owner=work)

    def _map_discarded(self, work):
        self.page.window().status("Residual map cancelled", workspace="mark", after=work)

    def _map_current(self, work):
        target = self.face.current_target()
        if isinstance(target, str):
            return False
        region, geometry = target
        return (self.selection_key(region, geometry) == work.selection and self.cache.key(region, geometry) == work.request.key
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
        self.page.window().status(message, workspace="mark", after=work)
        self.show_uv_for_selection()

    def _clear_plots(self, message, *, keep_zoom=False):
        if not keep_zoom:
            self._last_drawn = None
        self.face.region_selection.cancel()
        self.data = None
        self.face.uv_meta_label.setText(message)
        self.face.region_selection.sync(None)
        self.face.features.remove_feature_overlay()
        self.face.plots.clear()
        self.face.sync_controls()
        self.face.refresh_markers()
        self.page.state.view_inputs_changed()
