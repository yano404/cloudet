"""Run region and marker edit commands using the face's current map."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cloudet.core.array_backend import resolve_compute_backend
from cloudet.gui.common.errors import UserError
from cloudet.gui.mark.entity_labels import plane_id_token, plane_label
from cloudet.mark.face_fitting import (
    MIN_REGION_MARKER_POINTS, MIN_REGION_PLANE_POINTS, RegionFitRefusal,
    fit_clicked_marker, fit_region_marker, fit_region_plane, precise_circle_near,
)
from cloudet.mark.stickers import MATCH_MM


@dataclass(frozen=True)
class _Support:
    group: dict
    plane: dict
    cloud: np.ndarray
    indices: np.ndarray


class FaceEdits:
    """Capture the face inputs, run the calculations, and enter the finished edit."""

    def __init__(self, face, host):
        self.face = face
        self.host = host

    def _support(self):
        target = self.face.current_target()
        if isinstance(target, str):
            if self.host.edits.active_group() is None:
                raise UserError("no fitted active group")
            raise UserError("no supporting plane; Fit a plane first")
        group, entry = target
        return _Support(group, entry, self.host.state.full_points, group["indices"])

    def _select_samples(self):
        selected = self.face.region_indices()
        if selected is None:
            raise UserError("The region points are not available. Select a region again.")
        return selected

    def fit_region_marker(self):
        """Fit one rim from the current map region without changing the plane."""
        if self.face.region_bounds is None:
            raise UserError("select a u–v rectangle first")
        target = self._support()
        selected = self._select_samples()
        count = len(selected)
        if count < MIN_REGION_MARKER_POINTS:
            raise UserError(f"too few points in selection ({count}; need ≥ {MIN_REGION_MARKER_POINTS})")
        diameter = float(self.face.controls.diameter.value())
        self.host.window().status(
            f"fitting marker on {target.group['name']}/{plane_label(target.plane)} "
            f"(Φ={diameter:.3f} mm, {count:,} selected pts) ...", workspace="mark"
        )
        features = self.host.state.settings.features
        started = perf_counter()
        try:
            result = yield lambda: fit_region_marker(
                target.cloud[target.indices], selected, target.indices, target.plane, diameter, features,
            )
        except RegionFitRefusal as error:
            raise UserError(str(error)) from error
        if self._store_marker(target, result, perf_counter() - started):
            self.face.clear_region()

    def fit_clicked_marker(self, u, v):
        """Fit one rim near the chosen image point and use the usual duplicate check."""
        target = self._support()
        host = self.host
        local = host.edits.aux_peek(target.plane)["uv_local_idx"]
        basis = host.edits.aux_peek(target.plane)["uv_basis"]
        click = np.asarray(basis["center"], float) + u * np.asarray(basis["u"], float) + v * np.asarray(basis["v"], float)
        diameter = float(self.face.controls.diameter.value())
        circles = target.group["fit"].get("circles") or ()
        near = precise_circle_near(circles, target.plane, click, 0.75 * diameter)
        if near is not None:
            host.window().status(f"{near} is already fitted there (rim fit); select its rim to refit it", workspace="mark")
            return
        host.window().status(f"fitting marker near u={u:.1f} v={v:.1f} (Φ={diameter:.3f} mm) ...", workspace="mark")
        features = host.state.settings.features
        started = perf_counter()
        try:
            fit = yield lambda: fit_clicked_marker(
                target.cloud[target.indices], local, target.indices, target.plane, click, diameter, features,
            )
        except RegionFitRefusal as error:
            host.window().status(f"no rim of Φ {diameter:.2f} mm near u={u:.1f} v={v:.1f} ({error})", workspace="mark")
            return
        center = np.asarray(fit.result.circle.center, dtype=np.float64)
        near = precise_circle_near(circles, target.plane, center, MATCH_MM)
        if near is not None:
            host.window().status(f"the fit ended on {near} (a rim fit already); click nearer the sticker centre", workspace="mark")
            return
        self._store_marker(target, fit, perf_counter() - started)

    def _store_marker(self, target, fit, seconds):
        host = self.host
        saved = self.face.features.store_marker_circles(target.group, [fit.entry])
        if saved is None:
            return False
        circle, = saved
        name = circle["name"]
        count = len(host.window().project_state.mark.group(target.group["id"]).entities("circle"))
        detection = host.state.settings.detection
        host.feedback.log_fit_timing({
            "group": f"{target.group['name']}/{name}", "n_pts": fit.n_points,
            "compute": resolve_compute_backend(detection.compute_backend, n_points=fit.n_points),
            "ransac_backend": detection.ransac_backend, "multi": False, "fit_kind": "circle",
            "fit_s": seconds, "uv_s": 0.0, "total_s": seconds, "wall_s": seconds, "circles": [circle],
        }, kind="uv_circle")
        mad = float(fit.result.stats_inliers.get("mad_sigma") or 0.0)
        sigma = fit.entry["center_sigma_mm"]
        height = fit.entry["normal_offset_mm"]
        extra = "" if sigma is None else f" center σ≈{sigma * 1e3:.0f}um"
        extra += "" if height is None else f" height {height * 1e3:+.0f}um"
        host.window().status(
            f"{target.group['name']}: {name} Φ={fit.result.circle.diameter_mm:.3f}mm "
            f"radial mad≈{mad * 1e3:.0f}um{extra} {fit.result.status} "
            f"({fit.note} / {plane_label(target.plane)}; {count} circle(s) on this group)"
            + "".join(f"  ⚠ {warning}" for warning in fit.warnings), workspace="mark"
        )
        return True

    def fit_region_plane(self):
        """Fit and append a new plane in the selected bounds, preserving the old face."""
        bounds = self.face.region_bounds
        if bounds is None:
            raise UserError("select a u–v rectangle first")
        target = self._support()
        selected = self._select_samples()
        count = len(selected)
        if count < MIN_REGION_PLANE_POINTS:
            raise UserError(f"too few points in selection ({count}; need ≥ {MIN_REGION_PLANE_POINTS})")
        planes = target.group["fit"]["planes"]
        next_index = max(int(plane.get("plane_index", 0)) for plane in planes) + 1
        host = self.host
        detection = host.state.settings.detection
        compute = resolve_compute_backend(detection.compute_backend, n_points=count)
        name = target.group["name"]
        source_index = int(target.plane["plane_index"])
        host.window().status(f"refitting {name}/p{source_index} on {count:,} selected pts ({compute}) ...", workspace="mark")
        started = perf_counter()
        try:
            entry = yield lambda: fit_region_plane(
                target.cloud[target.indices], selected, target.plane, next_index, detection,
            )
        except RegionFitRefusal as error:
            raise UserError(str(error)) from error
        fitted = perf_counter()
        slot = host.edits.aux(entry)
        slot["uv_basis"] = host.edits.aux_peek(target.plane).get("uv_basis")
        yield from self.face.cache.prepare(target.group, entry)
        elapsed = perf_counter() - started
        timing = {
            "group": f"{name}/p{next_index}", "n_pts": count, "compute": compute,
            "ransac_backend": detection.ransac_backend, "multi": False,
            "fit_s": fitted - started, "uv_s": elapsed - (fitted - started), "total_s": elapsed, "wall_s": elapsed,
            "planes": [entry],
        }
        host.feedback.log_fit_timing(timing, kind="selection_refit")
        group_id = target.group["id"]
        with host.window().project_state.mark.transaction():
            host.window().project_state.mark.update_group(group_id, fit={**target.group["fit"], "planes": [*planes, entry]})
            host.window().project_state.mark.select(group_id, "plane", next_index)
        self.face.show_region(bounds)
        host.window().status(
            f"{name}/p{next_index} from selection on {name}/p{source_index} "
            f"({count:,} pts) → mad {entry['mad_sigma_mm'] * 1e3:.0f} µm  |  {entry['status']}"
            + (" BIMODAL" if entry["bimodal"] else "")
            + f"  |  {host.feedback.fit_timing_status(timing)}"
            + f"  |  import as {name}_{plane_id_token(entry)}  |  fit.log", workspace="mark"
        )

    def undo_region_plane(self):
        """Remove the last region refit, preserving earlier planes."""
        group = self.host.edits.active_group()
        if group is None or group.get("fit") is None:
            return
        planes = group["fit"].get("planes") or []
        removed = next((plane for plane in reversed(planes) if "selection_refit" in (plane.get("reasons") or [])), None)
        if removed is None:
            self.host.window().status("no selection-refit plane to remove", workspace="mark")
            return
        index = planes.index(removed)
        remaining = [plane for plane in planes if plane is not removed]
        group_id = group["id"]
        with self.host.window().project_state.mark.transaction():
            self.host.edits.remove_entities(group_id, "plane", [int(removed.get("plane_index", 0))])
            if remaining:
                stay = remaining[min(index, len(remaining) - 1)]
                self.host.window().project_state.mark.select(group_id, "plane", int(stay.get("plane_index", 0)))
        self.host.window().status(f"removed {group['name']}/{plane_label(removed)} (selection refit); earlier planes kept", workspace="mark")
