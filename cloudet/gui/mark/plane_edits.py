"""Run region and marker edit commands using the face's current map."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from cloudet.gui.common.errors import UserError
from cloudet.gui.mark.entity_labels import fit_point_count
from cloudet.mark.sticker_measurements import measure_scan_markers
from cloudet.mark.face_fitting import (
    MIN_REGION_MARKER_POINTS, MIN_REGION_PLANE_POINTS, RegionFitRefusal,
    fit_clicked_marker, fit_region_marker, fit_region_plane, precise_circle_near,
)
from cloudet.mark.stickers import MATCH_MM


@dataclass(frozen=True)
class _PlaneFitInput:
    """The plane being edited, its fitted geometry and the source points it references."""

    plane_record: dict
    support_fit: dict
    source_points: np.ndarray
    plane_indices: np.ndarray


class PlaneEdits:
    """Capture the face inputs, run the calculations, and enter the finished edit."""

    def __init__(self, face, page):
        self.face = face
        self.page = page

    def _fit_input(self) -> _PlaneFitInput:
        target = self.face.current_target()
        if isinstance(target, str):
            if self.page.edits.active_plane() is None:
                raise UserError("no fitted active plane")
            raise UserError("no supporting plane; Fit a plane first")
        plane_record, support_fit = target
        return _PlaneFitInput(plane_record, support_fit, self.page.state.full_points, plane_record["indices"])

    def _select_samples(self, minimum):
        selected = self.face.region_indices()
        if selected is None:
            raise UserError("The region points are not available. Select a region again.")
        count = len(selected)
        if count < minimum:
            raise UserError(f"Too few points in the selected region within the residual band ({count:,}; need ≥ {minimum:,}).")
        return selected

    def fit_region_marker(self):
        """Fit one rim from the current map region without changing the plane."""
        if self.face.region_bounds is None:
            raise UserError("select a u–v rectangle first")
        target = self._fit_input()
        selected = self._select_samples(MIN_REGION_MARKER_POINTS)
        count = len(selected)
        diameter = float(self.face.controls.diameter.value())
        self.page.window().status(
            f"fitting marker on {target.plane_record['name']} "
            f"(Φ={diameter:.3f} mm, {count:,} selected pts) ...", workspace="mark"
        )
        features = self.page.state.settings.features
        started = perf_counter()
        try:
            result = yield lambda: fit_region_marker(
                target.source_points[target.plane_indices], selected, target.plane_indices,
                target.support_fit, diameter, features,
            )
        except RegionFitRefusal as error:
            raise UserError(str(error)) from error
        if self._store_marker(target, result, perf_counter() - started):
            self.face.clear_region()

    def fit_clicked_marker(self, u, v):
        """Fit one rim near the chosen image point and use the usual duplicate check."""
        target = self._fit_input()
        page = self.page
        map_values = page.edits.aux_peek(target.support_fit)
        local_indices = map_values["uv_local_idx"]
        basis = map_values["uv_basis"]
        click = np.asarray(basis["center"], float) + u * np.asarray(basis["u"], float) + v * np.asarray(basis["v"], float)
        diameter = float(self.face.controls.diameter.value())
        circles = target.plane_record["fit"].get("circles") or ()
        near = precise_circle_near(circles, target.support_fit, click, 0.75 * diameter)
        if near is not None:
            page.window().status(f"{near} is already fitted there (rim fit); select its rim to refit it", workspace="mark")
            return
        page.window().status(f"fitting marker near u={u:.1f} v={v:.1f} (Φ={diameter:.3f} mm) ...", workspace="mark")
        features = page.state.settings.features
        started = perf_counter()
        try:
            fit = yield lambda: fit_clicked_marker(
                target.source_points[target.plane_indices], local_indices, target.plane_indices,
                target.support_fit, click, diameter, features,
            )
        except RegionFitRefusal as error:
            page.window().status(f"no rim of Φ {diameter:.2f} mm near u={u:.1f} v={v:.1f} ({error})", workspace="mark")
            return
        center = np.asarray(fit.result.circle.center, dtype=np.float64)
        near = precise_circle_near(circles, target.support_fit, center, MATCH_MM)
        if near is not None:
            page.window().status(f"the fit ended on {near} (a rim fit already); click nearer the sticker centre", workspace="mark")
            return
        self._store_marker(target, fit, perf_counter() - started)

    def _store_marker(self, target, fit, seconds):
        page = self.page
        saved = self.face.features.store_marker_circles(target.plane_record, [fit.entry])
        if saved is None:
            return False
        circle, = saved
        name = circle["name"]
        count = len(page.window().project_state.mark.plane(target.plane_record["id"]).entities("circle"))
        detection = page.state.settings.detection
        page.feedback.log_fit_timing({
            "plane": f"{target.plane_record['name']}/{name}", "n_pts": fit.n_points,
            "compute": "numpy",
            "ransac_backend": detection.ransac_backend, "multi": False, "fit_kind": "circle",
            "fit_s": seconds, "uv_s": 0.0, "total_s": seconds, "wall_s": seconds, "circles": [circle],
        }, kind="uv_circle")
        mad = float(fit.result.stats_inliers.get("mad_sigma") or 0.0)
        sigma = fit.entry["center_sigma_mm"]
        height = fit.entry["normal_offset_mm"]
        extra = "" if sigma is None else f" center σ≈{sigma * 1e3:.0f}um"
        extra += "" if height is None else f" height {height * 1e3:+.0f}um"
        page.window().status(
            f"{target.plane_record['name']}: {name} Φ={fit.result.circle.diameter_mm:.3f}mm "
            f"radial mad≈{mad * 1e3:.0f}um{extra} {fit.result.status} "
            f"({fit.note}; {count} circle(s) on this plane)"
            + "".join(f"  ⚠ {warning}" for warning in fit.warnings), workspace="mark"
        )
        return True

    def fit_region_plane(self):
        """Replace the active plane's fit and remeasure its markers."""
        bounds = self.face.region_bounds
        if bounds is None:
            raise UserError("select a u–v rectangle first")
        target = self._fit_input()
        selected = self._select_samples(MIN_REGION_PLANE_POINTS)
        count = len(selected)
        page = self.page
        detection = page.detection_for_work(count)
        name = target.plane_record["name"]
        page.window().status(f"Refitting {name} on {count:,} selected points …", workspace="mark")
        started = perf_counter()
        try:
            entry = yield lambda: fit_region_plane(
                target.source_points[target.plane_indices], selected, target.support_fit, detection,
            )
        except RegionFitRefusal as error:
            raise UserError(str(error)) from error
        model = page.window().project_state.mark
        plane_id = target.plane_record["id"]
        previous = model.plane(plane_id)
        updated = replace(previous, fit={**previous.fit, "plane": entry})
        settings = page.state.settings
        changes, _ = yield lambda: measure_scan_markers(
            (updated,), target.source_points, settings.features, settings.markers.rim_max_move_mm,
        )
        fitted = perf_counter()
        page.edits.aux(entry)["uv_basis"] = page.edits.aux_peek(target.support_fit).get("uv_basis")
        yield from self.face.residual_map.cache.prepare(target.plane_record, entry)
        elapsed = perf_counter() - started
        page.feedback.log_fit_timing({
            "plane": name, "n_pts": count, "compute": detection.compute_backend,
            "ransac_backend": detection.ransac_backend, "multi": False,
            "fit_s": fitted - started, "uv_s": elapsed - (fitted - started), "total_s": elapsed, "wall_s": elapsed,
            "planes": [entry],
        }, kind="selection_refit")
        plane_id = target.plane_record["id"]
        with model.transaction():
            model.update_plane(plane_id, fit=updated.fit)
            for _, index, fields in changes:
                page.edits.edit_entity(plane_id, "circle", index, **fields)
            model.select(plane_id)
        self.face.show_region(bounds)
        points = fit_point_count(entry, entry["n_points"])
        page.window().status(f"{name} refitted · {points} · MAD {entry['mad_sigma_mm'] * 1e3:.0f} µm", workspace="mark")
