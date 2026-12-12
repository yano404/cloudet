"""Run region and marker edit commands using the face's current map."""

from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

import numpy as np

from cloudet.gui.common.edit_history import UndoRecord
from cloudet.gui.common.errors import UserError
from cloudet.gui.mark.edit_state import entity_signature
from cloudet.mark.sticker_measurements import measure_scan_markers
from cloudet.mark.face_fitting import (
    MIN_REGION_MARKER_POINTS, MIN_REGION_PLANE_POINTS, RegionFitRefusal,
    fit_clicked_marker, fit_region_marker, fit_region_plane, precise_circle_near,
)
from cloudet.mark.stickers import MATCH_MM


@dataclass(frozen=True)
class _Support:
    region: dict
    geometry: dict
    cloud: np.ndarray
    indices: np.ndarray


class PlaneEdits:
    """Capture the face inputs, run the calculations, and enter the finished edit."""

    def __init__(self, face, page):
        self.face = face
        self.page = page

    def _support(self):
        target = self.face.current_target()
        if isinstance(target, str):
            if self.page.edits.active_plane() is None:
                raise UserError("no fitted active plane")
            raise UserError("no supporting plane; Fit a plane first")
        plane, entry = target
        return _Support(plane, entry, self.page.state.full_points, plane["indices"])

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
        target = self._support()
        selected = self._select_samples(MIN_REGION_MARKER_POINTS)
        count = len(selected)
        diameter = float(self.face.controls.diameter.value())
        self.page.window().status(
            f"fitting marker on {target.region['name']} "
            f"(Φ={diameter:.3f} mm, {count:,} selected pts) ...", workspace="mark"
        )
        features = self.page.state.settings.features
        started = perf_counter()
        try:
            result = yield lambda: fit_region_marker(
                target.cloud[target.indices], selected, target.indices, target.geometry, diameter, features,
            )
        except RegionFitRefusal as error:
            raise UserError(str(error)) from error
        if self._store_marker(target, result, perf_counter() - started):
            self.face.clear_region()

    def fit_clicked_marker(self, u, v):
        """Fit one rim near the chosen image point and use the usual duplicate check."""
        target = self._support()
        page = self.page
        local = page.edits.aux_peek(target.geometry)["uv_local_idx"]
        basis = page.edits.aux_peek(target.geometry)["uv_basis"]
        click = np.asarray(basis["center"], float) + u * np.asarray(basis["u"], float) + v * np.asarray(basis["v"], float)
        diameter = float(self.face.controls.diameter.value())
        circles = target.region["fit"].get("circles") or ()
        near = precise_circle_near(circles, target.geometry, click, 0.75 * diameter)
        if near is not None:
            page.window().status(f"{near} is already fitted there (rim fit); select its rim to refit it", workspace="mark")
            return
        page.window().status(f"fitting marker near u={u:.1f} v={v:.1f} (Φ={diameter:.3f} mm) ...", workspace="mark")
        features = page.state.settings.features
        started = perf_counter()
        try:
            fit = yield lambda: fit_clicked_marker(
                target.cloud[target.indices], local, target.indices, target.geometry, click, diameter, features,
            )
        except RegionFitRefusal as error:
            page.window().status(f"no rim of Φ {diameter:.2f} mm near u={u:.1f} v={v:.1f} ({error})", workspace="mark")
            return
        center = np.asarray(fit.result.circle.center, dtype=np.float64)
        near = precise_circle_near(circles, target.geometry, center, MATCH_MM)
        if near is not None:
            page.window().status(f"the fit ended on {near} (a rim fit already); click nearer the sticker centre", workspace="mark")
            return
        self._store_marker(target, fit, perf_counter() - started)

    def _store_marker(self, target, fit, seconds):
        page = self.page
        saved = self.face.features.store_marker_circles(target.region, [fit.entry])
        if saved is None:
            return False
        circle, = saved
        name = circle["name"]
        count = len(page.window().project_state.mark.plane(target.region["id"]).entities("circle"))
        detection = page.state.settings.detection
        page.feedback.log_fit_timing({
            "plane": f"{target.region['name']}/{name}", "n_pts": fit.n_points,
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
            f"{target.region['name']}: {name} Φ={fit.result.circle.diameter_mm:.3f}mm "
            f"radial mad≈{mad * 1e3:.0f}um{extra} {fit.result.status} "
            f"({fit.note}; {count} circle(s) on this plane)"
            + "".join(f"  ⚠ {warning}" for warning in fit.warnings), workspace="mark"
        )
        return True

    def _region_undo(self):
        current = self.face.current_target()
        if isinstance(current, str):
            return None
        window = self.page.window()
        model = window.project_state.mark
        scope = _region_scope(model, model.open_sid, current[0]["id"])
        entry = window.edit_history.latest(scope)
        return entry if entry is not None and entry.problem() is None else None

    def can_undo_region_plane(self):
        """Whether the selected plane still has a region edit to undo."""
        return self._region_undo() is not None

    def fit_region_plane(self):
        """Replace the active plane's fit and remeasure its markers."""
        bounds = self.face.region_bounds
        if bounds is None:
            raise UserError("select a u–v rectangle first")
        target = self._support()
        selected = self._select_samples(MIN_REGION_PLANE_POINTS)
        count = len(selected)
        page = self.page
        detection = page.detection_for_work(count)
        name = target.region["name"]
        page.window().status(f"Refitting {name} on {count:,} selected points …", workspace="mark")
        started = perf_counter()
        try:
            entry = yield lambda: fit_region_plane(
                target.cloud[target.indices], selected, target.geometry, detection,
            )
        except RegionFitRefusal as error:
            raise UserError(str(error)) from error
        model = page.window().project_state.mark
        plane_id = target.region["id"]
        previous = model.plane(plane_id)
        updated = replace(previous, fit={**previous.fit, "plane": entry})
        settings = page.state.settings
        changes, _ = yield lambda: measure_scan_markers(
            (updated,), target.cloud, settings.features, settings.markers.rim_max_move_mm,
        )
        fitted = perf_counter()
        page.edits.aux(entry)["uv_basis"] = page.edits.aux_peek(target.geometry).get("uv_basis")
        yield from self.face.cache.prepare(target.region, entry)
        elapsed = perf_counter() - started
        page.feedback.log_fit_timing({
            "plane": name, "n_pts": count, "compute": detection.compute_backend,
            "ransac_backend": detection.ransac_backend, "multi": False,
            "fit_s": fitted - started, "uv_s": elapsed - (fitted - started), "total_s": elapsed, "wall_s": elapsed,
            "planes": [entry],
        }, kind="selection_refit")
        prior = {}
        for _, index, fields in changes:
            marker = previous.entity("circle", index)
            prior[index] = (entity_signature({**marker, **fields}), {key: marker.get(key) for key in fields})
        scan = model.open_sid
        expected = entity_signature(entry)
        plane_key = model, scan, plane_id
        problem = partial(self._region_problem, plane_key, expected)
        with model.transaction():
            model.update_plane(plane_id, fit=updated.fit)
            for _, index, fields in changes:
                page.edits.edit_entity(plane_id, "circle", index, **fields)
            model.select(plane_id)
        window = page.window()
        window.edit_history.record(UndoRecord(
            "plane in region", window.project_state.view.root,
            partial(self._restore_region, plane_key, target.geometry, prior),
            self._region_restored, scope=_region_scope(model, scan, plane_id), unavailable_reason=problem,
        ))
        self.face.show_region(bounds)
        page.window().status(
            f"{name} refitted on {count:,} points · mad {entry['mad_sigma_mm'] * 1e3:.0f} µm",
            workspace="mark",
        )

    def undo_region_plane(self):
        """Restore the preceding shared history entry for this plane."""
        entry = self._region_undo()
        if entry is not None:
            self.page.window().edit_history.undo(entry)

    def _region_problem(self, plane_key, expected):
        model, scan, plane_id = plane_key
        if self.page.window().project_state.mark is not model:
            return "the Mark editing session was closed"
        try:
            fit = model.plane(plane_id, scan).fit
        except KeyError:
            return "the plane was deleted"
        geometry = None if fit is None else fit.get("plane")
        if geometry is None or entity_signature(geometry) != expected:
            return "the plane fit changed"
        return None

    def _restore_region(self, plane_key, geometry, marker_fields, _root):
        model, scan, plane_id = plane_key
        if model.open_sid == scan and self.page.edits.active_plane_id == plane_id:
            self.page.edits.aux(geometry)["uv_rect"] = self.face.region_bounds
        previous = model.plane(plane_id, scan)
        with model.transaction():
            model.update_plane(plane_id, sid=scan, fit={**previous.fit, "plane": geometry})
            for index, (signature, fields) in marker_fields.items():
                marker = previous.entity("circle", index)
                if marker is not None and entity_signature(marker) == signature:
                    self.page.edits.edit_entity(plane_id, "circle", index, sid=scan, **fields)
        return previous.name

    def _region_restored(self, name, workspace):
        if workspace == "mark":
            self.face.show_uv_for_selection()
        self.page.window().status(f"Restored the previous fit of {name}", workspace=workspace)


def _region_scope(model, scan, plane_id):
    return "mark plane region", model, scan, plane_id
