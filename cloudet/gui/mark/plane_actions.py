"""Apply Pick and plane Fit commands to the Mark edit model."""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np

from cloudet.core.plane import mad_sigma
from cloudet.data.schema import plane_from_json
from cloudet.gui.common.errors import UserError
from cloudet.mark.plane_fitting import fit_plane, separate_planes
from cloudet.mark.plane_picking import DepthLayer, pick_depth_layers, pick_mark_plane


# A weak seed is a routine refusal. Other fitting errors need a traceback.
_PICK_REFUSALS = re.compile(r"^too few |^accumulation selected no points")


@contextmanager
def pick_refusal():
    """A pick on a spot that cannot seed a region is a refusal for the user."""
    try:
        yield
    except ValueError as e:
        if isinstance(e, np.linalg.LinAlgError) or not _PICK_REFUSALS.search(str(e)):
            raise
        raise UserError(f"nothing picked here: {e}") from e


def _fit_detail(fit: dict) -> str:
    """The status line's summary of a plane's fit: the planes (and circles)."""
    geometry = fit.get("plane")
    detail = "not fitted"
    if geometry is not None:
        detail = f"{geometry['mad_sigma_mm'] * 1e3:.0f} µm {geometry['status']}"
        if geometry.get("bimodal"):
            detail += " BIMODAL"
    n_cir = len(fit.get("circles") or [])
    return detail + (f" · {n_cir} circle(s)" if n_cir else "")


@dataclass(frozen=True)
class _PickRay:
    raw_hit: np.ndarray
    layers: tuple[DepthLayer, ...]
    selected_index: int = 0
    replacement_plane: int | None = None


class PlaneActions:
    """Capture calculation inputs and apply each completed edit on the UI thread."""

    def __init__(self, page, view, cloud, save_pending_export):
        self.page = page
        self.view = view
        self.cloud = cloud
        self.save_pending_export = save_pending_export
        self._pick_ray: _PickRay | None = None

    def reset_pick_tools(self):
        """Clear the depth navigator when a different scan is opened."""
        self._pick_ray = None
        self.view.show_depth((), 0)

    def camera_ray_through(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (camera_origin, unit direction toward ``world``)."""
        state = self.page.window().view3d.camera_state()
        if state is None:
            raise UserError("3D view not available")
        camera = state.position
        origin = np.asarray(camera[0], dtype=np.float64)
        world = np.asarray(world, dtype=np.float64)
        direction = world - origin
        direction_length = float(np.linalg.norm(direction))
        if direction_length == 0.0:
            # Fallback: camera look direction.
            focus = np.asarray(camera[1], dtype=np.float64)
            direction = focus - origin
            direction_length = float(np.linalg.norm(direction)) or 1.0
        return origin, direction / direction_length

    def _pick_layer_computation(self, world: np.ndarray):
        origin, direction = self.camera_ray_through(world)
        display = self.cloud.prepare_display_points()
        pick_radius = self.page.state.settings.detection.local_radius_mm
        return lambda: pick_depth_layers(display, world, origin, direction, pick_radius)

    def pick_point(self, picked_point, *_):
        """Anchor Mark's depth candidates at a picker hit on the open scan.

        Measure instead starts from the cursor ray and considers all visible
        registered scans, so it can find surfaces without a nearest point hit.
        """
        world = np.asarray(picked_point, dtype=np.float64)
        self.page.window().guard(lambda: self._start_pick_at(world), workspace="mark")

    def _start_pick_at(self, world: np.ndarray):
        self.page.run_mark_operation(self._pick_steps(world))

    def _pick_steps(self, world: np.ndarray):
        """Snap a new Pick to the frontmost surface on the current view ray."""
        if len(self.page.state.full_points) == 0:
            raise UserError("load a cloud first")
        wall_t0 = time.perf_counter()
        if self.view.snap_front_cb.isChecked():
            layers = yield self._pick_layer_computation(world)
        else:
            layers = (DepthLayer(world, 0.0, 1),)
        self._pick_ray = _PickRay(world, layers)
        yield from self._extract_at_current_layer(replacing=False, wall_t0=wall_t0)

    def cycle_pick_depth(self, delta: int):
        """Choose another surface along the last pick ray."""
        ray = self._pick_ray
        if ray is None:
            raise UserError("no depth candidates — press P to pick first")
        count = len(ray.layers)
        if count == 1:
            raise UserError("only one surface on the view ray — nothing to step with < >")
        selected = int(np.clip(ray.selected_index + delta, 0, count - 1))
        if selected == ray.selected_index:
            raise UserError(
                f"already at the {'nearest' if delta < 0 else 'farthest'} surface ({count} candidates)"
            )
        self._pick_ray = replace(ray, selected_index=selected)
        self.page.run_mark_operation(self._extract_at_current_layer(replacing=True))

    def _extract_at_current_layer(self, *, replacing: bool, wall_t0: float | None = None):
        flow_t0 = wall_t0 if wall_t0 is not None else time.perf_counter()
        ray = self._pick_ray
        self.view.show_depth(ray.layers, ray.selected_index)
        world = np.asarray(ray.layers[ray.selected_index].seed, dtype=np.float64).reshape(3)
        depth_tag = f"surface {ray.selected_index + 1}/{len(ray.layers)}"
        move_mm = float(np.linalg.norm(world - ray.raw_hit))
        if move_mm > 1.0:
            depth_tag += f", snapped {move_mm:.0f} mm nearer"
        if len(ray.layers) > 1:
            depth_tag += " (> farther / < nearer)"

        # Depth cycling replaces the plane this Pick made, without consuming an ID.
        reuse_gid = ray.replacement_plane if replacing else None
        if reuse_gid is not None and self.page.edits.get_plane(reuse_gid) is None:
            reuse_gid = None

        t_pick0 = time.perf_counter()
        depth_s = (t_pick0 - wall_t0) if wall_t0 is not None else None
        points = self.page.state.full_points
        detection = self.page.detection_for_work(len(points))
        had_grid = self.cloud.has_pick_index()
        grid_started = time.perf_counter()
        grid = yield from self.cloud.grid_steps()
        grid_seconds = 0.0 if had_grid else time.perf_counter() - grid_started
        self.page.window().status(f"picking ({depth_tag}): local plane + refine ...", workspace="mark")
        compute = detection.compute_backend
        with pick_refusal():
            indices, plane, pick_detail = yield lambda: pick_mark_plane(
                points, world, grid, detection, compute, grid_seconds,
            )
        pick_s = time.perf_counter() - t_pick0

        gid, action = self._store_picked(np.asarray(indices, dtype=np.int64), plane, world,
                                         replacing=replacing, reuse_gid=reuse_gid)
        yield from self._after_pick(gid, plane, action=action, depth_tag=depth_tag, pick_s=pick_s, depth_s=depth_s,
                         pick_detail=pick_detail, flow_t0=flow_t0)

    def _after_pick(self, plane_id: int, coarse_plane, *, action: str, depth_tag: str, pick_s: float, depth_s,
                    pick_detail: dict, flow_t0: float) -> None:
        """After a pick stored plane ``gid``: its coarse spread in the status line, then the fit
        (Auto-fit on) or the pick alone in fit.log, and what came out in the status line."""
        plane = self.page.edits.get_plane(plane_id)
        coarse_mad = float(mad_sigma(coarse_plane.signed_distances(self.page.state.full_points[plane["indices"]])))
        coarse_msg = f"{action} | {depth_tag} | coarse mad≈{coarse_mad * 1e3:.0f} µm"
        self.page.window().status(coarse_msg, workspace="mark")
        compute = pick_detail["compute_backend"]
        if self.view.multiplane_cb.isChecked() and not self.page.browser.append_cb.isChecked():
            if (yield from self._separate_pick(plane)):
                return
        if not self.view.autofit_cb.isChecked():
            timing = {
                "plane": plane["name"], "n_pts": len(plane["indices"]), "compute": compute,
                "ransac_backend": pick_detail["ransac_backend"], "multi": False,
                "fit_s": 0.0, "uv_s": 0.0, "total_s": 0.0, "pick_s": pick_s, "pick_detail": pick_detail,
                "planes": [],
            }
            if depth_s is not None:
                timing["depth_s"] = depth_s
            timing["wall_s"] = time.perf_counter() - flow_t0
            self.page.feedback.log_fit_timing(timing, kind="pick")
            self.page.window().status(
                f"{coarse_msg}  |  pick {pick_s:.2f}s"
                + (f" + depth {depth_s:.2f}s" if depth_s is not None else "")
                + f" = {timing['wall_s']:.2f}s  |  fit.log", workspace="mark")
            return
        self.page.window().status(f"{coarse_msg} → fitting {len(plane['indices']):,} pts ({compute}) ...", workspace="mark")
        timing = yield from self._fit_plane_steps(plane, log=False)
        t_post0 = time.perf_counter()
        plane = self.page.edits.get_plane(plane_id)
        timing["pick_s"] = pick_s
        if depth_s is not None:
            timing["depth_s"] = depth_s
        timing["post_s"] = time.perf_counter() - t_post0
        timing["wall_s"] = time.perf_counter() - flow_t0
        timing["pick_detail"] = pick_detail
        self.page.feedback.log_fit_timing(timing, kind="pick+fit")
        self.page.window().status(f"{plane['name']}: {_fit_detail(plane.get('fit') or {})} "
                        f"[{compute}, {self.page.feedback.fit_timing_status(timing)}]  | {depth_tag}  |  fit.log", workspace="mark")

    def _store_picked(self, indices, plane, world, *, replacing: bool, reuse_gid) -> tuple[int, str]:
        """Store picked points: appended to the active plane (Append), replacing the plane a depth
        step made, or as a new plane. Returns (plane id, what was done)."""
        if (
            not replacing
            and self.page.browser.append_cb.isChecked()
            and self.page.edits.active_plane_id is not None
        ):
            old = self.page.edits.active_plane()
            gid = old["id"]
            merged = np.union1d(old["indices"], indices)
            self.page.window().project_state.mark.update_plane(
                gid, indices=merged, clicked=world, coarse_plane=plane.as_array(), fit=None
            )
            action = (
                f"appended {len(merged) - len(old['indices']):,} pts to {old['name']} "
                f"(total {len(merged):,})"
            )
            self._pick_ray = replace(self._pick_ray, replacement_plane=None)
        elif reuse_gid is not None:
            gid = reuse_gid
            self.page.window().project_state.mark.update_plane(
                gid, indices=indices, clicked=world, coarse_plane=plane.as_array(), fit=None
            )
            self.page.window().project_state.mark.select(gid)
            action = f"replaced {self.page.edits.get_plane(gid)['name']} with {len(indices):,} points"
        else:
            gid = self.page.window().project_state.mark.add_plane(indices, clicked=world, coarse_plane=plane.as_array())
            self._pick_ray = replace(self._pick_ray, replacement_plane=gid)
            action = f"added {self.page.edits.get_plane(gid)['name']} with {len(indices):,} points"
        return gid, action

    def _separate_pick(self, plane):
        """Replace a picked region by separate fitted planes when several are found."""
        model = self.page.window().project_state.mark
        region = model.plane(plane["id"])
        cloud = self.page.state.full_points
        settings = self.page.detection_for_work(len(region.indices))
        self.page.window().status("Separating nearby planes …", workspace="mark")
        separated = yield lambda: separate_planes(
            cloud, region, ransac_backend=settings.ransac_backend, compute_backend=settings.compute_backend,
        )
        if not separated:
            return False
        with model.transaction():
            (indices, fit), *additional = separated
            model.update_plane(region.id, indices=indices, fit=fit)
            identifiers = [region.id]
            for indices, fit in additional:
                geometry = plane_from_json(fit["plane"])
                identifiers.append(model.add_plane(indices, coarse_plane=geometry.as_array(), fit=fit))
            model.select(region.id)
        self.reset_pick_tools()
        names = " and ".join(model.plane(identifier).name for identifier in identifiers)
        summary = f"{len(separated)} planes"
        if len(separated) == 2:
            left, right = (plane_from_json(fit["plane"]) for _, fit in separated)
            cosine = float(left.normal @ right.normal)
            tolerance = self.page.state.settings.rules.step_parallel_deg
            if abs(cosine) >= np.cos(np.deg2rad(tolerance)):
                point = np.asarray(region.clicked, dtype=float)
                difference = (left.normal @ point + left.d
                              - np.copysign(1, cosine) * (right.normal @ point + right.d))
                summary = f"2 parallel planes {abs(difference):.1f} mm apart"
        self.page.window().status(f"P: {summary} → {names}", workspace="mark")
        return True

    def _fit_plane_steps(self, plane, *, log: bool = True):
        started = time.perf_counter()
        cloud = self.page.state.full_points
        model = self.page.window().project_state.mark
        region = model.plane(plane["id"])
        count = len(region.indices)
        detection = self.page.detection_for_work(count)
        compute = detection.compute_backend
        fit = yield lambda: fit_plane(
            cloud, region, ransac_backend=detection.ransac_backend, compute_backend=compute,
        )
        fitted = time.perf_counter()
        yield from self.page.face.cache.prepare(plane, fit["plane"])
        with model.transaction():
            model.update_plane(region.id, fit=fit)
            if region.id == self.page.edits.active_plane_id:
                model.select(region.id)
        finished = time.perf_counter()
        timing = {
            "plane": region.name,
            "n_pts": count,
            "compute": compute,
            "ransac_backend": detection.ransac_backend,
            "multi": False,
            "fit_kind": "plane",
            "fit_s": fitted - started,
            "uv_s": finished - fitted,
            "total_s": finished - started,
            "planes": [fit["plane"]],
        }
        if log:
            self.page.feedback.log_fit_timing(timing)
        return timing

    def fit_active_plane(self):
        """Fit the plane or named face currently selected."""
        self.page.run_mark_operation(self._fit_active_steps())

    def _fit_active_steps(self):
        g = self.page.edits.active_plane()
        if g is None:
            raise UserError("no active plane")
        n_pts = len(g["indices"])
        compute = self.page.compute_for_work(n_pts)
        wall_t0 = time.perf_counter()
        self.page.window().status(f"fitting {g['name']} ({n_pts:,} pts, {compute}) ...", workspace="mark")
        timing = yield from self._fit_plane_steps(g, log=False)
        t_post0 = time.perf_counter()
        g = self.page.edits.get_plane(g["id"])
        timing["post_s"] = time.perf_counter() - t_post0
        timing["wall_s"] = time.perf_counter() - wall_t0
        self.page.feedback.log_fit_timing(timing)
        detail = _fit_detail(g.get("fit") or {})
        self.page.window().status(
            f"{g['name']}: {detail} [{compute}, "
            f"{self.page.feedback.fit_timing_status(timing)}]  |  fit.log", workspace="mark"
        )
        self.page.browser.sync_action_states()

    def fit_all(self):
        self.page.run_mark_operation(self._fit_all_steps())

    def _fit_all_steps(self):
        totals: list[dict] = []
        all_t0 = time.perf_counter()
        for g in self.page.edits.planes:
            n_pts = len(g["indices"])
            compute = self.page.compute_for_work(n_pts)
            self.page.window().status(f"fitting {g['name']} ({n_pts:,} pts, {compute}) ...", workspace="mark")
            wall_t0 = time.perf_counter()
            timing = yield from self._fit_plane_steps(g, log=False)
            timing["wall_s"] = time.perf_counter() - wall_t0
            self.page.feedback.log_fit_timing(timing)
            totals.append(timing)
        total_s = sum(t["wall_s"] for t in totals)
        self.page.feedback.append_fit_log(
            f"fit_all  planes={len(totals)}  wall={total_s:.3f}s  "
            f"session={time.perf_counter() - all_t0:.3f}s"
        )
        self.page.window().status(
            f"fit all done ({len(totals)} planes, {total_s:.1f}s) — see fit.log", workspace="mark"
        )
        self.page.browser.sync_action_states()

    def save_all_planes(self):
        """Write every scan with unsaved planes.

        Fit planes in the open scan before saving if their points are available.
        """
        if self.save_pending_export is not None and self.save_pending_export():
            return
        if self.page.window().project_state.mark is None:
            raise UserError("open a project first")
        self.page.run_mark_operation(self._save_steps())

    def _save_steps(self):
        yield from self._fit_unfitted_planes()
        self.page.stickers.save_all_scans()

    def _fit_unfitted_planes(self):
        if not len(self.page.state.full_points):
            return
        for g in self.page.edits.planes:
            if g["fit"] is None:
                self.page.window().status(f"fitting {g['name']} ...", workspace="mark")
                yield from self._fit_plane_steps(g)
