"""Apply Pick and plane Fit commands to the Mark edit model."""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np

from cloudet.core.array_backend import resolve_compute_backend
from cloudet.core.plane import mad_sigma
from cloudet.gui.common.coordinates import to_survey_point, to_view_points
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.workers import run_steps
from cloudet.mark.plane_fitting import fit_group_planes
from cloudet.mark.plane_picking import DepthLayer, pick_depth_layers, pick_group_plane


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
    """The status line's summary of a group's fit: the planes (and circles)."""
    planes = fit.get("planes") or []
    detail = f"{len(planes)} plane(s): " + " | ".join(
        f"p{p['plane_index']} {p['mad_sigma_mm'] * 1e3:.0f}um {p['status']}" + (" BIMODAL" if p.get("bimodal") else "")
        for p in planes)
    n_cir = len(fit.get("circles") or [])
    return detail + (f" · {n_cir} circle(s)" if n_cir else "")


@dataclass(frozen=True)
class _PickRay:
    raw_hit: np.ndarray
    layers: tuple[DepthLayer, ...]
    selected_index: int = 0
    replacement_group: int | None = None


class PlaneActions:
    """Capture calculation inputs and apply each completed edit on the UI thread."""

    def __init__(self, win, view, cloud, save_pending_export):
        self.win = win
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
        origin = np.asarray(self.win.plotter.camera_position[0], dtype=np.float64)
        world = np.asarray(world, dtype=np.float64)
        direction = world - origin
        direction_length = float(np.linalg.norm(direction))
        if direction_length == 0.0:
            # Fallback: camera look direction.
            focus = np.asarray(self.win.plotter.camera_position[1], dtype=np.float64)
            direction = focus - origin
            direction_length = float(np.linalg.norm(direction)) or 1.0
        return origin, direction / direction_length

    def _pick_layer_computation(self, world: np.ndarray):
        origin, direction = self.camera_ray_through(world)
        display = self.cloud.prepare_display_points()
        frame = self.win.view_frame
        pick_radius = self.win.settings.detection.local_radius_mm
        return lambda: pick_depth_layers(to_view_points(frame, display), world, origin, direction, pick_radius)

    def pick_point(self, picked_point, *_):
        """Dispatch a 3D hit to the current workspace's pick operation."""
        world = np.asarray(picked_point, dtype=np.float64)
        if self.win.review_panel.active():  # Register and Measure: a face on every checked scan (no group is made)
            self.win.guard(lambda: self.win.review_panel.pick_at(world))
            return
        self.win.guard(lambda: self._start_pick_at(world))

    def _start_pick_at(self, world: np.ndarray):
        self.run_steps(self._pick_steps(world))

    def _pick_steps(self, world: np.ndarray):
        """Snap a new Pick to the frontmost surface on the current view ray."""
        if len(self.win.full_points) == 0:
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
        if self.win.review_panel.active():  # Register and Measure: the next surface of the face pick
            self.win.review_panel.cycle(delta)
            return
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
        self.run_steps(self._extract_at_current_layer(replacing=True))

    def _extract_at_current_layer(self, *, replacing: bool, wall_t0: float | None = None):
        flow_t0 = wall_t0 if wall_t0 is not None else time.perf_counter()
        ray = self._pick_ray
        self.view.show_depth(ray.layers, ray.selected_index)
        world_view = ray.layers[ray.selected_index].seed
        depth_tag = f"surface {ray.selected_index + 1}/{len(ray.layers)}"
        move_mm = float(np.linalg.norm(world_view - ray.raw_hit))
        if move_mm > 1.0:
            depth_tag += f", snapped {move_mm:.0f} mm nearer"
        if len(ray.layers) > 1:
            depth_tag += " (> farther / < nearer)"
        world = to_survey_point(self.win.view_frame, world_view)

        # Depth cycling replaces the group this Pick made, without consuming an ID.
        reuse_gid = ray.replacement_group if replacing else None
        if reuse_gid is not None and self.win.get_group(reuse_gid) is None:
            reuse_gid = None

        t_pick0 = time.perf_counter()
        depth_s = (t_pick0 - wall_t0) if wall_t0 is not None else None
        points, detection = self.win.full_points, self.win.settings.detection
        had_grid = self.cloud.has_pick_index()
        grid_started = time.perf_counter()
        grid = yield from self.cloud.grid_steps()
        grid_seconds = 0.0 if had_grid else time.perf_counter() - grid_started
        self.win.status(f"picking ({depth_tag}): local plane + refine ...")
        compute = resolve_compute_backend(detection.compute_backend, n_points=len(points))
        with pick_refusal():
            indices, plane, pick_detail = yield lambda: pick_group_plane(
                points, world, grid, detection, compute, grid_seconds,
            )
        pick_s = time.perf_counter() - t_pick0

        gid, action = self._store_picked(np.asarray(indices, dtype=np.int64), plane, world,
                                         replacing=replacing, reuse_gid=reuse_gid)
        yield from self._after_pick(gid, plane, action=action, depth_tag=depth_tag, pick_s=pick_s, depth_s=depth_s,
                         pick_detail=pick_detail, flow_t0=flow_t0)

    def _after_pick(self, group_id: int, plane, *, action: str, depth_tag: str, pick_s: float, depth_s,
                    pick_detail: dict, flow_t0: float, autofit_note: str = "") -> None:
        """After a pick stored group ``gid``: its coarse spread in the status line, then the fit
        (Auto-fit on) or the pick alone in fit.log, and what came out in the status line."""
        group = self.win.get_group(group_id)
        coarse_mad = float(mad_sigma(plane.signed_distances(self.win.full_points[group["indices"]])))
        coarse_msg = f"{action} | {depth_tag} | coarse mad≈{coarse_mad * 1e3:.0f} µm"
        self.win.status(coarse_msg)
        compute = resolve_compute_backend(self.win.settings.detection.compute_backend, n_points=len(group["indices"]))
        if not self.view.autofit_cb.isChecked():
            timing = {
                "group": group["name"], "n_pts": len(group["indices"]), "compute": compute,
                "ransac_backend": self.win.settings.detection.ransac_backend, "multi": False,
                "fit_s": 0.0, "uv_s": 0.0, "total_s": 0.0, "pick_s": pick_s, "pick_detail": pick_detail,
                "planes": [],
            }
            if depth_s is not None:
                timing["depth_s"] = depth_s
            timing["wall_s"] = time.perf_counter() - flow_t0
            self.win.log_fit_timing(timing, kind="pick")
            self.win.status(autofit_note.format(coarse=coarse_msg) if autofit_note else (
                f"{coarse_msg}  |  pick {pick_s:.2f}s"
                + (f" + depth {depth_s:.2f}s" if depth_s is not None else "")
                + f" = {timing['wall_s']:.2f}s  |  fit.log"))
            return
        self.win.status(f"{coarse_msg} → fitting {len(group['indices']):,} pts ({compute}) ...")
        timing = yield from self._fit_group_steps(group, log=False)
        t_post0 = time.perf_counter()
        group = self.win.get_group(group_id)
        timing["pick_s"] = pick_s
        if depth_s is not None:
            timing["depth_s"] = depth_s
        timing["post_s"] = time.perf_counter() - t_post0
        timing["wall_s"] = time.perf_counter() - flow_t0
        timing["pick_detail"] = pick_detail
        self.win.log_fit_timing(timing, kind="pick+fit")
        self.win.status(f"{group['name']}: {_fit_detail(group.get('fit') or {})} "
                        f"[{compute}, {self.win.fit_timing_status(timing)}]  | {depth_tag}  |  fit.log")

    def _store_picked(self, indices, plane, world, *, replacing: bool, reuse_gid) -> tuple[int, str]:
        """Store picked points: appended to the active group (Append), replacing the group a depth
        step made, or as a new group. Returns (group id, what was done)."""
        if (
            not replacing
            and self.win.append_cb.isChecked()
            and self.win.active_group_id is not None
        ):
            old = self.win.active_group()
            gid = old["id"]
            merged = np.union1d(old["indices"], indices)
            self.win.model.update_group(
                gid, indices=merged, clicked=world, coarse_plane=plane.as_array(), fit=None
            )
            action = (
                f"appended {len(merged) - len(old['indices']):,} pts to {old['name']} "
                f"(total {len(merged):,})"
            )
            self._pick_ray = replace(self._pick_ray, replacement_group=None)
        elif reuse_gid is not None:
            gid = reuse_gid
            self.win.model.update_group(
                gid, indices=indices, clicked=world, coarse_plane=plane.as_array(), fit=None
            )
            self.win.model.select(gid)
            action = f"replaced {self.win.get_group(gid)['name']} with {len(indices):,} points"
        else:
            gid = self.win.model.add_group(indices, clicked=world, coarse_plane=plane.as_array())
            self._pick_ray = replace(self._pick_ray, replacement_group=gid)
            action = f"added {self.win.get_group(gid)['name']} with {len(indices):,} points"
        return gid, action

    def run_steps(self, steps):
        """Start a Mark operation or run it using the comparison window's dispatcher."""
        if self.view.operations is not None:
            self.view.operations.start(steps)
            return
        run_steps(steps, self.win.compute_with_pump)

    def _fit_group_steps(self, group, *, log: bool = True):
        started = time.perf_counter()
        cloud = self.win.full_points
        model_group = self.win.model.group(group["id"])
        count = len(model_group.indices)
        detection = self.win.settings.detection
        compute = resolve_compute_backend(detection.compute_backend, n_points=count)
        multiple = self.view.multiplane_cb.isChecked()
        fit = yield lambda: fit_group_planes(
            cloud, model_group, multiple=multiple,
            ransac_backend=detection.ransac_backend, compute_backend=compute,
        )
        fitted = time.perf_counter()
        for entry in fit["planes"]:
            if self.view.operations is None:
                self.win.uv_panel.ensure_uv(group, entry, "plane")
            else:
                yield from self.win.uv_panel.uv_steps(group, entry, "plane")
        with self.win.model.transaction():
            model = self.win.model
            model.update_group(model_group.id, fit=fit)
            if model_group.id == self.win.active_group_id:
                if model.view().focus == "plane" and fit["planes"]:
                    model.select(model_group.id, "plane", int(fit["planes"][0]["plane_index"]))
                else:
                    model.select(model_group.id)
        finished = time.perf_counter()
        timing = {
            "group": model_group.name,
            "n_pts": count,
            "compute": compute,
            "ransac_backend": detection.ransac_backend,
            "multi": multiple,
            "fit_kind": "plane",
            "fit_s": fitted - started,
            "uv_s": finished - fitted,
            "total_s": finished - started,
            "planes": fit["planes"],
        }
        if log:
            self.win.log_fit_timing(timing)
        return timing

    def fit_active_group(self):
        """Fit the group or named face currently selected."""
        if self.win.workspace == "measure":
            self.win.faces_panel.fit_selected()
            return
        self.run_steps(self._fit_active_steps())

    def _fit_active_steps(self):
        g = self.win.active_group()
        if g is None:
            raise UserError("no active group")
        n_pts = len(g["indices"])
        compute = resolve_compute_backend(
            self.win.settings.detection.compute_backend, n_points=n_pts
        )
        wall_t0 = time.perf_counter()
        self.win.status(f"fitting {g['name']} ({n_pts:,} pts, {compute}) ...")
        timing = yield from self._fit_group_steps(g, log=False)
        t_post0 = time.perf_counter()
        g = self.win.get_group(g["id"])
        timing["post_s"] = time.perf_counter() - t_post0
        timing["wall_s"] = time.perf_counter() - wall_t0
        self.win.log_fit_timing(timing)
        detail = _fit_detail(g.get("fit") or {})
        self.win.status(
            f"{g['name']}: {detail} [{compute}, "
            f"{self.win.fit_timing_status(timing)}]  |  fit.log"
        )
        self.win.sync_action_states()

    def fit_all(self):
        self.run_steps(self._fit_all_steps())

    def _fit_all_steps(self):
        totals: list[dict] = []
        all_t0 = time.perf_counter()
        for g in self.win.groups:
            n_pts = len(g["indices"])
            compute = resolve_compute_backend(
                self.win.settings.detection.compute_backend, n_points=n_pts
            )
            self.win.status(f"fitting {g['name']} ({n_pts:,} pts, {compute}) ...")
            wall_t0 = time.perf_counter()
            timing = yield from self._fit_group_steps(g, log=False)
            timing["wall_s"] = time.perf_counter() - wall_t0
            self.win.log_fit_timing(timing)
            totals.append(timing)
        total_s = sum(t["wall_s"] for t in totals)
        self.win.append_fit_log(
            f"fit_all  groups={len(totals)}  wall={total_s:.3f}s  "
            f"session={time.perf_counter() - all_t0:.3f}s"
        )
        self.win.status(
            f"fit all done ({len(totals)} groups, {total_s:.1f}s) — see fit.log"
        )
        self.win.sync_action_states()

    def save_all_groups(self):
        """Write every scan with unsaved groups (multi-scan: all scans of the phase).

        Groups of the open scan that have no fit yet are fitted first. Measure: the faces picked and not
        saved yet first (D83).
        """
        if self.save_pending_export is not None and self.save_pending_export():
            return
        if self.win.workspace == "measure":
            self.win.faces_panel.save_pending()
            for sid in self.win.model.save_all(phase="measure"):
                self.win.status(f"{sid}: Measure groups saved")
            return
        if self.win.model is None or self.win.model.open_sid is None:
            raise UserError("open a scan first")
        self.run_steps(self._save_steps())

    def _save_steps(self):
        yield from self._fit_unfitted_groups()
        self.win.scans_panel.ms_save_all_scans()

    def _fit_unfitted_groups(self):
        if not len(self.win.full_points):
            return
        for g in self.win.groups:
            if g["fit"] is None:
                self.win.status(f"fitting {g['name']} ...")
                yield from self._fit_group_steps(g)
