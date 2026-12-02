"""The new window's Mark (layout design K1–K6), without Qt: the old window's Mark model and computations, called as its
panels call them — nothing computed anew.

* the edit state: :class:`cloudet.project.model.ProjectModel` on the project's scans (Register's phase), as the old
  window keeps it (the same group files, the same unsaved state);
* K1 a scan opened: its cloud read whole (the old window's reading), its spatial index from the old window's cache
  or built in memory;
* K2 a face picked at a point: :func:`cloudet.fit.picking.pick_plane_region` on the index's neighbours, the group
  added, its plane fitted (:func:`cloudet.fit.mainplane.extract_main_plane`, the old window's plane fit) and its map
  (:func:`cloudet.ui.uv_data.plane_uv_data`, the old window's u–v map, its band and bins);
* K3 Detect on face (:func:`cloudet.core.circular_feature.detect_circular_features` on both sides, the better
  kept; each found circle refitted by its rim, :func:`cloudet.registration.stickers.rim_fit_from_detect`) and Fit
  marker at a point of the map (:func:`cloudet.core.circle.rim_fit_from_seed`), stored as the old window stores them
  (one sticker one circle; a new circle at an old one's place replaces it, keeping its name);
* K4 Measure marker points (:func:`cloudet.registration.stickers.measure_scan_markers`);
* K5 the names: :func:`cloudet.registration.multiscan.sticker_table` (what Save writes: names kept from markers.json
  at the same point, else a circle's of another scan within 3 mm, else new; its warnings), a name given by hand;
* K6 Save: the scans saved (the model) and the stickers of every scan gathered into markers.json
  (:func:`cloudet.registration.multiscan.export_markers`, over the cones as read) — the old window's Ctrl+S in Mark.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["MarkSession", "MarkError"]

FIT_MAX_THRESHOLD_MM = 0.5  # the old window's plane fit ceiling (cloudet.ui.constants)
UV_BIN_MM = 0.5  # the old window's map bins
DIAMETER_MM = 20.32  # the stickers' diameter (the old window's Φ)
STICKER_SIGMA_MM = 0.1  # the a-priori sticker noise written (the old window's Markers dock)
_FEATURE_NAME = re.compile(r"^S(\d+)$")


class MarkError(ValueError):
    """A Mark action refused (said to the user)."""


@dataclass(frozen=True)
class Snapshot:
    """What a heavy computation works on, taken when it starts (nothing of the session is read or written off the
    UI thread): the open scan, which opening of it, its cloud, its spatial index if built."""

    sid: str | None
    generation: int
    points: np.ndarray
    grid: object | None


@dataclass
class FaceMap:
    """A face's u–v map (the old window's plane_uv_data) and what it was made of."""

    gid: int
    plane_index: int
    uv: dict  # mean (residual per bin, mm), counts, u_edges, v_edges, vlim_mm, …
    basis: dict  # u, v, center (the map's frame)


class MarkSession:
    def __init__(self, root: str | Path, settings):
        from cloudet.project.layout import PHASE_REGISTER
        from cloudet.project.model import DiskGroupRepository, ProjectModel

        self.root = Path(root)
        self.settings = settings
        # the old window's repository: saving writes each group's PLY from the scan's cloud, and its manifest
        self.model = ProjectModel(DiskGroupRepository(root=self.root, points_for=self._points_for,
                                                      source_for=self._source_for,
                                                      detection_for=lambda: self.settings.detection),
                                  phase=PHASE_REGISTER)
        self.points = np.zeros((0, 3))  # the open scan's whole cloud (its exported frame)
        self.grid = None
        self.maps: dict = {}  # (gid, plane_index, group digest) -> FaceMap
        self.generation = 0  # each opening of a scan: a result of another opening is not applied
        self.disk_sig: dict = {}  # scan -> its groups/ on disk when the model read it (another window's saves seen)

    # ---------------------------------------------------------------- scans (K1)

    def _points_for(self, sid: str) -> np.ndarray:
        """A scan's cloud for saving its groups: the open one's, else read (the old window's way)."""
        if sid == self.open_sid and len(self.points):
            return self.points
        return self.read_cloud(sid)

    def _source_for(self, sid: str):
        from cloudet.core.plyio import read_ply_count
        from cloudet.project.store import SourceInfo
        from cloudet.registration.scans import resolve_cloud_path

        cloud = resolve_cloud_path(self.root, self.scans().get(sid))
        return SourceInfo(path=str(cloud), n_points=int(read_ply_count(cloud)),
                          size_bytes=cloud.stat().st_size if cloud.is_file() else None)

    def scans(self):
        from cloudet.registration.scans import load_scans

        return load_scans(self.root)

    def scan_ids(self) -> list[str]:
        s = self.scans()
        return [x.id for x in s.enabled()] if s is not None else []

    @property
    def open_sid(self) -> str | None:
        return self.model.open_sid

    def add_scans(self, files) -> list[str]:
        """Add Scans…: the PLY files as new scans (scans.json; their folders made). Returns the new ids."""
        from cloudet.registration.multiscan import add_scans, propose_scans

        new = propose_scans(self.root, files, self.scans())
        if not new:
            raise MarkError("these files are scans of the project already")
        add_scans(self.root, new)
        return [s.id for s in new]

    def read_cloud(self, sid: str) -> np.ndarray:
        """The scan's whole cloud as the old window reads it (off the UI thread)."""
        from cloudet.core.plyio import read_ply_xyz
        from cloudet.registration.scans import resolve_cloud_path

        scan = self.scans().get(sid)
        if scan is None:
            raise MarkError(f"no scan {sid}")
        return np.asarray(read_ply_xyz(resolve_cloud_path(self.root, scan)), dtype=np.float64)

    def open_scan(self, sid: str, points: np.ndarray) -> None:
        """Open ``sid`` with its cloud (read by :meth:`read_cloud`): its groups as saved, or as edited since."""
        fresh = not self.model.is_loaded(sid)  # read from the disk now (else its edits kept from before)
        self.model.open_scan(sid)
        if fresh or sid not in self.disk_sig:
            self.disk_sig[sid] = self._signature(sid)
        self.points = np.asarray(points, dtype=np.float64)
        self.grid = None
        self.maps = {}
        self.generation += 1

    # ---------------------------------------------------------------- one rule for results computed meanwhile

    def snapshot(self) -> Snapshot:
        return Snapshot(self.open_sid, self.generation, self.points, self.grid)

    def check(self, snap: Snapshot, gid: int | None = None, digest: str | None = None) -> None:
        """A result computed on ``snap`` may be applied only to the same opening of the same scan and, for a face,
        to the face as it was (``digest``): else MarkError, nothing applied. Every store goes through here, after
        any question asked meanwhile."""
        if snap.sid != self.open_sid or snap.generation != self.generation:
            raise MarkError("another scan was opened meanwhile: nothing stored (do it again)")
        if gid is not None and (gid not in self.model.doc().ids or self.model.group(gid).digest != digest):
            raise MarkError("the face changed meanwhile: nothing stored (do it again)")

    # ---------------------------------------------------------------- another window's saves

    def _signature(self, sid: str) -> tuple:
        from cloudet.project.model import _dir_signature

        return _dir_signature(self.model.repository.folder(self.model.phase, sid) / "groups")

    def stale_scans(self) -> list[str]:
        """The scans read whose groups/ another window saved since (the old window, Mark there)."""
        return [sid for sid, sig in self.disk_sig.items() if self._signature(sid) != sig]

    def reload(self) -> None:
        """Every scan read again from the disk (nothing unsaved here); the open one stays open with its cloud."""
        from cloudet.project.layout import PHASE_REGISTER
        from cloudet.project.model import ProjectModel

        if self.model.dirty_sids():
            raise MarkError("unsaved edits: they would be lost")
        sid, points = self.open_sid, self.points
        self.model = ProjectModel(self.model.repository, phase=PHASE_REGISTER)
        self.disk_sig = {}
        if sid is not None:
            self.open_scan(sid, points)

    def _grid_for(self, snap: Snapshot):
        """The spatial index of the snapshot's cloud (its own, or the old window's cache, else built in memory); the
        session is not written (the caller keeps it on the UI thread)."""
        from cloudet.core.neighbors import VoxelHashGrid
        from cloudet.project.spatial_cache import load_voxel_grid
        from cloudet.registration.multiscan import scan_dir
        from cloudet.registration.scans import resolve_cloud_path

        cell = VoxelHashGrid.cell_size_for_radius(float(self.settings.detection.local_radius_mm))
        if snap.grid is not None and snap.grid.cell_size == cell:
            return snap.grid
        grid = None
        try:
            grid = load_voxel_grid(scan_dir(self.root, snap.sid), snap.points,
                                   resolve_cloud_path(self.root, self.scans().get(snap.sid)), cell)
        except (OSError, ValueError):
            grid = None
        return grid if grid is not None else VoxelHashGrid(snap.points, cell)

    def ensure_grid(self):
        """The spatial index of the open cloud: the old window's cache when it is there, else built (in memory)."""
        from cloudet.core.neighbors import VoxelHashGrid
        from cloudet.project.spatial_cache import load_voxel_grid
        from cloudet.registration.multiscan import scan_dir
        from cloudet.registration.scans import resolve_cloud_path

        cell = VoxelHashGrid.cell_size_for_radius(float(self.settings.detection.local_radius_mm))
        if self.grid is not None and self.grid.cell_size == cell:
            return self.grid
        sid = self.open_sid
        grid = None
        try:
            grid = load_voxel_grid(scan_dir(self.root, sid), self.points,
                                   resolve_cloud_path(self.root, self.scans().get(sid)), cell)
        except (OSError, ValueError):
            grid = None
        self.grid = grid if grid is not None else VoxelHashGrid(self.points, cell)
        return self.grid

    def groups(self, sid: str | None = None):
        return self.model.groups(sid)

    def dirty(self, sid: str | None = None) -> bool:
        return self.model.is_dirty(sid)

    def dirty_sids(self) -> list[str]:
        return self.model.dirty_sids()

    # ---------------------------------------------------------------- faces (K2)

    def pick_face(self, world) -> int:
        """P at ``world``: :meth:`pick_compute` then :meth:`pick_store` (tests, scripts; the window runs the first
        off the UI thread)."""
        return self.pick_store(self.pick_compute(world, self.snapshot()))

    def pick_compute(self, world, snap: Snapshot) -> dict:
        """P at ``world`` (the open scan's frame), the heavy part (off the UI thread, on ``snap`` only): the plane
        region around it (the old window's pick) and its plane fit (the old window's fit, Auto-fit on)."""
        from cloudet.core.array_backend import resolve_compute_backend
        from cloudet.fit.picking import pick_plane_region

        if not len(snap.points):
            raise MarkError("open a scan first")
        world = np.asarray(world, dtype=np.float64)
        det = self.settings.detection
        grid = self._grid_for(snap)
        nb = grid.radius_indices(world, float(det.local_radius_mm))
        if len(nb) < 3:
            raise MarkError("no surface there (too few points around the cursor)")
        compute = resolve_compute_backend(det.compute_backend, n_points=len(snap.points))
        indices, plane = pick_plane_region(snap.points, world, nb, det, compute_backend=compute)
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) < 10:
            raise MarkError("no plane there (too few points on it)")
        return {"snap": snap, "grid": grid, "indices": indices, "world": world, "coarse": plane.as_array(),
                "planes": self._plane_fit(snap.points, indices, world, plane.as_array())}

    def pick_store(self, picked: dict) -> int:
        """The picked face stored as a new group with its plane (on the UI thread). Returns the group id."""
        self.check(picked["snap"])
        if self.grid is None:  # the index built for this opening, kept (on the UI thread)
            self.grid = picked["grid"]
        with self.model.transaction():
            gid = self.model.add_group(picked["indices"], clicked=picked["world"], coarse_plane=picked["coarse"])
            self.model.update_group(gid, fit={"planes": picked["planes"], "circles": []})
        return gid

    def fit_plane(self, gid: int) -> None:
        """The old window's plane fit of a group again (one plane), its circles kept."""
        from cloudet.project.model import thaw

        g = self.model.group(gid)
        fit = dict(thaw(g.fit) or {}) if g.fit else {}
        fit["planes"] = self._plane_fit(self.points, g.indices, g.clicked, g.coarse_plane)
        fit.setdefault("circles", list(fit.get("circles") or []))
        fit.pop("cylinders", None)
        self.model.update_group(gid, fit=fit)

    def _plane_fit(self, points, indices, clicked, coarse) -> list[dict]:
        from cloudet.core.array_backend import resolve_compute_backend
        from cloudet.fit.mainplane import MainPlaneParams, extract_main_plane
        from cloudet.fit.multiplane import bimodality_flag
        from cloudet.project.schema import plane_to_json

        pts = points[indices]
        det = self.settings.detection
        compute = resolve_compute_backend(det.compute_backend, n_points=len(pts))
        res = extract_main_plane(pts, MainPlaneParams(ransac_backend=det.ransac_backend,
                                                      max_threshold_mm=FIT_MAX_THRESHOLD_MM, compute_backend=compute),
                                 clicked=clicked, coarse_plane=coarse)
        return [{
            "plane_index": 0, **plane_to_json(res.plane), "n_points": res.n_main, "status": res.status,
            "reasons": res.reasons,
            "bimodal": bool(bimodality_flag(res.plane.signed_distances(pts[res.main_mask]),
                                            res.fit.stats_inliers["mad_sigma"])),
            "mad_sigma_mm": res.fit.stats_inliers["mad_sigma"], "threshold_mm": res.fit.threshold,
            "inlier_local": np.flatnonzero(res.main_mask).astype(np.int64),
        }]

    def plane_entry(self, gid: int, plane_index: int = 0) -> dict | None:
        from cloudet.project.model import thaw

        g = self.model.group(gid)
        for p in g.entities("plane"):
            if int(p.get("plane_index", 0)) == plane_index:
                return thaw(p)
        return None

    def face_map(self, gid: int, plane_index: int = 0) -> FaceMap:
        """The face's u–v map (residual to its plane per 0.5 mm bin; the old window's band keeps the stickers' tops),
        kept per group state."""
        from cloudet.project.schema import plane_from_json
        from cloudet.ui.uv_data import plane_uv_data

        g = self.model.group(gid)
        key = (gid, plane_index, g.digest)
        if key in self.maps:
            return self.maps[key]
        fm = self._map(self.points, g, self.plane_entry(gid, plane_index), plane_index)
        self.maps = {k: v for k, v in self.maps.items() if k[0] != gid}
        self.maps[key] = fm
        return fm

    def _map(self, points, g, p, plane_index) -> FaceMap:
        """A face's map from its points (pure: read only)."""
        from cloudet.project.schema import plane_from_json
        from cloudet.ui.uv_data import plane_uv_data

        if p is None:
            raise MarkError("the face has no plane: pick it again")
        pts = points[g.indices]
        vlim = FIT_MAX_THRESHOLD_MM
        h = abs(float(getattr(self.settings.features, "height_mm", 0.15)))
        band = max(vlim, FIT_MAX_THRESHOLD_MM, 2.0 * h + 0.1, float(p.get("threshold_mm") or 0.0))
        mask = np.abs(plane_from_json(p).signed_distances(pts)) <= band
        if not mask.any():
            raise MarkError("no point within the map's band")
        data = plane_uv_data(pts, p, mask, bin_mm=UV_BIN_MM, vlim_mm=vlim, band_mm=band, basis=None,
                             compute_backend=str(self.settings.detection.compute_backend))
        return FaceMap(g.id, plane_index, data["uv"], data["uv_basis"])

    def uv_to_world(self, fm: FaceMap, u: float, v: float) -> np.ndarray:
        b = fm.basis
        return np.asarray(b["center"], float) + u * np.asarray(b["u"], float) + v * np.asarray(b["v"], float)

    def world_to_uv(self, fm: FaceMap, x) -> tuple[float, float]:
        b = fm.basis
        w = np.asarray(x, float) - np.asarray(b["center"], float)
        return float(w @ np.asarray(b["u"], float)), float(w @ np.asarray(b["v"], float))

    # ---------------------------------------------------------------- stickers (K3)

    def _feature_face(self, points, g, p, fm: FaceMap, side: int):
        from cloudet.core.circular_feature import FaceCloud, FeatureFrame
        from cloudet.project.schema import plane_from_json

        plane = plane_from_json(p)
        center = np.asarray(fm.basis["center"], dtype=np.float64)
        origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
        frame = FeatureFrame.from_axes(origin, fm.basis["u"], fm.basis["v"], side * plane.normal)
        return frame, FaceCloud(points[g.indices], frame, float(self.settings.features.slab_mm))

    def detect(self, gid: int, plane_index: int = 0, snap: Snapshot | None = None) -> tuple[list[dict], list[str]]:
        """Detect on face, then each found circle's rim fit (the old window's Detect and its accept of every
        candidate). Returns (the circle entries to store, why some were not fitted). Heavy: off the UI thread, on
        ``snap`` (the model only read: its values are immutable)."""
        from cloudet.core.circular_feature import detect_circular_features
        from cloudet.project.schema import plane_from_json
        from cloudet.registration.stickers import rim_fit_from_detect
        from cloudet.ui.feature_panel import _result_rank

        snap = snap or self.snapshot()
        g = self.model.doc(snap.sid).group(gid)
        p = next((dict(x) for x in g.entities("plane") if int(x.get("plane_index", 0)) == plane_index), None)
        if p is None:
            raise MarkError("the face has no plane")
        from cloudet.project.model import thaw

        p = thaw(p)
        fm = self._map(snap.points, g, p, plane_index)
        params = self.settings.features
        tried = []
        for s in (1, -1):  # both sides; the better result wins (the old window's way)
            frame, cloud = self._feature_face(snap.points, g, p, fm, s)
            existing = []
            for c in g.entities("circle"):
                if int(c.get("support_plane_index", -1)) == plane_index:
                    w = np.asarray(c["center"], dtype=np.float64) - frame.origin
                    existing.append((w @ frame.u, w @ frame.v))
            res = detect_circular_features(cloud, None, DIAMETER_MM, params,
                                           exclude_uv=np.asarray(existing, dtype=np.float64).reshape(-1, 2))
            if res:
                tried.append((_result_rank(res), s, res))
        if not tried:
            return [], []
        _rank, _s, found = min(tried, key=lambda t: t[0])
        pts = snap.points[g.indices]
        plane = plane_from_json(p)
        entries, missed = [], []
        for k, f in enumerate(found, start=1):
            refit = rim_fit_from_detect(
                pts, plane, f.circle.center, float(f.circle.diameter_mm), plane_index=plane_index,
                group_indices=g.indices, features=params, max_move_mm=float(self.settings.markers.rim_max_move_mm),
                up_normal=f.up_normal)
            if refit.entry is None:
                missed.append(f"candidate {k} at u={f.center_uv[0]:.1f} v={f.center_uv[1]:.1f}: {refit.failed}")
            else:
                entries.append(refit.entry)
        return entries, missed

    def fit_marker(self, gid: int, u: float, v: float, plane_index: int = 0, *, replacing: int | None = None) -> dict:
        """Fit marker at a point of the map: the rim fit from that seed (the old window's Fit marker by a click).
        Returns the circle entry to store. Refused near a rim fit already there (but the circle ``replacing``: Fit
        marker again)."""
        from cloudet.core.circle import rim_fit_from_seed
        from cloudet.project.schema import plane_from_json
        from cloudet.registration.stickers import MATCH_MM, rim_circle_entry

        g = self.model.group(gid)
        p = self.plane_entry(gid, plane_index)
        fm = self.face_map(gid, plane_index)
        plane = plane_from_json(p)
        pts = self.points[g.indices]
        local = np.flatnonzero(np.abs(plane.signed_distances(pts)) <= float(fm.uv["map_band_mm"]))
        click = self.uv_to_world(fm, u, v)
        near = self._rim_circle_near(g, plane_index, plane, click, 0.75 * DIAMETER_MM, skip=replacing)
        if near is not None:
            raise MarkError(f"{near} is fitted there already")
        try:
            cir_res, sel = rim_fit_from_seed(pts[local], plane, DIAMETER_MM, click, threshold=FIT_MAX_THRESHOLD_MM)
        except ValueError as e:
            raise MarkError(f"no rim of Φ {DIAMETER_MM:.2f} mm near u={u:.1f} v={v:.1f} ({e})") from e
        center = np.asarray(cir_res.circle.center, dtype=np.float64)
        same = self._rim_circle_near(g, plane_index, plane, center, MATCH_MM, skip=replacing)
        if same is not None:
            raise MarkError(f"the fit ended on {same} (fitted already): click nearer the sticker's centre")
        moved = float(np.linalg.norm(np.cross(center - click, plane.normal)))
        far = ([f"centre {moved:.1f} mm from the click: check the circle (click nearer the centre)"]
               if moved > 3.0 else [])
        return rim_circle_entry(cir_res, pts, local[sel], plane_index=plane_index, how="rim_click",
                                group_indices=g.indices, features=self.settings.features, warnings=far)

    def _rim_circle_near(self, g, plane_index, plane, xyz, radius, skip=None):
        for c in g.entities("circle"):
            if int(c.get("support_plane_index", -1)) != plane_index or "circular_feature" not in (c.get("reasons") or []):
                continue
            if skip is not None and int(c.get("circle_index", -1)) == skip:
                continue
            d = np.asarray(c["center"], dtype=np.float64) - xyz
            if float(np.linalg.norm(np.cross(d, plane.normal))) <= radius:
                return str(c.get("name") or f"cir{c.get('circle_index', 0)}")
        return None

    def same_circles(self, center) -> list[tuple[int, dict, float]]:
        """(group id, circle, distance) of the open scan's sticker circles within the duplicate distance."""
        from cloudet.registration.stickers import is_marker_circle

        limit = float(self.settings.markers.duplicate_mm)
        xyz = np.asarray(center, dtype=np.float64)
        out = []
        for g in self.model.groups():
            for c in g.entities("circle"):
                if is_marker_circle(dict(c)):
                    d = float(np.linalg.norm(np.asarray(c["center"], dtype=np.float64) - xyz))
                    if d <= limit:
                        out.append((g.id, c, d))
        return sorted(out, key=lambda t: t[2])

    def next_name(self) -> str:
        used = 0
        for g in self.model.groups():
            for c in g.entities("circle"):
                m = _FEATURE_NAME.match(str(c.get("name") or ""))
                if m:
                    used = max(used, int(m.group(1)))
        return f"S{used + 1:03d}"

    def store(self, gid: int, entries: list[dict], *, replace: bool, snap: Snapshot | None = None,
              digest: str | None = None) -> list[dict]:
        """Store circle ``entries`` on group ``gid`` as the old window does (one sticker, one circle): one at the
        place of a circle there already replaces it, keeping its name — only when ``replace`` (asked first by the
        caller); else nothing is stored (MarkError). Each new one gets the next automatic name. ``snap``,
        ``digest``: what they were computed on (:meth:`check`, before anything is stored)."""
        if snap is not None:
            self.check(snap, gid, digest)
        hits = {i: self.same_circles(e["center"]) for i, e in enumerate(entries)}
        if any(hits.values()) and not replace:
            raise MarkError("the same sticker has a circle already")
        stored = []
        with self.model.transaction():
            for i, original in enumerate(entries):
                e = dict(original)
                gone = hits[i]
                if gone:
                    e["name"] = gone[0][1].get("name")
                    e["name_auto"] = bool(gone[0][1].get("name_auto"))
                    for ogid, oc, _d in gone:
                        self._remove_circle(ogid, int(oc["circle_index"]))
                else:
                    e["name"], e["name_auto"] = self.next_name(), True
                index = self._append_circle(gid, e)
                stored.append({**e, "circle_index": index})
        return stored

    def duplicates(self, entries) -> list[str]:
        """What storing ``entries`` would replace (the question asked first)."""
        out = []
        for e in entries:
            d = self.same_circles(e["center"])
            if d:
                out.append(f"{d[0][1].get('name') or 'a circle'} is {d[0][2]:.2f} mm from the new circle")
        return out

    # the old window's entity edits (cloudet.ui.edit_state.EditStateMixin: they use only ``self.model``)
    def _append_circle(self, gid: int, entry: dict) -> int:
        from cloudet.ui.edit_state import EditStateMixin

        return EditStateMixin._append_entity(self, gid, "circle", entry)

    def _remove_circle(self, gid: int, index: int) -> None:
        from cloudet.ui.edit_state import EditStateMixin

        EditStateMixin._remove_entities(self, gid, "circle", [index])

    def set_circle(self, gid: int, index: int, **changes) -> None:
        """Fields of one circle replaced (None removes one), as the old window's _set_entity."""
        from cloudet.ui.edit_state import EditStateMixin

        EditStateMixin._set_entity(self, gid, "circle", index, **changes)

    def _group_fit(self, gid: int) -> dict:
        from cloudet.ui.edit_state import EditStateMixin

        return EditStateMixin._group_fit(self, gid)

    def remove_circle(self, gid: int, index: int) -> None:
        with self.model.transaction():
            self._remove_circle(gid, index)

    # ---------------------------------------------------------------- marker points (K4)

    def measure(self, snap: Snapshot | None = None) -> tuple[list, list[str]]:
        """Measure marker points of the open scan (the old window's, one command) on ``snap``. Returns (the edits,
        the circles left without a marker point). Heavy: the computation off the UI thread, the store on it
        (``apply_measure``)."""
        from cloudet.registration.stickers import measure_scan_markers

        snap = snap or self.snapshot()
        if not len(snap.points):
            raise MarkError("open a scan first")
        return measure_scan_markers(self.model.doc(snap.sid).groups, snap.points, self.settings.features)

    def apply_measure(self, edits, snap: Snapshot | None = None, fingerprint: str | None = None) -> None:
        """The measured edits stored — only on the opening and the scan's state they were computed on."""
        if snap is not None:
            self.check(snap)
            if fingerprint is not None and self.model.doc(snap.sid).fingerprint != fingerprint:
                raise MarkError("the scan changed meanwhile: Measure marker points again")
        with self.model.transaction():
            for gid, index, changes in edits:
                self.set_circle(gid, index, **changes)

    # ---------------------------------------------------------------- names, the table, Save (K5, K6)

    def table(self):
        """(rows, merge) of every scan's circles — the open scan's as edited — and what Save would write
        (:func:`cloudet.registration.multiscan.sticker_table`, the old window's Markers table)."""
        from cloudet.project.layout import PHASE_REGISTER
        from cloudet.registration.multiscan import sticker_table

        sids = self.scan_ids()
        docs = {sid: [g.doc() for g in self.model.summaries(sid, phase=PHASE_REGISTER)] for sid in sids}
        return sticker_table(self.root, sids, docs, diameter_mm=DIAMETER_MM, include_warned=False,
                             sigma_mm=STICKER_SIGMA_MM,
                             unreadable={sid: self.model.unreadable(sid, phase=PHASE_REGISTER) for sid in sids})

    def rename(self, gid: int, index: int, name: str) -> None:
        """A sticker's name given by hand (kept by Save: names win over positions)."""
        name = name.strip()
        if not name:
            raise MarkError("a sticker's name cannot be empty")
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
            raise MarkError(f"{name!r}: letters, digits, '_', '.', '-' only")
        with self.model.transaction():
            self.set_circle(gid, index, name=name, name_auto=False)

    def save(self) -> tuple[list[str], str]:
        """Save (Ctrl+S): every scan edited saved, then every scan's stickers gathered into markers.json over the
        cones as they were read (refused, nothing written, when markers.json's cones changed meanwhile). Returns
        (the scans saved, what markers.json got)."""
        from cloudet.registration.markers import manual_digest
        from cloudet.registration.multiscan import export_markers
        from cloudet.registration.stickers import STICKER_CLASS

        stale = self.stale_scans()
        if stale:  # another window saved these scans' faces since they were read here
            dirty = [s for s in stale if self.model.is_dirty(s)]
            if dirty:
                raise MarkError(f"{', '.join(dirty)}: its faces were saved in another window since Mark read them; "
                                "nothing saved (your edits would replace them) — note them, then discard and redo")
            self.reload()
        saved = self.model.save_all()
        for sid in saved:
            self.disk_sig[sid] = self._signature(sid)
        rows, merged = self.table()
        # the cones as read for this table: export_markers refuses when markers.json's cones changed since
        based_on = manual_digest([o for o in merged.markers.observations if o.kind != STICKER_CLASS])
        path = export_markers(self.root, merged, based_on=based_on)
        not_written = sum(1 for r in rows if r.selected and not r.used) + sum(1 for r in rows if not r.selected)
        text = f"{path.name}: {sum(1 for r in rows if r.used)} stickers written" + (
            f", {not_written} circles not written (their reasons in the table)" if not_written else "")
        return saved, text
