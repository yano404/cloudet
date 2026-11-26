"""Register: the result of the registration seen (design notes §4).

* The Browser, in Register, is a list of the project's scans (check, colour, name, position 1σ):
  the checked ones are drawn in the main 3D view in the registered frame (each scan's T applied; no
  open scan as reference, no FRAME); before an adjustment, as exported (said so; no Pick).
* P on the main view finds the shown points on the view ray, front to back, one candidate per
  surface and scan; < > steps through them. The chosen candidate's scan is S; Mark's pick on S's
  source points there gives the face F (not saved), and every other checked, registered scan's
  surface is set against it (:mod:`cloudet.registration.face_gap`, off the UI thread). P again on the
  same face moves the section only.
* The Review dock (bottom), one quantity throughout (v2.1): each point's height from the face's plane
  P. The pick's row; the zoomed 3D view (every scan's points on the face, S's included, at (u, v,
  k × h) in the scan's colour; its own camera; ⤢ swaps it with the main view); the projection (u
  right, v up; the range grey, each scan's bins in its colour, the section's band; a click moves the
  section; row / column; ▲ ▼); the section (every scan's points within ±band of its line, height
  from P, with a moving median per scan; below the projection sharing u for a row, right of it
  sharing v for a column); the legend (S: the spread of its points' heights; every other scan: the
  median of its gaps to S in the same bins, in words, bins, predicted 1σ).

This is no edit state: the panel holds it and calls no ProjectModel command. The main view's part is
drawn by the window's view listener (:meth:`sync_review_view`), which runs last and, while Register
is current, hides every other actor (and shows them again when Register is left).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError
from cloudet.ui.widgets import UI_STYLE
from cloudet.ui.workers import Worker

WS = "register"
PREFIX = "rv_"
SUSPECT_MAD_UM = 40.0  # a face with a larger spread about its plane is marked suspect (open-decisions §4)
SECTION_DRAWN = 20_000  # the section draws at most this many points per scan (its moving median uses all)


class _BlocksWorker(Worker):
    """Build one scan's block cache off the UI thread (the one worker of this kind); always reports once."""

    built = Signal(object, str)  # job (root, scan, path), error text ("" when built, "stopped")

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job
        self._stop = False

    def stop(self) -> None:
        """Asks the build to end after the chunk it is on (it leaves nothing behind)."""
        self._stop = True

    def run(self) -> None:
        from cloudet.registration.block_cache import build_blocks

        root, scan, path = self.job
        try:
            done = build_blocks(root, scan, path, should_stop=lambda: self._stop)
            error = "" if done is not None else "stopped"
        except Exception as e:  # reported on the UI thread
            error = f"{type(e).__name__}: {e}"
        self.built.emit(self.job, error)


def _stat(path) -> tuple | None:
    try:
        st = Path(path).stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _swatch(colour: str) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(colour))
    return QIcon(pix)


class ReviewPanel:
    """Register's scan list, view, Pick and Review dock."""

    scan_list = None
    stale_label = None
    pick_label = None
    legend_label = None
    _restore_camera = None
    zoom = None  # the second 3D view (pyvistaqt)
    proj_plot = None
    section_plot = None
    last_info = None  # the last computation's info (what was read, how, how long)

    def __init__(self, win):
        self.win = win
        self.checked: set[str] = set()
        self.colours: dict[str, str] = {}
        self.k = 100
        self.along = "u"
        self.at_mm = 0.0  # the section's line: v (along u) or u (along v), mm on the face
        self.band_mm = 1.0
        self.smooth_mm = 5.0
        self.show_bins = False  # the zoomed view: also each bin's median as a square
        self.face = None
        self.gaps: dict = {}  # scan → Gap, for the face
        self.candidates: list[dict] = []
        self.cand_i = 0
        self.pick = None  # (world point, view_dir, view_up) of the last pick
        self.swapped = False
        self.message = ""
        self._cache = None  # CropCache (lazily)
        self._hidden: list = []
        self._drawn = None
        self._camera = None  # the main camera outside Register
        self._fitted = False
        self._recompute_queued = False
        self._zoom_drawn = None
        self._zoom_camera_set = False
        self._zoom_refit = False
        self._started = False
        self._root = None  # the project the state belongs to
        self._cand_camera = None  # (view_dir, view_up) when P found the candidates
        self._blocks_queue: list = []  # (root, scan, path) whose block cache is to be built, one at a time
        self._blocks_worker = None
        self._blocks_failed: dict = {}  # (root, scan, path) → the cloud's (mtime, size) when its build failed

    # ================================================================== Browser (Register)

    def build_scan_list(self, layout) -> None:
        """The Register scan list, put into the Browser's Groups tab (shown in Register only)."""
        t = QTreeWidget()
        t.setHeaderLabels(["scan", "colour", "position 1σ", ""])
        t.setRootIsDecorated(False)
        t.setColumnWidth(0, 120)
        t.setColumnWidth(1, 52)
        t.setColumnWidth(2, 90)
        t.setToolTip("Checked scans are shown in the registered frame. Click a colour to change it.")
        t.itemChanged.connect(lambda item, col: self.win._guard(lambda: self._item_changed(item, col), busy=False))
        t.itemClicked.connect(lambda item, col: self.win._guard(lambda: self._item_clicked(item, col), busy=False))
        t.setVisible(False)
        layout.insertWidget(1, t, 1)
        self.scan_list = t

    def registered(self) -> dict:
        return self.win.scans_panel._ms_transforms or {}

    def colour(self, sid: str) -> str:
        from cloudet.registration.face_gap import default_colour

        if sid not in self.colours:
            self.colours[sid] = default_colour(sid, self.win.scans_panel.project_scan_ids())
        return self.colours[sid]

    def _check_project(self) -> None:
        """Another project: nothing of the last one is kept (checks, pick, face, crops)."""
        root = self.win._ms_root
        if root == self._root:
            return
        self._root = root
        self.checked, self.colours, self._started = set(), {}, False
        self.face, self.gaps, self.candidates, self.cand_i, self.pick = None, {}, [], 0, None
        self._cand_camera, self.message, self._drawn, self._fitted = None, "", None, False
        if self._cache is not None:
            self._cache.clear()
        self._blocks_queue = []
        if self._blocks_worker is not None:
            self._blocks_worker.stop()  # the last project's build: stopped (it leaves nothing behind)

    def fill_scan_list(self) -> None:
        self._check_project()
        t = self.scan_list
        if t is None:
            return
        ids = self.win.scans_panel.project_scan_ids() if self.win._ms_root is not None else []
        if not self._started and self.win._ms_current in ids:
            self.checked.add(self.win._ms_current)  # the first time: the open scan
            self._started = True
        self.checked &= set(ids)
        doc = self.win._rg_doc or {}
        info = doc.get("scans") or {}
        T = self.registered()
        t.blockSignals(True)
        t.clear()
        for sid in ids:
            item = QTreeWidgetItem([sid, "", "", ""])
            item.setData(0, Qt.UserRole, sid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if sid in self.checked else Qt.Unchecked)
            item.setIcon(1, _swatch(self.colour(sid)))
            if not T:
                item.setText(3, "")
            elif sid not in T:
                item.setText(3, "not registered")
                item.setForeground(3, QColor("#b45309"))
            else:
                s = info.get(sid) or {}
                std = s.get("translation_std_max_mm")
                item.setText(2, "fixed" if s.get("fixed") else (f"{std * 1e3:.0f} µm" if std is not None else ""))
            t.addTopLevelItem(item)
        t.blockSignals(False)

    def _item_changed(self, item, col) -> None:
        if col != 0:
            return
        sid = item.data(0, Qt.UserRole)
        if item.checkState(0) == Qt.Checked:
            self.checked.add(sid)
            self.win.scans_panel.preload_overlay(sid)
        else:
            self.checked.discard(sid)
        self._fitted = self._fitted and bool(self.checked)
        self.win._view_inputs_changed()
        if self.face is not None:
            self._queue_compute()  # the newly shown scan's gap (only its own)
        self._show()

    def _item_clicked(self, item, col) -> None:
        if col != 1:
            return
        sid = item.data(0, Qt.UserRole)
        c = QColorDialog.getColor(QColor(self.colour(sid)), self.win, f"Colour of {sid}")
        if c.isValid():
            self.colours[sid] = c.name()
            self.fill_scan_list()
            self._drawn = None
            self.win._view_inputs_changed()
            self._show()

    # ================================================================== workspace

    def active(self) -> bool:
        return self.win._ws_current == WS and self.win._ms_root is not None

    def on_workspace(self, workspace: str) -> None:
        """Register shows its scan list instead of Mark's pick and group controls (§4.4)."""
        gp = self.win.groups_panel
        reg = workspace == WS
        for w in (getattr(gp, "pick_card", None), getattr(gp, "depth_card", None), getattr(gp, "group_list_box", None),
                  getattr(self.win.workspace_panel, "ws_hint", None)):
            if w is not None:
                w.setVisible(not reg)
        if self.scan_list is not None:
            self.scan_list.setVisible(reg)
        if reg:
            cam = self.win.plotter.camera
            if self._camera is None:
                self._camera = (cam.position, cam.focal_point, cam.up)
            self.fill_scan_list()
            for sid in self.checked:
                self.win.scans_panel.preload_overlay(sid)
            self._fitted = False
        elif self._camera is not None:
            if self.swapped:
                self.set_swapped(False)
            self._restore_camera = self._camera
            self._camera = None
        self.win._view_inputs_changed()
        if not reg and self._restore_camera is not None:
            cam = self.win.plotter.camera
            cam.position, cam.focal_point, cam.up = self._restore_camera
            self._restore_camera = None
            self.win.plotter.render()

    def on_registration_changed(self) -> None:
        """A new adjustment (or none): the list, the view and the result made again, outside the
        notification or a pump."""
        self.fill_scan_list()
        self._drawn = None
        self.gaps = {}
        if self.pick is not None and self.active():
            self.face = None
            self._queue_compute()
        else:
            self.face = None
        self.sync_stale()
        self._show()

    def sync_stale(self) -> None:
        if self.stale_label is None:
            return
        ws = self.win.workspace_panel.ws_stale_label
        self.stale_label.setVisible(bool(ws is not None and not ws.isHidden()))

    # ================================================================== main view (listener)

    def _display(self, sid: str) -> np.ndarray:
        """A scan's display points, registered frame (as exported before an adjustment)."""
        pts = self.win.scans_panel.display_points(sid)
        T = self.registered().get(sid)
        return pts if T is None else pts @ T[:3, :3].T + T[:3, 3]

    def shown(self) -> list[str]:
        """The checked scans drawn (registered ones once an adjustment exists)."""
        ids = self.win.scans_panel.project_scan_ids() if self.win._ms_root is not None else []
        return [s for s in ids if s in self.checked]

    def sync_review_view(self) -> None:
        plotter = self.win.plotter
        if plotter is None:
            return
        if not self.active():
            if self._drawn is not None or self._hidden:
                for name in [n for n in plotter.actors if str(n).startswith(PREFIX)]:
                    plotter.remove_actor(name, render=False)
                for actor in self._hidden:
                    actor.SetVisibility(True)
                self._hidden, self._drawn = [], None
            return
        for name, actor in list(plotter.actors.items()):
            if str(name).startswith(PREFIX) or not hasattr(actor, "GetVisibility"):
                continue
            if actor.GetVisibility():
                actor.SetVisibility(False)
                self._hidden.append(actor)
        T = self.registered()
        shown = self.shown()
        f = self.face
        key = (tuple(shown), tuple(self.colours.get(s) for s in shown), id(T), float(self.win.settings.view.base_point_size),
               id(f), self.along, self.at_mm, self.message)
        if key == self._drawn:
            return
        self._drawn = key
        import pyvista as pv

        drawn = set()
        for sid in shown:
            name = f"{PREFIX}scan_{sid}"
            if T and sid not in T:
                pass  # shown as exported: it is "not registered" (in the list)
            plotter.add_points(self._display(sid), name=name, color=self.colour(sid),
                               point_size=float(self.win.settings.view.base_point_size),
                               render_points_as_spheres=False, reset_camera=False, pickable=True)
            drawn.add(name)
        note = ("before registration (exported coordinates): Adjust first to pick and review" if not T
                else "registered frame")
        plotter.add_text(note, position="upper_left", font_size=7, color="#b45309" if not T else "#555555",
                         name=f"{PREFIX}note")
        drawn.add(f"{PREFIX}note")
        if f is not None:
            segs = _outline(f)
            if len(segs):
                P = f.to_world(segs[..., 0], segs[..., 1], 0.3)
                lines = pv.PolyData(P.reshape(-1, 3))
                lines.lines = np.hstack([[2, 2 * k, 2 * k + 1] for k in range(len(segs))])
                plotter.add_mesh(lines, name=f"{PREFIX}outline", color="#333333", line_width=2, reset_camera=False,
                                 pickable=False)
                drawn.add(f"{PREFIX}outline")
            a, b = self._line_ends()
            plotter.add_mesh(pv.Line(f.to_world(*a, 0.5), f.to_world(*b, 0.5)), name=f"{PREFIX}line", color="black",
                             line_width=4, reset_camera=False, pickable=False)
            drawn.add(f"{PREFIX}line")
        for name in [n for n in plotter.actors if str(n).startswith(PREFIX) and n not in drawn]:
            plotter.remove_actor(name, render=False)
        if shown and not self._fitted:
            P = np.vstack([self._display(s) for s in shown])
            lo, hi = P.min(axis=0), P.max(axis=0)
            plotter.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
            self._fitted = True

    def _line_ends(self):
        from cloudet.registration.face_gap import line_extent

        e0, e1 = line_extent(self.face, self.along, self.at_mm)
        c = self.at_mm
        return ((e0, c), (e1, c)) if self.along == "u" else ((c, e0), (c, e1))

    def _through(self, f, x) -> float:
        """The line's place through x on face f (v for a row, u for a column)."""
        r = np.asarray(x, dtype=np.float64) - f.origin
        return float(r @ (f.v if self.along == "u" else f.u))

    # ================================================================== Pick (§4.2)

    def pick_at(self, world) -> None:
        """P on the main view: the candidates along the view ray, the frontmost chosen."""
        if not self.registered():
            raise UserError("before registration: Adjust first to pick and review")
        from cloudet.core.neighbors import depth_layers_along_ray

        origin, direction = self.win.groups_panel._camera_ray_through(np.asarray(world, dtype=np.float64))
        cands = []
        base_r = max(self.win.settings.detection.local_radius_mm * 0.3, 2.0)
        for sid in self.shown():
            if sid not in self.registered():
                continue
            xyz = self._display(sid)
            for scale in (1.0, 2.0, 4.0):
                layers = depth_layers_along_ray(xyz, origin, direction, cylinder_radius_mm=base_r * scale, min_points=6)
                if layers:
                    break
            for L in layers:
                cands.append({"scan": sid, "seed": np.asarray(L["seed"], dtype=np.float64),
                              "depth_mm": float(L["depth_mm"]), "n_points": int(L["n_points"])})
        if not cands:
            self.message = "no shown point there"
            self._show()
            return
        cands.sort(key=lambda c: c["depth_mm"])
        cam = self.win.plotter.camera
        view_dir = np.asarray(cam.focal_point, dtype=np.float64) - np.asarray(cam.position, dtype=np.float64)
        first = 0
        f = self.face
        if f is not None:  # P again on the face: its scan's candidate there (the section moves; F stays)
            on = [k for k, c in enumerate(cands) if c["scan"] == f.scan and f.holds(c["seed"])]
            first = on[0] if on else 0
        self.candidates, self.cand_i = cands, first
        self._cand_camera = (view_dir / np.linalg.norm(view_dir), np.asarray(cam.up, dtype=np.float64))
        self._take()

    def cycle(self, delta: int) -> None:
        """< >: the next candidate on the view ray (another scan's face too)."""
        if not self.candidates:
            raise UserError("press P on the view first")
        i = int(np.clip(self.cand_i + delta, 0, len(self.candidates) - 1))
        if i == self.cand_i:
            raise UserError(f"already at the {'nearest' if delta < 0 else 'farthest'} candidate "
                            f"({len(self.candidates)})")
        self.cand_i = i
        self._take()

    def _take(self) -> None:
        """The chosen candidate: the section moved on the face, or a new face seen from the camera
        the candidates were found with."""
        view_dir, view_up = self._cand_camera
        c = self.candidates[self.cand_i]
        x = c["seed"]
        f = self.face
        if f is not None and f.scan == c["scan"] and f.holds(x):  # the same face: move the section only
            self.pick = (x, f.camera[0], f.camera[1])
            self.at_mm = self._through(f, x)
            self.message = ""
            self._show()
            return
        self.pick = (x, view_dir, view_up)
        self.face, self.gaps = None, {}
        self.compute()

    def _queue_compute(self) -> None:
        if not self._recompute_queued:
            self._recompute_queued = True
            QTimer.singleShot(0, self.win, self._run_queued)

    def _run_queued(self) -> None:
        self._recompute_queued = False
        if self.win._closed or not self.active():
            return
        if self.win._pumping:
            self._recompute_queued = True
            QTimer.singleShot(50, self.win, self._run_queued)
            return
        self.win._guard(self.compute, busy=False)

    def compute(self) -> None:
        """The face (when not yet made) and the gaps of the shown scans missing (off the UI thread)."""
        from cloudet.registration.face_gap import CropCache, face_gap_project

        if self.pick is None or not self.candidates:
            return
        x, vd, up = self.pick
        S = self.candidates[self.cand_i]["scan"]
        if S not in self.registered():
            raise UserError(f"{S} is not registered: it cannot be picked")
        others = [s for s in self.shown() if s != S and s in self.registered()]
        if self.face is not None and all(s in self.gaps for s in [S, *others]):
            self._show()
            return
        if self._cache is None:
            self._cache = CropCache()
        root, cache, face, gaps = Path(self.win._ms_root), self._cache, self.face, dict(self.gaps)
        display = {s: self._display(s) for s in others}  # which clouds to read: those whose shown points see F
        self.message = f"reading around the pick and comparing {S} with {', '.join(others) or 'no other scan'} ..."
        self._show_band()
        self.win._status(self.message)
        import time

        t_start = time.perf_counter()
        try:
            face, new, info = self.win._compute_with_pump(
                lambda: face_gap_project(root, S, x, vd, up, others, cache=cache, face=face, gaps=gaps, display=display))
        except ValueError as e:
            self.face, self.gaps = None, {}
            self.message = str(e)
            self._show()
            raise UserError(str(e)) from e
        except BaseException:
            self.message = "the comparison failed (see the error)"
            self._show()
            raise
        if self.face is None:  # a new face: the section through the pick
            self.at_mm = self._through(face, face.seed)
            self._zoom_camera_set = False
        self.face = face
        self.gaps.update(new)
        self.message = ("the face goes beyond the range read (only a part is used)" if face.beyond else "")
        self.last_info = info
        skipped = [s for s, n in info.get("screen", {}).items() if s not in info.get("read", {})]
        secs = time.perf_counter() - t_start  # elapsed (the steps partly run side by side)
        self.win._status(f"face of {S}: {face.n_points:,} points; {secs:.1f} s; read "
                         + (", ".join(f"{s} ({v})" for s, v in info.get("read", {}).items()) or "nothing")
                         + (f"; not read (their shown points miss the face): {', '.join(skipped)}" if skipped else "")
                         + f"; {info['crop_points']:,} points held ({info['crop_bytes'] / 1e6:.0f} MB)")
        self._queue_blocks(root, [s for s, v in info.get("read", {}).items() if v == "file"])
        self._show()

    # ------------------------------------------------------------------ block caches (one build at a time)

    def _queue_blocks(self, root: Path, scans) -> None:
        """Scans read through their whole cloud: build their block caches in the background, one at
        a time, so the next pick reads only the blocks it needs."""
        from cloudet.registration.pair_diff import _source_path

        for s in scans:
            try:
                job = (root, s, _source_path(root, s))
            except (KeyError, OSError):
                continue
            running = self._blocks_worker.job if self._blocks_worker is not None else None
            if job in self._blocks_failed and self._blocks_failed[job] == _stat(job[2]):
                continue  # it failed on this very cloud: not again until the cloud changes
            if job != running and job not in self._blocks_queue:
                self._blocks_queue.append(job)
        self._start_blocks()

    def _start_blocks(self) -> None:
        if self._blocks_worker is not None or not self._blocks_queue or self.win._closed:
            return
        job = self._blocks_queue.pop(0)
        worker = _BlocksWorker(job, parent=self.win)
        worker.built.connect(self._on_blocks_built)
        worker.finished.connect(worker.deleteLater)
        self._blocks_worker = worker
        self.win._status(f"{job[1]}: building its block cache in the background (picks read faster after) ...")
        worker.start()

    def _on_blocks_built(self, job, error: str) -> None:
        self._blocks_worker = None
        if error and error != "stopped":
            self._blocks_failed[job] = _stat(job[2])
            self.win._status(f"{job[1]}: block cache not built: {error}")
        elif not error:
            self.win._status(f"{job[1]}: block cache built")
        self._start_blocks()

    # ================================================================== dock (§4.3)

    def build_dock(self) -> None:
        import pyqtgraph as pg
        from pyvistaqt import QtInteractor

        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
        dock = QDockWidget("Review", self.win)
        dock.setObjectName("dockReview")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(4)
        # the pick's row
        band = QHBoxLayout()
        badge = QLabel(" P  pick a face ")
        badge.setStyleSheet("border: 1px solid palette(mid); border-radius: 4px; font-weight: 600;")
        badge.setToolTip("Hover the main 3D view and press P on a surface; < > step to the next candidate on the ray")
        band.addWidget(badge)
        self.prev_btn = QPushButton("<")
        self.prev_btn.setObjectName("depthArrow")
        self.prev_btn.clicked.connect(lambda: self.win._guard(lambda: self.cycle(-1), busy=False))
        self.next_btn = QPushButton(">")
        self.next_btn.setObjectName("depthArrow")
        self.next_btn.clicked.connect(lambda: self.win._guard(lambda: self.cycle(+1), busy=False))
        self.depth_label = QLabel("depth — / —")
        band.addWidget(self.prev_btn)
        band.addWidget(self.depth_label)
        band.addWidget(self.next_btn)
        self.pick_label = QLabel("")
        self.pick_label.setTextFormat(Qt.RichText)
        band.addWidget(self.pick_label, 1)
        self.stale_label = QLabel("Registration may be stale")
        self.stale_label.setObjectName("badgeWarn")
        self.stale_label.setVisible(False)
        band.addWidget(self.stale_label)
        outer.addLayout(band)
        # the zoomed view | the projection and the gaps
        body = QHBoxLayout()
        body.setSpacing(8)
        left = QVBoxLayout()
        zh = QHBoxLayout()
        zt = QLabel("Zoomed heights")
        zt.setObjectName("sectionTitle")
        zh.addWidget(zt)
        zh.addStretch(1)
        self.k_combo = QComboBox()
        from cloudet.registration.face_gap import ZOOMS

        for k in ZOOMS:
            self.k_combo.addItem(f"×{k}", k)
        self.k_combo.setCurrentIndex(list(ZOOMS).index(100))
        self.k_combo.setStyleSheet("font-size: 18px; font-weight: 700;")
        self.k_combo.setToolTip("Heights magnified k times in the zoomed view")
        self.k_combo.currentIndexChanged.connect(lambda _i: self.win._guard(self._k_changed, busy=False))
        zh.addWidget(self.k_combo)
        self.bins_cb = QCheckBox("bins")
        self.bins_cb.setToolTip("Also draw each 5 mm bin's median height as a square")
        self.bins_cb.toggled.connect(lambda on: self.win._guard(lambda: self._bins_toggled(on), busy=False))
        zh.addWidget(self.bins_cb)
        self.swap_btn = QPushButton("⤢")
        self.swap_btn.setToolTip("Swap the zoomed view with the main 3D view")
        self.swap_btn.setFixedWidth(36)
        self.swap_btn.clicked.connect(lambda: self.win._guard(lambda: self.set_swapped(not self.swapped), busy=False))
        zh.addWidget(self.swap_btn)
        left.addLayout(zh)
        self.zoom_host = QWidget()
        self.zoom_host_lay = QVBoxLayout(self.zoom_host)
        self.zoom_host_lay.setContentsMargins(0, 0, 0, 0)
        self.zoom = QtInteractor(self.zoom_host)
        self.zoom.set_background("white")
        self.zoom.setMinimumSize(200, 140)
        self.zoom_host_lay.addWidget(self.zoom)
        left.addWidget(self.zoom_host, 1)
        body.addLayout(left, 2)
        right = QVBoxLayout()
        ph = QHBoxLayout()
        pt = QLabel("Projection (as seen at the pick)")
        pt.setObjectName("sectionTitle")
        ph.addWidget(pt)
        ph.addStretch(1)
        self.along_combo = QComboBox()
        self.along_combo.addItem("row", "u")
        self.along_combo.addItem("column", "v")
        self.along_combo.setToolTip("Cut along a bin row (u) or a column (v)")
        self.along_combo.currentIndexChanged.connect(lambda _i: self.win._guard(self._along_changed, busy=False))
        ph.addWidget(self.along_combo)
        up = QPushButton("▲")
        up.setFixedWidth(32)
        up.setToolTip("Move the section's line 5 mm up (a row) or right (a column)")
        up.clicked.connect(lambda: self.win._guard(lambda: self.step(+1), busy=False))
        down = QPushButton("▼")
        down.setFixedWidth(32)
        down.setToolTip("Move the section's line 5 mm down (a row) or left (a column)")
        down.clicked.connect(lambda: self.win._guard(lambda: self.step(-1), busy=False))
        ph.addWidget(up)
        ph.addWidget(down)
        ph.addWidget(QLabel("band ±"))
        self.band_spin = QDoubleSpinBox()
        self.band_spin.setRange(0.1, 20.0)
        self.band_spin.setSingleStep(0.5)
        self.band_spin.setDecimals(1)
        self.band_spin.setSuffix(" mm")
        self.band_spin.setValue(self.band_mm)
        self.band_spin.setToolTip("The section shows every scan's points within this distance of its line")
        self.band_spin.valueChanged.connect(lambda v: self.win._guard(lambda: self._band_changed(v), busy=False))
        ph.addWidget(self.band_spin)
        ph.addWidget(QLabel("median over"))
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.5, 100.0)
        self.smooth_spin.setSingleStep(1.0)
        self.smooth_spin.setDecimals(1)
        self.smooth_spin.setSuffix(" mm")
        self.smooth_spin.setValue(self.smooth_mm)
        self.smooth_spin.setToolTip("Each scan's line in the section: the moving median of its points over this "
                                    "length along the line")
        self.smooth_spin.valueChanged.connect(lambda v: self.win._guard(lambda: self._smooth_changed(v), busy=False))
        ph.addWidget(self.smooth_spin)
        right.addLayout(ph)
        self.plots = QGridLayout()
        self.plots.setSpacing(2)
        self.proj_plot = pg.PlotWidget()
        self.proj_plot.setBackground("w")
        self.proj_plot.setAspectLocked(False)  # the face fills the plot; the axes say mm (decisions D6)
        self.proj_plot.setLabel("bottom", "u (mm), right in the view")
        self.proj_plot.setLabel("left", "v (mm), up")
        self.proj_plot.setMinimumSize(200, 110)
        self.proj_plot.scene().sigMouseClicked.connect(
            lambda ev: self.win._guard(lambda: self._proj_clicked(ev), busy=False))
        self.section_plot = pg.PlotWidget()
        self.section_plot.setBackground("w")
        self.section_plot.showGrid(x=True, y=True, alpha=0.3)
        self.section_plot.setMinimumSize(160, 100)
        right.addLayout(self.plots, 1)
        body.addLayout(right, 3)
        outer.addLayout(body, 1)
        self.legend_label = QLabel("")
        self.legend_label.setTextFormat(Qt.RichText)
        self.legend_label.setWordWrap(True)
        self.legend_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        outer.addWidget(self.legend_label)
        frame = QFrame()
        frame.setLayout(QVBoxLayout())
        frame.layout().setContentsMargins(0, 0, 0, 0)
        dock.setWidget(w)
        self.win.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.win.review_dock = dock
        dock.visibilityChanged.connect(lambda shown: None if shown or not self.swapped else self.set_swapped(False))
        dock.setVisible(False)
        self._place_plots()
        self._show()

    # ------------------------------------------------------------------ controls

    def _k_changed(self) -> None:
        self.k = int(self.k_combo.currentData())
        self._zoom_refit = True  # the heights changed scale: fit them again (the direction is kept)
        self._draw_zoom()

    def _bins_toggled(self, on: bool) -> None:
        self.show_bins = bool(on)
        self._draw_zoom()

    def _band_changed(self, v: float) -> None:
        self.band_mm = float(v)
        self._show()

    def _smooth_changed(self, v: float) -> None:
        self.smooth_mm = float(v)
        self._draw_section()

    def _along_changed(self) -> None:
        new = str(self.along_combo.currentData())
        if new == self.along:
            return
        if self.face is not None:  # the new line through the old line's middle
            a, e = self._line_ends()
            mid = (np.asarray(a) + np.asarray(e)) / 2.0
            self.at_mm = float(mid[0] if new == "v" else mid[1])
        self.along = new
        self._place_plots()
        self._show()

    def step(self, delta: int) -> None:
        from cloudet.registration.face_gap import step_line

        if self.face is None:
            return
        self.at_mm = step_line(self.face, self.along, self.at_mm, delta)
        self._show()

    def select_at(self, u_mm: float, v_mm: float) -> None:
        """The section's line through (u, v) on the face (a click on the projection)."""
        self.at_mm = float(v_mm if self.along == "u" else u_mm)
        self._show()

    def _proj_clicked(self, ev) -> None:
        if self.face is None:
            return
        vb = self.proj_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        p = vb.mapSceneToView(ev.scenePos())
        self.select_at(float(p.x()), float(p.y()))

    def set_swapped(self, on: bool) -> None:
        """⤢: the zoomed view takes the main view's place (and back)."""
        if on == self.swapped:
            return
        central = self.win.centralWidget().layout()
        main = self.win.plotter
        # out of both layouts first (adding a widget to a layout takes it from its old one), then across
        big, small = (self.zoom, main) if on else (main, self.zoom)
        for lay in (central, self.zoom_host_lay):
            lay.removeWidget(main)
            lay.removeWidget(self.zoom)
        central.addWidget(big)
        self.zoom_host_lay.addWidget(small)
        main.show()  # a widget moved to another parent is hidden until shown
        self.zoom.show()
        self.swapped = on
        self.swap_btn.setDown(on)
        self._zoom_drawn = None
        self._draw_zoom()
        self.win.plotter.render()

    def _place_plots(self) -> None:
        """The section below the projection (a row: sharing u) or right of it (a column: sharing v)."""
        g = self.plots
        for wdg in (self.proj_plot, self.section_plot):
            g.removeWidget(wdg)
        self.section_plot.setXLink(None)
        self.section_plot.setYLink(None)
        g.addWidget(self.proj_plot, 0, 0)
        if self.along == "u":
            g.addWidget(self.section_plot, 1, 0)
            g.setRowStretch(0, 1)  # the section is where heights are read: as tall as the projection
            g.setRowStretch(1, 1)
            g.setColumnStretch(0, 1)
            g.setColumnStretch(1, 0)
            self.section_plot.setXLink(self.proj_plot)
        else:
            g.addWidget(self.section_plot, 0, 1)
            g.setRowStretch(0, 1)
            g.setRowStretch(1, 0)
            g.setColumnStretch(0, 1)
            g.setColumnStretch(1, 1)
            self.section_plot.setYLink(self.proj_plot)

    # ------------------------------------------------------------------ drawing the dock

    def _show(self) -> None:
        self._show_band()
        self._draw_proj()
        self._draw_section()
        self._draw_zoom()
        self._fill_legend()
        self.win._view_inputs_changed()

    def _show_band(self) -> None:
        if self.pick_label is None:
            return
        n = len(self.candidates)
        self.depth_label.setText(f"depth {self.cand_i + 1} / {n}" if n else "depth — / —")
        self.prev_btn.setEnabled(n > 1 and self.cand_i > 0)
        self.next_btn.setEnabled(n > 1 and self.cand_i < n - 1)
        parts = []
        if not self.registered():
            parts.append("<span style='color:#b45309'><b>before registration</b>: Adjust first to pick and review</span>")
        f = self.face
        if f is not None:
            warn = f.mad_um > SUSPECT_MAD_UM
            mad = f"mad {f.mad_um:.0f} µm" + (" (suspect)" if warn else "")
            parts.append(f"Pick: <b style='color:{self.colour(f.scan)}'>{f.scan}</b> · {f.n_points / 1e6:.1f} M points · "
                         + (f"<span style='color:#b45309'><b>{mad}</b></span>" if warn else mad))
        if self.message:
            parts.append(f"<span style='color:#b45309'>{self.message}</span>")
        if not parts:
            parts.append("<span style='color:#666'>Check scans in the Browser, then press P on a surface in the view.</span>")
        self.pick_label.setText(" · ".join(parts))
        self.sync_stale()

    def visible_gaps(self) -> list:
        """The other shown scans' gaps (not S's own points)."""
        f = self.face
        return [self.gaps[s] for s in self.shown() if s in self.gaps and (f is None or s != f.scan)]

    def reference(self):
        """S's own points on the face (``Gap`` with ``reference``), when computed."""
        return None if self.face is None else self.gaps.get(self.face.scan)

    def drawn_gaps(self) -> list:
        """What the pictures draw: S's own points first, then every other shown scan's."""
        ref = self.reference()
        return ([ref] if ref is not None else []) + self.visible_gaps()

    def current_section(self):
        from cloudet.registration.face_gap import point_section

        if self.face is None:
            return None
        return point_section(self.face, self.drawn_gaps(), along=self.along, at_mm=self.at_mm, band_mm=self.band_mm,
                             smooth_mm=self.smooth_mm)

    def _draw_proj(self) -> None:
        import pyqtgraph as pg
        from PySide6.QtCore import QRectF

        plot = self.proj_plot
        if plot is None:
            return
        plot.clear()
        f = self.face
        if f is None:
            return
        i, j, b = f.bins_i, f.bins_j, f.bin_mm
        ni, nj = i.max() - i.min() + 1, j.max() - j.min() + 1
        rect = QRectF(i.min() * b, j.min() * b, ni * b, nj * b)

        def image(mask, colour, alpha):
            rgba = np.zeros((ni, nj, 4), dtype=np.uint8)
            c = QColor(colour)
            rgba[i[mask] - i.min(), j[mask] - j.min()] = (c.red(), c.green(), c.blue(), int(255 * alpha))
            img = pg.ImageItem(rgba, axisOrder="col-major")  # [u, v]: u right, v up
            img.setRect(rect)
            plot.addItem(img)
            return img

        self._proj_items = [image(np.ones(len(i), dtype=bool), "#d9d9d9", 1.0)]
        for g in self.visible_gaps():
            self._proj_items.append(image(g.has, self.colour(g.scan), 0.35))
        band = pg.LinearRegionItem(values=(self.at_mm - self.band_mm, self.at_mm + self.band_mm),
                                   orientation="horizontal" if self.along == "u" else "vertical", movable=False,
                                   brush=pg.mkBrush(0, 0, 0, 60), pen=pg.mkPen((0, 0, 0, 160), width=1))
        plot.addItem(band)
        plot.addItem(pg.InfiniteLine(pos=self.at_mm, angle=0 if self.along == "u" else 90, pen=pg.mkPen("k", width=1)))
        plot.addItem(pg.ScatterPlotItem([0.0], [0.0], symbol="+", size=12, pen=pg.mkPen("k", width=1.5)))
        grid = pg.GridItem(textPen=None)
        grid.setTickSpacing(x=[50.0, 5.0], y=[50.0, 5.0])
        grid.setPen(pg.mkPen((0, 0, 0, 40)))
        plot.addItem(grid)
        plot.setRange(xRange=(i.min() * b - 10, (i.max() + 1) * b + 10), yRange=(j.min() * b - 10, (j.max() + 1) * b + 10),
                      padding=0)

    def _draw_section(self) -> None:
        """Every scan's points within ±band of the line: along it (mm) against their height from P
        (µm, + nearer), in the scan's colour, with each scan's moving median as a line."""
        import pyqtgraph as pg

        from cloudet.registration.face_gap import height_range, thin

        plot = self.section_plot
        if plot is None:
            return
        plot.clear()
        sec = self.current_section()
        if sec is None:
            plot.setTitle("")
            return
        row = self.along == "u"
        for g in self.drawn_gaps():
            ss, hh = sec.points.get(g.scan, (np.zeros(0), np.zeros(0)))
            if not len(ss):
                continue
            k = thin(len(ss), SECTION_DRAWN, g.scan)
            c = pg.mkColor(self.colour(g.scan))
            dots = pg.mkColor(self.colour(g.scan))
            dots.setAlpha(70)
            x, y = (ss[k], hh[k]) if row else (hh[k], ss[k])
            plot.addItem(pg.ScatterPlotItem(x, y, size=2.5, pen=None, brush=dots, pxMode=True))
            gs, gm = sec.smooth[g.scan]
            plot.plot(*((gs, gm) if row else (gm, gs)), pen=pg.mkPen(c, width=2.5), connect="finite")
        where = f"line v = {sec.at_mm:.1f} mm" if row else f"line u = {sec.at_mm:.1f} mm"
        plot.setTitle(f"every scan's points within ±{sec.band_mm:g} mm of the {where}; "
                      f"lines: moving median over {sec.smooth_mm:g} mm of the same points", size="9pt")
        what = "height from the plane (µm, " + ("↑ nearer)" if row else "→ nearer)")
        hr = height_range(sec)  # a few stray points do not squash the rest
        if row:
            plot.setLabel("left", what)
            plot.setLabel("bottom", "u (mm)")
            if hr is not None:
                plot.setYRange(*hr, padding=0)
        else:
            plot.setLabel("bottom", what)
            plot.setLabel("left", "v (mm)")
            if hr is not None:
                plot.setXRange(*hr, padding=0)

    def _fill_legend(self) -> None:
        from cloudet.registration.face_gap import legend_rows

        f = self.face
        if f is None or self.legend_label is None:
            if self.legend_label is not None:
                self.legend_label.setText("")
            return
        parts = []
        for sid, text, warn in legend_rows(f, self.drawn_gaps()):
            c = self.colour(sid)
            t = text.replace(f"{sid}: ", "", 1) if sid != f.scan else text.replace(f"{sid} ", "", 1)
            t = f"<span style='color:#b45309'>{t}</span>" if warn else t
            parts.append(f"<span style='color:{c}; font-size:16px'>■</span> <b>{sid}</b> {t}")
        for s in self.shown():
            if s != f.scan and s not in self.registered():
                parts.append(f"<span style='color:{self.colour(s)}; font-size:16px'>■</span> <b>{s}</b> "
                             "<span style='color:#b45309'>not registered: left out</span>")
        self.legend_label.setText(" &nbsp;&nbsp; ".join(parts))

    def _draw_zoom(self) -> None:
        """The zoomed points: every scan's points on the face (S's included) at (u, v, k × h) in its
        colour (at most SHOWN_POINTS per scan; the counts are written), optionally each bin's median as
        a square; the face's grid at height 0, the section's line, a µm ruler, a large ×k."""
        import pyvista as pv

        from cloudet.registration.face_gap import SHOWN_POINTS, thin

        z = self.zoom
        if z is None:
            return
        f = self.face
        drawn = self.drawn_gaps()
        key = (id(f), tuple((id(g), self.colour(g.scan)) for g in drawn), self.k, self.along, self.at_mm,
               self.show_bins, float(self.win.settings.view.base_point_size))
        if key == self._zoom_drawn:
            return
        self._zoom_drawn = key
        z.clear()
        z.add_text(f"×{self.k}", position="upper_right", font_size=28, color="black", name="k")
        if f is None:
            z.render()
            return
        b, k = f.bin_mm, self.k
        counts = []
        for g in drawn:
            if not len(g.uvh):
                continue
            q = thin(len(g.uvh), SHOWN_POINTS, g.scan)
            P = np.c_[g.uvh[q, 0], g.uvh[q, 1], g.uvh[q, 2] * k]
            z.add_points(P, color=self.colour(g.scan), name=f"p_{g.scan}", point_size=2.0,
                         render_points_as_spheres=False, lighting=False)
            counts.append(f"{g.scan}: {len(q):,}" + (f" of {len(g.uvh):,}" if len(q) < len(g.uvh) else "") + " points")
            if self.show_bins:
                m = np.isfinite(g.h)
                if m.any():
                    cu, cv = (f.bins_i[m] + 0.5) * b, (f.bins_j[m] + 0.5) * b
                    z.add_mesh(_squares(cu, cv, g.h[m] * k, b * 0.9), color=self.colour(g.scan), name=f"s_{g.scan}",
                               show_edges=False, lighting=False, opacity=0.5)
        if counts:
            z.add_text("\n".join(counts), position="lower_left", font_size=8, color="#444444", name="counts")
        lo_u, hi_u = f.bins_i.min() * b, (f.bins_i.max() + 1) * b
        lo_v, hi_v = f.bins_j.min() * b, (f.bins_j.max() + 1) * b
        grid = []
        for u in np.arange(np.floor(lo_u / 50) * 50, hi_u + 1, 50):
            grid.append(((u, lo_v, 0), (u, hi_v, 0)))
        for v in np.arange(np.floor(lo_v / 50) * 50, hi_v + 1, 50):
            grid.append(((lo_u, v, 0), (hi_u, v, 0)))
        if grid:
            P = np.asarray(grid, dtype=np.float64).reshape(-1, 3)
            lines = pv.PolyData(P)
            lines.lines = np.hstack([[2, 2 * q, 2 * q + 1] for q in range(len(grid))])
            z.add_mesh(lines, color="#bbbbbb", line_width=1, name="grid")
        a, e = self._line_ends()
        z.add_mesh(pv.Line((a[0], a[1], 0), (e[0], e[1], 0)), color="black", line_width=4, name="line")
        # the ruler: a round number of µm about a fifth of the face's size on screen
        span = max(hi_u - lo_u, hi_v - lo_v)
        want_um = span / 5.0 / k * 1e3
        ruler = float(min((1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000), key=lambda r: abs(np.log(r / want_um))))
        x0, y0 = lo_u - 0.06 * span, lo_v
        z.add_mesh(pv.Line((x0, y0, 0), (x0, y0, ruler * 1e-3 * k)), color="black", line_width=5, name="ruler")
        z.add_point_labels([(x0, y0, ruler * 1e-3 * k)], [f"{ruler:g} µm"], font_size=11, shape=None,
                           show_points=False, name="ruler_label", always_visible=True)
        if not self._zoom_camera_set:  # low along the face from its lower edge: heights up, layers one above another
            c = np.array([(lo_u + hi_u) / 2, (lo_v + hi_v) / 2, 0.0])
            d = span * 1.3
            look = np.array([0.0, -np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
            z.camera.focal_point = tuple(c)
            z.camera.position = tuple(c + d * look)
            z.camera.up = (0.0, 0.0, 1.0)
            self._zoom_camera_set = True
            self._zoom_refit = True
        if self._zoom_refit:  # fit the face and most heights (a few stray points do not count)
            hz = [g.uvh[:, 2] for g in drawn if len(g.uvh)]
            lo_h, hi_h = (np.quantile(np.concatenate(hz), [0.002, 0.998]) * k) if hz else (0.0, 0.0)
            z.reset_camera(bounds=(lo_u, hi_u, lo_v, hi_v, min(lo_h, 0.0), max(hi_h, 0.0)))
            self._zoom_refit = False
        z.render()


def _squares(u, v, h, size):
    import pyvista as pv

    s = size / 2.0
    n = len(u)
    corners = np.stack([np.c_[u - s, v - s, h], np.c_[u + s, v - s, h], np.c_[u + s, v + s, h], np.c_[u - s, v + s, h]],
                       axis=1).reshape(-1, 3)
    faces = np.hstack([np.full((n, 1), 4), np.arange(4 * n).reshape(n, 4)]).ravel()
    return pv.PolyData(corners, faces)


def _outline(f) -> np.ndarray:
    """The face's range: edges between range bins and bins outside, as (k, 2, 2) u, v segments."""
    occupied = set(zip(f.bins_i.tolist(), f.bins_j.tolist()))
    b = f.bin_mm
    segs = []
    for i, j in occupied:
        if (i - 1, j) not in occupied:
            segs.append(((i * b, j * b), (i * b, (j + 1) * b)))
        if (i + 1, j) not in occupied:
            segs.append((((i + 1) * b, j * b), ((i + 1) * b, (j + 1) * b)))
        if (i, j - 1) not in occupied:
            segs.append(((i * b, j * b), ((i + 1) * b, j * b)))
        if (i, j + 1) not in occupied:
            segs.append(((i * b, (j + 1) * b), ((i + 1) * b, (j + 1) * b)))
    return np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2)
