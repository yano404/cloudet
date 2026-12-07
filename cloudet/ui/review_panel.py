"""Register: the result of the registration seen.

* The Browser, in Register, is a list of the project's scans (check, colour, name, position 1σ):
  the checked ones are drawn in the main 3D view in the registered frame (each scan's T applied; no
  open scan as reference, no FRAME); before an adjustment, as exported (said so; no Pick).
* P on the main view finds the shown points on the view ray, front to back, one candidate per
  surface (the scans on one surface are one candidate); < > steps to another surface. The surface's
  scan with most points seeds the picks: Mark's pick on its source points, then every other checked,
  registered scan's own pick of the face (:mod:`cloudet.registration.face_gap`, off the UI thread).
  Every scan alike (v2.6): P is their common plane, each scan is compared with the median of the
  others. P again on the same face (any scan's point) moves the section only.
* The Review dock (bottom), one quantity throughout: each point's height from the face's plane P.
  The pick's row; the zoomed 3D view (parallel projection, the normal always up on the screen, turned
  about it and looking down 0–30°; every scan's points at (u, v, k × h), the scan chosen in the legend
  strong and the others faint; "×k" the heights' magnification; the "height grid"); the
  2D map, twice its sections down and across (u and v at one scale; the spread between the scans per
  bin, or the chosen scan's d, with a colour scale; the cross: a click puts it there, ▲ ▼ ◀ ▶ move it);
  both sections always (every scan's points within ±band of the line, with a moving median per scan);
  the legend in the free corner (one row per scan that sees the face: its d, bins, 1σ; its one-to-one
  gaps on hovering; the others counted).

This is no edit state: the panel holds it and calls no ProjectModel command. The main view's part is
drawn by the window's view listener (:meth:`sync_review_view`), which runs last and, while Register
is current, hides every other actor (and shows them again when Register is left).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFrame,
    QSplitter,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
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

WS = ("register", "measure")  # the workspaces that show every checked scan registered and pick faces on them
PREFIX = "rv_"
SUSPECT_MAD_UM = 40.0  # a face with a larger spread about its plane is marked suspect
FOCUS_HALF_MM = 80.0  # a Registration row's marker: the camera takes in this much around it
_COLOUR_WORDS = {"#ea580c": "orange", "#c026d3": "purple", "#0f766e": "green"}
SECTION_DRAWN = 20_000  # the section draws at most this many points per scan (its moving median uses all)
ZOOM_ELEVATION = (0.0, 30.0)  # the zoomed view looks down on the face within these angles (degrees)
ZOOM_START_ELEVATION = 12.0
MAP_SHARE = (2, 1)  # the 2D map against its sections, down and across (u and v stay shared)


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



def _thin_ticks(plot, px: float = 46.0) -> None:
    """The bottom axis's labels at a round step leaving about ``px`` pixels for each (pyqtgraph's own choice
    crowds four-digit labels on a narrow plot)."""
    vb = plot.getViewBox()
    (x0, x1), _ = vb.viewRange()
    w = float(vb.width())
    if w <= 0 or not np.isfinite(x1 - x0) or x1 <= x0:
        return
    raw = (x1 - x0) / max(2.0, w / px)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1.0, 2.0, 5.0, 10.0) if m * mag >= raw)
    plot.getAxis("bottom").setTickSpacing(major=step, minor=step / 2)

# The rows of controls above the views: the smaller text only; the controls keep the platform's own height
# and padding (fixed heights and padding cut their text on a Mac); the rows sit 1 px apart.
_LOW_ROW = "QComboBox, QCheckBox, QLabel, QPushButton, QDoubleSpinBox { font-size: 11px; }"


class _Splitter(QSplitter):
    """A splitter with the docks' grab (7 px, thin to the eye); ``partner``: another splitter kept at the same
    sizes (dragged, or set by setSizes)."""

    partner = None
    leads = False  # on a resize, the leading one of two partners sets the sizes, the other follows

    def __init__(self, orientation, linked: bool = False):
        super().__init__(orientation)
        from cloudet.ui.widgets import SEPARATOR_PX, SPLITTER_STYLE

        self.setHandleWidth(SEPARATOR_PX)
        self.setChildrenCollapsible(False)
        self.setStyleSheet(SPLITTER_STYLE)
        if linked:
            self.splitterMoved.connect(lambda *_: self._sync())

    def setSizes(self, sizes) -> None:  # noqa: N802 (Qt's name)
        super().setSizes(sizes)
        self._sync()

    def _sync(self) -> None:
        p = self.partner
        if p is not None and p.sizes() != self.sizes():
            QSplitter.setSizes(p, self.sizes())

    def resizeEvent(self, ev) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        p = self.partner
        if p is None:
            return
        if self.leads:
            self._sync()
        elif p.sizes() != self.sizes() and sum(p.sizes()) == sum(self.sizes()):
            QSplitter.setSizes(self, p.sizes())


def _splitter(orientation, linked: bool = False) -> _Splitter:
    return _Splitter(orientation, linked)


def _surfaces(cands: list[dict], same_mm: float = 3.0) -> list[dict]:
    """The candidates on the view ray, one per surface: by depth, those within ``same_mm`` of the one
    before are the same surface; it is seeded by the scan with most points there (``scans``: all of them)."""
    out: list[dict] = []
    for c in sorted(cands, key=lambda c: c["depth_mm"]):
        if out and c["depth_mm"] - out[-1]["_last"] <= same_mm:
            top = out[-1]
            top["scans"].append(c["scan"])
            top["_last"] = c["depth_mm"]
            if c["n_points"] > top["n_points"]:
                top.update(scan=c["scan"], seed=c["seed"], depth_mm=c["depth_mm"], n_points=c["n_points"])
            continue
        out.append({**c, "scans": [c["scan"]], "_last": c["depth_mm"]})
    for c in out:
        c.pop("_last")
    return out


class ReviewPanel:
    """Register's scan list, view, Pick and Review dock."""

    scan_list = None
    stale_label = None
    pick_label = None
    legend_list = None
    vsection_plot = None
    _restore_camera = None
    zoom = None  # the second 3D view (pyvistaqt)
    proj_plot = None
    map_combo = None
    _proj_bar = None  # the 2D map's colour scale
    section_plot = None
    last_info = None  # the last computation's info (what was read, how, how long)

    def __init__(self, win):
        self.win = win
        self.checked: set[str] = set()
        self.colours: dict[str, str] = {}
        self.k = 100
        self.cross_u = 0.0  # the cross on the face (mm): the vertical section's line is at u = cross_u,
        self.cross_v = 0.0  # the horizontal section's at v = cross_v
        self.focus = None  # the scan chosen in the legend: drawn strong (the others faint), its d on the 2D map
        self.map_mode = "scans"  # the 2D map: "scans" (where each scan's points are) or "gaps" (spread, or d)
        self.map_drawn: tuple = ()  # what the 2D map draws now (for tests): ("scans", {scan: bins}) / ("gaps", None | scan)
        self.show_planes = True  # the zoomed view: planes parallel to P at round heights
        self.plane_step_um = None  # their spacing (None: chosen from the heights and k)
        self.band_mm = 1.0
        self.smooth_mm = 5.0
        self.show_bins = False  # the zoomed view: also each bin's median as a square
        self.face = None  # the face (v2.6: every scan alike, P their common plane)
        self.gaps: dict = {}  # scan → Gap: its heights and its gaps to the other scans
        self.candidates: list[dict] = []
        self.cand_i = 0
        self.pick = None  # (world point, view_dir, view_up) of the last pick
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
        self._focus = None  # a Registration row shown in the main view (show_focus), or None
        self._focus_camera = None  # the camera before it, given back when the row is let go
        self._focus_fit = False
        self._pick_source = None  # "P" / "cycle" (Measure: the face goes to the Faces tab) / "show" (a face shown)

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
        t.itemChanged.connect(lambda item, col: self.win.guard(lambda: self._item_changed(item, col), busy=False))
        t.itemClicked.connect(lambda item, col: self.win.guard(lambda: self._item_clicked(item, col), busy=False))
        t.setVisible(False)
        layout.addWidget(t, 1)
        self.scan_list = t

    def registered(self) -> dict:
        """The scans' poses (exported → common frame); a lone scan without a registration: its own frame."""
        T = self.win.scans_panel.ms_transforms or {}
        if not T and self.win.project_root is not None:
            from cloudet.registration.propagate import lone_scan

            lone = lone_scan(self.win.project_root)
            if lone is not None:
                return {lone: np.eye(4)}
        return T

    def left_out(self) -> set[str]:
        """Scans the last adjustment left out (their positions are not determined by it)."""
        return set((self.win.registration_doc or {}).get("excluded_scans") or [])

    def colour(self, sid: str) -> str:
        from cloudet.registration.face_gap import default_colour

        if sid not in self.colours:
            self.colours[sid] = default_colour(sid, self.win.scans_panel.project_scan_ids())
        return self.colours[sid]

    def cloud_colour(self, sid: str) -> str:
        """The colour the scan's cloud is drawn in: its own (the list's), or grey in Measure coloured by plane
        (the planes' colours stand out; D96)."""
        from cloudet.ui.faces_panel import CLOUD_GREY, COLOUR_PLANES

        fp = self.win.faces_panel
        if self.win.workspace == "measure" and fp.colour_mode() == COLOUR_PLANES:
            return CLOUD_GREY
        return self.colour(sid)

    def _check_project(self) -> None:
        """Another project: nothing of the last one is kept (checks, pick, face, crops)."""
        root = self.win.project_root
        if root == self._root:
            return
        self._root = root
        self.checked, self.colours, self._started = set(), {}, False
        self.face, self.gaps, self.candidates, self.cand_i, self.pick = None, {}, [], 0, None
        self.face, self.gaps, self.focus = None, {}, None
        self._cand_camera, self.message, self._drawn, self._fitted = None, "", None, False
        self._focus = self._focus_camera = None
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
        ids = self.win.scans_panel.project_scan_ids()
        if not self._started and self.win.open_scan in ids:
            self.checked.add(self.win.open_scan)  # the first time: the open scan
            self._started = True
        self.checked &= set(ids)
        doc = self.win.registration_doc or {}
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
                left = sid in (doc.get("excluded_scans") or [])
                item.setText(3, "left out (no position)" if left else "not registered")
                item.setToolTip(3, "The last adjustment left this scan out: the observations it used do not "
                                   "determine its position. It is not compared." if left else "")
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
        self.win.view_inputs_changed()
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
            self.win.view_inputs_changed()
            self._show()

    # ================================================================== workspace

    def active(self) -> bool:
        return self.win.workspace in WS

    def on_workspace(self, workspace: str) -> None:
        """Register shows its scan list instead of Mark's pick and group controls (§4.4)."""
        gp = self.win.groups_panel
        reg = workspace in WS
        # Register: the scan list only; Measure: its own pick row over the Groups/Scans tabs (Mark's cards hidden)
        for w in (getattr(gp, "pick_card", None), getattr(gp, "depth_card", None)):
            if w is not None:  # Measure: one row in its Browser part instead (FacesPanel.pick_row)
                w.setVisible(workspace not in ("register", "measure"))
        for w in (getattr(gp, "group_list_box", None), getattr(self.win.workspace_panel, "ws_hint", None)):
            if w is not None:
                w.setVisible(not reg)
        gp.show_measure_pick(workspace == "measure")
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
            self._focus = self._focus_camera = None  # a Registration row's view ends with Register
            self._restore_camera = self._camera
            self._camera = None
        self.win.view_inputs_changed()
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
        self._set_face(None, {})
        self._pose = None
        if self.pick is not None and self.active():
            self._queue_compute()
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
        ids = self.win.scans_panel.project_scan_ids()
        return [s for s in ids if s in self.checked]

    # ------------------------------------------------------------------ a Registration row in the view

    def show_focus(self, spec: dict | None) -> None:
        """Show where a Registration row is (v2.3 B): only its scans, its points marked and joined, the
        camera on them; ``None`` gives back the scans checked and the camera as they were. ``spec``: see
        :meth:`RegistrationPanel.focus_of_selection`."""
        if spec is None or not self.active():
            if self._focus is None:
                return
            self._focus, self._drawn = None, None
            self.win.view_inputs_changed()
            if self._focus_camera is not None and self.win.plotter is not None:
                cam = self.win.plotter.camera
                cam.position, cam.focal_point, cam.up = self._focus_camera
                self.win.plotter.render()
            self._focus_camera = None
            return
        if self._focus is None and self.win.plotter is not None:
            cam = self.win.plotter.camera
            self._focus_camera = (cam.position, cam.focal_point, cam.up)
        T = self.registered()
        spec = dict(spec, scans=[s for s in spec.get("scans", []) if not T or s in T])
        for sid in spec["scans"]:
            self.win.scans_panel.preload_overlay(sid)
        self._focus, self._focus_fit, self._drawn = spec, True, None
        self.win.view_inputs_changed()

    def _focus_bounds(self, spec) -> tuple | None:
        """What the camera takes in for a focus: the scans, their overlap, or the marked points (±150 mm)."""
        fit = spec.get("fit")
        pts = [np.asarray(p, dtype=np.float64) for p, _c, _l in spec.get("points", [])]
        if fit == "points" and pts:
            c = np.mean(pts, axis=0)
            lo, hi = c - FOCUS_HALF_MM, c + FOCUS_HALF_MM
            return lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]
        clouds = [self._display(s) for s in spec.get("scans", [])]
        clouds = [P for P in clouds if len(P)]
        if not clouds:
            return None
        P = np.vstack(clouds)
        if fit == "overlap" and len(clouds) == 2:
            from scipy.spatial import cKDTree

            rng = np.random.default_rng(0)
            a, b = (X[rng.choice(len(X), size=min(len(X), 60_000), replace=False)] for X in clouds)
            near_a = cKDTree(b).query(a, distance_upper_bound=15.0)[0] < np.inf
            near_b = cKDTree(a).query(b, distance_upper_bound=15.0)[0] < np.inf
            both = np.vstack([a[near_a], b[near_b]])
            if len(both) >= 20:
                P = both
        lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
        return lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]

    def _draw_focus(self, plotter, drawn: set) -> None:
        import pyvista as pv

        spec = self._focus
        pts = spec.get("points", [])
        for k, (p, colour, label) in enumerate(pts):
            name = f"{PREFIX}focus_pt{k}"
            plotter.add_points(np.asarray(p, dtype=np.float64)[None], name=name, color=colour, point_size=26,
                               render_points_as_spheres=True, reset_camera=False, pickable=False)
            drawn.add(name)
        if pts:
            name = f"{PREFIX}focus_labels"
            plotter.add_point_labels(np.array([p for p, _c, _l in pts], dtype=np.float64), [l for _p, _c, l in pts],
                                     name=name, font_size=11, point_size=1, shape_opacity=0.6,
                                     always_visible=True, reset_camera=False)
            drawn.add(name)
        for k, (a, b) in enumerate(spec.get("lines", [])):
            name = f"{PREFIX}focus_line{k}"
            plotter.add_mesh(pv.Line(np.asarray(a, float), np.asarray(b, float)), name=name, color="black",
                             line_width=3, reset_camera=False, pickable=False)
            drawn.add(name)
        name = f"{PREFIX}focus_note"
        marks = " · ".join(f"{label} ({_COLOUR_WORDS.get(c, c)})" for _p, c, label in pts)
        if len(pts) == 2:
            marks += f", {np.linalg.norm(np.asarray(pts[0][0]) - np.asarray(pts[1][0])) * 1e3:.0f} µm apart"
        plotter.add_text(f"Registration: {spec.get('label', '')}" + (f" — {marks}" if marks else "")
                         + " (select nothing to go back)", position="lower_left", font_size=9, color="#333333", name=name)
        drawn.add(name)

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
        keep = ("rd_", "faces_layer") if self.win.workspace == "measure" else ()  # Measure: entities, the selected face
        for name, actor in list(plotter.actors.items()):
            if str(name).startswith(PREFIX) or str(name).startswith(keep or (PREFIX,)) or not hasattr(actor, "GetVisibility"):
                continue
            if actor.GetVisibility():
                actor.SetVisibility(False)
                self._hidden.append(actor)
        T = self.registered()
        focus = self._focus
        shown = focus["scans"] if focus is not None else self.shown()
        if self.win.faces_panel.solo():  # V in Measure: only the selected face (the faces layer)
            shown = []
        f = self.face if focus is None else None
        cloud_colour = self.cloud_colour
        key = (tuple(shown), tuple(cloud_colour(s) for s in shown), id(T), float(self.win.settings.view.base_point_size),
               id(f), self.cross_u, self.cross_v, self.message, id(focus))
        if key == self._drawn:
            return
        self._drawn = key
        import pyvista as pv

        drawn = set()
        for sid in shown:
            name = f"{PREFIX}scan_{sid}"
            if T and sid not in T:
                if sid in self.left_out():
                    continue  # no position in this registration: not drawn, not compared
                # otherwise shown as exported: it is "not registered" (in the list)
            pts = self._display(sid)
            if not len(pts):  # no display points (its cloud is not found): nothing to draw
                continue
            plotter.add_points(pts, name=name, color=cloud_colour(sid),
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
            for along in ("u", "v"):  # the cross
                a, b = self._line_ends(along)
                plotter.add_mesh(pv.Line(f.to_world(*a, 0.5), f.to_world(*b, 0.5)), name=f"{PREFIX}line_{along}",
                                 color="black", line_width=3, reset_camera=False, pickable=False)
                drawn.add(f"{PREFIX}line_{along}")
        if focus is not None:
            self._draw_focus(plotter, drawn)
        for name in [n for n in plotter.actors if str(n).startswith(PREFIX) and n not in drawn]:
            plotter.remove_actor(name, render=False)
        if focus is not None:
            if self._focus_fit:
                self._focus_fit = False
                bounds = self._focus_bounds(focus)
                if bounds is not None:
                    plotter.reset_camera(bounds=bounds)
            return
        if shown and not self._fitted:
            P = np.vstack([self._display(s) for s in shown])
            if len(P):  # (scans without a cloud have no display points)
                lo, hi = P.min(axis=0), P.max(axis=0)
                plotter.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
                self._fitted = True

    def _line_ends(self, along: str):
        """The ends (u, v) of the cross's line along u (the horizontal one, at v = cross_v) or along v."""
        from cloudet.registration.face_gap import line_extent

        c = self.cross_v if along == "u" else self.cross_u
        e0, e1 = line_extent(self.face, along, c)
        return ((e0, c), (e1, c)) if along == "u" else ((c, e0), (c, e1))

    def _through(self, f, x) -> tuple[float, float]:
        """The cross's place (u, v) through x on face f."""
        r = np.asarray(x, dtype=np.float64) - f.origin
        return float(r @ f.u), float(r @ f.v)

    # ================================================================== Pick (§4.2)

    def pick_at(self, world) -> None:
        """P on the main view: the candidates along the view ray, the frontmost chosen."""
        if not self.registered():
            raise UserError("before registration: Adjust first to pick and review")
        from cloudet.core.neighbors import depth_layers_along_ray

        origin, direction = self.win.groups_panel.camera_ray_through(np.asarray(world, dtype=np.float64))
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
        cands = _surfaces(cands)  # one candidate per surface on the ray, not per scan (every scan alike)
        self._pick_source = "P"
        cam = self.win.plotter.camera
        view_dir = np.asarray(cam.focal_point, dtype=np.float64) - np.asarray(cam.position, dtype=np.float64)
        first = 0
        f = self.face
        if f is not None:  # P again on the face: its candidate there (the section moves; F stays)
            on = [k for k, c in enumerate(cands) if f.holds(c["seed"])]
            first = on[0] if on else 0
        self.candidates, self.cand_i = cands, first
        self._cand_camera = (view_dir / np.linalg.norm(view_dir), np.asarray(cam.up, dtype=np.float64))
        self._take()

    def show_face_at(self, x, normal, scan: str) -> None:
        """A face named in Measure shown here: picked on ``scan`` at ``x`` (registered), seen along ``normal``
        (the main camera is not moved); it makes no new face in the Faces tab."""
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.asarray(x, dtype=np.float64)
        self.candidates = [{"scan": scan, "seed": x, "depth_mm": 0.0, "n_points": 1, "scans": [scan]}]
        self.cand_i = 0
        self._cand_camera = (-n, up)
        self.pick = (x, -n, up)
        self._set_face(None, {})
        self._pick_source = "show"
        self.compute()

    def cycle(self, delta: int) -> None:
        """< >: the next surface on the view ray (the scans on one surface are one candidate)."""
        if not self.candidates:
            raise UserError("press P on the view first")
        i = int(np.clip(self.cand_i + delta, 0, len(self.candidates) - 1))
        if i == self.cand_i:
            raise UserError(f"already at the {'nearest' if delta < 0 else 'farthest'} candidate "
                            f"({len(self.candidates)})")
        self.cand_i = i
        self._pick_source = "cycle"
        self._take()

    def _take(self) -> None:
        """The chosen candidate: the section moved on the face, or a new face seen from the camera
        the candidates were found with."""
        view_dir, view_up = self._cand_camera
        c = self.candidates[self.cand_i]
        x = c["seed"]
        f = self.face
        if f is not None and f.holds(x):  # the same face (whichever scan's point): move the section only
            self.pick = (x, f.camera[0], f.camera[1])
            self.cross_u, self.cross_v = self._through(f, x)
            self.message = ""
            self._show()
            source, self._pick_source = self._pick_source, None
            if source == "P" and self.win.workspace == "measure":  # Measure: P on it is a pick all the same (review 4)
                self.win.faces_panel.face_picked(replace=False)
            return
        self.pick = (x, view_dir, view_up)
        self._set_face(None, {})
        self.compute()

    def present_face(self, face, gaps: dict):
        """Show an already computed face and put the sections through its seed."""
        self._zoom_camera_set = False
        self._set_face(face, gaps)
        self.cross_u, self.cross_v = self._through(face, face.seed)
        self._show()

    def _set_face(self, face, gaps: dict) -> None:
        """The face and every scan's gaps (computed)."""
        self.face, self.gaps = face, dict(gaps)

    def _queue_compute(self) -> None:
        if not self._recompute_queued:
            self._recompute_queued = True
            QTimer.singleShot(0, self.win, self._run_queued)

    def _run_queued(self) -> None:
        self._recompute_queued = False
        if self.win.closed or not self.active():
            return
        if self.win.pumping:
            self._recompute_queued = True
            QTimer.singleShot(50, self.win, self._run_queued)
            return
        self.win.guard(self.compute, busy=False)

    def compute(self) -> None:
        """The face (when not yet made) and the gaps of the shown scans missing (off the UI thread)."""
        from cloudet.registration.face_gap import CropCache, face_gap_project

        if self.pick is None or not self.candidates:
            return
        x, vd, up = self.pick
        S = self.face.scan if self.face is not None else self.candidates[self.cand_i]["scan"]  # the seed's scan
        if S not in self.registered():
            raise UserError(f"{S} is not registered: it cannot be picked")
        others = [s for s in self.shown() if s != S and s in self.registered()]
        gone = self.face is not None and any(s not in others for s in self.face.regions)  # its pick widens the range
        if self.face is not None and not gone and all(s in self.gaps for s in [S, *others]):
            self._show()
            return
        if self._cache is None:
            self._cache = CropCache()
        root, cache, face, gaps = Path(self.win.project_root), self._cache, self.face, dict(self.gaps)
        display = {s: self._display(s) for s in others}  # which clouds to read: those whose shown points see F
        self.message = f"reading around the pick and comparing {S} with {', '.join(others) or 'no other scan'} ..."
        self._show_band()
        self.win.status(self.message)
        import time

        t_start = time.perf_counter()
        step = {"text": ""}

        def told(text: str) -> None:  # from the worker thread: only a str is set
            step["text"] = f"{S}: {text}"

        try:
            face, new, info = self.win.compute_with_pump(
                lambda: face_gap_project(root, S, x, vd, up, others, cache=cache, face=face, gaps=gaps, display=display,
                                         progress=told),
                progress=lambda: step["text"])
        except ValueError as e:
            self._set_face(None, {})
            self.message = str(e)
            self._show()
            raise UserError(str(e)) from e
        except BaseException:
            self.message = "the comparison failed (see the error)"
            self._show()
            raise
        fresh = self.face is None
        if fresh:  # a new face: the cross through the pick
            self.cross_u, self.cross_v = self._through(face, face.seed)
            self._zoom_camera_set = False
            self.focus = None
        self._set_face(face, new)  # every gap is the new face's (the range or P may have changed)
        self.message = ("the face goes beyond the range read (only a part is used)" if face.beyond else "")
        self.last_info = info
        skipped = [s for s, n in info.get("screen", {}).items() if s not in info.get("read", {})]
        secs = time.perf_counter() - t_start  # elapsed (the steps partly run side by side)
        regions, refused = info.get("regions", {}), info.get("refused", {})
        self.win.status(f"face: {len(face.bins_i):,} bins, the picks of {', '.join(regions) or S}"
                         + f"; {secs:.1f} s; read "
                         + (", ".join(f"{s} ({v})" for s, v in info.get("read", {}).items()) or "nothing")
                         + ("; own pick not used: " + "; ".join(f"{s}: {why}" for s, why in refused.items())
                            if refused else "")
                         + (f"; not read (their shown points miss the face): {', '.join(skipped)}" if skipped else "")
                         + f"; {info['crop_points']:,} points held ({info['crop_bytes'] / 1e6:.0f} MB)")
        self._queue_blocks(root, [s for s, v in info.get("read", {}).items() if v == "file"])
        self._show()
        source, self._pick_source = self._pick_source, None
        if fresh and source in ("P", "cycle") and self.win.workspace == "measure":
            self.win.faces_panel.face_picked(replace=source == "cycle")  # as Mark's P makes (< > replace) a group

    # ------------------------------------------------------------------ block caches (one build at a time)

    def _queue_blocks(self, root: Path, scans) -> None:
        """Scans read through their whole cloud: build their block caches in the background, one at
        a time, so the next pick reads only the blocks it needs."""
        from cloudet.registration.scans import scan_cloud_path

        for s in scans:
            try:
                job = (root, s, scan_cloud_path(root, s))
            except (KeyError, OSError):
                continue
            running = self._blocks_worker.job if self._blocks_worker is not None else None
            if job in self._blocks_failed and self._blocks_failed[job] == _stat(job[2]):
                continue  # it failed on this very cloud: not again until the cloud changes
            if job != running and job not in self._blocks_queue:
                self._blocks_queue.append(job)
        self._start_blocks()

    def _start_blocks(self) -> None:
        if self._blocks_worker is not None or not self._blocks_queue or self.win.closed:
            return
        job = self._blocks_queue.pop(0)
        worker = _BlocksWorker(job, parent=self.win)
        worker.built.connect(self._on_blocks_built)
        worker.finished.connect(worker.deleteLater)
        self._blocks_worker = worker
        self.win.status(f"{job[1]}: building its block cache in the background (picks read faster after) ...")
        worker.start()

    def _on_blocks_built(self, job, error: str) -> None:
        self._blocks_worker = None
        if error and error != "stopped":
            self._blocks_failed[job] = _stat(job[2])
            self.win.status(f"{job[1]}: block cache not built: {error}")
        elif not error:
            self.win.status(f"{job[1]}: block cache built")
        self._start_blocks()

    # ================================================================== dock (§4.3)

    def build_dock(self) -> None:
        dock = QDockWidget("Review", self.win)
        dock.setObjectName("dockReview")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        dock.setWidget(self.build_body())
        self.win.addDockWidget(Qt.BottomDockWidgetArea, dock)
        dock.dockLocationChanged.connect(self._placed)
        self.win.review_dock = dock
        dock.setVisible(False)
        self._show()

    def build_body(self) -> QWidget:
        """The Review's display (the pick's row, the zoomed view, the 2D map, its two sections, the legend) as one
        widget: the old window puts it in its dock (:meth:`build_dock`); the new window under its 3D view
        (:mod:`cloudet.app2.review_part`)."""
        import pyqtgraph as pg

        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(4, 2, 4, 2)
        outer.setSpacing(1)
        outer.addWidget(self._build_pick_row())
        # the zoomed view | the 2D map, its two sections and the legend: dragged apart at the splitters
        self.body_split = _splitter(Qt.Horizontal)
        left = QWidget()
        left.setLayout(self._build_zoom_column())
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(1)
        rl.addWidget(self._build_map_controls())
        rl.addWidget(self._build_plots(pg), 1)
        self.body_split.addWidget(left)
        self.body_split.addWidget(right)
        self.body_split.setStretchFactor(0, 2)
        self.body_split.setStretchFactor(1, 3)
        outer.addWidget(self.body_split, 1)
        return w

    def _placed(self, area) -> None:
        """The dock's body laid out for where it is: the zoomed view beside the map under a wide band (Register's
        bottom area), above it in a tall one (Measure's right docks, stage 5)."""
        side = area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea)
        want = Qt.Vertical if side else Qt.Horizontal
        if self.body_split is not None and self.body_split.orientation() != want:
            self.body_split.setOrientation(want)

    def _build_pick_row(self) -> QWidget:
        """The pick's row: the P badge, the depth steps, what was picked, stale (low: small text, tight)."""
        self.pick_row = QWidget()
        self.pick_row.setObjectName("pickRow")
        band = QHBoxLayout(self.pick_row)
        band.setContentsMargins(0, 0, 0, 0)
        band.setSpacing(4)
        badge = QLabel(" P  pick a face ")
        badge.setStyleSheet("border: 1px solid palette(mid); border-radius: 4px; font-weight: 600;")
        badge.setToolTip("Hover the main 3D view and press P on a surface; < > step to the next candidate on the ray")
        band.addWidget(badge)
        self.prev_btn = QPushButton("<")
        self.prev_btn.setObjectName("depthArrow")
        self.prev_btn.clicked.connect(lambda: self.win.guard(lambda: self.cycle(-1), busy=False))
        self.next_btn = QPushButton(">")
        self.next_btn.setObjectName("depthArrow")
        self.next_btn.clicked.connect(lambda: self.win.guard(lambda: self.cycle(+1), busy=False))
        self.depth_label = QLabel("depth — / —")
        band.addWidget(self.prev_btn)
        band.addWidget(self.depth_label)
        band.addWidget(self.next_btn)
        band.addSpacing(12)
        self.pick_label = QLabel("")
        self.pick_label.setTextFormat(Qt.RichText)
        self.pick_label.setMinimumWidth(0)  # the band may be narrow (Register's right docks run the full height)
        self.pick_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        band.addWidget(self.pick_label, 1)
        self.stale_label = QLabel("Registration may be stale")
        self.stale_label.setObjectName("badgeWarn")
        self.stale_label.setVisible(False)
        band.addWidget(self.stale_label)
        self.pick_row.setStyleSheet(_LOW_ROW)
        for b in (self.prev_btn, self.next_btn):
            b.setFixedWidth(28)
        return self.pick_row

    def _build_zoom_column(self) -> QVBoxLayout:
        """The zoomed view and its controls (right-aligned above it, in the smaller text)."""
        from cloudet.registration.face_gap import PLANE_STEPS_UM, ZOOMS
        from cloudet.ui.qt_helpers import make_vtk_view

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(1)
        zh = QHBoxLayout()  # the zoomed view's controls, right-aligned above it, in the smaller text (1a7a920)
        zh.setSpacing(4)
        zh.addStretch(1)
        self.k_combo = QComboBox()
        for k in ZOOMS:
            self.k_combo.addItem(f"×{k}", k)
        self.k_combo.setCurrentIndex(list(ZOOMS).index(100))
        self.k_combo.setToolTip("Heights magnified k times in the zoomed view")
        self.k_combo.currentIndexChanged.connect(lambda _i: self.win.guard(self._k_changed, busy=False))
        zh.addWidget(self.k_combo)
        self.planes_cb = QCheckBox("height grid")
        self.planes_cb.setChecked(self.show_planes)
        self.planes_cb.setToolTip("Thin planes parallel to the face's plane at round heights (0 darker), each "
                                  "labelled in µm: read a scan's height, and its tilt, against them")
        self.planes_cb.toggled.connect(lambda on: self.win.guard(lambda: self._planes_toggled(on), busy=False))
        zh.addWidget(self.planes_cb)
        zh.addSpacing(2)  # "every" belongs to the grid's spacing that follows, not to the check box
        zh.addWidget(QLabel("every"))
        self.step_combo = QComboBox()
        self.step_combo.addItem("auto", None)
        for st in PLANE_STEPS_UM:
            self.step_combo.addItem(f"{st:g} µm", st)
        self.step_combo.setToolTip("The height grid's spacing (auto: from the heights and k)")
        self.step_combo.currentIndexChanged.connect(lambda _i: self.win.guard(self._step_changed, busy=False))
        zh.addWidget(self.step_combo)
        self.bins_cb = QCheckBox("bins")
        self.bins_cb.setToolTip("Also draw each 5 mm bin's median height as a square")
        self.bins_cb.toggled.connect(lambda on: self.win.guard(lambda: self._bins_toggled(on), busy=False))
        zh.addWidget(self.bins_cb)
        self.zoom_controls = QWidget()
        self.zoom_controls.setObjectName("zoomControls")
        self.zoom_controls.setLayout(zh)
        zh.setContentsMargins(0, 0, 0, 0)
        self.zoom_controls.setStyleSheet(_LOW_ROW)
        left.addWidget(self.zoom_controls)
        self.zoom_host = QWidget()
        self.zoom_host_lay = QVBoxLayout(self.zoom_host)
        self.zoom_host_lay.setContentsMargins(0, 0, 0, 0)
        self.zoom = make_vtk_view(self.zoom_host)
        self.zoom.set_background("white")
        self.zoom.setMinimumSize(200, 140)
        self._zoom_style()
        self.zoom_host_lay.addWidget(self.zoom)
        left.addWidget(self.zoom_host, 1)
        return left

    def _build_map_controls(self) -> QWidget:
        """Above the 2D map: what it shows (scans | gaps), the section lines' steps, the band and the
        median's length."""
        self.map_controls = QWidget()
        self.map_controls.setObjectName("mapControls")
        ph = QHBoxLayout(self.map_controls)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.setSpacing(4)
        ph.addWidget(QLabel("map"))
        self.map_combo = QComboBox()
        self.map_combo.addItem("scans", "scans")
        self.map_combo.addItem("gaps", "gaps")
        self.map_combo.setToolTip("scans: where each scan's points are (its pick, or its points on the face), in its "
                                  "colour; gaps: how far the scans lie apart in each bin (max − min), or the chosen "
                                  "scan's gaps to the others")
        self.map_combo.currentIndexChanged.connect(
            lambda _i: self.win.guard(lambda: self.set_map_mode(self.map_combo.currentData()), busy=False))
        ph.addWidget(self.map_combo)
        ph.addStretch(1)
        for text, axis, delta, tip in (("▲", "v", +1, "Move the horizontal line 5 mm up"),
                                       ("▼", "v", -1, "Move the horizontal line 5 mm down"),
                                       ("◀", "u", -1, "Move the vertical line 5 mm left"),
                                       ("▶", "u", +1, "Move the vertical line 5 mm right")):
            b = QPushButton(text)
            b.setFixedWidth(26)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, a=axis, d=delta: self.win.guard(lambda: self.step(a, d), busy=False))
            ph.addWidget(b)
        lab = QLabel("±")
        lab.setToolTip("The sections' band: every scan's points within this distance of their lines")
        ph.addWidget(lab)
        self.band_spin = QDoubleSpinBox()
        self.band_spin.setRange(0.1, 20.0)
        self.band_spin.setSingleStep(0.5)
        self.band_spin.setDecimals(1)
        self.band_spin.setSuffix(" mm")
        self.band_spin.setValue(self.band_mm)
        self.band_spin.setToolTip("The sections show every scan's points within this distance of their lines")
        self.band_spin.valueChanged.connect(lambda v: self.win.guard(lambda: self._band_changed(v), busy=False))
        ph.addWidget(self.band_spin)
        lab = QLabel("median")
        lab.setToolTip("Each scan's line in the sections: the moving median over this length")
        ph.addWidget(lab)
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.5, 100.0)
        self.smooth_spin.setSingleStep(1.0)
        self.smooth_spin.setDecimals(1)
        self.smooth_spin.setSuffix(" mm")
        self.smooth_spin.setValue(self.smooth_mm)
        self.smooth_spin.setToolTip("Each scan's line in the sections: the moving median of its points over this "
                                    "length along the line")
        self.smooth_spin.valueChanged.connect(lambda v: self.win.guard(lambda: self._smooth_changed(v), busy=False))
        ph.addWidget(self.smooth_spin)
        self.map_controls.setStyleSheet(_LOW_ROW)
        for spin in (self.band_spin, self.smooth_spin):  # never narrower than their text: "1.0 mm", "5.0 mm"
            spin.ensurePolished()
            spin.setMinimumWidth(spin.sizeHint().width())
        return self.map_controls

    def _build_plots(self, pg) -> QWidget:
        """The 2D map (the projection), its horizontal and vertical sections (sharing u and v) and the legend,
        at splitters: the map | the vertical section over the horizontal section | the legend, the two rows'
        splitters moving together (the map and the section below it keep one width), and the rows apart (the
        map and the section right of it keep one height)."""
        self.proj_plot = pg.PlotWidget()
        self.proj_plot.setBackground("w")
        self.proj_plot.setAspectLocked(True)  # u and v at one scale (v2.2): the face as it is
        self.proj_plot.setLabel("bottom", "u (mm), right in the view")
        self.proj_plot.setLabel("left", "v (mm), up")
        self.proj_plot.setMinimumSize(160, 110)
        self.proj_plot.scene().sigMouseClicked.connect(
            lambda ev: self.win.guard(lambda: self._proj_clicked(ev), busy=False))
        self.section_plot = pg.PlotWidget()  # horizontal: below the projection, sharing u
        self.section_plot.setBackground("w")
        self.section_plot.showGrid(x=True, y=True, alpha=0.3)
        self.section_plot.setMinimumSize(160, 80)
        self.section_plot.getViewBox().disableAutoRange(pg.ViewBox.XAxis)  # u: the projection's, not its points'
        self.vsection_plot = pg.PlotWidget()  # vertical: right of the projection, sharing v (turned 90°)
        self.vsection_plot.setBackground("w")
        self.vsection_plot.showGrid(x=True, y=True, alpha=0.3)
        self.vsection_plot.setMinimumSize(100, 110)
        self.vsection_plot.getViewBox().disableAutoRange(pg.ViewBox.YAxis)  # v: the projection's
        # The shared axes follow the projection's range in values (pyqtgraph's links align pixels, which the
        # projection's one scale breaks); equal axis sizes keep them in line on the screen too.
        self.proj_plot.getViewBox().sigRangeChanged.connect(lambda *_: self._share_ranges())
        for plot in (self.proj_plot, self.section_plot):
            plot.getAxis("left").setWidth(56)
        for plot in (self.proj_plot, self.vsection_plot):
            plot.getAxis("bottom").setHeight(42)
        vb = self.vsection_plot.getViewBox()  # narrow at 1240 px: fewer labels on its height axis, none overlapping
        vb.sigRangeChanged.connect(lambda *_: _thin_ticks(self.vsection_plot))
        vb.sigResized.connect(lambda *_: _thin_ticks(self.vsection_plot))
        self.legend_list = QListWidget()
        self.legend_list.setMinimumSize(100, 60)
        self.legend_list.setWordWrap(True)  # narrow at 1240 px: rows wrap (P's weights, the scans' gaps)
        self.legend_list.setTextElideMode(Qt.ElideNone)
        self.legend_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.legend_list.setResizeMode(QListWidget.Adjust)
        self.legend_list.setFrameShape(QFrame.NoFrame)
        self.legend_list.setStyleSheet("QListWidget { font-size: 11px; } QListWidget::item { padding: 1px 2px; }")
        self.legend_list.setToolTip("")
        self.legend_list.itemClicked.connect(lambda it: self.win.guard(lambda: self._legend_clicked(it), busy=False))
        self.map_split_top = _splitter(Qt.Horizontal, linked=True)
        self.map_split_top.addWidget(self.proj_plot)
        self.map_split_top.addWidget(self.vsection_plot)
        self.map_split_bottom = _splitter(Qt.Horizontal, linked=True)
        self.map_split_bottom.addWidget(self.section_plot)
        self.map_split_bottom.addWidget(self.legend_list)
        self.map_split_top.partner, self.map_split_bottom.partner = self.map_split_bottom, self.map_split_top
        self.map_split_top.leads = True
        self.map_split_v = _splitter(Qt.Vertical)
        self.map_split_v.addWidget(self.map_split_top)
        self.map_split_v.addWidget(self.map_split_bottom)
        # the 2D map twice its sections: 2:1 down and across (v2.4), as it starts
        for sp in (self.map_split_top, self.map_split_bottom, self.map_split_v):
            sp.setStretchFactor(0, MAP_SHARE[0])
            sp.setStretchFactor(1, MAP_SHARE[1])
        return self.map_split_v

    def _zoom_style(self) -> None:
        """The zoomed view: parallel projection; the face's normal stays up on the screen; the mouse turns
        it about the normal and tilts it between ZOOM_ELEVATION (0–30°)."""
        z = self.zoom
        z.enable_parallel_projection()
        z.enable_terrain_style(mouse_wheel_zooms=True)
        style = z.iren.interactor.GetInteractorStyle()
        style.AddObserver("InteractionEvent", lambda *_: self._clamp_zoom_camera())

    def _clamp_zoom_camera(self) -> None:
        """Keep the normal (z) up on the screen and the look down within ZOOM_ELEVATION."""
        cam = self.zoom.camera
        f = np.asarray(cam.focal_point, dtype=np.float64)
        d = np.asarray(cam.position, dtype=np.float64) - f
        r = float(np.linalg.norm(d))
        if r == 0:
            return
        flat = np.hypot(d[0], d[1])
        az = np.arctan2(d[1], d[0]) if flat > 1e-12 * r else np.arctan2(*cam.up[1::-1]) + np.pi
        el = np.degrees(np.arctan2(d[2], flat))
        lo, hi = ZOOM_ELEVATION
        el = float(np.radians(np.clip(el, lo, hi)))
        cam.position = tuple(f + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
        cam.up = (0.0, 0.0, 1.0)

    # ------------------------------------------------------------------ controls

    def _k_changed(self) -> None:
        self.k = int(self.k_combo.currentData())
        self._zoom_refit = True  # the heights changed scale: fit them again (the direction is kept)
        self._draw_zoom()

    def _bins_toggled(self, on: bool) -> None:
        self.show_bins = bool(on)
        self._draw_zoom()

    def _planes_toggled(self, on: bool) -> None:
        self.show_planes = bool(on)
        self._draw_zoom()

    def _step_changed(self) -> None:
        self.plane_step_um = self.step_combo.currentData()
        self._draw_zoom()

    def _band_changed(self, v: float) -> None:
        self.band_mm = float(v)
        self._show()

    def _smooth_changed(self, v: float) -> None:
        self.smooth_mm = float(v)
        self._draw_section()

    def _legend_clicked(self, item) -> None:
        self.choose(item.data(Qt.UserRole))

    def set_map_mode(self, mode: str) -> None:
        """The 2D map: "scans" or "gaps" (the cross and the sections stay)."""
        self.map_mode = "gaps" if mode == "gaps" else "scans"
        if self.map_combo is not None and self.map_combo.currentData() != self.map_mode:
            self.map_combo.blockSignals(True)
            self.map_combo.setCurrentIndex(self.map_combo.findData(self.map_mode))
            self.map_combo.blockSignals(False)
        self._draw_proj()

    def choose(self, sid) -> None:
        """A legend row's click: that scan drawn strong (the others faint) and its d on the 2D map; the same
        row again: every scan alike, the spread on the map."""
        if sid is None or self.face is None:
            return
        self.focus = None if self.focus == sid else sid
        self._show()

    def step(self, axis: str, delta: int) -> None:
        """▲ ▼ move the horizontal line (axis "v"), ◀ ▶ the vertical one (axis "u"), 5 mm (a bin) a press."""
        from cloudet.registration.face_gap import step_line

        if self.face is None:
            return
        if axis == "v":
            self.cross_v = step_line(self.face, "u", self.cross_v, delta)
        else:
            self.cross_u = step_line(self.face, "v", self.cross_u, delta)
        self._show()

    def select_at(self, u_mm: float, v_mm: float) -> None:
        """The cross through (u, v) on the face (a click on the projection)."""
        self.cross_u, self.cross_v = float(u_mm), float(v_mm)
        self._show()

    def _proj_clicked(self, ev) -> None:
        if self.face is None:
            return
        vb = self.proj_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        p = vb.mapSceneToView(ev.scenePos())
        self.select_at(float(p.x()), float(p.y()))

    # ------------------------------------------------------------------ drawing the dock

    def _show(self) -> None:
        self._show_band()
        self._draw_proj()
        self._draw_section()
        self._draw_zoom()
        self._fill_legend()
        self.win.view_inputs_changed()

    def _show_band(self) -> None:
        if self.pick_label is None:
            return
        n = len(self.candidates)
        self.depth_label.setText(f"depth {self.cand_i + 1} / {n}" if n else "depth — / —")
        self.win.faces_panel.sync_depth(n, self.cand_i)
        self.prev_btn.setEnabled(n > 1 and self.cand_i > 0)
        self.next_btn.setEnabled(n > 1 and self.cand_i < n - 1)
        parts = []
        if not self.registered():
            parts.append("<span style='color:#b45309'><b>before registration</b>: Adjust first to pick and review</span>")
        f = self.face
        if f is not None:
            warn = f.mad_um > SUSPECT_MAD_UM
            mad = f"mad {f.mad_um:.0f} µm" + (" (suspect)" if warn else "")
            from cloudet.registration.face_gap import datum_words

            parts.append(f"Face: {len(f.bins_i):,} bins, the picks of {len(f.owners)} scan{'s' if len(f.owners) > 1 else ''}"
                         f" · <b>{datum_words(f, short=True).replace('P: ', 'P = ')}</b> · seed: {f.scan}'s pick, "
                         + (f"<span style='color:#b45309'><b>{mad}</b></span>" if warn else mad))
        if self.message:
            parts.append(f"<span style='color:#b45309'>{self.message}</span>")
        if not parts:
            parts.append("<span style='color:#666'>Check scans in the Browser, then press P on a surface in the view.</span>")
        self.pick_label.setText(" · ".join(parts))
        import re

        self.pick_label.setToolTip(re.sub("<[^>]+>", "", " · ".join(parts)))  # the whole line, when the band cuts it
        self.sync_stale()

    def visible_gaps(self) -> list:
        """Every shown scan's gap (every scan alike)."""
        return [self.gaps[s] for s in self.shown() if s in self.gaps]

    def seeing_gaps(self) -> list:
        """The other shown scans that see the face (their gaps have a number)."""
        return [g for g in self.visible_gaps() if "median_um" in g.summary]

    def drawn_gaps(self) -> list:
        """What the zoomed view, the projection and the sections draw: every shown scan's."""
        return self.visible_gaps()

    def zoom_gaps(self) -> list:
        """What the zoomed view draws: every shown scan that has points on the face."""
        return [g for g in self.visible_gaps() if len(g.uvh)]

    def current_section(self, along: str = "u"):
        """The section along u (the horizontal one, at v = cross_v) or along v (at u = cross_u)."""
        from cloudet.registration.face_gap import point_section

        if self.face is None:
            return None
        return point_section(self.face, self.drawn_gaps(), along=along,
                             at_mm=self.cross_v if along == "u" else self.cross_u, band_mm=self.band_mm,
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

        self._proj_items = [image(np.ones(len(i), dtype=bool), "#e3e3e3", 1.0)]  # the range
        if self.map_mode == "scans":
            self._draw_map_scans(image)
        else:
            self._draw_map_gaps(plot, ni, nj, rect)
        for at, orient, angle in ((self.cross_v, "horizontal", 0), (self.cross_u, "vertical", 90)):  # the cross
            plot.addItem(pg.LinearRegionItem(values=(at - self.band_mm, at + self.band_mm), orientation=orient,
                                             movable=False, brush=pg.mkBrush(0, 0, 0, 50),
                                             pen=pg.mkPen((0, 0, 0, 140), width=1)))
            plot.addItem(pg.InfiniteLine(pos=at, angle=angle, pen=pg.mkPen("k", width=1)))
        plot.addItem(pg.ScatterPlotItem([0.0], [0.0], symbol="+", size=12, pen=pg.mkPen("k", width=1.5)))
        grid = pg.GridItem(textPen=None)
        grid.setTickSpacing(x=[50.0, 5.0], y=[50.0, 5.0])
        grid.setPen(pg.mkPen((0, 0, 0, 40)))
        plot.addItem(grid)
        plot.setRange(xRange=(i.min() * b - 10, (i.max() + 1) * b + 10), yRange=(j.min() * b - 10, (j.max() + 1) * b + 10),
                      padding=0)

    def _map_bins(self, g) -> np.ndarray:
        """The bins where a scan's points are: its pick's (owners), else the bins where it has a height."""
        m = self.face.owners.get(g.scan)
        return m if m is not None else np.isfinite(g.h)

    def _draw_map_scans(self, image) -> None:
        """Where each scan's points are, in its colour, pale and laid over each other (overlaps darker);
        the chosen scan strong, the others fainter."""
        if self._proj_bar is not None:
            self._proj_bar.setVisible(False)
        painted = {}
        for g in self.drawn_gaps():
            m = self._map_bins(g)
            if not m.any():
                continue
            alpha = 0.25 if self.focus is None else (0.65 if g.scan == self.focus else 0.07)
            self._proj_items.append(image(m, self.colour(g.scan), alpha))
            painted[g.scan] = int(m.sum())
        self.map_drawn = ("scans", painted)

    def _draw_map_gaps(self, plot, ni: int, nj: int, rect) -> None:
        """How far the scans lie apart in each bin (max − min, µm), or the chosen scan's d (µm, 0 in the
        middle), with a colour scale."""
        import pyqtgraph as pg

        from cloudet.registration.face_gap import spread_per_bin

        f = self.face
        i, j = f.bins_i, f.bins_j
        g = self.gaps.get(self.focus) if self.focus is not None else None
        if g is not None:  # the chosen scan's d: its height minus the median of the others' (µm)
            values, title, cmap = g.d * 1e3, f"{g.scan}: d (µm)", pg.colormap.get("CET-D1")
            lim = float(np.nanpercentile(np.abs(values), 98)) if np.isfinite(values).any() else 1.0
            levels = (-max(lim, 1.0), max(lim, 1.0))
        else:  # how far the scans' heights lie apart in each bin (µm)
            values, title, cmap = spread_per_bin(self.drawn_gaps()) * 1e3, "max − min (µm)", pg.colormap.get("viridis")
            levels = (0.0, max(float(np.nanpercentile(values, 98)), 1.0) if np.isfinite(values).any() else 1.0)
        arr = np.full((ni, nj), np.nan)
        arr[i - i.min(), j - j.min()] = values
        img = pg.ImageItem(arr, axisOrder="col-major")
        img.setRect(rect)
        plot.addItem(img)
        self._proj_items.append(img)
        if self._proj_bar is None:
            self._proj_bar = pg.ColorBarItem(values=levels, colorMap=cmap, label=title, interactive=False, width=12)
            self._proj_bar.setImageItem(img, insert_in=plot.getPlotItem())
        else:
            self._proj_bar.setImageItem(img)
            self._proj_bar.setColorMap(cmap)
            self._proj_bar.setLevels(levels)
            self._proj_bar.axis.setLabel(title)
        self._proj_bar.axis.setLabel(title)
        self._proj_bar.setVisible(True)
        self.map_drawn = ("gaps", None if g is None else g.scan, values)

    def _share_ranges(self) -> None:
        """The horizontal section's u and the vertical one's v: the projection's."""
        (x0, x1), (y0, y1) = self.proj_plot.getViewBox().viewRange()
        self.section_plot.setXRange(x0, x1, padding=0)
        self.vsection_plot.setYRange(y0, y1, padding=0)

    def _draw_section(self) -> None:
        """Both sections: every scan's points within ±band of the cross's lines, against their height
        from P (µm, + nearer) in the scan's colour, with each scan's moving median as a line. The
        horizontal one below the projection (u across, height up), the vertical one right of it (height
        across, v up)."""
        for along, plot in (("u", self.section_plot), ("v", self.vsection_plot)):
            if plot is not None:
                self._draw_one_section(plot, along)

    def _draw_one_section(self, plot, along: str) -> None:
        import pyqtgraph as pg

        from cloudet.registration.face_gap import height_range, thin

        plot.clear()
        from cloudet.registration.face_gap import height_words

        sec = self.current_section(along)
        if sec is None:
            plot.setTitle("")
            return
        row = along == "u"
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
        if row:
            plot.setTitle(f"line v = {sec.at_mm:.0f} mm", size="8pt")  # short: a title sets the plot's least width
        else:
            plot.setTitle("")  # its top in line with the projection's
            plot.getAxis("bottom").setLabel(f"µm → {'outside' if getattr(self.face, 'surface', 'plane') == 'cylinder' else 'nearer'}"
                                            f" · line u = {sec.at_mm:.0f} mm")
        plot.setToolTip(f"Every scan's points within ±{sec.band_mm:g} mm of the {'horizontal' if row else 'vertical'} "
                        f"line ({'v' if row else 'u'} = {sec.at_mm:.0f} mm), {height_words(self.face)}; "
                        f"the lines: each scan's moving median over {sec.smooth_mm:g} mm.")
        hr = height_range(sec)  # a few stray points do not squash the rest
        if row:
            plot.setLabel("left", "µm ↑ outside" if getattr(self.face, "surface", "plane") == "cylinder" else "µm ↑ nearer")
            if hr is not None:
                plot.setYRange(*hr, padding=0)
        elif hr is not None:
            plot.setXRange(*hr, padding=0)
        self._share_ranges()

    def _fill_legend(self) -> None:
        """One row per scan that sees the face (click: draw it strong and its gaps on the 2D map, again:
        every scan alike; hover: the details and its one-to-one gaps); the others counted in one line."""
        from cloudet.registration.face_gap import legend_entries

        lst = self.legend_list
        if lst is None:
            return
        lst.clear()
        f = self.face
        if f is None:
            return
        from cloudet.registration.face_gap import datum_words

        rows, unseen = legend_entries(f, self.drawn_gaps())
        bold = QFont(lst.font())
        bold.setBold(True)
        head = QListWidgetItem(datum_words(f, short=True))  # short: the weights on hovering (the row never cut)
        head.setFlags(Qt.ItemIsEnabled)
        head.setForeground(QColor("#333333"))
        head.setToolTip(datum_words(f) + (".\nEach scan's number: the median over the bins of its radial difference "
                                          "minus the median of the other scans' there." if f.surface == "cylinder" else
                                          ".\nP is the mean of the scans' own planes, each fitted to its pick and "
                                          "weighted by the range bins it covers. Each scan's number: the median over the "
                                          "bins of its height minus the median of the other scans' heights there."))
        lst.addItem(head)
        for e in rows:
            text = f"{e.scan}  {e.short}" + (f"\n    {e.pairs} µm" if e.pairs else "")  # one to one: always shown
            it = QListWidgetItem(_swatch(self.colour(e.scan)), text)
            it.setData(Qt.UserRole, e.scan)
            it.setToolTip(e.detail + ("\nClick again: every scan alike." if e.scan == self.focus else
                                      "\nClick: draw it strong (the others faint) and its gaps on the 2D map."))
            if e.warn:
                it.setForeground(QColor("#b45309"))
            if e.scan == self.focus:
                it.setFont(bold)
                it.setBackground(QColor(0, 0, 0, 22))
            lst.addItem(it)
        no_pos = [s for s in self.shown() if s not in self.registered()]
        for text, names in (("not seeing the face", unseen), ("no position (not compared)", no_pos)):
            if names:
                it = QListWidgetItem(f"{text}: {len(names)} scan{'s' if len(names) > 1 else ''}")
                it.setToolTip("\n".join(f"{s}: {f.refused[s]}" if s in f.refused else s for s in names))
                it.setForeground(QColor("#777777"))
                it.setFlags(Qt.ItemIsEnabled)
                lst.addItem(it)

    def plane_step(self) -> float:
        """The reference planes' spacing (µm): the one chosen, else a round value that puts about six
        planes over the heights drawn and keeps them apart on the screen."""
        from cloudet.registration.face_gap import plane_step_um, shown_points

        if self.plane_step_um:
            return float(self.plane_step_um)
        f = self.face
        hz = [p[:, 2] for p in (shown_points(f, g)[0] for g in self.zoom_gaps()) if len(p)] if f is not None else []
        if f is None or not hz:
            return 100.0
        lo, hi = np.quantile(np.concatenate(hz), [0.002, 0.998]) * 1e3
        b = f.bin_mm
        span = max((f.bins_i.max() - f.bins_i.min() + 1) * b, (f.bins_j.max() - f.bins_j.min() + 1) * b)
        return plane_step_um(float(lo), float(hi), self.k, span)

    def _draw_zoom(self) -> None:
        """The zoomed points: S's points and the compared scan's (every seeing scan's with "all") at
        (u, v, k × h) in their colours (at most SHOWN_POINTS per scan; the counts are written); planes
        parallel to P at round heights, labelled; the cross at height 0; optionally each bin's median."""
        import pyvista as pv

        from cloudet.registration.face_gap import SHOWN_POINTS, shown_points, thin

        z = self.zoom
        if z is None:
            return
        f = self.face
        drawn = self.zoom_gaps()
        step = self.plane_step() if f is not None else None
        key = (id(f), self.focus, tuple((id(g), self.colour(g.scan)) for g in drawn), self.k, self.cross_u, self.cross_v,
               self.show_bins, self.show_planes, step, float(self.win.settings.view.base_point_size))
        if key == self._zoom_drawn:
            return
        self._zoom_drawn = key
        z.clear()
        if f is None:
            z.render()
            return
        b, k = f.bin_mm, self.k
        counts = []
        shown = {g.scan: shown_points(f, g) for g in drawn}
        for g in drawn:
            pts, what = shown[g.scan]
            if not len(pts):
                continue
            q = thin(len(pts), SHOWN_POINTS, g.scan)
            P = np.c_[pts[q, 0], pts[q, 1], pts[q, 2] * k]
            faint = self.focus is not None and g.scan != self.focus
            z.add_points(P, color=self.colour(g.scan), name=f"p_{g.scan}", point_size=3.0 if g.scan == self.focus else 2.0,
                         opacity=0.12 if faint else 1.0, render_points_as_spheres=False, lighting=False)
            counts.append(f"{g.scan}: {len(q):,}" + (f" of {len(pts):,}" if len(q) < len(pts) else "")
                          + (" pick points" if what == "pick" else " band points"))
            if self.show_bins:
                m = np.isfinite(g.h)
                if m.any():
                    cu, cv = (f.bins_i[m] + 0.5) * b, (f.bins_j[m] + 0.5) * b
                    z.add_mesh(_squares(cu, cv, g.h[m] * k, b * 0.9), color=self.colour(g.scan), name=f"s_{g.scan}",
                               show_edges=False, lighting=False, opacity=0.5)
        if counts:
            z.add_text("\n".join(counts) + (f"\nheight grid every {step:g} µm" if self.show_planes else ""),
                       position="lower_left", font_size=8, color="#444444", name="counts")
        lo_u, hi_u = f.bins_i.min() * b, (f.bins_i.max() + 1) * b
        lo_v, hi_v = f.bins_j.min() * b, (f.bins_j.max() + 1) * b
        hz = [pts[:, 2] for pts, _what in shown.values() if len(pts)]
        lo_h, hi_h = (np.quantile(np.concatenate(hz), [0.002, 0.998])) if hz else (0.0, 0.0)
        if self.show_planes:
            self._draw_planes(f, step, float(lo_h) * 1e3, float(hi_h) * 1e3)
        for along in ("u", "v"):  # the cross at height 0
            a, e = self._line_ends(along)
            z.add_mesh(pv.Line((a[0], a[1], 0), (e[0], e[1], 0)), color="black", line_width=3, name=f"line_{along}")
        span = max(hi_u - lo_u, hi_v - lo_v)
        if not self._zoom_camera_set:  # from the pick's lower edge (u right as at the pick), looking down a little
            c = np.array([(lo_u + hi_u) / 2, (lo_v + hi_v) / 2, 0.0])
            el = np.radians(ZOOM_START_ELEVATION)
            z.camera.focal_point = tuple(c)
            z.camera.position = tuple(c + span * 2.0 * np.array([0.0, -np.cos(el), np.sin(el)]))
            z.camera.up = (0.0, 0.0, 1.0)
            self._zoom_camera_set = True
            self._zoom_refit = True
        if self._zoom_refit:  # fit the face and most heights (a few stray points do not count)
            self._fit_zoom((lo_u, hi_u, lo_v, hi_v, min(lo_h * k, 0.0), max(hi_h * k, 0.0)))
            self._zoom_refit = False
        z.render()

    def _fit_zoom(self, bounds) -> None:
        """Fill the zoomed view with the box (parallel projection), the direction kept: its corners
        projected on the screen's axes give the scale."""
        z = self.zoom
        cam = z.camera
        b = np.asarray(bounds, dtype=np.float64).reshape(3, 2)
        c = b.mean(axis=1)
        d = np.asarray(cam.position, dtype=np.float64) - np.asarray(cam.focal_point, dtype=np.float64)
        dist = float(np.linalg.norm(d)) or 1.0
        d /= dist
        right = np.cross(-d, (0.0, 0.0, 1.0))
        right = right / (np.linalg.norm(right) or 1.0)
        up = np.cross(right, -d)
        corners = np.array([[x, y, w] for x in b[0] for y in b[1] for w in b[2]]) - c
        hw = float(np.abs(corners @ right).max())
        hh = float(np.abs(corners @ up).max())
        aspect = max(z.width(), 1) / max(z.height(), 1)
        span = float(np.ptp(b[:2], axis=1).max())
        cam.focal_point = tuple(c)
        cam.position = tuple(c + d * max(dist, 3.0 * span))
        cam.up = (0.0, 0.0, 1.0)
        cam.parallel_scale = max(hh * 1.06, hw * 1.2 / aspect)  # room for the planes' labels at the right
        z.renderer.ResetCameraClippingRange()

    def _draw_planes(self, f, step_um: float, lo_um: float, hi_um: float) -> None:
        """Planes parallel to P every ``step_um`` over the heights drawn (and 0), the shape of the face's
        range, translucent (0 darker), each labelled at its right front corner."""
        import pyvista as pv

        z, k, b = self.zoom, self.k, f.bin_mm
        levels = np.arange(np.floor(min(lo_um, 0.0) / step_um), np.ceil(max(hi_um, 0.0) / step_um) + 1) * step_um
        levels = levels[np.abs(levels) <= 50 * step_um]  # no more than a hundred
        base = _squares((f.bins_i + 0.5) * b, (f.bins_j + 0.5) * b, np.zeros(len(f.bins_i)), b)
        u0, u1 = f.bins_i.min() * b, (f.bins_i.max() + 1) * b  # each plane's edge: a crisp line at its height
        v0, v1 = f.bins_j.min() * b, (f.bins_j.max() + 1) * b
        rim = pv.PolyData(np.array([[u0, v0, 0], [u1, v0, 0], [u1, v1, 0], [u0, v1, 0]], dtype=np.float64))
        rim.lines = np.array([5, 0, 1, 2, 3, 0])
        corner = (float((f.bins_i.max() + 1) * b), float(f.bins_j.min() * b))
        pts, labels = [], []
        for lev in levels:
            m = base.copy()
            m.points[:, 2] = lev * 1e-3 * k
            zero = abs(lev) < 1e-9
            z.add_mesh(m, color="#4a6fa5" if not zero else "#222222", opacity=0.12 if zero else 0.04,
                       show_edges=False, lighting=False, name=f"plane_{lev:g}", pickable=False)
            r = rim.copy()
            r.points[:, 2] = lev * 1e-3 * k
            z.add_mesh(r, color="#222222" if zero else "#4a6fa5", opacity=0.9 if zero else 0.55,
                       line_width=2 if zero else 1, lighting=False, name=f"rim_{lev:g}", pickable=False)
            pts.append((corner[0], corner[1], lev * 1e-3 * k))
            labels.append(f"{lev:+g} µm" if not zero else "0 (P)")
        if pts:
            z.add_point_labels(pts, labels, font_size=10, shape=None, show_points=False, name="plane_labels",
                               always_visible=True, text_color="#334466")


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
