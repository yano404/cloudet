"""Register: the gap between two scans' surfaces (the Pair dock and Pair mode; design notes).

The computation is :mod:`cloudet.registration.pair_diff` (``cloudet pair-diff``). The dock, in the
bottom area, holds from left to right the pair and summary, the map of the gap (u right, v up: as
the view was at the click) and the section through one bin row (or column).

Pair mode shows only A and B in the registered frame (A blue, B orange; their display points): every
other actor (the open scan, groups, markers, overlays) is hidden while it lasts and shown again when
it ends, with the camera. A pick (P, or a double-click) on the view chooses the place: A's datum
plane there, the map and the section are computed off the UI thread (the source clouds read once per
scan while the mode lasts). A click on the map moves the section (and its line in the view); ⇄ swaps
A and B. A new adjustment makes the result recomputed (outside notifications and pumps).

This is no edit state: the panel holds it (not ProjectModel) and issues no command. The view is drawn
by the window's view listener (:meth:`sync_pair_view`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError
from cloudet.ui.widgets import UI_STYLE

ACTOR_A, ACTOR_B, ACTOR_OUTLINE, ACTOR_ROW, ACTOR_SPOT = "pair_a", "pair_b", "pair_outline", "pair_row", "pair_spot"
OWN = (ACTOR_A, ACTOR_B, ACTOR_OUTLINE, ACTOR_ROW, ACTOR_SPOT)
COLOUR_A, COLOUR_B = "#1f77b4", "#ff7f0e"
SNAP_MM = 5.0  # a pick snaps to the nearest shown point of A or B within this of the view ray


def summary_lines(r) -> list[tuple[str, str, bool]]:
    """The summary as (label, text, warn) rows."""
    s = r.summary
    d = r.datum
    rows = [("datum", f"{d.label} (mad {d.mad_um:.0f} µm {d.status})".replace(" )", ")"),
             d.status == "suspect" or d.source == "fit")]
    if "median_um" not in s:
        rows.append(("gap", s.get("note", "no gap"), True))
        return rows
    rows.append(("gap", f"median {s['median_um']:+.0f} µm: {s['words']}", False))
    rows.append(("bins", f"{s['n_bins']:,} of {r.bin_mm:g} mm, spread {s['spread_um']:.0f} µm"
                 + ("  (few bins)" if s["few_bins"] else ""), bool(s["few_bins"])))
    if "tilt_urad" in s:
        rows.append(("tilt difference", f"{s['tilt_urad']:.0f} µrad (u {s['tilt_u_urad']:+.0f}, v {s['tilt_v_urad']:+.0f})", False))
    if "sigma_um" in s:
        rows.append(("predicted 1σ", f"gap {s['sigma_um']:.0f} µm (with δ {s['sigma_delta_um']:.0f}); tilt "
                     f"{s.get('tilt_sigma_urad', float('nan')):.0f} µrad (with δ {s.get('tilt_sigma_delta_urad', float('nan')):.0f})",
                     False))
    return rows


class PairPanel:
    """The Pair dock (Register, bottom area) and Pair mode."""

    a_combo = None
    b_combo = None
    edge_combo = None
    mode_btn = None
    lim_spin = None
    along_combo = None
    summary_grid = None
    stale_label = None
    status_label = None
    map_plot = None
    section_plot = None

    def __init__(self, win):
        self.win = win
        self.active = False
        self.result = None  # PairDiff
        self.section = None  # Section
        self.place = None  # (x_reg, view_dir, view_up) of the last pick
        self._key = None  # what the result was computed from
        self._clouds: dict = {}  # source clouds while the mode lasts (exported frame)
        self._planes: dict = {}  # A's Mark planes, by scan
        self._hidden: list = []  # actors hidden by the mode
        self._camera = None  # the camera before the mode
        self._drawn_key = None
        self._map_img = self._foot_img = self._map_line = None
        self._recompute_queued = False

    # ------------------------------------------------------------------ dock

    def build_dock(self) -> None:
        import pyqtgraph as pg

        dock = QDockWidget("Pair", self.win)
        dock.setObjectName("dockPair")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(10)
        # left: the pair and the summary (scrolls by itself; the plots keep the dock's height)
        from PySide6.QtWidgets import QScrollArea

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(4)
        title = QLabel("PAIR: the gap of B's surface from A's")
        title.setObjectName("sectionTitle")
        lv.addWidget(title)
        g = QGridLayout()
        self.a_combo, self.b_combo = QComboBox(), QComboBox()
        for combo in (self.a_combo, self.b_combo):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(7)
        g.addWidget(QLabel("A (datum)"), 0, 0)
        g.addWidget(self.a_combo, 0, 1)
        g.addWidget(QLabel("B"), 1, 0)
        g.addWidget(self.b_combo, 1, 1)
        swap = QPushButton("⇄ swap")
        swap.setObjectName("secondaryBtn")
        swap.setToolTip("Swap A and B: the datum becomes the new A's plane; recomputed at the same place")
        swap.clicked.connect(lambda: self.win._guard(self.swap))
        g.addWidget(swap, 0, 2, 2, 1)
        self.edge_combo = QComboBox()
        self.edge_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.edge_combo.setMinimumContentsLength(10)
        self.edge_combo.setToolTip("An ICP edge (χ²/dof) gives A and B")
        self.edge_combo.activated.connect(lambda i: self.win._guard(lambda: self._edge_chosen(i), busy=False))
        g.addWidget(QLabel("from edge"), 2, 0)
        g.addWidget(self.edge_combo, 2, 1, 1, 2)
        lv.addLayout(g)
        self.mode_btn = QPushButton("Pair mode")
        self.mode_btn.setCheckable(True)
        self.mode_btn.setObjectName("primaryBtn")
        self.mode_btn.setToolTip("Show only A and B in the registered frame; pick (P or double-click) a place")
        self.mode_btn.toggled.connect(lambda on: self.win._guard(lambda: self.set_mode(on)))
        lv.addWidget(self.mode_btn)
        self.status_label = QLabel("Choose A and B, then Pair mode.")
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        lv.addWidget(self.status_label)
        self.stale_label = QLabel("Registration may be stale")
        self.stale_label.setObjectName("badgeWarn")
        self.stale_label.setVisible(False)
        lv.addWidget(self.stale_label)
        box = QFrame()
        self.summary_grid = QGridLayout(box)
        self.summary_grid.setContentsMargins(0, 2, 0, 0)
        self.summary_grid.setHorizontalSpacing(8)
        self.summary_grid.setVerticalSpacing(2)
        lv.addWidget(box)
        lv.addStretch(1)
        left_scroll = QScrollArea()
        left_scroll.setWidget(left)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # wraps instead of running off
        left_scroll.setMinimumWidth(300)
        left_scroll.setMaximumWidth(400)
        row.addWidget(left_scroll, 0)
        # middle: the map
        mid = QWidget()
        mv = QVBoxLayout(mid)
        mv.setContentsMargins(0, 0, 0, 0)
        mh = QHBoxLayout()
        self.map_title = QLabel("Map of B − A, as seen in the view (u right, v up)")
        mh.addWidget(self.map_title, 1)
        mh.addWidget(QLabel("±"))
        self.lim_spin = QDoubleSpinBox()
        self.lim_spin.setRange(10.0, 5000.0)
        self.lim_spin.setValue(400.0)
        self.lim_spin.setSuffix(" µm")
        self.lim_spin.valueChanged.connect(lambda _v: self.win._guard(self._draw_map, busy=False))
        mh.addWidget(self.lim_spin)
        mv.addLayout(mh)
        self.map_plot = pg.PlotWidget()
        self.map_plot.setBackground("w")
        self.map_plot.setAspectLocked(True)
        self.map_plot.setLabel("bottom", "u (mm), right in the view")
        self.map_plot.setLabel("left", "v (mm), up in the view")
        self.map_plot.setMinimumSize(220, 140)
        self.map_plot.scene().sigMouseClicked.connect(lambda ev: self.win._guard(lambda: self._map_clicked(ev),
                                                                                  busy=False))
        mv.addWidget(self.map_plot, 1)
        self.legend_label = QLabel("blue = B behind A (farther from you) · white = same · red = B in front of A (nearer)")
        self.legend_label.setObjectName("muted")
        self.legend_label.setWordWrap(True)
        mv.addWidget(self.legend_label)
        row.addWidget(mid, 1)
        # right: the section
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rh = QHBoxLayout()
        self.section_title = QLabel("Section through one bin row: raw points and per-bin medians")
        self.section_title.setWordWrap(True)
        rh.addWidget(self.section_title, 1)
        self.along_combo = QComboBox()
        self.along_combo.addItem("row (along u)", "u")
        self.along_combo.addItem("column (along v)", "v")
        self.along_combo.currentIndexChanged.connect(lambda _i: self.win._guard(self._along_changed, busy=False))
        rh.addWidget(self.along_combo)
        rv.addLayout(rh)
        self.section_key = QLabel("")
        rv.addWidget(self.section_key)
        self.section_plot = pg.PlotWidget()
        self.section_plot.setBackground("w")
        self.section_plot.setLabel("left", "height (µm), ↑ nearer")
        self.section_plot.setLabel("bottom", "u (mm)")
        self.section_plot.showGrid(x=True, y=True, alpha=0.3)
        self.section_plot.setMinimumSize(260, 140)
        rv.addWidget(self.section_plot, 1)
        row.addWidget(right, 1)
        dock.setWidget(w)
        self.win.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.win.pair_dock = dock
        dock.setVisible(False)
        self.fill_choices()

    def fill_choices(self) -> None:
        """A and B: the scans in the registration; edges with their χ²/dof."""
        if self.a_combo is None:
            return
        doc = self.win._rg_doc or {}
        ids = [s for s in (self.win.scans_panel.project_scan_ids() if self.win._ms_root is not None else [])
               if s in (doc.get("transforms") or {})]
        for combo in (self.a_combo, self.b_combo):
            keep = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(ids)
            if keep in ids:
                combo.setCurrentText(keep)
            combo.blockSignals(False)
        if len(ids) > 1 and self.a_combo.currentText() == self.b_combo.currentText():
            self.b_combo.setCurrentIndex(1)
        self.edge_combo.blockSignals(True)
        self.edge_combo.clear()
        self.edge_combo.addItem("—", None)
        for e in sorted(doc.get("edges") or [], key=lambda e: -(e.get("chi2", 0) / max(e.get("dof", 1), 1))):
            chi = f"χ²/dof {e['chi2'] / max(e['dof'], 1):.2f}" if "chi2" in e else "not used"
            self.edge_combo.addItem(f"{e['source']}–{e['target']}  ({chi})", (e["source"], e["target"]))
        self.edge_combo.blockSignals(False)
        self.sync_stale()

    def _edge_chosen(self, i: int) -> None:
        pair = self.edge_combo.itemData(i)
        if pair:
            self.set_pair(*pair)

    def set_pair(self, a: str, b: str) -> None:
        self.a_combo.setCurrentText(a)
        self.b_combo.setCurrentText(b)
        if self.active:
            self._drop_result()
            self._fit_camera()

    def sync_stale(self) -> None:
        ws = self.win.workspace_panel.ws_stale_label
        self.stale_label.setVisible(bool(ws is not None and not ws.isHidden()))

    # ------------------------------------------------------------------ the mode

    def pair(self) -> tuple[str, str]:
        a, b = self.a_combo.currentText(), self.b_combo.currentText()
        if not a or not b or a == b:
            raise UserError("choose two different scans in the registration")
        return a, b

    def set_mode(self, on: bool) -> None:
        if on == self.active:
            return
        if on:
            try:
                a, b = self.pair()
                if self.win._ms_root is None or not self.win.scans_panel._ms_transforms:
                    raise UserError("Adjust first: Pair mode shows the registered frame")
                for s in (a, b):
                    self.win.scans_panel.preload_overlay(s)  # display points, off the UI thread
            except UserError:
                self.mode_btn.blockSignals(True)
                self.mode_btn.setChecked(False)
                self.mode_btn.blockSignals(False)
                raise
            cam = self.win.plotter.camera
            self._camera = (cam.position, cam.focal_point, cam.up)
            self.active = True
            self.win.plotter.track_click_position(callback=self._double_clicked, side="left", double=True)
            self.status_label.setText("Pick a place on A's surface (P, or double-click).")
            self.win._view_inputs_changed()
            self._fit_camera()
        else:
            self.active = False
            self.win.plotter.untrack_click_position(side="left")
            self._clouds, self._planes = {}, {}
            self._drop_result()
            self.win._view_inputs_changed()  # the listener shows again what the mode hid
            if self._camera is not None:
                cam = self.win.plotter.camera
                cam.position, cam.focal_point, cam.up = self._camera
                self._camera = None
            self.status_label.setText("Choose A and B, then Pair mode.")
        self.mode_btn.blockSignals(True)
        self.mode_btn.setChecked(self.active)
        self.mode_btn.setText("Leave Pair mode" if self.active else "Pair mode")
        self.mode_btn.blockSignals(False)

    def _display(self, sid: str) -> np.ndarray:
        """A scan's display points in the registered frame."""
        T = self.win.scans_panel._ms_transforms[sid]
        return self.win.scans_panel.display_points(sid) @ T[:3, :3].T + T[:3, 3]

    def _fit_camera(self) -> None:
        a, b = self.pair()
        P = np.vstack([self._display(a), self._display(b)])
        lo, hi = P.min(axis=0), P.max(axis=0)
        self.win.plotter.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
        self.win.plotter.render()

    def _double_clicked(self, point, *_):
        self.win._guard(lambda: self.pick_at(np.asarray(point, dtype=np.float64)), busy=False)

    def snap(self, x) -> np.ndarray:
        """The pick moved onto a shown point along the view ray (within SNAP_MM): A's nearest the camera
        (the datum is A's surface), else B's (then A does not see the place, and says so)."""
        a, b = self.pair()
        cam = np.asarray(self.win.plotter.camera.position, dtype=np.float64)
        d = np.asarray(x, dtype=np.float64) - cam
        d /= np.linalg.norm(d)
        for sid in (a, b):
            P = self._display(sid)
            q = P - cam
            t = q @ d
            off = np.linalg.norm(q - t[:, None] * d, axis=1)
            near = (off <= SNAP_MM) & (t > 0)
            if near.any():
                return P[np.flatnonzero(near)[np.argmin(t[near])]]
        raise UserError("no point of A or B there: pick on their surface")

    def pick_at(self, point) -> None:
        """A pick in Pair mode: the place, the camera's direction, then the gap there."""
        if not self.active:
            return
        cam = self.win.plotter.camera
        view_dir = np.asarray(cam.focal_point, dtype=np.float64) - np.asarray(cam.position, dtype=np.float64)
        x = self.snap(point)
        self.place = (x, view_dir / np.linalg.norm(view_dir), np.asarray(cam.up, dtype=np.float64))
        self.compute()

    def compute(self) -> None:
        """The gap at the last place (off the UI thread); nothing when its inputs are those of the result."""
        from cloudet.registration.pair_diff import _mark_planes, _source_cloud, bin_of, pair_diff_project, section

        if self.place is None:
            return
        a, b = self.pair()
        root = Path(self.win._ms_root)
        x, vd, up = self.place
        key = (a, b, (self.win._rg_doc or {}).get("adjustment_id") or (self.win._rg_doc or {}).get("created"),
               tuple(np.round(x, 3)), tuple(np.round(vd, 6)), tuple(np.round(up, 6)))
        if key == self._key and self.result is not None:
            return
        clouds, planes = self._clouds, self._planes

        def work():
            for s in (a, b):
                if s not in clouds:
                    clouds[s] = _source_cloud(root, s)
            if a not in planes:
                planes[a] = _mark_planes(root, a)
            return pair_diff_project(root, a, b, x, vd, up, clouds=clouds, planes=planes)

        self.status_label.setText(f"computing the gap of {b} from {a} (reading the source clouds once) ...")
        self.win._status(f"pair {a}–{b}: computing at ({x[0]:.0f}, {x[1]:.0f}, {x[2]:.0f}) ...")
        try:
            r = self.win._compute_with_pump(work)
        except ValueError as e:
            self._drop_result()
            self.status_label.setText(str(e))
            raise UserError(str(e)) from e
        self._key = key
        self.result = r
        i, j = bin_of(r, 0.0, 0.0)
        self.section = section(r, row=j) if self.along() == "u" else section(r, col=i)
        self.status_label.setText(f"{b} against {a} at ({x[0]:.0f}, {x[1]:.0f}, {x[2]:.0f}); click the map for "
                                  "another row or column")
        s = r.summary
        self.win._status(f"pair {a}–{b}: " + (f"median {s['median_um']:+.0f} µm, {s['words']}" if "median_um" in s
                                              else s.get("note", "")))
        self._show()

    def swap(self) -> None:
        a, b = self.pair()
        self.a_combo.setCurrentText(b)
        self.b_combo.setCurrentText(a)
        self.result, self._key = None, None
        if self.active and self.place is not None:
            self.compute()
        else:
            self._show()

    def on_registration_changed(self) -> None:
        """A new adjustment: the choices, and the gap recomputed soon (outside the notification or pump)."""
        self.fill_choices()
        if self.active and self.place is not None and not self._recompute_queued:
            self._recompute_queued = True
            QTimer.singleShot(0, self.win, self._recompute)

    def _recompute(self) -> None:
        self._recompute_queued = False
        if self.win._closed or not self.active:
            return
        if self.win._pumping:
            self._recompute_queued = True
            QTimer.singleShot(50, self.win, self._recompute)
            return
        self.win._guard(self.compute, busy=False)

    def on_workspace(self, workspace: str) -> None:
        """Pair mode belongs to Register: leaving it ends the mode."""
        if self.active and workspace != "register":
            self.set_mode(False)

    def _drop_result(self) -> None:
        self.result, self.section, self._key, self.place = None, None, None, None
        self._show()

    # ------------------------------------------------------------------ map and section

    def along(self) -> str:
        return str(self.along_combo.currentData()) if self.along_combo is not None else "u"

    def _along_changed(self) -> None:
        from cloudet.registration.pair_diff import section

        if self.result is None or self.section is None:
            return
        r, s = self.result, self.section
        # keep the bin under the current line's middle
        if self.along() == "u" and s.along == "v":
            j = int(np.median(r.bins_j[r.bins_i == s.index])) if np.any(r.bins_i == s.index) else 0
            self.section = section(r, row=j)
        elif self.along() == "v" and s.along == "u":
            i = int(np.median(r.bins_i[r.bins_j == s.index])) if np.any(r.bins_j == s.index) else 0
            self.section = section(r, col=i)
        self._show()

    def _map_clicked(self, ev) -> None:
        from cloudet.registration.pair_diff import bin_of

        if self.result is None:
            return
        vb = self.map_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        p = vb.mapSceneToView(ev.scenePos())
        self.select_bin(*bin_of(self.result, float(p.x()), float(p.y())))

    def select_bin(self, i: int, j: int) -> None:
        from cloudet.registration.pair_diff import section

        r = self.result
        self.section = section(r, row=j) if self.along() == "u" else section(r, col=i)
        self._show()

    def _show(self) -> None:
        self._fill_summary()
        self._draw_map()
        self._draw_section()
        self.win._view_inputs_changed()  # the row line and the outline in the view

    def _fill_summary(self) -> None:
        grid = self.summary_grid
        while grid.count():
            item = grid.takeAt(0)
            w = item.widget()
            if w is not None:  # gone now, not when the deferred delete runs
                w.hide()
                w.setParent(None)
                w.deleteLater()
        if self.result is None:
            return
        for k, (label, text, warn) in enumerate(summary_lines(self.result)):
            a = QLabel(label)
            a.setObjectName("muted")
            b = QLabel(text)
            b.setWordWrap(True)
            if warn:
                b.setStyleSheet("color: #b45309; font-weight: bold;")
            grid.addWidget(a, k, 0, Qt.AlignTop)
            grid.addWidget(b, k, 1)

    def _draw_map(self) -> None:
        import pyqtgraph as pg
        from PySide6.QtCore import QRectF

        from cloudet.ui.uv_plot import _rdbu_r_colormap

        plot = self.map_plot
        if plot is None:
            return
        plot.clear()
        r = self.result
        if r is None:
            self.map_title.setText("Map of B − A, as seen in the view (u right, v up)")
            return
        a, b = r.a, r.b
        self.map_title.setText(f"{b} − {a}: the gap per {r.bin_mm:g} mm bin, as seen in the view")
        i, j = r.bins_i, r.bins_j
        ni, nj = i.max() - i.min() + 1, j.max() - j.min() + 1
        rect = QRectF(i.min() * r.bin_mm, j.min() * r.bin_mm, ni * r.bin_mm, nj * r.bin_mm)
        foot = np.full((ni, nj), np.nan)
        foot[i - i.min(), j - j.min()] = 0.0
        grey = pg.ImageItem(foot, axisOrder="col-major")  # [u, v]: u right, v up (whatever the global order)
        grey.setLookupTable(np.array([[225, 225, 225, 255]] * 256, dtype=np.uint8))
        grey.setLevels([0, 1])
        grey.setRect(rect)
        plot.addItem(grey)
        vals = np.full((ni, nj), np.nan)
        has = r.has
        vals[i[has] - i.min(), j[has] - j.min()] = r.d[has] * 1e3
        lim = float(self.lim_spin.value())
        img = pg.ImageItem(vals, axisOrder="col-major")
        img.setLookupTable(_rdbu_r_colormap().getLookupTable(nPts=256))
        img.setLevels([-lim, lim])
        img.setRect(rect)
        plot.addItem(img)
        self._map_img, self._foot_img = img, grey
        s = self.section
        if s is not None:
            pos = (s.index + 0.5) * r.bin_mm
            line = pg.InfiniteLine(pos=pos, angle=0 if s.along == "u" else 90, pen=pg.mkPen("k", width=1.5))
            plot.addItem(line)
            self._map_line = line
        plot.addItem(pg.ScatterPlotItem([0.0], [0.0], symbol="+", size=12, pen=pg.mkPen("k", width=1.5)))

    def _draw_section(self) -> None:
        import pyqtgraph as pg

        plot = self.section_plot
        if plot is None:
            return
        plot.clear()
        s, r = self.section, self.result
        if s is None or r is None:
            self.section_title.setText("Section through one bin row: raw points and per-bin medians")
            self.section_key.setText("")
            return
        from cloudet.registration.pair_diff import words

        where = (f"row v ∈ [{s.index * r.bin_mm:g}, {(s.index + 1) * r.bin_mm:g}) mm" if s.along == "u"
                 else f"column u ∈ [{s.index * r.bin_mm:g}, {(s.index + 1) * r.bin_mm:g}) mm")
        gap = (f"gap median {s.d_median_um:+.0f} µm: {words(s.d_median_um)}" if s.d_median_um is not None
               else "no bin with both scans")
        self.section_title.setText(f"Section, {where}: raw points of these bins and their medians — {gap}")
        self.section_key.setText(f"<span style='color:{COLOUR_A}'>● {r.a} (A)</span> &nbsp; "
                                 f"<span style='color:{COLOUR_B}'>● {r.b} (B)</span> &nbsp; lines: median per bin")
        plot.setLabel("bottom", f"{s.along} (mm)")
        rng = np.random.default_rng(0)
        for name, ss, hh, line, col in ((r.a, s.a_s, s.a_h, s.h_a, COLOUR_A), (r.b, s.b_s, s.b_h, s.h_b, COLOUR_B)):
            if len(ss):
                k = rng.choice(len(ss), min(len(ss), 5000), replace=False)
                c = pg.mkColor(col)
                c.setAlpha(90)
                plot.plot(ss[k], hh[k], pen=None, symbol="o", symbolSize=3, symbolPen=None, symbolBrush=c)
            plot.plot(s.bins_s, line, pen=pg.mkPen(col, width=2.5), connect="finite")

    # ------------------------------------------------------------------ the view (listener)

    def sync_pair_view(self) -> None:
        """While the mode lasts: A and B (registered frame), the datum's outline and the section's line;
        every other actor hidden. When it ends: what it hid shown again."""
        plotter = self.win.plotter
        if plotter is None:
            return
        if not self.active:
            if self._drawn_key is not None or self._hidden:
                for name in OWN:
                    plotter.remove_actor(name, render=False)
                for actor in self._hidden:
                    actor.SetVisibility(True)
                self._hidden, self._drawn_key = [], None
            return
        # hide everything else (other listeners may have drawn something new)
        for name, actor in list(plotter.actors.items()):
            if name in OWN or not hasattr(actor, "GetVisibility"):
                continue
            if actor.GetVisibility():
                actor.SetVisibility(False)
                self._hidden.append(actor)
        a, b = self.pair()
        s = self.section
        key = (a, b, id(self.win.scans_panel._ms_transforms), id(self.result), None if s is None else (s.along, s.index))
        if key == self._drawn_key:
            return
        self._drawn_key = key
        import pyvista as pv

        v = self.win.settings.view
        for name, sid, colour in ((ACTOR_A, a, COLOUR_A), (ACTOR_B, b, COLOUR_B)):
            plotter.add_points(self._display(sid), name=name, color=colour, point_size=float(v.base_point_size),
                               render_points_as_spheres=False, reset_camera=False, pickable=True)
        for name in (ACTOR_OUTLINE, ACTOR_ROW, ACTOR_SPOT):
            plotter.remove_actor(name, render=False)
        r = self.result
        if r is None:
            return
        segs = _outline_segments(r)
        if len(segs):
            P = r.origin + segs[..., 0:1] * r.u + segs[..., 1:2] * r.v + 0.2 * r.n
            lines = pv.PolyData(P.reshape(-1, 3))
            lines.lines = np.hstack([[2, 2 * k, 2 * k + 1] for k in range(len(segs))])
            plotter.add_mesh(lines, name=ACTOR_OUTLINE, color="#444444", line_width=2, reset_camera=False, pickable=False)
        if s is not None:
            if s.along == "u":
                lo, hi = (r.bins_i.min()) * r.bin_mm, (r.bins_i.max() + 1) * r.bin_mm
                c = (s.index + 0.5) * r.bin_mm
                p0, p1 = r.origin + lo * r.u + c * r.v, r.origin + hi * r.u + c * r.v
            else:
                lo, hi = (r.bins_j.min()) * r.bin_mm, (r.bins_j.max() + 1) * r.bin_mm
                c = (s.index + 0.5) * r.bin_mm
                p0, p1 = r.origin + c * r.u + lo * r.v, r.origin + c * r.u + hi * r.v
            plotter.add_mesh(pv.Line(p0 + 0.3 * r.n, p1 + 0.3 * r.n), name=ACTOR_ROW, color="black", line_width=4,
                             reset_camera=False, pickable=False)
        plotter.add_mesh(pv.Sphere(radius=3.0, center=r.origin), name=ACTOR_SPOT, color="black", reset_camera=False,
                         pickable=False)


def _outline_segments(r) -> np.ndarray:
    """The datum's range: the edges between footprint bins and bins outside it, as (k, 2, 2) u, v segments."""
    occupied = set(zip(r.bins_i.tolist(), r.bins_j.tolist()))
    b = r.bin_mm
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
