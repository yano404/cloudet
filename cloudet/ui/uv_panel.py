"""Residual u–v map dock and histogram panel."""

from __future__ import annotations

import time
import weakref
from typing import Any

import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.array_backend import resolve_compute_backend
from cloudet.core.circle import rim_fit_finish, rim_fit_from_seed, robust_fit_circle
from cloudet.fit.mainplane import MainPlaneParams, extract_main_plane
from cloudet.fit.multiplane import bimodality_flag
from cloudet.fit.pipeline import residual_uv_map
from cloudet.project.schema import (
    plane_from_json,
    plane_to_json,
)
from cloudet.registration.stickers import MATCH_MM, rim_circle_entry
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.constants import FIT_MAX_THRESHOLD_MM
from cloudet.ui.edit_state import entity_signature
from cloudet.ui.plane_labels import plane_id_token, plane_label
from cloudet.ui.uv_data import cylinder_uv_data, plane_uv_data, residual_hist_from_r
from cloudet.ui.uv_plot import UVSelectViewBox, rdbu_r_colormap
from cloudet.ui.widgets import UI_STYLE, make_collapsible_card


class SameObject:
    """Part of a key: equal to another only while both refer to one live object (``is``)."""

    __slots__ = ("_ref",)

    def __init__(self, obj) -> None:
        try:
            self._ref = weakref.ref(obj)
        except TypeError:
            self._ref = lambda obj=obj: obj

    def __eq__(self, other) -> bool:
        if not isinstance(other, SameObject):
            return NotImplemented
        a = self._ref()
        return a is not None and a is other._ref()

    __hash__ = None


PLANE_NO_MAP = "Not enough inliers for residual plots."
_CYLINDER_NO_MAP = "Not enough inliers for cylinder residual map."
NO_CLOUD = "Open the scan's cloud to see residuals."
# what a map's computation replaces; its u-v axes (uv_basis) are an input too, kept until a new map
# replaces them (a selection rectangle and a locked refit basis are in those axes)
_UV_DERIVED_KEYS = ("uv", "uv_local_idx", "residual_hist", "uv_samples", "uv_none", "uv_key")


class UvPanel:
    """Residual map, histogram, and selection refit UI.

    The map's data is derived per fitted entity and kept in its ``EntityAux``
    slot with the key of what it was made from (:meth:`_uv_key`). Drawing
    (:meth:`show_uv_for_selection`, called from model notifications) never
    computes: missing data is computed by :meth:`run_pending_uv`, from a timer
    outside notifications and pumps, or synchronously by a user action that
    needs it (:meth:`ensure_uv`). Map input (clicks, selections) is accepted
    only while the map drawn is the active entity's current data.
    """

    _uv_shown_key: Any = None
    _uv_current = False  # the drawn map is the active entity's current data
    _uv_scheduled = False  # a run_pending_uv is queued
    uv_bin_mm_spin = None
    uv_clear_rect_btn = None
    uv_clear_refit_btn = None
    uv_fit_circle_btn = None
    uv_meta_label = None
    uv_range_spin = None
    uv_refit_btn = None

    @property
    def plot_widget(self):
        return self._uv_glw

    @property
    def histogram_plot(self):
        return self._hist_plot

    @property
    def has_current_map(self):
        return bool(self._uv_current)

    def current_target(self):
        return self._uv_target()

    def map_key(self, group, entry, kind):
        return self._uv_key(group, entry, kind)

    def map_state(self, group, entry, kind):
        return self._uv_state(group, entry, kind)

    def map_computation(self, group, entry, kind):
        return self._uv_computation(group, entry, kind)

    def store_map(self, entry, key, data, reason=None):
        if reason is None:
            self._store_uv(entry, key, data)
        else:
            self._store_uv(entry, key, data, reason)

    def build_uv_dock(self):
        self._build_uv_dock()

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        self._uv_glw = None
        self._hist_plot = None
        self._uv_img = None
        self._uv_cbar = None
        self._uv_roi = None
        self._uv_cmap = None
        self._hist_bar = None
        self._hist_lines: list = []
        self._uv_rect = None  # (u0, u1, v0, v1) in mm, or None = whole face
        self._uv_roi_block = False

    def _build_uv_dock(self):
        dock = QDockWidget("Face", self.win)
        dock.setObjectName("dockFace")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )
        dock.setStyleSheet(UI_STYLE)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        title = QLabel("FACE")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)

        self.uv_meta_label = QLabel(
            "Fit a plane or cylinder to see the residual map and histogram."
        )
        self.uv_meta_label.setObjectName("muted")
        self.uv_meta_label.setWordWrap(True)
        lay.addWidget(self.uv_meta_label)

        self._build_uv_display_card(lay)
        self._build_uv_selection_card(lay, dock)
        self._build_uv_plots(lay)

        dock.setWidget(w)
        dock.setMinimumWidth(360)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.uv_dock = dock

    def _build_uv_display_card(self, lay: QVBoxLayout) -> None:
        """DISPLAY: residual-map bin size and range, Apply display."""
        disp_card, disp_lay = make_collapsible_card("DISPLAY", expanded=True)
        disp_form = QFormLayout()
        disp_form.setContentsMargins(0, 0, 0, 0)
        disp_form.setSpacing(4)
        disp_form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.uv_bin_mm_spin = QDoubleSpinBox()
        self.uv_bin_mm_spin.setRange(0.1, 20.0)
        self.uv_bin_mm_spin.setDecimals(2)
        self.uv_bin_mm_spin.setSingleStep(0.1)
        self.uv_bin_mm_spin.setValue(0.50)
        self.uv_bin_mm_spin.setSuffix(" mm")
        self.uv_bin_mm_spin.setToolTip(
            "Target residual-map bin pitch (mm per pixel) in the face plane "
            "(u–v) or unrolled cylinder (s–z). Smaller = finer; the grid is "
            "clamped to 8…1024 bins per axis on huge / tiny faces."
        )
        disp_form.addRow("bin size", self.uv_bin_mm_spin)
        self.uv_range_spin = QDoubleSpinBox()
        self.uv_range_spin.setRange(50.0, 5000.0)
        self.uv_range_spin.setDecimals(0)
        self.uv_range_spin.setSingleStep(50.0)
        self.uv_range_spin.setValue(FIT_MAX_THRESHOLD_MM * 1e3)
        self.uv_range_spin.setSuffix(" µm")
        self.uv_range_spin.setToolTip(
            "Colorbar / histogram half-range (±), and the height band of points "
            "shown on the plane residual map (stickers sit above the fit inliers). "
            "Does not change the plane fit. Raise for taller features or cylinders."
        )
        disp_form.addRow("range ±", self.uv_range_spin)
        disp_lay.addLayout(disp_form)
        disp_btn_row = QHBoxLayout()
        self.uv_apply_display_btn = QPushButton("Apply display")
        self.uv_apply_display_btn.setObjectName("secondaryBtn")
        self.uv_apply_display_btn.setToolTip(
            "Rebuild the residual map and histogram with the bin size / range above."
        )
        self.uv_apply_display_btn.clicked.connect(
            lambda: self.win.guard(self._apply_uv_display_settings)
        )
        disp_btn_row.addWidget(self.uv_apply_display_btn)
        disp_btn_row.addStretch(1)
        disp_lay.addLayout(disp_btn_row)

        map_hint = QLabel("u–v map: wheel zoom / drag pan.")
        map_hint.setObjectName("muted")
        map_hint.setWordWrap(True)
        disp_lay.addWidget(map_hint)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.addWidget(disp_card, 1)
        lay.addLayout(top_row)

    def _build_uv_selection_card(self, lay: QVBoxLayout, dock: QDockWidget) -> None:
        """SELECTION: refit / clear on the u-v rectangle, Φ, Fit marker and the circular-feature controls."""
        sel_card, sel_lay = make_collapsible_card("SELECTION", expanded=True)
        sel_hint = QLabel(
            "Cmd/Ctrl+drag on the map to select; handles resize the rectangle. "
            "Markers: set Φ, then Fit marker on a selected rim band, or Fit "
            "marker without a selection and click near a sticker's centre — "
            "both rim fits, stored as S001, … and exportable. Detect on face "
            "searches the whole face (step h) and rim-fits what it finds."
        )
        sel_hint.setObjectName("muted")
        sel_hint.setWordWrap(True)
        sel_lay.addWidget(sel_hint)
        sel_btn_row = QHBoxLayout()
        self.uv_refit_btn = QPushButton("Refit selection")
        self.uv_refit_btn.setObjectName("primaryBtn")
        self.uv_refit_btn.setEnabled(False)
        self.uv_refit_btn.setToolTip(
            "Fit a plane on the selected u–v rectangle and add it as the next "
            "plane (p1, p2, …) on this group. The original plane is kept. "
            "Import the new plane into Reduction as G6_p1, etc."
        )
        self.uv_refit_btn.clicked.connect(
            lambda: self.win.guard(self._refit_uv_selection)
        )
        sel_btn_row.addWidget(self.uv_refit_btn)
        self.uv_clear_refit_btn = QPushButton("Clear refit")
        self.uv_clear_refit_btn.setObjectName("secondaryBtn")
        self.uv_clear_refit_btn.setEnabled(False)
        self.uv_clear_refit_btn.setToolTip(
            "Remove the last plane added by Refit selection (p1, p2, …). "
            "The original plane and the u–v rectangle stay."
        )
        self.uv_clear_refit_btn.clicked.connect(self._clear_uv_refit)
        sel_btn_row.addWidget(self.uv_clear_refit_btn)
        self.uv_clear_rect_btn = QPushButton("Clear selection")
        self.uv_clear_rect_btn.setObjectName("secondaryBtn")
        self.uv_clear_rect_btn.setEnabled(False)
        self.uv_clear_rect_btn.setToolTip(
            "Clear the u–v rectangle (and any selection refit)."
        )
        self.uv_clear_rect_btn.clicked.connect(self._clear_uv_rect)
        sel_btn_row.addWidget(self.uv_clear_rect_btn)
        sel_lay.addLayout(sel_btn_row)

        cir_row = QHBoxLayout()
        cir_row.addWidget(QLabel("Φ (mm)"))
        self.win.uv_diameter_mm_spin = QDoubleSpinBox()
        self.win.uv_diameter_mm_spin.setRange(0.01, 1.0e6)
        self.win.uv_diameter_mm_spin.setDecimals(3)
        self.win.uv_diameter_mm_spin.setValue(20.32)
        self.win.uv_diameter_mm_spin.setToolTip(
            "Marker / sticker drawing diameter (mm). Fit marker and Detect on "
            "face always lock Φ to this value."
        )
        cir_row.addWidget(self.win.uv_diameter_mm_spin, stretch=1)
        # Kept for older callers/tests; marker fit always locks Φ.
        self.uv_diameter_fixed_cb = QCheckBox("Fix Φ")
        self.uv_diameter_fixed_cb.setChecked(True)
        self.uv_diameter_fixed_cb.setVisible(False)
        self.uv_fit_circle_btn = QPushButton("Fit marker")
        self.uv_fit_circle_btn.setObjectName("primaryBtn")
        self.uv_fit_circle_btn.setCheckable(True)
        self.uv_fit_circle_btn.setEnabled(False)
        self.uv_fit_circle_btn.setToolTip(
            "Fit a marker circle of known Φ.\n"
            "With a u–v selection: a rim fit on the selection only (select a thin "
            "band on the inner or outer rim) — the precise fit.\n"
            "Without a selection: press, then click near the centre of a sticker "
            "on the map; the same rim fit runs on rings around the click (within "
            "~2 mm of the centre it matches a selection fit; a far move is "
            "reported). Press again or Esc to cancel."
        )
        self.uv_fit_circle_btn.clicked.connect(self._on_fit_marker_pressed)
        QShortcut(QKeySequence(Qt.Key_Escape), dock, lambda: self.uv_fit_circle_btn.setChecked(False),
                  context=Qt.WidgetWithChildrenShortcut)
        sel_lay.addLayout(cir_row)
        self.win.feature_panel.build_feature_controls(sel_lay, fit_marker_btn=self.uv_fit_circle_btn)
        lay.addWidget(sel_card)

    def _build_uv_plots(self, lay: QVBoxLayout) -> None:
        """The residual map with its colour bar, and the histogram (or why pyqtgraph is missing)."""
        try:
            import pyqtgraph as pg

            pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
            self._uv_cmap = rdbu_r_colormap()
            self._uv_glw = pg.GraphicsLayoutWidget()
            self._uv_glw.setBackground("#f7f7f5")
            self._uv_glw.setMinimumHeight(220)  # the dock scrolls; not so tall it pushes others off

            vb = UVSelectViewBox.create(self._apply_uv_rect, self._on_uv_click)
            self.win._uv_plot = self._uv_glw.addPlot(
                row=0, col=0, viewBox=vb, title="u–v map"
            )
            self.win._uv_plot.setLabel("bottom", "u (mm)")
            self.win._uv_plot.setLabel("left", "v (mm)")
            self.win._uv_plot.showGrid(x=True, y=True, alpha=0.15)
            self._uv_img = pg.ImageItem(axisOrder="row-major")
            self.win._uv_plot.addItem(self._uv_img)
            vlim0 = float(self._uv_vlim_mm()) * 1e3
            self._uv_cbar = pg.ColorBarItem(
                values=(-vlim0, vlim0),
                colorMap=self._uv_cmap,
                label="µm",
                interactive=False,
                width=14,
            )
            self._uv_glw.addItem(self._uv_cbar, row=0, col=1)
            self._uv_cbar.setImageItem(self._uv_img)

            self._hist_plot = self._uv_glw.addPlot(row=1, col=0, colspan=2)
            self._hist_plot.setLabel("bottom", "residual", units="µm")
            self._hist_plot.setLabel("left", "count")
            self._hist_plot.showGrid(x=True, y=True, alpha=0.15)
            self._uv_glw.ci.layout.setRowStretchFactor(0, 3)
            self._uv_glw.ci.layout.setRowStretchFactor(1, 2)
            self._uv_glw.ci.layout.setColumnStretchFactor(0, 10)
            self._uv_glw.ci.layout.setColumnStretchFactor(1, 1)

            lay.addWidget(self._uv_glw, stretch=1)
            self._clear_uv_plot()
        except Exception as e:
            self._uv_glw = None
            self.win._uv_plot = None
            self._hist_plot = None
            self._uv_img = None
            err = QLabel(f"pyqtgraph unavailable:\n{e}")
            err.setObjectName("muted")
            err.setWordWrap(True)
            lay.addWidget(err)
            lay.addStretch(1)

    def _uv_bin_mm_value(self) -> float:
        if self.uv_bin_mm_spin is not None:
            return max(float(self.uv_bin_mm_spin.value()), 0.1)
        return 0.50

    def _uv_grid_label(self, uv: dict | None = None) -> str:
        bin_mm = self._uv_bin_mm_value()
        if uv is not None and uv.get("bins_uv") is not None:
            nu, nv = uv["bins_uv"]
            return f"{bin_mm:g} mm (~{int(nu)}×{int(nv)})"
        return f"{bin_mm:g} mm"

    def _uv_vlim_mm(self) -> float:
        if self.uv_range_spin is not None:
            return max(float(self.uv_range_spin.value()) * 1e-3, 1e-4)
        return float(FIT_MAX_THRESHOLD_MM)

    def _plane_map_band_mm(self, plane_entry: dict | None = None) -> float:
        """Half-thickness of points included in the plane residual u–v map.

        Fit inliers alone (often ≪ 0.1 mm) drop sticker tops (~0.15–0.3 mm),
        so the map would hide markers that are still in the 3D selection.
        Use the display range, the fit ceiling, and the configured step height.
        """
        band = max(float(self._uv_vlim_mm()), float(FIT_MAX_THRESHOLD_MM))
        try:
            h = abs(float(self.win.settings.features.height_mm))
        except Exception:
            h = 0.15
        band = max(band, 2.0 * h + 0.1)
        if plane_entry is not None:
            try:
                thr = float(plane_entry.get("threshold_mm") or 0.0)
            except (TypeError, ValueError):
                thr = 0.0
            if thr > 0.0:
                band = max(band, thr)
        return float(band)

    def _plane_residual_map_mask(
        self, pts: np.ndarray, plane_entry: dict
    ) -> np.ndarray:
        """Boolean mask on group-local points for the residual map (not fit)."""
        plane = plane_from_json(plane_entry)
        band = self._plane_map_band_mm(plane_entry)
        return np.abs(plane.signed_distances(pts)) <= band

    def _cylinder_vlim_mm(self, cyl_entry: dict | None = None) -> float:
        """Colorbar half-range for cylinder radial residuals (mm)."""
        spin = self._uv_vlim_mm()
        fit_thr = 0.0
        if cyl_entry is not None:
            try:
                fit_thr = float(cyl_entry.get("threshold_mm") or 0.0)
            except (TypeError, ValueError):
                fit_thr = 0.0
        # Duct fits often need > plane's 0.5 mm; use the larger of spin / fit.
        return float(max(spin, fit_thr, 1.0))

    def _apply_uv_display_settings(self):
        """Rebuild residual plots using the current bin size / range controls."""
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            raise UserError("no fitted active group")
        target = self._uv_target()
        if isinstance(target, str):
            raise UserError("no active plane or cylinder")
        g, entry, kind = target
        thr = self._cylinder_vlim_mm(entry) if kind == "cylinder" else self._uv_vlim_mm()
        self.win.status(
            f"rebuilding {'cylinder ' if kind == 'cylinder' else ''}residual display "
            f"({self._uv_grid_label()}, ±{thr*1e3:.0f} µm) ..."
        )
        self.win.aux(entry).pop("uv_key", None)  # Apply tries again what failed or had no map
        uv = self.ensure_uv(g, entry, kind)
        self.show_uv_for_selection()
        if uv is None:
            self.win.status(str(self.win.aux_peek(entry).get("uv_none") or "no residual map"))
            return
        self.win.status(f"display updated: {self._uv_grid_label(uv)}, ±{thr*1e3:.0f} µm")

    def _uv_key(self, g: dict, entry: dict, kind: str) -> tuple:
        """What the map of ``entry`` is a function of, besides the entity itself (the slot's key):
        the display settings, the open cloud (by identity) and the group's size. Scalars and
        references only: cheap enough for every redraw."""
        n = len(g.get("indices", [])) if g is not None else 0
        cloud = SameObject(self.win.full_points)
        bin_mm = float(self._uv_bin_mm_value())
        if kind == "cylinder":
            return ("cylinder", bin_mm, float(self._cylinder_vlim_mm(entry)), cloud, n)
        return ("plane", bin_mm, float(self._uv_vlim_mm()), float(self._plane_map_band_mm(entry)),
                str(self.win.settings.detection.compute_backend), cloud, n)

    def _uv_state(self, g: dict, entry: dict, kind: str) -> str:
        """``"fresh"`` (the slot holds the map for the current key), ``"none"`` (it holds that
        there is no map, or that computing it failed) or ``"missing"``."""
        slot = self.win.aux_peek(entry)
        if slot.get("uv_key") != self._uv_key(g, entry, kind):
            return "missing"
        if slot.get("uv_none"):
            return "none"
        if slot.get("uv") is None or slot.get("residual_hist") is None or slot.get("uv_local_idx") is None:
            return "missing"
        return "fresh"

    def _store_uv(self, entry: dict, key: tuple, data: dict | None, none_reason: str = "") -> None:
        """Put the map of ``entry`` (or that it has none: ``none_reason``) in its slot under ``key``;
        its u-v axes are replaced only by a new map's."""
        slot = self.win.aux(entry)
        for k in _UV_DERIVED_KEYS:
            slot.pop(k, None)
        slot["uv_key"] = key
        if data is None:
            slot["uv_none"] = none_reason
        else:
            slot.update(data)

    def _uv_computation(self, g: dict, entry: dict, kind: str):
        """A function computing the map of ``entry`` from copies of its inputs (it reads nothing of
        the window: it runs off the UI thread), or None without points."""
        if self.win.full_points.size == 0 or len(g.get("indices", [])) == 0:
            return None
        pts = self.win.full_points[g["indices"]]
        entry = dict(entry)
        bin_mm = float(self._uv_bin_mm_value())
        if kind == "cylinder":
            vlim = float(self._cylinder_vlim_mm(entry))
            mask = None
            local = entry.get("inlier_local")
            if local is not None and len(local) > 0:
                mask = np.zeros(len(pts), dtype=bool)
                idx = np.asarray(local, dtype=np.int64)
                mask[idx[(idx >= 0) & (idx < len(pts))]] = True
                if int(np.count_nonzero(mask)) < 3:
                    mask = None
            return lambda: cylinder_uv_data(pts, entry, mask, bin_mm=bin_mm, vlim_mm=vlim)
        vlim = float(self._uv_vlim_mm())
        band = float(self._plane_map_band_mm(entry))
        basis = self.win.aux_peek(entry).get("uv_basis")
        basis = None if basis is None else dict(basis)
        backend = self.win.settings.detection.compute_backend

        def plane_map():
            # Residual map uses a wider height band than fit inliers so sticker tops show.
            mask = np.abs(plane_from_json(entry).signed_distances(pts)) <= band
            if not np.any(mask):
                raise ValueError("no point within the residual map's band")
            return plane_uv_data(pts, entry, mask, bin_mm=bin_mm, vlim_mm=vlim, band_mm=band, basis=basis,
                                 compute_backend=backend)

        return plane_map

    def ensure_uv(self, g: dict, entry: dict, kind: str) -> dict | None:
        """The map of ``entry`` (its ``uv``), computed now when missing (off the UI thread, input
        dropped meanwhile) and kept in its slot; None when it has none. Afterwards the slot always
        holds a result for the current key (the map, or why there is none), so a missing map
        means only "not tried yet". It pumps: for user actions and run_pending_uv; drawing uses
        what the slot holds."""
        state = self._uv_state(g, entry, kind)
        if state == "fresh":
            return self.win.aux(entry)["uv"]
        if state == "none":
            return None
        key = self._uv_key(g, entry, kind)
        no_map = _CYLINDER_NO_MAP if kind == "cylinder" else PLANE_NO_MAP
        try:
            fn = self._uv_computation(g, entry, kind)
            if fn is None:
                self._store_uv(entry, key, None, NO_CLOUD)
                return None
            data = self.win.compute_with_pump(fn)
        except ValueError:  # too few points for a map
            self._store_uv(entry, key, None, no_map)
            return None
        except Exception as e:  # remembered: not computed (nor reported) again for the same inputs
            self._store_uv(entry, key, None, f"Residual map failed: {e}")
            raise
        self._store_uv(entry, key, data)
        return data["uv"]

    def _ensure_cylinder_uv(self, g: dict, cyl_entry: dict) -> dict | None:
        return self.ensure_uv(g, cyl_entry, "cylinder")

    def _ensure_uv_samples(self, g: dict, plane_entry: dict) -> dict | None:
        """Build per-point u/v/r samples on demand (selection / refit)."""
        samples = self.win.aux(plane_entry).get("uv_samples")
        if (
            samples is not None
            and "local_idx" in samples
            and samples.get("basis") == "minrect"
        ):
            return samples
        local = self.win.aux(plane_entry).get("uv_local_idx")
        basis = self.win.aux(plane_entry).get("uv_basis")
        if local is None or len(local) == 0:
            if self.ensure_plane_uv(g, plane_entry) is None:
                return None
            local = self.win.aux(plane_entry).get("uv_local_idx")
            basis = self.win.aux(plane_entry).get("uv_basis")
        if local is None or len(local) == 0 or self.win.full_points.size == 0:
            return None
        pts = np.asarray(self.win.full_points[g["indices"]][local], dtype=np.float64)
        plane = plane_from_json(plane_entry)
        if basis is not None and basis.get("basis") == "minrect":
            u = np.asarray(basis["u"], dtype=np.float64)
            v = np.asarray(basis["v"], dtype=np.float64)
            center = np.asarray(basis["center"], dtype=np.float64)
            uu = (pts - center) @ u
            vv = (pts - center) @ v
            r = plane.signed_distances(pts)
        else:
            uv = residual_uv_map(
                pts,
                plane,
                mask=None,
                bin_size_mm=self._uv_bin_mm_value(),
                return_points=True,
                compute_backend=self.win.settings.detection.compute_backend,
            )
            uu, vv, r = uv["u"], uv["v"], uv["r"]
        self.win.aux(plane_entry)["uv_samples"] = {
            "u": np.asarray(uu, dtype=np.float32),
            "v": np.asarray(vv, dtype=np.float32),
            "r": np.asarray(r, dtype=np.float32),
            "local_idx": np.asarray(local, dtype=np.int32),
            "basis": "minrect",
        }
        return self.win.aux(plane_entry)["uv_samples"]

    @staticmethod
    def _residual_hist_from_r(r: np.ndarray, *, threshold_mm: float, mad_mm: float | None = None) -> dict | None:
        return residual_hist_from_r(r, threshold_mm=threshold_mm, mad_mm=mad_mm)

    def _hist_for_current_uv_rect(self, plane_entry: dict) -> dict | None:
        thr = float(self._uv_vlim_mm())
        if self._uv_rect is None:
            hist = self.win.aux(plane_entry).get("residual_hist")
            if hist is not None:
                return hist
        g = self.win.active_group()
        if g is None:
            return self.win.aux(plane_entry).get("residual_hist")
        samples = self._ensure_uv_samples(g, plane_entry)
        if samples is None:
            return self.win.aux(plane_entry).get("residual_hist")
        u = samples["u"]
        v = samples["v"]
        r = samples["r"]
        if self._uv_rect is None:
            return self._residual_hist_from_r(r, threshold_mm=thr)
        u0, u1, v0, v1 = self._uv_rect
        sel = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
        return self._residual_hist_from_r(r[sel], threshold_mm=thr)

    def _uv_hist_scope(self, plane_entry: dict | None) -> str:
        if self._uv_rect is not None:
            return "selection"
        return "full face"

    def find_plane(self, g: dict | None, plane_index: int) -> dict | None:
        """Plane ``plane_index`` of group ``g``'s fit, or None."""
        if g is None or g.get("fit") is None:
            return None
        planes = g["fit"].get("planes") or []
        return next(
            (x for x in planes if int(x.get("plane_index", 0)) == int(plane_index)),
            None,
        )

    def active_plane_entry(self) -> dict | None:
        """The active group's current plane (its first when none is chosen), or None without a fitted plane."""
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            return None
        planes = g["fit"].get("planes") or []
        if not planes:
            return None
        p = self.find_plane(g, self.win._active_plane_index)
        return p if p is not None else planes[0]

    def _find_cylinder(self, g: dict | None, cylinder_index: int) -> dict | None:
        if g is None or g.get("fit") is None:
            return None
        cylinders = g["fit"].get("cylinders") or []
        return next(
            (
                x
                for x in cylinders
                if int(x.get("cylinder_index", 0)) == int(cylinder_index)
            ),
            None,
        )

    def _active_cylinder_entry(self) -> dict | None:
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            return None
        cylinders = g["fit"].get("cylinders") or []
        if not cylinders:
            return None
        ci = int(self.win._active_cylinder_index)
        c = self._find_cylinder(g, ci)
        return c if c is not None else cylinders[0]

    def residual_map_prefers_cylinder(self, g: dict | None) -> bool:
        """Prefer cylinder s–z map when focus is cylinder or only cylinders exist."""
        if g is None or g.get("fit") is None:
            return False
        cylinders = g["fit"].get("cylinders") or []
        if not cylinders:
            return False
        planes = g["fit"].get("planes") or []
        focus = self.win._tree_focus
        if focus == "cylinder":
            return True
        if focus in ("plane", "circle"):
            return False
        # Group focus: cylinder-only groups.
        return not planes

    def _uv_rect_local_indices(self, plane_entry: dict) -> np.ndarray:
        """Group-local indices of points inside the current u–v rectangle."""
        if self._uv_rect is None:
            raise UserError("no u–v rectangle selected")
        g = self.win.active_group()
        if g is None:
            raise UserError("no active group")
        samples = self._ensure_uv_samples(g, plane_entry)
        if samples is None or "local_idx" not in samples:
            raise UserError("u–v samples missing; Fit the plane again first")
        u0, u1, v0, v1 = self._uv_rect
        sel = (
            (samples["u"] >= u0)
            & (samples["u"] <= u1)
            & (samples["v"] >= v0)
            & (samples["v"] <= v1)
        )
        return np.asarray(samples["local_idx"][sel], dtype=np.int64)

    def _sync_uv_action_buttons(self):
        has_rect = self._uv_rect is not None
        g = self.win.active_group()
        cyl_mode = self.residual_map_prefers_cylinder(g)
        p = None if cyl_mode else self.active_plane_entry()
        has_promoted = bool(
            g is not None
            and g.get("fit")
            and any(
                "selection_refit" in (x.get("reasons") or [])
                for x in (g["fit"].get("planes") or [])
            )
        )
        current = self._uv_current
        if self.uv_refit_btn is not None:
            self.uv_refit_btn.setEnabled(has_rect and not cyl_mode and current)
        if self.uv_fit_circle_btn is not None:
            can_fit = p is not None and not cyl_mode and current
            self.uv_fit_circle_btn.setEnabled(can_fit)
            if not can_fit or has_rect:  # waiting for a click only without a selection
                self.uv_fit_circle_btn.setChecked(False)
        if self.uv_clear_rect_btn is not None:
            self.uv_clear_rect_btn.setEnabled(has_rect)
        if self.uv_clear_refit_btn is not None:
            self.uv_clear_refit_btn.setEnabled(has_promoted and not cyl_mode)
        self.win.feature_panel.sync_feature_buttons()

    def _binned_uv_mean(
        self,
        u: np.ndarray,
        v: np.ndarray,
        r: np.ndarray,
        u_edges: np.ndarray,
        v_edges: np.ndarray,
        *,
        vlim_mm: float,
    ) -> dict:
        """Mean signed residual on an existing (u, v) grid."""
        counts, _, _ = np.histogram2d(u, v, bins=[u_edges, v_edges])
        sums, _, _ = np.histogram2d(u, v, bins=[u_edges, v_edges], weights=r)
        with np.errstate(invalid="ignore"):
            mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        return {
            "mean": mean,
            "counts": counts,
            "u_edges": np.asarray(u_edges, dtype=np.float64),
            "v_edges": np.asarray(v_edges, dtype=np.float64),
            "vlim_mm": float(vlim_mm),
            "n_used": int(len(r)),
            "bin_mm": float(self._uv_bin_mm_value()),
            "bins_uv": (int(len(u_edges) - 1), int(len(v_edges) - 1)),
        }

    def _active_uv_map(self, plane_entry: dict) -> dict | None:
        thr = float(self._uv_vlim_mm())
        uv = self.win.aux(plane_entry).get("uv")
        if uv is not None:
            uv["vlim_mm"] = thr
        return uv

    def _set_uv_rect_buttons(self, enabled: bool):
        # Backward-compatible helper used by clear-plot paths.
        if not enabled:
            if self.uv_refit_btn is not None:
                self.uv_refit_btn.setEnabled(False)
            if self.uv_clear_rect_btn is not None:
                self.uv_clear_rect_btn.setEnabled(False)
            if self.uv_clear_refit_btn is not None:
                self.uv_clear_refit_btn.setEnabled(False)
            return
        self._sync_uv_action_buttons()

    def _persist_uv_rect_to_plane(self):
        p = self.active_plane_entry()
        if p is None:
            return
        self.win.aux(p)["uv_rect"] = None if self._uv_rect is None else tuple(self._uv_rect)

    def _restore_uv_rect_from_plane(self, plane_entry: dict):
        stored = self.win.aux(plane_entry).get("uv_rect")
        self._uv_rect = None if stored is None else tuple(stored)

    def _uv_meta_text(
        self,
        *,
        title: str,
        uv: dict,
        mad_um: float,
        status: str,
        hist: dict | None,
        plane_entry: dict | None = None,
    ) -> str:
        n_hist = int(hist["n_used"]) if hist else 0
        rect_note = ""
        if self._uv_rect is not None:
            u0, u1, v0, v1 = self._uv_rect
            kind = str((uv or {}).get("kind") or "plane")
            if kind == "cylinder":
                rect_note = (
                    f"  |  rect s[{u0:.1f},{u1:.1f}] z[{v0:.1f},{v1:.1f}] mm"
                    f"  |  {n_hist:,} sel pts"
                )
            else:
                rect_note = (
                    f"  |  rect u[{u0:.1f},{u1:.1f}] v[{v0:.1f},{v1:.1f}] mm"
                    f"  |  {n_hist:,} sel pts"
                )
        return (
            f"{title}  |  {uv['n_used']:,} pts  |  "
            f"base mad {mad_um:.0f} µm  |  {status}{rect_note}"
        )

    def _remove_uv_roi(self):
        if self._uv_roi is not None and self.win._uv_plot is not None:
            try:
                self._uv_roi.sigRegionChangeFinished.disconnect(self._on_uv_roi_finished)
            except Exception:
                pass
            try:
                self.win._uv_plot.removeItem(self._uv_roi)
            except Exception:
                pass
        self._uv_roi = None

    def _sync_uv_roi_item(self):
        """Keep an editable RectROI in sync with ``self._uv_rect``."""
        import pyqtgraph as pg

        if self.win._uv_plot is None:
            return
        if self._uv_rect is None:
            self._remove_uv_roi()
            return
        u0, u1, v0, v1 = self._uv_rect
        self._uv_roi_block = True
        try:
            if self._uv_roi is None:
                self._uv_roi = pg.RectROI(
                    [u0, v0],
                    [max(u1 - u0, 1e-6), max(v1 - v0, 1e-6)],
                    pen=pg.mkPen("#1a4a9a", width=1.5),
                    hoverPen=pg.mkPen("#2a6fdb", width=2.0),
                    handlePen=pg.mkPen("#1a4a9a"),
                    invertible=True,
                )
                self._uv_roi.addScaleHandle([1, 1], [0, 0])
                self._uv_roi.addScaleHandle([0, 0], [1, 1])
                self._uv_roi.addScaleHandle([1, 0], [0, 1])
                self._uv_roi.addScaleHandle([0, 1], [1, 0])
                self.win._uv_plot.addItem(self._uv_roi)
                self._uv_roi.sigRegionChangeFinished.connect(self._on_uv_roi_finished)
            else:
                self._uv_roi.setPos([u0, v0], update=False)
                self._uv_roi.setSize([max(u1 - u0, 1e-6), max(v1 - v0, 1e-6)])
        finally:
            self._uv_roi_block = False

    def _on_uv_roi_finished(self):
        if self._uv_roi_block or self._uv_roi is None:
            return
        pos = self._uv_roi.pos()
        size = self._uv_roi.size()
        u0, u1 = sorted((float(pos.x()), float(pos.x() + size.x())))
        v0, v1 = sorted((float(pos.y()), float(pos.y() + size.y())))
        if (u1 - u0) <= 0 or (v1 - v0) <= 0:
            return
        self._apply_uv_rect(u0, u1, v0, v1, from_roi=True)

    def _apply_uv_rect(self, u0, u1, v0, v1, *, from_roi: bool = False):
        if not self._uv_current:  # the map drawn is not the active entity's: its coordinates mean nothing
            return
        self._uv_rect = (float(u0), float(u1), float(v0), float(v1))
        p = self.active_plane_entry()
        if p is not None:
            self.win.aux(p)["uv_rect"] = self._uv_rect
        if not from_roi:
            self._sync_uv_roi_item()
        self._sync_uv_action_buttons()
        self._update_uv_view_hist()
        self._refresh_uv_hist_panel()

    def _on_uv_rect_selected(self, eclick, erelease):
        # Kept for compatibility; Cmd/Ctrl+drag / ROI handles call _apply_uv_rect.
        if eclick.xdata is None or erelease.xdata is None:
            return
        if eclick.ydata is None or erelease.ydata is None:
            return
        u0, u1 = sorted((float(eclick.xdata), float(erelease.xdata)))
        v0, v1 = sorted((float(eclick.ydata), float(erelease.ydata)))
        if (u1 - u0) <= 0 or (v1 - v0) <= 0:
            return
        self._apply_uv_rect(u0, u1, v0, v1)

    def _clear_uv_rect(self):
        p = self.active_plane_entry()
        if p is not None:
            self.win.aux(p)["uv_rect"] = None
        self._uv_rect = None
        self._remove_uv_roi()
        self._sync_uv_action_buttons()
        self._update_uv_view_hist()
        self._refresh_uv_hist_panel()

    def _clear_uv_refit(self):
        """Remove the last plane added by Refit selection on this group."""
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            return
        planes = g["fit"].get("planes") or []
        refits = [p for p in planes if "selection_refit" in (p.get("reasons") or [])]
        if refits:
            removed = refits[-1]
            i = planes.index(removed)
            rest = [p for p in planes if p is not removed]
            with self.win.model.transaction():
                self.win._remove_entities(g["id"], "plane", [int(removed.get("plane_index", 0))])
                if rest:
                    stay = rest[min(i, len(rest) - 1)]
                    self.win.model.select(g["id"], "plane", int(stay.get("plane_index", 0)))
            self.win.status(
                f"removed {g['name']}/{plane_label(removed)} "
                "(selection refit); earlier planes kept"
            )
            return
        self.win.status("no selection-refit plane to remove")

    def _on_fit_marker_pressed(self) -> None:
        """Fit marker: a rim fit on the selection, or wait for a click on the map."""
        btn = self.uv_fit_circle_btn
        if self._uv_rect is not None:
            btn.setChecked(False)
            btn.setEnabled(False)  # until the fit is over (clicks meanwhile are dropped by guard)
            try:
                self.win.guard(self._fit_circle_uv_selection)
            finally:
                self._sync_uv_action_buttons()
        elif btn.isChecked():
            self.win.status("Fit marker: click a sticker on the u–v map (Esc to cancel)")
        else:
            self.win.status("Fit marker cancelled")

    def _on_uv_click(self, u: float, v: float) -> bool:
        """A plain click on the map: fits a marker when Fit marker waits for one."""
        btn = self.uv_fit_circle_btn
        if btn is None or not btn.isChecked() or not btn.isEnabled() or not self._uv_current:
            return False
        btn.setChecked(False)  # one click, one fit
        self.win.guard(lambda: self._fit_marker_at_click(u, v))
        return True

    # A click fit whose centre lands farther than this from the click is
    # reported: a seed several mm off can end on a different circle.
    CLICK_MOVED_WARN_MM = 3.0

    def _marker_target(self):
        """``(g, p, local, pts, plane, diam)`` for a marker fit on the active face.

        ``local``: group-local indices of the u–v map points; ``pts``: the
        group's points.
        """
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            raise UserError("no fitted active group")
        p = self.active_plane_entry()
        if p is None:
            raise UserError("no supporting plane; Fit a plane first")
        if self.win.aux(p).get("uv") is None and self.ensure_plane_uv(g, p) is None:
            raise UserError("u–v map missing; Fit the plane again first")
        samples = self._ensure_uv_samples(g, p)
        if samples is None:
            raise UserError("u–v samples missing; Fit the plane again first")
        pts = self.win.full_points[g["indices"]]
        local = np.asarray(samples["local_idx"], dtype=np.int64)
        return g, p, local, pts, plane_from_json(p), float(self.win.uv_diameter_mm_spin.value())

    def _fit_circle_uv_selection(self):
        """Fit marker with a u–v selection: a rim fit on the selected points (known Φ)."""
        if self._uv_rect is None:
            raise UserError("select a u–v rectangle first")
        g, p, _, pts, plane, diam = self._marker_target()
        local = self._uv_rect_local_indices(p)
        n_sel = int(len(local))
        if n_sel < 20:
            raise UserError(f"too few points in selection ({n_sel}; need ≥ 20)")
        self.win.status(
            f"fitting marker on {g['name']}/{plane_label(p)} (Φ={diam:.3f} mm, {n_sel:,} selected pts) ..."
        )
        self.win.pump()
        t0 = time.perf_counter()
        cir_res = robust_fit_circle(
            pts[local], threshold=FIT_MAX_THRESHOLD_MM, seed=0, plane=plane,
            diameter_mm=diam, diameter_fixed=True, ransac_iterations=800,
        )
        # every rim fit ends with the same finish (a narrow band about the radius)
        try:
            cir_res, band, _rounds = rim_fit_finish(pts, plane, diam, np.asarray(cir_res.circle.center),
                                                    threshold=FIT_MAX_THRESHOLD_MM)
            local = band
        except ValueError as e:
            raise UserError(f"no rim around the selection's circle: {e}") from e
        self.win.aux(p)["uv_rect"] = tuple(self._uv_rect)
        if self._store_rim_fit(g, p, pts, local, cir_res, "uv_selection", time.perf_counter() - t0,
                               note="marker on selection"):
            self._clear_uv_rect()  # pressing Fit marker again does not fit the same points again

    def _fit_marker_at_click(self, u: float, v: float) -> None:
        """Fit marker by a click: the same rim fit, on annuli re-centred from the click.

        Matches a hand-selected rim fit when the click is within ~2 mm of the
        sticker centre (real stickers); the status says how far it moved.
        """
        g, p, local, pts, plane, diam = self._marker_target()
        b = self.win.aux(p)["uv_basis"]
        click = np.asarray(b["center"], float) + u * np.asarray(b["u"], float) + v * np.asarray(b["v"], float)
        R = 0.5 * diam
        near = self._precise_circle_near(g, p, plane, click, 1.5 * R)
        if near is not None:
            self.win.status(f"{near} is already fitted there (rim fit); select its rim to refit it")
            return
        self.win.status(f"fitting marker near u={u:.1f} v={v:.1f} (Φ={diam:.3f} mm) ...")
        self.win.pump()
        t0 = time.perf_counter()
        try:
            cir_res, sel = rim_fit_from_seed(pts[local], plane, diam, click, threshold=FIT_MAX_THRESHOLD_MM)
        except ValueError as e:
            self.win.status(f"no rim of Φ {diam:.2f} mm near u={u:.1f} v={v:.1f} ({e})")
            return
        center = np.asarray(cir_res.circle.center, dtype=np.float64)
        same = self._precise_circle_near(g, p, plane, center, MATCH_MM)
        if same is not None:
            self.win.status(f"the fit ended on {same} (a rim fit already); click nearer the sticker centre")
            return
        moved = float(np.linalg.norm(np.cross(center - click, plane.normal)))
        far = (
            [f"centre {moved:.1f} mm from the click: check the circle (click nearer the centre)"]
            if moved > self.CLICK_MOVED_WARN_MM else []
        )
        self._store_rim_fit(g, p, pts, local[sel], cir_res, "rim_click", time.perf_counter() - t0,
                            note=f"marker from a click, moved {moved:.1f} mm", warnings=far)

    def _precise_circle_near(self, g, p, plane, xyz, radius):
        """Name of a stored rim-fit circle on this face within ``radius`` (in-plane) of ``xyz``."""
        for c in (g.get("fit") or {}).get("circles") or []:
            if int(c.get("support_plane_index", -1)) != int(p.get("plane_index", 0)):
                continue
            if "circular_feature" not in (c.get("reasons") or []):
                continue
            d = np.asarray(c["center"], dtype=np.float64) - xyz
            if float(np.linalg.norm(np.cross(d, plane.normal))) <= radius:
                return str(c.get("name") or f"cir{c.get('circle_index', 0)}")
        return None

    def _store_rim_fit(self, g, p, pts, local, cir_res, how, fit_s, *, note, warnings=()) -> bool:
        """Store a rim fit (``how``: uv_selection / rim_click) as the next circle of ``g``
        (through feature_panel.store_marker_circles: one sticker, one circle).

        ``warnings`` are kept with the circle (Markers table, status). False:
        nothing stored (the user kept the circle already there).
        """
        circle_entry = rim_circle_entry(cir_res, pts, local, plane_index=int(p.get("plane_index", 0)), how=how,
                                        group_indices=g["indices"], features=self.win.settings.features,
                                        warnings=warnings)
        h, csig = circle_entry["normal_offset_mm"], circle_entry["center_sigma_mm"]
        stored = self.win.feature_panel.store_marker_circles(g, [circle_entry])
        if stored is None:
            return False
        circle_entry = stored[0]
        name = circle_entry["name"]
        n_circles = len(self.win.model.group(g["id"]).entities("circle"))
        timing = {
            "group": f"{g['name']}/{name}",
            "n_pts": int(len(local)),
            "compute": resolve_compute_backend(self.win.settings.detection.compute_backend, n_points=int(len(local))),
            "ransac_backend": self.win.settings.detection.ransac_backend,
            "multi": False,
            "fit_kind": "circle",
            "fit_s": fit_s,
            "uv_s": 0.0,
            "total_s": fit_s,
            "wall_s": fit_s,
            "circles": [circle_entry],
        }
        self.win.log_fit_timing(timing, kind="uv_circle")
        mad = float(cir_res.stats_inliers.get("mad_sigma") or 0.0)
        extra = "" if csig is None else f" center σ≈{csig*1e3:.0f}um"
        extra += "" if h is None else f" height {h*1e3:+.0f}um"
        self.win.status(
            f"{g['name']}: {name} Φ={cir_res.circle.diameter_mm:.3f}mm "
            f"radial mad≈{mad*1e3:.0f}um{extra} {cir_res.status} "
            f"({note} / {plane_label(p)}; {n_circles} circle(s) on this group)"
            + "".join(f"  ⚠ {w}" for w in warnings)
        )
        return True

    def _refit_uv_selection(self):
        """Fit the u–v selection and append it as the next plane (p1, p2, …)."""
        if self._uv_rect is None:
            raise UserError("select a u–v rectangle first")
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            raise UserError("no fitted active group")
        planes = g["fit"].get("planes") or []
        if not planes:
            raise UserError("no planes to refit")
        p = self.active_plane_entry()
        if p is None:
            raise UserError("no planes to refit")
        if self.win.aux(p).get("uv") is None and self.ensure_plane_uv(g, p) is None:
            raise UserError("u–v map missing; Fit the plane again first")
        samples = self._ensure_uv_samples(g, p)
        if samples is None:
            raise UserError("u–v samples missing; Fit the plane again first")
        local = self._uv_rect_local_indices(p)
        n_sel = int(len(local))
        if n_sel < 50:
            raise UserError(f"too few points in selection ({n_sel}; need ≥ 50)")

        pts = self.win.full_points[g["indices"]]
        subset = pts[local]
        backend = self.win.settings.detection.ransac_backend
        min_pts = min(1000, max(50, n_sel // 5))
        compute = resolve_compute_backend(
            self.win.settings.detection.compute_backend, n_points=n_sel
        )
        self.win.status(
            f"refitting {g['name']}/p{p['plane_index']} on {n_sel:,} selected pts "
            f"({compute}) ..."
        )
        self.win.pump()

        t0 = time.perf_counter()
        res = extract_main_plane(
            subset,
            MainPlaneParams(
                ransac_backend=backend,
                max_threshold_mm=FIT_MAX_THRESHOLD_MM,
                min_points=min_pts,
                compute_backend=self.win.settings.detection.compute_backend,
            ),
            clicked=None,
            coarse_plane=plane_from_json(p).as_array(),
        )
        t_fit = time.perf_counter()
        if res.n_main < 50:
            raise UserError("refit produced too few main-component points")

        mad = float(res.fit.stats_inliers["mad_sigma"])
        bimodal = bool(
            bimodality_flag(
                res.plane.signed_distances(subset[res.main_mask]),
                mad,
            )
        )
        inlier_local = np.asarray(local, dtype=np.int64)[res.main_mask]
        next_index = max(int(x.get("plane_index", 0)) for x in planes) + 1
        entry = {
            "plane_index": next_index,
            **plane_to_json(res.plane),
            "n_points": int(res.n_main),
            "status": res.status,
            "reasons": list(res.reasons) + ["selection_refit"],
            "bimodal": bimodal,
            "mad_sigma_mm": mad,
            "threshold_mm": float(res.fit.threshold),
            "source_plane_index": int(p["plane_index"]),
            "n_selected": n_sel,
            "inlier_local": inlier_local,
        }
        self.win.aux(p)["uv_rect"] = tuple(self._uv_rect)
        # the new plane's map keeps the u-v axes of the one it was selected on
        self.win.aux(entry)["uv_basis"] = self.win.aux(p).get("uv_basis")
        self.ensure_uv(g, entry, "plane")
        t_end = time.perf_counter()
        timing = {
            "group": f"{g['name']}/p{next_index}",
            "n_pts": n_sel,
            "compute": compute,
            "ransac_backend": backend,
            "multi": False,
            "fit_s": t_fit - t0,
            "uv_s": t_end - t_fit,
            "total_s": t_end - t0,
            "wall_s": t_end - t0,
            "planes": [{
                "plane_index": next_index,
                "status": res.status,
                "n_points": int(res.n_main),
                "mad_sigma_mm": mad,
                "bimodal": bimodal,
            }],
        }
        self.win.log_fit_timing(timing, kind="selection_refit")
        fit = self.win._group_fit(g["id"])
        fit["planes"] = [*fit.get("planes", []), entry]
        with self.win.model.transaction():
            self.win.model.update_group(g["id"], fit=fit)
            self.win.model.select(g["id"], "plane", next_index)
        self.win.status(
            f"{g['name']}/p{next_index} from selection on {g['name']}/p{p['plane_index']} "
            f"({n_sel:,} pts) → mad {mad*1e3:.0f} µm  |  {res.status}"
            + (" BIMODAL" if bimodal else "")
            + f"  |  {self.win._fit_timing_status(timing)}"
            + f"  |  import as {g['name']}_{plane_id_token(entry)}  |  fit.log"
        )

    def _update_uv_view_hist(self):
        if self.win._uv_view is None:
            return
        p = self.active_plane_entry()
        if p is None:
            return
        self.win._uv_view["hist"] = self._hist_for_current_uv_rect(p)
        self.win._uv_view["plane_entry"] = p

    def _refresh_uv_hist_panel(self):
        """Update only the histogram + meta after a u–v rectangle change."""
        if self.win._uv_view is None or self._hist_plot is None:
            return
        view = self.win._uv_view
        uv = view["uv"]
        hist = view["hist"]
        p = view.get("plane_entry") or self.active_plane_entry()
        vlim_um = float(uv["vlim_mm"]) * 1e3
        scope = self._uv_hist_scope(p)
        self._draw_hist(
            hist, vlim_um=vlim_um, mad_um=view["mad_um"], scope=scope
        )
        if self.uv_meta_label is not None:
            self.uv_meta_label.setText(
                self._uv_meta_text(
                    title=view["title"],
                    uv=uv,
                    mad_um=view["mad_um"],
                    status=view["status"],
                    hist=hist,
                    plane_entry=p,
                )
            )

    def _clear_uv_plot(self, msg: str = "Fit a plane or cylinder to see residuals.", *, keep_zoom: bool = False):
        """Empty the map and histogram, saying ``msg``; ``keep_zoom``: the same entity is drawn
        again soon (its map is being computed), keep the view range for it."""
        if not keep_zoom:
            self._uv_shown_key = None
        self._uv_current = False
        if self.uv_meta_label is not None:
            self.uv_meta_label.setText(msg)
        self.win._uv_view = None
        self._uv_rect = None
        self._remove_uv_roi()
        self._set_uv_rect_buttons(False)
        if self.win._uv_plot is not None:
            self.win.feature_panel.remove_feature_overlay()
        if self._uv_img is not None:
            self._uv_img.clear()
        if self.win._uv_plot is not None:
            self.win._uv_plot.setTitle("residual map")
            self.win._uv_plot.setLabel("bottom", "u / s (mm)")
            self.win._uv_plot.setLabel("left", "v / z (mm)")
        self._clear_hist_items()
        if self._hist_plot is not None:
            self._hist_plot.setTitle("no data")
        self.win.view_inputs_changed()  # the u-v basis (the outline's input) may have changed

    def _clear_hist_items(self):

        if self._hist_plot is None:
            return
        if self._hist_bar is not None:
            try:
                self._hist_plot.removeItem(self._hist_bar)
            except Exception:
                pass
            self._hist_bar = None
        for line in self._hist_lines:
            try:
                self._hist_plot.removeItem(line)
            except Exception:
                pass
        self._hist_lines = []

    def _draw_hist(self, hist: dict | None, *, vlim_um: float, mad_um: float, scope: str):
        import pyqtgraph as pg

        if self._hist_plot is None:
            return
        self._clear_hist_items()
        if hist is not None and hist.get("counts") is not None and hist["n_used"] > 0:
            edges_um = np.asarray(hist["edges_mm"], dtype=np.float64) * 1e3
            counts = np.asarray(hist["counts"], dtype=np.float64)
            centers = 0.5 * (edges_um[:-1] + edges_um[1:])
            width = float(edges_um[1] - edges_um[0]) if len(edges_um) > 1 else 1.0
            cmap = self._uv_cmap or rdbu_r_colormap()
            brushes = []
            pens = []
            for c in centers:
                t = 0.5 + 0.5 * float(np.clip(c / max(vlim_um, 1e-9), -1.0, 1.0))
                qcol = cmap.map(t, mode="qcolor")
                brushes.append(pg.mkBrush(qcol))
                pens.append(pg.mkPen("#4a4a4a", width=0.5))
            self._hist_bar = pg.BarGraphItem(
                x=centers,
                height=counts,
                width=width * 0.92,
                brushes=brushes,
                pens=pens,
            )
            self._hist_plot.addItem(self._hist_bar)
            mad = float(hist.get("mad_mm", mad_um / 1e3)) * 1e3
            for x, style in (
                (0.0, Qt.SolidLine),
                (+mad, Qt.DashLine),
                (-mad, Qt.DashLine),
            ):
                line = pg.InfiniteLine(
                    pos=x,
                    angle=90,
                    pen=pg.mkPen("#333333" if x == 0.0 else "#666666", width=1, style=style),
                )
                self._hist_plot.addItem(line)
                self._hist_lines.append(line)
            n_out = int(hist.get("n_outside", 0))
            out_note = f"  ·  {n_out} outside" if n_out else ""
            threshold_um = float(hist.get("threshold_mm", vlim_um / 1e3)) * 1e3
            self._hist_plot.setTitle(
                f"{scope}  ·  ±{threshold_um:.0f} µm"
                f"  ·  mad {mad:.0f} µm{out_note}",
                size="9pt",
            )
            self._hist_plot.setXRange(-vlim_um, vlim_um, padding=0.02)
            ymax = float(counts.max()) if counts.size else 1.0
            self._hist_plot.setYRange(0.0, ymax * 1.05, padding=0.0)
        else:
            self._hist_plot.setTitle("no points in selection", size="9pt")

    def _redraw_uv_view(self, *, keep_selector: bool = False):
        from PySide6.QtCore import QRectF

        if self.win._uv_view is None or self._uv_img is None or self.win._uv_plot is None:
            return
        view = self.win._uv_view
        uv = view["uv"]
        hist = view["hist"]
        title = view["title"]
        mad_um = view["mad_um"]
        status = view["status"]
        p = view.get("plane_entry") or self.active_plane_entry()
        vlim_um = float(uv["vlim_mm"]) * 1e3

        mean = np.asarray(uv["mean"], dtype=np.float64) * 1e3
        # ImageItem: row = v, col = u (matches former mean.T pcolormesh).
        img = np.array(mean.T, copy=True)
        img[~np.isfinite(img)] = np.nan
        ue = np.asarray(uv["u_edges"], dtype=np.float64)
        ve = np.asarray(uv["v_edges"], dtype=np.float64)
        self._uv_img.setImage(img, autoLevels=False)
        self._uv_img.setLevels([-vlim_um, vlim_um])
        if self._uv_cmap is not None:
            self._uv_img.setLookupTable(self._uv_cmap.getLookupTable(nPts=256))
        self._uv_img.setRect(QRectF(ue[0], ve[0], ue[-1] - ue[0], ve[-1] - ve[0]))
        if self._uv_cbar is not None:
            self._uv_cbar.setLevels((-vlim_um, vlim_um))

        kind = str(uv.get("kind") or view.get("kind") or "plane")
        if kind == "cylinder":
            map_title = f"{title}  ·  s–z map (radial)"
            if self.win._uv_plot is not None:
                self.win._uv_plot.setLabel("bottom", "s = r·θ (mm)")
                self.win._uv_plot.setLabel("left", "z axial (mm)")
        else:
            map_title = f"{title}  ·  u–v map"
            if self.win._uv_plot is not None:
                self.win._uv_plot.setLabel("bottom", "u (mm)")
                self.win._uv_plot.setLabel("left", "v (mm)")
        self.win._uv_plot.setTitle(map_title, size="9pt")
        # Keep view range stable when toggling base/refit on the same axes.
        if keep_selector or self._uv_rect is not None:
            pass
        else:
            self.win._uv_plot.getViewBox().autoRange()

        scope = self._uv_hist_scope(p) if kind != "cylinder" else "cylinder radial"
        self._draw_hist(hist, vlim_um=vlim_um, mad_um=mad_um, scope=scope)
        self._sync_uv_roi_item()
        self._sync_uv_action_buttons()
        self.win.feature_panel.draw_feature_overlay()

        if self.uv_meta_label is not None:
            self.uv_meta_label.setText(
                self._uv_meta_text(
                    title=title,
                    uv=uv,
                    mad_um=mad_um,
                    status=status,
                    hist=hist,
                    plane_entry=p,
                )
            )

    def _draw_uv(
        self,
        uv: dict,
        hist: dict | None,
        *,
        title: str,
        mad_um: float,
        status: str,
        plane_entry: dict | None = None,
        kind: str = "plane",
    ):
        # Keep the zoom while the same face is redrawn (e.g. after a circle is added).
        key = (
            self.win.active_group_id,
            kind,
            None if plane_entry is None else entity_signature(plane_entry),
        )
        same_face = key == self._uv_shown_key
        self._uv_shown_key = key
        self._uv_current = True
        self.win._uv_view = {
            "uv": uv,
            "hist": hist,
            "title": title,
            "mad_um": mad_um,
            "status": status,
            "plane_entry": plane_entry,
            "kind": kind,
        }
        self._redraw_uv_view(keep_selector=same_face)

    def ensure_plane_uv(self, g: dict, plane_entry: dict) -> dict | None:
        return self.ensure_uv(g, plane_entry, "plane")

    def _uv_target(self):
        """``(group, entry, kind)`` whose map the dock shows, or the message to show instead."""
        g = self.win.active_group()
        if g is None or g.get("fit") is None:
            return "Fit a plane or cylinder to see residuals."
        if self.residual_map_prefers_cylinder(g):
            c = self._active_cylinder_entry()
            return "No cylinders in fit." if c is None else (g, c, "cylinder")
        p = self.active_plane_entry()
        return "No planes in fit." if p is None else (g, p, "plane")

    def _schedule_uv(self) -> None:
        """Compute the missing map soon, outside the notification or pump that asked (once)."""
        if self._uv_scheduled:
            return
        self._uv_scheduled = True
        QTimer.singleShot(0, self.win, self._on_uv_timer)

    def _on_uv_timer(self) -> None:
        """Not a user action (no busy message, no refusal): while an action pumps (a model
        notification may be pumping too), wait for it quietly and try again."""
        self._uv_scheduled = False
        if self.win.closed:
            return
        if self.win.pumping:
            self._uv_scheduled = True
            QTimer.singleShot(50, self.win, self._on_uv_timer)
            return
        try:
            with self.win._rendering_held():
                self.run_pending_uv()
        except Exception as e:  # remembered in the slot (not computed again for the same inputs)
            report_exception(e, "residual map")

    def run_pending_uv(self) -> None:
        """Compute the active entity's map if it is missing (off the UI thread) and draw it. Runs
        outside notifications and pumps (the timer, waiting while an action pumps)."""
        target = self._uv_target()
        if isinstance(target, str):
            return
        g, entry, kind = target
        try:
            if self._uv_state(g, entry, kind) == "missing":
                self.ensure_uv(g, entry, kind)
        finally:  # drawn whatever came out (a failure is remembered in the slot and shown)
            self.show_uv_for_selection()

    def show_uv_for_selection(self):
        """Show the residual map and histogram of the active plane or cylinder from its slot. Never
        computes (it runs in model notifications): missing data is scheduled (run_pending_uv)."""
        target = self._uv_target()
        if isinstance(target, str):
            self._clear_uv_plot(target)
            return
        g, entry, kind = target
        if kind == "cylinder":
            self._uv_rect = None
            self._remove_uv_roi()
            title = f"{g['name']} / cyl{int(entry.get('cylinder_index', 0))}"
        else:
            title = f"{g['name']} / {plane_label(entry)}"
            self._restore_uv_rect_from_plane(entry)
        state = self._uv_state(g, entry, kind)
        if state == "missing":
            same = (self.win.active_group_id, kind, entity_signature(entry)) == self._uv_shown_key
            self._clear_uv_plot(f"computing the residual map of {title} ...", keep_zoom=same)
            self._schedule_uv()
            return
        if state == "none":
            self._clear_uv_plot(str(self.win.aux_peek(entry).get("uv_none")))
            return
        slot = self.win.aux(entry)
        if kind == "cylinder":
            uv, hist = slot["uv"], slot.get("residual_hist")
            mad_um = float(entry.get("mad_sigma_mm") or 0.0) * 1e3
        else:
            uv = self._active_uv_map(entry) or slot["uv"]
            hist = self._hist_for_current_uv_rect(entry)
            mad_um = float(entry["mad_sigma_mm"]) * 1e3
        self._draw_uv(uv, hist, title=title, mad_um=mad_um, status=str(entry.get("status", "")),
                      plane_entry=entry, kind=kind)
        self.win.view_inputs_changed()  # the u-v basis (the outline's input) may have changed
