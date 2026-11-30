"""Measure's Residuals dock (stage 4): the single-scan Residuals tab (f1682aa) for a group over the scans.

For the plane selected in the Groups tab (p0, p1…, once fitted: its merged plane), the u–v map of the
signed residuals (µm, the blue–white–red map, a colour bar) and their histogram, over the group's points of
every scan in it (registered frame; those within the map's height band) — saved or not: shown as soon as the
plane is fitted (F), as f1682aa's map was (D95). Cmd/Ctrl+drag on the map selects a
rectangle: the group's points in it refitted give its next plane p1, p2… (:meth:`FacesPanel.add_plane`, kept
until Save All), as f1682aa's selection refit did. The map's data are the shared pure functions
(:func:`cloudet.ui.uv_data.plane_uv_data`); Mark's Face dock (``uv_panel``) is not involved.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.plane import mad_sigma
from cloudet.ui.constants import FIT_MAX_THRESHOLD_MM
from cloudet.ui.errors import UserError
from cloudet.ui.uv_data import plane_uv_data
from cloudet.ui.uv_plot import UVSelectViewBox, rdbu_r_colormap
from cloudet.ui.widgets import UI_STYLE

_NO_PLANE = "Select a group's plane and Fit it (F) to see its residuals."


class ResidualsPanel:
    """The Residuals dock of Measure: map, histogram, rectangle → a new plane of the group."""

    dock = None
    meta_label = None
    bin_spin = None
    range_spin = None
    plot = None
    hist_plot = None

    def __init__(self, win):
        self.win = win
        self._glw = None
        self._img = None
        self._cbar = None
        self._cmap = None
        self._hist_items: list = []
        self.shown = None  # (name, k, the plane's record id): what the map is of
        self.data = None  # the shown map's data (plane_uv_data's dict) and its source
        self.message = _NO_PLANE

    # ------------------------------------------------------------------ the dock

    def build_dock(self) -> None:
        dock = QDockWidget("Residuals", self.win)
        dock.setObjectName("dockMeasureResiduals")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        title = QLabel("RESIDUALS")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        self.meta_label = QLabel(_NO_PLANE)
        self.meta_label.setObjectName("muted")
        self.meta_label.setWordWrap(True)
        lay.addWidget(self.meta_label)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.bin_spin = QDoubleSpinBox()
        self.bin_spin.setRange(0.1, 50.0)
        self.bin_spin.setDecimals(2)
        self.bin_spin.setValue(2.0)
        self.bin_spin.setSuffix(" mm")
        self.bin_spin.setToolTip("Residual-map bin pitch (mm per pixel) in the face plane (u–v)")
        self.range_spin = QDoubleSpinBox()
        self.range_spin.setRange(50.0, 5000.0)
        self.range_spin.setDecimals(0)
        self.range_spin.setSingleStep(50.0)
        self.range_spin.setValue(FIT_MAX_THRESHOLD_MM * 1e3)
        self.range_spin.setSuffix(" µm")
        self.range_spin.setToolTip("Colour bar / histogram half-range (±), and the height band of the points shown")
        row = QHBoxLayout()
        row.addWidget(QLabel("bin"))
        row.addWidget(self.bin_spin)
        row.addWidget(QLabel("range ±"))
        row.addWidget(self.range_spin)
        apply = QPushButton("Apply display")
        apply.setObjectName("secondaryBtn")
        apply.clicked.connect(lambda: self.win.guard(lambda: self.show_selected(force=True)))
        row.addWidget(apply)
        row.addStretch(1)
        form.addRow(row)
        lay.addLayout(form)
        hint = QLabel("Cmd/Ctrl+drag on the map: the rectangle refitted as the group's next plane (p1, p2…). "
                      "Wheel zoom / drag pan.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self._build_plots(lay)
        dock.setWidget(w)
        dock.setMinimumWidth(320)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.measure_uv_dock = dock
        self.dock = dock

    def _build_plots(self, lay) -> None:
        try:
            import pyqtgraph as pg

            pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
            self._cmap = rdbu_r_colormap()
            self._glw = pg.GraphicsLayoutWidget()
            self._glw.setBackground("#f7f7f5")
            self._glw.setMinimumHeight(220)
            vb = UVSelectViewBox.create(self._on_rect)
            self.plot = self._glw.addPlot(row=0, col=0, viewBox=vb, title="u–v map")
            self.plot.setLabel("bottom", "u (mm)")
            self.plot.setLabel("left", "v (mm)")
            self.plot.showGrid(x=True, y=True, alpha=0.15)
            self._img = pg.ImageItem(axisOrder="row-major")
            self.plot.addItem(self._img)
            v = float(self.range_spin.value())
            self._cbar = pg.ColorBarItem(values=(-v, v), colorMap=self._cmap, label="µm", interactive=False, width=14)
            self._glw.addItem(self._cbar, row=0, col=1)
            self._cbar.setImageItem(self._img)
            self.hist_plot = self._glw.addPlot(row=1, col=0, colspan=2)
            self.hist_plot.setLabel("bottom", "residual", units="µm")
            self.hist_plot.setLabel("left", "count")
            self.hist_plot.showGrid(x=True, y=True, alpha=0.15)
            self._glw.ci.layout.setRowStretchFactor(0, 3)
            self._glw.ci.layout.setRowStretchFactor(1, 2)
            lay.addWidget(self._glw, stretch=1)
        except Exception as e:  # pyqtgraph missing: said in the dock
            self._glw = self.plot = self.hist_plot = self._img = None
            err = QLabel(f"pyqtgraph unavailable:\n{e}")
            err.setObjectName("muted")
            lay.addWidget(err)

    # ------------------------------------------------------------------ what is shown

    def show_selected(self, *, force: bool = False) -> None:
        """The selected group's selected plane, if fitted (drawn again only when it changed, or ``force``)."""
        fp = self.win.faces_panel
        if self.dock is None or fp.tree is None or self.win.workspace != "measure":
            return
        name, k = fp.selected_name, fp.selected_plane
        fit = fp.fit_of(name, k) if name is not None else None  # of the group as it is now
        gone = name is not None and name in fp.deleted
        if name is None or not fit or "error" in fit or fit.get("normal") is None or gone:
            why = (f"{fp.shown_name(name)} is deleted (Save All writes it)" if gone else
                   _NO_PLANE if name is None or not fit else
                   f"{fp.shown_name(name)}/p{k}: {fit.get('error', 'not fitted')}")
            self._clear(why)
            return
        key = (name, k, id(fit), tuple(sorted(fp.excluded_scans(name))))
        if key == self.shown and not force:
            return
        self.shown = key
        try:
            data = self.win.compute_with_pump(lambda: self._compute(name, k, fit))
        except ValueError as e:
            self._clear(f"{fp.shown_name(name)}/p{k}: {e}")
            return
        self.data = data
        self._draw(data, f"{fp.shown_name(name)}/p{k}")

    def _compute(self, name: str, k: int, fit: dict) -> dict:
        """The map over the group's points of every scan in it (registered), within the height band."""
        fp = self.win.faces_panel
        T = self.win.review_panel.registered()
        parts = [(sid, local @ T[sid][:3, :3].T + T[sid][:3, 3]) for sid, (local, _idx) in fp.member_points(name).items()
                 if sid in T]
        if not parts:
            raise ValueError("no scan's points of the group")
        P = np.vstack([p for _s, p in parts])
        n = np.asarray(fit["normal"], dtype=np.float64)
        n = n / np.linalg.norm(n)
        d = float(fit["d"])
        r = P @ n + d
        vlim = max(float(self.range_spin.value()) * 1e-3, 1e-4)
        band = max(vlim, float(FIT_MAX_THRESHOLD_MM))
        mask = np.abs(r) <= band
        if not np.any(mask):
            raise ValueError("no point within the map's band of the plane")
        entry = {"normal": n.tolist(), "d": d, "mad_sigma_mm": float(mad_sigma(r[mask]))}
        out = plane_uv_data(P, entry, mask, bin_mm=max(float(self.bin_spin.value()), 0.1), vlim_mm=vlim, band_mm=band,
                            basis=None, compute_backend=self.win.settings.detection.compute_backend)
        out.update(name=name, plane=k, scans=[s for s, _p in parts], mad_mm=entry["mad_sigma_mm"])
        return out

    def _clear(self, why: str) -> None:
        self.shown, self.data, self.message = None, None, why
        if self.meta_label is not None:
            self.meta_label.setText(why)
        if self._img is not None:
            self._img.clear()
            self.plot.setTitle("u–v map", size="9pt")
        self._clear_hist()

    def _clear_hist(self) -> None:
        for it in self._hist_items:
            try:
                self.hist_plot.removeItem(it)
            except Exception:
                pass
        self._hist_items = []

    def _draw(self, data: dict, title: str) -> None:
        import pyqtgraph as pg

        uv, hist = data["uv"], data["residual_hist"]
        vlim_um = float(uv["vlim_mm"]) * 1e3
        mad_um = float(data["mad_mm"]) * 1e3
        self.message = ""
        self.meta_label.setText(f"{title}: {uv['n_used']:,} points of {', '.join(data['scans'])} · mad {mad_um:.0f} µm · "
                                f"bin {uv['bin_mm']:g} mm (~{uv['bins_uv'][0]}×{uv['bins_uv'][1]})")
        if self._img is None:
            return
        img = np.array(np.asarray(uv["mean"], dtype=np.float64).T * 1e3, copy=True)
        img[~np.isfinite(img)] = np.nan
        ue, ve = np.asarray(uv["u_edges"], dtype=np.float64), np.asarray(uv["v_edges"], dtype=np.float64)
        self._img.setImage(img, autoLevels=False)
        self._img.setLevels([-vlim_um, vlim_um])
        self._img.setLookupTable(self._cmap.getLookupTable(nPts=256))
        self._img.setRect(QRectF(ue[0], ve[0], ue[-1] - ue[0], ve[-1] - ve[0]))
        self._cbar.setLevels((-vlim_um, vlim_um))
        self.plot.setTitle(f"{title}  ·  u–v map", size="9pt")
        self.plot.getViewBox().autoRange()
        self._clear_hist()
        if hist is None or not hist.get("n_used"):
            self.hist_plot.setTitle("no points", size="9pt")
            return
        edges = np.asarray(hist["edges_mm"], dtype=np.float64) * 1e3
        counts = np.asarray(hist["counts"], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
        brushes = [pg.mkBrush(self._cmap.map(0.5 + 0.5 * float(np.clip(c / max(vlim_um, 1e-9), -1, 1)), mode="qcolor"))
                   for c in centers]
        bar = pg.BarGraphItem(x=centers, height=counts, width=width * 0.92, brushes=brushes,
                              pens=[pg.mkPen("#4a4a4a", width=0.5)] * len(centers))
        self.hist_plot.addItem(bar)
        self._hist_items.append(bar)
        for x, style in ((0.0, Qt.SolidLine), (mad_um, Qt.DashLine), (-mad_um, Qt.DashLine)):
            line = pg.InfiniteLine(pos=x, angle=90, pen=pg.mkPen("#333333" if x == 0 else "#666666", width=1, style=style))
            self.hist_plot.addItem(line)
            self._hist_items.append(line)
        n_out = int(hist.get("n_outside", 0))
        self.hist_plot.setTitle(f"±{vlim_um:.0f} µm  ·  mad {mad_um:.0f} µm" + (f"  ·  {n_out} outside" if n_out else ""),
                                size="9pt")
        self.hist_plot.setXRange(-vlim_um, vlim_um, padding=0.02)
        self.hist_plot.setYRange(0.0, float(counts.max() or 1) * 1.05, padding=0.0)

    # ------------------------------------------------------------------ the rectangle

    def _on_rect(self, u0: float, u1: float, v0: float, v1: float) -> None:
        self.win.guard(lambda: self.refit_rect(u0, u1, v0, v1))

    def refit_rect(self, u0: float, u1: float, v0: float, v1: float) -> int:
        """The rectangle (map axes) refitted as the shown group's next plane; returns its number."""
        if self.data is None:
            raise UserError("no residual map: select a fitted plane of a group first")
        return self.win.faces_panel.add_plane(self.data["name"], self.data["plane"], self.data["uv_basis"],
                                              (u0, u1, v0, v1))
