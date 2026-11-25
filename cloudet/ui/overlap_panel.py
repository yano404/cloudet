"""Register: the overlap check of two scans (the Overlap dock).

The computation is :mod:`cloudet.registration.overlap` (GUI-free; ``cloudet check-overlap``). The
dock picks a pair (two scans, or the edge selected in the Registration dock's table), runs the check
off the UI thread, and shows its summary, its cubes in a table, a map of the cubes over the 3D view
coloured by the difference (or its ratio to the predicted 1σ), and a section through a chosen cube:
the original points of both scans in a ±1 mm slab, along the line (mm) against the normal (µm).
The map is drawn by the window's view listener (:meth:`sync_map`), like the other overlays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError
from cloudet.ui.widgets import UI_STYLE

MAP_ACTOR = "overlap_map"
MODES = (("difference", "B − A (µm)"), ("ratio", "ratio to σ (poses)"), ("ratio_delta", "ratio to σ (poses + δ)"))
CELL_COLUMNS = ("x", "y", "z", "B − A µm", "spread µm", "σ µm", "ratio", "ratio δ", "n B")


def summary_rows(result) -> list[tuple[str, str]]:
    """The summary of an overlap check as (label, value) rows."""
    s = result.summary
    if not s.get("n_cells"):
        return [("cubes", "0 (no overlap found)")]
    rows = [("cubes", f"{s['n_cells']}"), ("median B − A", f"{s['median_um']:.0f} µm"),
            ("RMS", f"{s['rms_um']:.0f} µm"), ("mean predicted σ (poses)", f"{s['mean_sigma_um']:.0f} µm"),
            ("|ratio| median (p90)", f"{s['ratio_abs_median']:.2f} ({s['ratio_abs_p90']:.1f})"),
            ("|ratio| with δ median (p90)", f"{s['ratio_delta_abs_median']:.2f} ({s['ratio_delta_abs_p90']:.1f})"),
            ("cubes over 3σ (with δ)", f"{s['frac_ratio_over_3'] * 100:.0f}% ({s['frac_ratio_delta_over_3'] * 100:.0f}%)")]
    if "tilt_urad" in s:
        rows += [("tilt", f"{s['tilt_urad']:.0f} µrad over {s['tilt_cells']} cubes"),
                 ("tilt predicted σ (with δ)", f"{s['tilt_sigma_urad']:.0f} ({s['tilt_sigma_delta_urad']:.0f}) µrad")]
    e = s.get("edge") or {}
    if "chi2" in e:
        rows.append(("edge χ²/dof", f"{e['chi2'] / max(e['dof'], 1):.2f}"))
    return rows


def cell_values(result, mode: str) -> np.ndarray:
    if mode == "ratio":
        return np.array([c.ratio for c in result.cells])
    if mode == "ratio_delta":
        return np.array([c.ratio_delta for c in result.cells])
    return np.array([c.median_um for c in result.cells])


def _perp(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


class OverlapPanel:
    """The Overlap dock (Register workspace)."""

    a_combo = None
    b_combo = None
    mode_combo = None
    summary_table = None
    cell_table = None
    dir_combo = None
    length_spin = None
    info_label = None

    def __init__(self, win):
        self.win = win
        self.result = None
        self.clouds: dict = {}  # registered-frame clouds of the checked pair (for sections)
        self.transforms: dict = {}
        self._map_key = None
        self._bar_title: str | None = None
        self.section_dialog = None
        self.last_section: dict | None = None

    # ------------------------------------------------------------------ dock

    def build_dock(self) -> None:
        dock = QDockWidget("Overlap check", self.win)
        dock.setObjectName("dockOverlap")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        title = QLabel("OVERLAP CHECK")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        hint = QLabel("Where two registered scans overlap: B's surface from A's, per cube (µm), against the "
                      "predicted 1σ of the registration (poses; with δ: and each scan's surface error).")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        row = QHBoxLayout()
        self.a_combo, self.b_combo = QComboBox(), QComboBox()
        row.addWidget(QLabel("A"))
        row.addWidget(self.a_combo, 1)
        row.addWidget(QLabel("B"))
        row.addWidget(self.b_combo, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        edge_btn = QPushButton("From selected edge")
        edge_btn.setObjectName("secondaryBtn")
        edge_btn.setToolTip("The pair of the edge selected in the Registration dock's table")
        edge_btn.clicked.connect(lambda: self.win._guard(self.pair_from_edge, busy=False))
        row.addWidget(edge_btn)
        run_btn = QPushButton("Check")
        run_btn.setObjectName("primaryBtn")
        run_btn.clicked.connect(lambda: self.win._guard(self.run))
        row.addWidget(run_btn)
        clear_btn = QPushButton("Clear map")
        clear_btn.setObjectName("secondaryBtn")
        clear_btn.clicked.connect(lambda: self.win._guard(lambda: self.set_result(None), busy=False))
        row.addWidget(clear_btn)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Colour"))
        self.mode_combo = QComboBox()
        for key, label in MODES:
            self.mode_combo.addItem(label, key)
        self.mode_combo.currentIndexChanged.connect(lambda _=0: self.win._view_inputs_changed())
        row.addWidget(self.mode_combo, 1)
        lay.addLayout(row)
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels(["", ""])
        self.summary_table.horizontalHeader().setVisible(False)
        self.summary_table.verticalHeader().setVisible(False)
        self.summary_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.summary_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.summary_table, stretch=2)
        self.cell_table = QTableWidget(0, len(CELL_COLUMNS))
        self.cell_table.setHorizontalHeaderLabels(list(CELL_COLUMNS))
        self.cell_table.verticalHeader().setVisible(False)
        self.cell_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.cell_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.cell_table.setSelectionMode(QTableWidget.SingleSelection)
        self.cell_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(self.cell_table, stretch=3)
        row = QHBoxLayout()
        row.addWidget(QLabel("Section"))
        self.dir_combo = QComboBox()
        self.dir_combo.addItem("along u", "u")
        self.dir_combo.addItem("along v", "v")
        row.addWidget(self.dir_combo)
        self.length_spin = QDoubleSpinBox()
        self.length_spin.setRange(20.0, 2000.0)
        self.length_spin.setValue(300.0)
        self.length_spin.setSuffix(" mm")
        row.addWidget(self.length_spin)
        sec_btn = QPushButton("Show section")
        sec_btn.setObjectName("secondaryBtn")
        sec_btn.setToolTip("Through the selected cube: both scans' original points in a ±1 mm slab")
        sec_btn.clicked.connect(lambda: self.win._guard(self.show_section, busy=False))
        row.addWidget(sec_btn)
        lay.addLayout(row)
        self.info_label = QLabel("")
        self.info_label.setObjectName("muted")
        self.info_label.setWordWrap(True)
        lay.addWidget(self.info_label)
        dock.setWidget(w)
        dock.setMinimumWidth(340)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.overlap_dock = dock
        if self.win.registration_dock is not None:
            self.win.tabifyDockWidget(self.win.registration_dock, dock)
        dock.setVisible(False)
        self.fill_scans()

    def fill_scans(self) -> None:
        """The scan choices: the project's enabled scans."""
        if self.a_combo is None:
            return
        ids = self.win.scans_panel.project_scan_ids()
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
        if self.result is not None and (self.result.a not in ids or self.result.b not in ids):
            self.set_result(None)

    # ------------------------------------------------------------------ actions

    def set_pair(self, a: str, b: str) -> None:
        self.a_combo.setCurrentText(a)
        self.b_combo.setCurrentText(b)

    def pair_from_edge(self) -> None:
        t = self.win.registration_panel.rg_edge_table
        row = t.currentRow() if t is not None else -1
        if row < 0:
            raise UserError("select an edge in the Registration dock's table first")
        self.set_pair(t.item(row, 0).text(), t.item(row, 1).text())

    def run(self) -> None:
        from cloudet.registration.overlap import check_overlap
        from cloudet.registration.run import load_transforms

        root = self.win._ms_root
        if root is None:
            raise UserError("open a multi-scan project first")
        a, b = self.a_combo.currentText(), self.b_combo.currentText()
        if not a or not b or a == b:
            raise UserError("choose two different scans")
        transforms = load_transforms(root) or {}
        if a not in transforms or b not in transforms:
            raise UserError("both scans need a registration (Adjust first)")
        clouds: dict = {}
        self.win._status(f"overlap check {a}–{b}: reading both clouds ...")
        result = self.win._compute_with_pump(lambda: check_overlap(Path(root), a, b, clouds=clouds))
        doc_edges = {(e["source"], e["target"]): e for e in (self.win._rg_doc or {}).get("edges", [])}
        e = doc_edges.get((a, b)) or doc_edges.get((b, a))
        if e:
            result.summary["edge"] = {k: e[k] for k in ("used", "reason", "chi2", "dof") if k in e}
        self.clouds, self.transforms = clouds, transforms
        self.set_result(result)
        s = result.summary
        self.win._status(f"overlap {a}–{b}: {s.get('n_cells', 0)} cubes"
                         + (f", median {s['median_um']:.0f} µm, RMS {s['rms_um']:.0f} µm" if s.get("n_cells") else ""))

    def set_result(self, result) -> None:
        self.result = result
        rows = [] if result is None else summary_rows(result)
        self.summary_table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.summary_table.setItem(i, 0, QTableWidgetItem(k))
            self.summary_table.setItem(i, 1, QTableWidgetItem(v))
        cells = [] if result is None else result.cells
        self.cell_table.setRowCount(len(cells))
        for i, c in enumerate(cells):
            vals = (*(f"{x:.0f}" for x in c.center), f"{c.median_um:.0f}", f"{c.spread_um:.0f}", f"{c.sigma_um:.0f}",
                    f"{c.ratio:.2f}", f"{c.ratio_delta:.2f}", f"{c.n_b}")
            for j, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.cell_table.setItem(i, j, item)
        if result is None:
            self.clouds = {}
            self.info_label.setText("")
        else:
            self.info_label.setText(f"{result.a} (A) – {result.b} (B); cubes of {result.params.get('block_mm', 0):g} mm; "
                                    "select a cube for its section")
        self.win._view_inputs_changed()  # the map is an input of the 3D view

    def mode(self) -> str:
        return str(self.mode_combo.currentData()) if self.mode_combo is not None else "difference"

    def show_section(self) -> None:
        from cloudet.registration.overlap import section

        if self.result is None or not self.result.cells:
            raise UserError("check a pair first")
        row = self.cell_table.currentRow()
        if row < 0:
            raise UserError("select a cube in the table first")
        c = self.result.cells[row]
        n = np.asarray(c.normal)
        u, v = _perp(n)
        d = u if self.dir_combo.currentData() == "u" else v
        a, b = self.result.a, self.result.b
        cut = section(self.clouds[a], self.clouds[b], c.center, d, n, length_mm=float(self.length_spin.value()),
                      half_mm=1.0)
        self.last_section = cut
        self._section_dialog(cut, f"{a} (A) and {b} (B) through ({', '.join(f'{x:.0f}' for x in c.center)}), "
                                  f"{self.dir_combo.currentText()}, ±1 mm")

    def _section_dialog(self, cut: dict, title: str) -> None:
        import pyqtgraph as pg

        if self.section_dialog is None:
            dlg = QDialog(self.win)
            dlg.setWindowTitle("Overlap section")
            lay = QVBoxLayout(dlg)
            plot = pg.PlotWidget()
            plot.setBackground("w")
            plot.addLegend()
            plot.setLabel("bottom", "along the line (mm)")
            plot.setLabel("left", "along the normal (µm)")
            plot.showGrid(x=True, y=True, alpha=0.3)
            lay.addWidget(plot)
            dlg.resize(820, 420)
            dlg.plot = plot
            self.section_dialog = dlg
        plot = self.section_dialog.plot
        plot.clear()
        plot.setTitle(title, size="9pt")
        for name, colour in (("a", (31, 119, 180, 140)), ("b", (255, 127, 14, 140))):
            s, h = cut[name]
            plot.plot(s, h, pen=None, symbol="o", symbolSize=3, symbolPen=None, symbolBrush=pg.mkBrush(*colour),
                      name=f"{'A' if name == 'a' else 'B'} ({len(s):,} points)")
        self.section_dialog.show()
        self.section_dialog.raise_()

    # ------------------------------------------------------------------ 3D map (view listener)

    def sync_map(self) -> None:
        """Draw (or remove) the map of the cubes over the 3D view, in the open scan's frame; only when
        its inputs changed (result, colour mode, open scan, view frame)."""
        plotter = self.win.plotter
        if plotter is None:
            return
        res = self.result
        cur = self.win._ms_current
        key = None if res is None or not res.cells or cur not in self.transforms else (
            id(res), self.mode(), cur, None if self.win._view_frame is None else id(self.win._view_frame))
        if key == self._map_key:
            return
        self._map_key = key
        plotter.remove_actor(MAP_ACTOR, render=False)
        if self._bar_title is not None:
            try:  # removing the actor may have removed its bar already
                plotter.remove_scalar_bar(self._bar_title, render=False)
            except KeyError:
                pass
            self._bar_title = None
        if key is None:
            return
        import pyvista as pv

        from cloudet.ui.view_coords import to_view_points

        half = 0.45 * float(res.params.get("block_mm", 100.0))
        to_open = np.linalg.inv(self.transforms[cur])
        verts, faces = [], []
        for k, c in enumerate(res.cells):
            n = np.asarray(c.normal)
            u, v = _perp(n)
            ctr = np.asarray(c.center)
            quad = [ctr + su * half * u + sv * half * v for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            verts += quad
            faces += [4, 4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3]
        P = np.asarray(verts)
        P = P @ to_open[:3, :3].T + to_open[:3, 3]
        P = to_view_points(self.win._view_frame, P)
        mesh = pv.PolyData(P, np.asarray(faces))
        vals = cell_values(res, self.mode())
        mesh.cell_data["value"] = vals
        lim = 5.0 if self.mode() != "difference" else max(50.0, float(np.percentile(np.abs(vals), 90)))
        label = dict(MODES)[self.mode()]
        plotter.add_mesh(mesh, scalars="value", cmap="RdBu_r", clim=(-lim, lim), name=MAP_ACTOR, opacity=0.85,
                         show_edges=False, scalar_bar_args={"title": label, "vertical": True}, render=False,
                         reset_camera=False)
        self._bar_title = label
