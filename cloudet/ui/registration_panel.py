"""Registration dock (multi-scan projects): settings, ICP edges, adjustment, results.

Compute edges runs :func:`cloudet.registration.run.compute_edges` in a worker
thread (minutes for a dozen scans; cached pairs are skipped) and can be
cancelled; Adjust runs :func:`adjust_project` with the markers in
``registration/markers.json``. The settings are ``registration`` in the
project's ``settings.json`` and are saved when either runs. The tables show
the pairs that overlap (with the acceptance under the current settings) and
the per-scan result of the last saved adjustment.
"""

from __future__ import annotations

from dataclasses import asdict, fields

import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QMessageBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.project.store import RegistrationParams, save_settings
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.workers import Worker
from cloudet.registration.run import (
    EDGE_KEYS,
    OBSERVATION_KINDS,
    EdgeSet,
    UndeterminedScans,
    adjust_project,
    compute_edges,
    has_previous,
    kinds_text,
    load_edges,
    load_previous,
    load_registration,
    observation_kinds,
    pending_previous,
    recover_previous,
    restore_previous,
)
from cloudet.registration.photogrammetry import (
    UNITS,
    PhotoSet,
    describe_photogrammetry,
    load_matches,
    load_photogrammetry,
    match_project,
    read_photogrammetry_csv,
    save_matches,
    save_photogrammetry,
)
from cloudet.ui.widgets import UI_STYLE

EDGE_COLUMNS = ("Source", "Target", "Used", "Overlap", "Inliers", "Blocks", "RMS µm", "χ²/dof", "Note")
SCAN_COLUMNS = ("Scan", "Hops", "|d| mm", "σt µm", "σr µrad")

# (field, label, decimals (None = integer), minimum, maximum, tooltip)
NUMBER_FIELDS = (
    ("voxel_mm", "Thinning mm", 2, 0.1, 50.0, "Each scan is thinned to one point per cube of this size before ICP."),
    ("overlap_mm", "ICP radius mm", 2, 0.1, 50.0, "ICP correspondence radius; also the overlap test."),
    ("min_overlap_points", "Min overlap", None, 0, 10**8, "Pairs with fewer overlapping (thinned) points are not tried."),
    ("block_mm", "Block mm", 1, 1.0, 10000.0, "Residuals within cubes of this size are treated as correlated."),
    ("max_iterations", "ICP iterations", None, 1, 1000, "ICP iterations per pair."),
    ("long_sigma_mm", "δ mm", 3, 0.0, 10.0, "Error shared by a whole overlap, added to every edge (0 = none)."),
    ("min_blocks", "Min blocks", None, 0, 10**6, "Edges with fewer blocks are not used."),
    ("min_inliers", "Min inliers", None, 0, 10**8, "Edges with fewer inlier correspondences are not used."),
    ("sticker_sigma_normal_mm", "Sticker σn mm", 3, 0.001, 10.0,
     "A-priori sticker noise along its face normal (every sticker); variance components start from it."),
    ("sticker_sigma_tangent_mm", "Sticker σt mm", 3, 0.001, 10.0,
     "A-priori sticker noise in its face; variance components start from it."),
)
# Photogrammetry (registration/photogrammetry.json and its matches).
PHOTO_NUMBER_FIELDS = (
    ("photogrammetry_sigma_mm", "Photo σ mm", 3, 0.001, 100.0,
     "Photogrammetry noise per coordinate for points without a sigma of their own; "
     "variance components start from it."),
    ("photogrammetry_match_mm", "Match within mm", 2, 0.01, 1000.0,
     "A photogrammetry point and a sticker farther apart than this (after the similarity) are not paired."),
)
# The kinds of observation Adjust uses (the "Use" row): field -> tooltip.
USE_TIPS = {
    "use_cones": "Adjust with the cones (and other markers that are not stickers).",
    "use_stickers": "Adjust with the stickers. The photogrammetry is tied to the scans through them: "
                    "without stickers it has nothing to hold on to.",
    "use_edges": "Adjust with the used ICP edges.",
    "use_photogrammetry": "Adjust with the matched photogrammetry points (when there are any).",
}
PHOTO_CHECK_FIELDS = (
    ("photogrammetry_fixed_scale", "Hold photo scale",
     "Hold the photogrammetry scale at 1 (same units as the scans); otherwise it is estimated."),
    ("hold_photogrammetry", "Hold photo σ", "Variance components leave the photogrammetry noise as given."),
)
PHOTO_COLUMNS = ("Photo", "Sticker", "State", "Dist µm", "res n µm", "res t µm", "|res| µm")


class _PairsDialog(QDialog):
    """Three or more (sticker, photogrammetry point) pairs typed by hand."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Match from pairs")
        lay = QVBoxLayout(self)
        info = QLabel("At least 3 pairs, far apart and not in a line: the sticker name (S012) and "
                      "the photogrammetry point name. The rest is matched from their similarity.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(3, 2, self)
        self.table.setHorizontalHeaderLabels(["Sticker", "Photogrammetry point"])
        for r in range(3):
            for c in range(2):
                self.table.setItem(r, c, QTableWidgetItem(""))
        lay.addWidget(self.table)
        add = QPushButton("Add row")
        add.clicked.connect(lambda *_: self._add_row())
        lay.addWidget(add)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _add_row(self) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c in range(2):
            self.table.setItem(r, c, QTableWidgetItem(""))

    def pairs(self) -> list[tuple[str, str]]:
        out = []
        for r in range(self.table.rowCount()):
            m, p = (self.table.item(r, c).text().strip() if self.table.item(r, c) else "" for c in range(2))
            if m or p:
                if not (m and p):
                    raise UserError(f"row {r + 1}: give both the sticker and the point")
                out.append((m, p))
        return out


# Apply when matching / importing, not at Adjust.
NOT_AT_ADJUST = frozenset({"photogrammetry_match_mm", "photogrammetry_units"})
CHECK_FIELDS = (
    ("variance_components", "Variance components", "Re-weight markers and edges by variance component estimation."),
    (
        "hold_sticker_normal",
        "Hold sticker σn",
        "Variance components leave the sticker noise along the normal at Sticker σn "
        "(with few stickers seen by several scans it cannot be estimated).",
    ),
    (
        "hold_sticker_tangent",
        "Hold sticker σt",
        "Variance components leave the sticker noise in the face at Sticker σt.",
    ),
)


class _EdgeWorker(Worker):
    progress = Signal(str, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, root, params, force, parent=None):
        super().__init__(parent)
        self.root, self.params, self.force = root, params, force
        self.cancel = False

    def stop(self) -> None:
        """Stop after the pair being computed (finished pairs are kept)."""
        self.cancel = True

    def run(self):  # noqa: D401 - QThread entry point
        try:
            edges = compute_edges(
                self.root, self.params, force=self.force,
                progress=lambda msg, frac: self.progress.emit(msg, frac),
                cancelled=lambda: self.cancel,
            )
        except Exception as e:  # reported in the dock
            report_exception(e, "compute edges")
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.finished_ok.emit(edges)


def _item(text: str, *, grey: bool = False, align_right: bool = False) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    if grey:
        it.setForeground(QBrush(QColor(140, 140, 140)))
    if align_right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return it


class RegistrationPanel:
    """Registration dock."""

    rg_inputs = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services

    _rg_worker: _EdgeWorker | None = None
    _rg_edges: EdgeSet | None = None
    _rg_doc: dict | None = None
    rg_photo_table = None

    def _build_registration_dock(self) -> None:
        dock = QDockWidget("Registration", self.win)
        dock.setObjectName("dockRegistration")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        title = QLabel("REGISTRATION")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        self.rg_inputs: dict[str, QWidget] = {}
        for k, (name, label, dec, lo, hi, tip) in enumerate(NUMBER_FIELDS):
            if dec is None:
                box = QSpinBox()
                box.setRange(int(lo), int(hi))
                box.setGroupSeparatorShown(True)
            else:
                box = QDoubleSpinBox()
                box.setDecimals(dec)
                box.setRange(lo, hi)
                box.setSingleStep(10 ** -dec if dec else 1.0)
            box.setToolTip(tip + (" Changing it recomputes the edges." if name in EDGE_KEYS else ""))
            lab = QLabel(label + (" *" if name in EDGE_KEYS else ""))
            lab.setToolTip(box.toolTip())
            r, c = k // 2, k % 2
            grid.addWidget(lab, r, 2 * c)
            grid.addWidget(box, r, 2 * c + 1)
            box.valueChanged.connect(lambda _=None: self._rg_on_form_changed())
            self.rg_inputs[name] = box
        row = (len(NUMBER_FIELDS) + 1) // 2
        for k, (name, label, tip) in enumerate(CHECK_FIELDS):
            cb = QCheckBox(label)
            cb.setToolTip(tip)
            cb.toggled.connect(lambda _=None: self._rg_on_form_changed())
            grid.addWidget(cb, row + k // 2, 2 * (k % 2), 1, 2)
            self.rg_inputs[name] = cb
        lay.addLayout(grid)
        use = QHBoxLayout()
        use.setSpacing(8)
        lab = QLabel("Use")
        lab.setToolTip("The kinds of observation Adjust uses: leave one out to see what it pulls. "
                       "A kind left out gets no variance factor.")
        use.addWidget(lab)
        for _key, name, label in OBSERVATION_KINDS:
            cb = QCheckBox(label[0].upper() + label[1:])
            cb.setToolTip(USE_TIPS[name])
            cb.toggled.connect(lambda _=None: self._rg_on_form_changed())
            use.addWidget(cb)
            self.rg_inputs[name] = cb
        use.addStretch(1)
        lay.addLayout(use)
        note = QLabel("* recomputes the ICP edges; the others apply at Adjust.")
        note.setObjectName("muted")
        lay.addWidget(note)
        self._rg_build_photo_form(lay)

        btns = QHBoxLayout()
        self.rg_edges_btn = QPushButton("Compute edges")
        self.rg_edges_btn.setObjectName("primaryBtn")
        self.rg_edges_btn.setToolTip(
            "ICP between every overlapping pair of enabled scans (reads the clouds; minutes). "
            "Pairs whose clouds and * settings are unchanged are reused."
        )
        self.rg_edges_btn.clicked.connect(lambda: self.win._guard(self._rg_compute, busy=False))
        btns.addWidget(self.rg_edges_btn)
        self.rg_cancel_btn = QPushButton("Cancel")
        self.rg_cancel_btn.setObjectName("secondaryBtn")
        self.rg_cancel_btn.setToolTip("Stop after the current pair (finished pairs are kept).")
        self.rg_cancel_btn.clicked.connect(self._rg_cancel)
        self.rg_cancel_btn.hide()
        btns.addWidget(self.rg_cancel_btn)
        self.rg_adjust_btn = QPushButton("Adjust")
        self.rg_adjust_btn.setObjectName("primaryBtn")
        self.rg_adjust_btn.setToolTip(
            "Joint adjustment of the scans from registration/markers.json (export the stickers "
            "in the Markers dock first) and the used edges. Writes transforms.json and covariance.npz."
        )
        self.rg_adjust_btn.clicked.connect(lambda: self.win._guard(self._rg_adjust))
        btns.addWidget(self.rg_adjust_btn)
        self.rg_restore_btn = QPushButton("Restore previous")
        self.rg_restore_btn.setObjectName("secondaryBtn")
        self.rg_restore_btn.setToolTip("Swap the adjustment in use and the one before the last Adjust "
                                       "(the one replaced is kept: press again to swap back).")
        self.rg_restore_btn.clicked.connect(lambda: self.win._guard(self._rg_restore))
        btns.addWidget(self.rg_restore_btn)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.rg_progress = QProgressBar()
        self.rg_progress.setRange(0, 1000)
        self.rg_progress.setTextVisible(True)
        self.rg_progress.hide()
        lay.addWidget(self.rg_progress)

        self.rg_summary = QLabel("")
        self.rg_summary.setObjectName("muted")
        self.rg_summary.setWordWrap(True)
        self.rg_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.rg_summary)

        self.rg_edge_table = self._rg_table(EDGE_COLUMNS)
        lay.addWidget(self.rg_edge_table, stretch=3)
        self.rg_scan_table = self._rg_table(SCAN_COLUMNS)
        self.rg_scan_table.setToolTip(
            "Last saved adjustment: links from a fixed scan, displacement and 1σ (largest axis) "
            "of translation / rotation at the scan's center."
        )
        lay.addWidget(self.rg_scan_table, stretch=2)

        dock.setWidget(w)
        dock.setMinimumWidth(340)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.registration_dock = dock
        if self.win.markers_dock is not None:
            self.win.tabifyDockWidget(self.win.markers_dock, dock)
        dock.setVisible(False)

    @staticmethod
    def _rg_table(columns) -> QTableWidget:
        t = QTableWidget(0, len(columns))
        t.setHorizontalHeaderLabels(list(columns))
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        return t

    # ------------------------------------------------------------------
    # settings form
    # ------------------------------------------------------------------

    def _rg_build_photo_form(self, lay) -> None:
        title = QLabel("PHOTOGRAMMETRY")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        for k, (name, label, dec, lo, hi, tip) in enumerate(PHOTO_NUMBER_FIELDS):
            box = QDoubleSpinBox()
            box.setDecimals(dec)
            box.setRange(lo, hi)
            box.setSingleStep(10 ** -dec)
            box.setToolTip(tip)
            lab = QLabel(label)
            lab.setToolTip(tip)
            grid.addWidget(lab, 0, 2 * k)
            grid.addWidget(box, 0, 2 * k + 1)
            box.valueChanged.connect(lambda _=None: self._rg_on_form_changed())
            self.rg_inputs[name] = box
        units = QComboBox()
        units.addItems(list(UNITS))
        units.setToolTip("Units of the coordinates in an imported CSV (read in mm).")
        units.currentIndexChanged.connect(lambda _=None: self._rg_on_form_changed())
        grid.addWidget(QLabel("CSV units"), 1, 0)
        grid.addWidget(units, 1, 1)
        self.rg_inputs["photogrammetry_units"] = units
        for k, (name, label, tip) in enumerate(PHOTO_CHECK_FIELDS):
            cb = QCheckBox(label)
            cb.setToolTip(tip)
            cb.toggled.connect(lambda _=None: self._rg_on_form_changed())
            grid.addWidget(cb, 2 + k // 2, 2 * (k % 2), 1, 2)
            self.rg_inputs[name] = cb
        lay.addLayout(grid)
        btns = QHBoxLayout()
        imp = QPushButton("Import CSV…")
        imp.setObjectName("secondaryBtn")
        imp.setToolTip("Read the photogrammetry points (name, x, y, z[, sigma_mm | sx, sy, sz][, use][, note]) "
                       "into registration/photogrammetry.json.")
        imp.clicked.connect(lambda: self.win._guard(lambda: self._rg_photo_import()))
        match = QPushButton("Match")
        match.setObjectName("secondaryBtn")
        match.setToolTip("Find which point is which sticker from the layout alone (the frames share nothing), "
                         "in the last adjustment's frame. Fixed and excluded pairs are kept.")
        match.clicked.connect(lambda: self.win._guard(lambda: self._rg_photo_match()))
        hand = QPushButton("Match from pairs…")
        hand.setObjectName("secondaryBtn")
        hand.setToolTip("Give 3 or more pairs by hand; the rest is matched from them.")
        hand.clicked.connect(lambda: self.win._guard(self._rg_photo_match_by_hand))
        for b in (imp, match, hand):
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.rg_photo_summary = QLabel("")
        self.rg_photo_summary.setObjectName("muted")
        self.rg_photo_summary.setWordWrap(True)
        lay.addWidget(self.rg_photo_summary)
        self.rg_photo_table = self._rg_table(PHOTO_COLUMNS)
        self.rg_photo_table.setToolTip("Double-click a pair to exclude it (or use it again).")
        self.rg_photo_table.cellDoubleClicked.connect(
            lambda r, _c: self.win._guard(lambda: self._rg_photo_toggle(r)))
        lay.addWidget(self.rg_photo_table, stretch=1)

    # ------------------------------------------------------------------
    # photogrammetry
    # ------------------------------------------------------------------

    def _rg_run_dialog(self, dlg) -> int:
        return dlg.exec()

    def _rg_photo_import(self, path=None) -> None:
        root = self.win._ms_root
        if root is None:
            raise UserError("not a multi-scan project")
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.win, "Photogrammetry points", str(root),
                                                  "CSV / TSV (*.csv *.tsv *.txt);;All files (*)")
            if not path:
                return
        params = self._rg_params()
        self._rg_save_params(params)
        points = read_photogrammetry_csv(path, units=params.photogrammetry_units)
        old = load_photogrammetry(root)
        if old is not None and old.points:
            ans = QMessageBox.question(self.win, "Photogrammetry points",
                                       f"Replace the {len(old.points)} photogrammetry points with {len(points)}?")
            if ans != QMessageBox.Yes:
                return
        # no file-wide sigma: points without one take the dock's Photo σ
        save_photogrammetry(root, PhotoSet(points))
        self._rg_fill_photo()
        stale = load_matches(root) is not None
        lines = describe_photogrammetry(points, units=params.photogrammetry_units,
                                        default_sigma_mm=params.photogrammetry_sigma_mm)
        n_warn = len(lines) - 1
        self.win._status(f"photogrammetry: {lines[0]} read" + (f"; {n_warn} warning(s)" if n_warn else "")
                         + "; press Match" + (" (pairs of points that changed stop Adjust until then)" if stale else ""))

    def _rg_photo_match(self, pairs=None) -> None:
        root = self.win._ms_root
        if root is None:
            raise UserError("not a multi-scan project")
        params = self._rg_params()
        self._rg_save_params(params)
        try:
            res = match_project(root, params, pairs=pairs)
        except ValueError as e:
            raise UserError(f"photogrammetry not matched: {e}") from e
        self._rg_fill_photo()
        self.win._status(f"photogrammetry: {len(res.used_pairs())} matched, RMS {res.rms_mm * 1e3:.0f} µm"
                         + (f"; {len(res.warnings)} warning(s)" if res.warnings else "") + " — press Adjust")

    def _rg_photo_match_by_hand(self) -> None:
        dlg = _PairsDialog(self.win)
        if self._rg_run_dialog(dlg) != QDialog.Accepted:
            return
        self._rg_photo_match(pairs=dlg.pairs())

    def _rg_photo_toggle(self, row: int) -> None:
        """Exclude a pair, or use an excluded one again (saved at once)."""
        item = self.rg_photo_table.item(row, 0)
        res = load_matches(self.win._ms_root) if self.win._ms_root is not None else None
        if item is None or res is None:
            return
        photo = item.text()
        from dataclasses import replace as dc_replace

        pairs = [dc_replace(p, excluded=not p.excluded) if p.photo == photo else p for p in res.pairs]
        try:  # one point, one sticker: a pair whose point or sticker is paired again is refused
            res = dc_replace(res, pairs=pairs)
        except ValueError as e:
            raise UserError(f"{photo}: not used again: {e}") from e
        save_matches(self.win._ms_root, res)
        self._rg_fill_photo()
        self.win._status(f"photogrammetry {photo}: "
                         f"{next(p.state for p in pairs if p.photo == photo)} — press Adjust")

    def _rg_fill_photo(self) -> None:
        if self.rg_photo_table is None:
            return
        root = self.win._ms_root
        points = res = None
        if root is not None:
            try:
                points, res = load_photogrammetry(root), load_matches(root)
            except (OSError, ValueError) as e:
                self.rg_photo_summary.setText(f"photogrammetry: {e}")
                return
        doc = (self.win._rg_doc or {}).get("photogrammetry") or {}
        resid = {d["name"]: d for d in doc.get("points", [])}
        parts = []
        if points is None:
            parts.append("No photogrammetry points (Import CSV…).")
        else:
            # the same lines as `cloudet photogrammetry import` prints, from the saved points
            box = (self.rg_inputs or {}).get("photogrammetry_sigma_mm")
            lines = describe_photogrammetry(points.points, default_sigma_mm=None if box is None else box.value())
            parts.append(lines[0] + ".")
            parts += [f"⚠ {w.removeprefix('warning: ')}" for w in lines[1:]]
        if res is not None:
            used = res.used_pairs()
            parts.append(f"{len(used)} matched (RMS {res.rms_mm * 1e3:.0f} µm, max {res.max_mm * 1e3:.0f} µm; "
                         f"{len(res.unmatched_photo)} points and {len(res.unmatched_markers)} stickers not matched).")
            parts += [f"⚠ {w}" for w in res.warnings[:4]]
            if len(res.warnings) > 4:
                parts.append(f"… {len(res.warnings) - 4} more warning(s)")
        if doc.get("unused") and not doc.get("points"):
            parts.append(f"Adjusted without photogrammetry: none of its {len(doc['unused'])} matched points is on "
                         "a sticker a scan observes.")
        elif doc:
            std = doc.get("std", {})
            sim = doc.get("similarity", {})
            parts.append(f"Adjusted: scale {sim.get('scale', 1.0):.6f}"
                         + (f" ±{std['scale_ppm']:.0f} ppm" if std.get("scale_ppm") is not None else " (held)")
                         + f", rotation ±{std.get('rotation_urad', 0):.0f} µrad, translation ±{std.get('translation_mm', 0) * 1e3:.0f} µm.")
        self.rg_photo_summary.setText("  ".join(parts))
        pairs = [] if res is None else res.pairs
        t = self.rg_photo_table
        t.setSortingEnabled(False)
        t.setRowCount(len(pairs))

        def um(v, fmt):
            return "" if v is None else fmt.format(v * 1e3)

        for i, p in enumerate(pairs):
            d = resid.get(p.photo) if p.state != "excluded" else None
            r3 = None if d is None else float(np.linalg.norm(d.get("residual_mm") or [0, 0, 0]))
            cells = (p.photo, p.marker, p.state, um(p.distance_mm, "{:.0f}"),
                     um(None if d is None else d.get("residual_normal_mm"), "{:+.0f}"),
                     um(None if d is None else d.get("residual_tangent_mm"), "{:.0f}"), um(r3, "{:.0f}"))
            for j, text in enumerate(cells):
                it = _item(text, grey=p.state == "excluded", align_right=j >= 3)
                t.setItem(i, j, it)
        t.setSortingEnabled(True)

    def _rg_write_form(self, params: RegistrationParams) -> None:
        for name, box in self.rg_inputs.items():
            box.blockSignals(True)
            v = getattr(params, name)
            if isinstance(box, QCheckBox):
                box.setChecked(bool(v))
            elif isinstance(box, QComboBox):
                box.setCurrentText(str(v))
            else:
                box.setValue(v)
            box.blockSignals(False)
        self._rg_sync_holds()

    def _rg_params(self) -> RegistrationParams:
        vals = {}
        for f in fields(RegistrationParams):
            box = self.rg_inputs[f.name]
            if isinstance(box, QCheckBox):
                vals[f.name] = box.isChecked()
            elif isinstance(box, QComboBox):
                vals[f.name] = box.currentText()
            else:
                vals[f.name] = box.value()
        return RegistrationParams(**vals)

    def _rg_changed_since(self, used: dict) -> bool:
        """Settings that apply at Adjust differ from those of the adjustment
        ``used`` (keys only one of them has do not count)."""
        now = asdict(self._rg_params())
        return any(used[k] != now[k] for k in used.keys() & now.keys() if k not in NOT_AT_ADJUST)

    def _rg_save_params(self, params: RegistrationParams) -> None:
        if params != self.win.settings.registration:
            self.win.settings.registration = params
            save_settings(self.win._ms_root, self.win.settings)

    def _rg_on_form_changed(self) -> None:
        # The settings live in one place: the form commits them as they change.
        self._rg_sync_holds()
        self._rg_save_params(self._rg_params())
        self._rg_fill_edges()

    def _rg_sync_holds(self) -> None:
        """Holding a part of the sticker noise means something only under
        variance component estimation."""
        on = self.rg_inputs["variance_components"].isChecked()
        for name in ("hold_sticker_normal", "hold_sticker_tangent", "hold_photogrammetry"):
            self.rg_inputs[name].setEnabled(on)

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------

    def reload_registration(self) -> None:
        """Re-read the cached edges and the last adjustment of the project."""
        if self.rg_inputs is None:
            return
        multi = self.win._ms_root is not None
        register = multi and not self.win.scans_panel._ms_is_measure()
        if self.win.registration_dock is not None:
            self.win.registration_dock.setVisible(register)
        self._rg_edges, self.win._rg_doc = None, None
        if multi:
            if pending_previous(self.win._ms_root):  # a keep / restore cut short: made whole before reading
                try:
                    recover_previous(self.win._ms_root)
                except OSError as e:
                    self.win._status(f"registration: could not finish the last Adjust / Restore: {e}")
            self._rg_write_form(self.win.settings.registration)
            self._rg_edges = load_edges(self.win._ms_root, self.win._ms_scans)
            try:
                self.win._rg_doc = load_registration(self.win._ms_root)
            except (OSError, ValueError) as e:
                self.win._status(f"registration: {e}")
        self._rg_fill_edges()
        self._rg_fill_scans()
        self._rg_fill_photo()
        self._rg_sync_buttons()
        self.win.scans_panel._ms_on_transforms_changed()

    def _rg_sync_buttons(self) -> None:
        running = self._rg_worker is not None
        n = len(self.win.scans_panel.project_scan_ids()) if self.win._ms_root is not None else 0
        self.rg_edges_btn.setEnabled(not running and n >= 2)
        self.rg_adjust_btn.setEnabled(not running and n >= 1)
        prev, problem = None, ""
        if self.win._ms_root is not None:
            try:
                prev = load_previous(self.win._ms_root)
            except (OSError, ValueError) as e:
                problem = f"\n{e}"
        self.rg_restore_btn.setEnabled(not running and prev is not None)
        self.rg_restore_btn.setToolTip(
            "Swap the adjustment in use and the one before the last Adjust (the one replaced is kept: "
            "press again to swap back)." + problem + ("" if prev is None else
                                                      f"\nPrevious: {_when(prev)}, {kinds_text(prev)}" + _left_out(prev)))
        self.rg_cancel_btn.setVisible(running)
        self.rg_progress.setVisible(running)

    def _rg_fill_edges(self) -> None:
        t = self.rg_edge_table
        edges = self._rg_edges
        params = self._rg_params()
        recs = [r for r in edges.records.values() if r.status != "no_overlap"] if edges else []
        used_doc = {
            (e["source"], e["target"]): e for e in (self.win._rg_doc or {}).get("edges", [])
        }
        t.setRowCount(len(recs))
        for i, rec in enumerate(recs):
            ok, why = rec.acceptance(params)
            r = rec.result
            d = used_doc.get((rec.source, rec.target), {})
            chi = f"{d['chi2'] / d['dof']:.2f}" if d.get("dof") else ""
            cells = (
                (rec.source, False), (rec.target, False), ("yes" if ok else "no", False),
                (f"{rec.overlap_points:,}", True),
                (f"{r.n_inliers:,}" if r else "", True), (str(r.n_blocks) if r else "", True),
                (f"{r.rmse_mm * 1e3:.0f}" if r else "", True), (chi, True),
                (why or rec.message, False),
            )
            for j, (text, right) in enumerate(cells):
                t.setItem(i, j, _item(text, grey=not ok, align_right=right))
        self._rg_fill_summary()

    def _rg_fill_scans(self) -> None:
        t = self.rg_scan_table
        doc = self.win._rg_doc or {}
        diag = doc.get("scans", {})
        sids = self.win.scans_panel.project_scan_ids() if self.win._ms_root is not None else []
        t.setRowCount(len(sids))
        for i, sid in enumerate(sids):
            d = diag.get(sid)
            if d is None:
                why = ("left out: not determined by the observations used" if sid in doc.get("excluded_scans", [])
                       else "not in the last adjustment" if doc else "")
                cells = (sid, "", "", "", why)
                grey = True
            elif d.get("fixed"):
                cells = (sid, "0", "fixed", "", "")
                grey = False
            else:
                disp = sum(x * x for x in d["displacement_mm"]) ** 0.5
                cells = (
                    sid, str(d["hops"]), f"{disp:.3f}",
                    f"{d['translation_std_max_mm'] * 1e3:.0f}", f"{d['rotation_std_max_urad']:.0f}",
                )
                grey = False
            for j, text in enumerate(cells):
                t.setItem(i, j, _item(text, grey=grey, align_right=j > 0))

    def _rg_fill_summary(self) -> None:
        parts = []
        edges = self._rg_edges
        if edges is None or not edges.records:
            parts.append("No edges yet (Compute edges).")
        else:
            params = self._rg_params()
            n = len(edges.records)
            n_ov = sum(1 for r in edges.records.values() if r.status != "no_overlap")
            n_ok = len(edges.accepted(params))
            parts.append(f"{n} pairs: {n_ov} overlap, {n_ok} used with these settings.")
        doc = self.win._rg_doc
        if doc is None:
            parts.append("Not adjusted yet.")
        else:
            cls = "; ".join(
                f"{k} n={c['count']} VF {c['variance_factor']:.2f}"
                + (f" (w÷{c['weight_scale']:.2f})" if abs(c.get("weight_scale", 1.0) - 1.0) > 1e-6 else "")
                for k, c in doc.get("classes", {}).items()
            )
            conv = "" if doc.get("converged", True) else "  NOT CONVERGED"
            parts.append(f"Last adjustment {_when(doc)} with {kinds_text(doc)}{_left_out(doc)}: {cls}{conv}")
            if doc.get("params") and self._rg_changed_since(doc["params"]):
                parts.append("(settings changed since; Adjust again)")
        self.rg_summary.setText("  ".join(parts))

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------

    def _rg_compute(self, *, force: bool = False, wait: bool = False) -> None:
        if self.win._ms_root is None or self._rg_worker is not None:
            return
        params = self._rg_params()
        self._rg_save_params(params)
        worker = _EdgeWorker(self.win._ms_root, params, force, self.win)
        worker.progress.connect(self._rg_on_progress)
        worker.finished_ok.connect(self._rg_on_edges)
        worker.failed.connect(self._rg_on_failed)
        self._rg_worker = worker
        self.rg_progress.setValue(0)
        self.rg_progress.setFormat("starting …")
        self._rg_sync_buttons()
        worker.start()
        if wait:
            worker.wait()

    def _rg_cancel(self) -> None:
        if self._rg_worker is not None:
            self._rg_worker.stop()
            self.rg_progress.setFormat("cancelling after this pair …")

    def _rg_on_progress(self, msg: str, frac: float) -> None:
        self.rg_progress.setValue(int(1000 * max(0.0, min(1.0, frac))))
        self.rg_progress.setFormat(f"{msg}  (%p%)")

    def _rg_done(self) -> None:
        if self._rg_worker is not None:
            self._rg_worker.wait()
            self._rg_worker.deleteLater()
        self._rg_worker = None
        self._rg_sync_buttons()

    def _rg_on_edges(self, edges: EdgeSet) -> None:
        cancelled = self._rg_worker is not None and self._rg_worker.cancel
        self._rg_done()
        self._rg_edges = edges
        self._rg_fill_edges()
        n_ok = len(edges.accepted(self._rg_params()))
        self.win._status(
            f"edges {'cancelled; kept' if cancelled else 'done:'} {len(edges.records)} pairs, "
            f"{n_ok} usable — press Adjust"
        )

    def _rg_on_failed(self, msg: str) -> None:
        self._rg_done()
        self.rg_summary.setText(f"Compute edges failed: {msg}")
        self.win._status(f"error: {msg}")

    def _rg_adjust(self) -> None:
        if self.win._ms_root is None:
            raise UserError("not a multi-scan project")
        params = self._rg_params()
        self._rg_save_params(params)
        edges = self._rg_edges if self._rg_edges is not None else EdgeSet()
        try:
            try:
                res = adjust_project(self.win._ms_root, params, edges)
            except UndeterminedScans as e:
                if not self._rg_ask_leave_out(e.scans, params):
                    self.rg_summary.setText(f"Not adjusted: with {kinds_text({'used_observations': observation_kinds(params)})} "
                                            f"the positions of {', '.join(e.scans)} are not determined.")
                    self.win._status("not adjusted: some scans are not determined by the observations used")
                    return
                res = adjust_project(self.win._ms_root, params, edges, exclude=e.scans)
        except (ValueError, OSError) as e:
            self.reload_registration()  # what is on the disk now (a failed save was undone)
            self.rg_summary.setText(f"Adjustment failed: {e}")
            self.win._status(f"adjustment failed: {e}")
            return
        self.reload_registration()
        n_used = sum(1 for ok, _ in res.edge_status.values() if ok)
        n_obs = len(res.adjustment.observations)
        note = ("; hand-entered markers not exported yet are not used (Export markers…)"
                if self.win.scans_panel.markers_unexported() else "")
        left = f"; left out (no position): {', '.join(res.excluded)}" if res.excluded else ""
        self.win._status(f"adjusted {len(res.adjustment.scans)} scans from {n_obs} marker observations "
                         f"and {n_used} edges{left}{note}")

    def _rg_ask_leave_out(self, scans, params) -> bool:
        """Ask whether to adjust without the scans the observations used leave undetermined."""
        box = QMessageBox(self.win)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Scans not determined")
        box.setText(f"With {kinds_text({'used_observations': observation_kinds(params)})}, the positions of "
                    f"{', '.join(scans)} are not determined (nothing links them to the fixed scan, "
                    "or too weakly).")
        box.setInformativeText("Adjust without them? They get no position in this result "
                               "(the scan table and Review say so). Nothing has been written yet.")
        go = box.addButton("Adjust without them", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(go)
        box.exec()
        return box.clickedButton() is go

    def _rg_restore(self) -> None:
        if self.win._ms_root is None:
            raise UserError("not a multi-scan project")
        try:
            doc = restore_previous(self.win._ms_root)
        finally:
            self.reload_registration()  # what is on the disk, restored or not
        self.win._status(f"restored the adjustment of {_when(doc)} ({kinds_text(doc)}); "
                         "the one replaced is kept as previous")


def _when(doc: dict) -> str:
    return doc.get("created", "").replace("T", " ")[:16]


def _left_out(doc: dict) -> str:
    left = doc.get("excluded_scans") or []
    return f"; left out: {', '.join(left)}" if left else ""
