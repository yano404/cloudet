"""Circular features on the residual u–v map: detect and review.

A circular feature is a disc of diameter Φ (the Fix Φ field) that sits above
(protrusion, positive step height) or below (recess, negative) its face.
Accepted features are stored as circles on the supporting plane with their
quality metrics; ``normal_offset_mm`` holds the signed feature height.

The face normal of a fitted plane has no physical orientation, so every
detection searches both sides of the face ("up" = +normal and -normal) and
keeps the better result; nothing about the side is stored on the plane. The
side only fixes the signs of a circle's height and ``feature_normal``, which
flip together, so the offset used by registration is the same either way.
(Older projects may hold a plane ``feature_side``; it is no longer read.)
"""

from __future__ import annotations

import re
from dataclasses import asdict, replace

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from cloudet.core.circular_feature import (
    SIGMA_FLOOR_MM,
    CircularFeatureFit,
    FaceCloud,
    FeatureFrame,
    detect_circular_features,
)
from cloudet.project.schema import circle_to_json, plane_from_json
from cloudet.registration.stickers import is_marker_circle, measure_marker_point
from cloudet.ui.errors import UserError
from cloudet.ui.plane_labels import circle_label, plane_label
_FEATURE_NAME = re.compile(r"^S(\d+)$")


def sigma_text(sigma_mm: float | None) -> str:
    """Centre scatter in µm; below the lattice step it is shown as an upper bound."""
    if sigma_mm is None:
        return ""
    if float(sigma_mm) < SIGMA_FLOOR_MM:
        return f"<{SIGMA_FLOOR_MM*1e3:.0f}"
    return f"{float(sigma_mm)*1e3:.0f}"


def feature_quality_text(c: dict) -> str | None:
    """Tree quality column for a circular-feature circle, or None."""
    q = c.get("feature_quality")
    if not isinstance(q, dict):
        return None
    parts = []
    h = q.get("feature_height_mm")
    if h is not None:
        parts.append(f"h {float(h)*1e3:+.0f}um")
    s = q.get("center_sigma_mm")
    if s is not None:
        parts.append(f"σ {sigma_text(s)}um")
    # A value that could not be measured is None (stickers.with_rim_quality): shown as —.
    def num(key, fmt):
        v = q.get(key)
        return "—" if v is None else fmt.format(float(v))

    parts.append(f"mis {num('mismatch', '{:.0%}')}")
    parts.append(f"cov {num('feature_coverage', '{:.2f}')}/{num('ring_coverage', '{:.2f}')}")
    return "  ".join(parts)


def _result_rank(fits) -> tuple:
    """Lower is better, for the detected candidates of one face side."""
    n_ok = sum(1 for f in fits if f.ok)
    return (-n_ok, -len(fits), float(np.mean([f.mismatch for f in fits])))


class CircularFeaturePanel:
    """Circular-feature controls inside the Residuals SELECTION card (shared Φ)."""

    _feat_candidates: tuple = ()
    _feat_overlay_items: tuple = ()
    _feat_side: int | None = None
    # (scan, group id, plane index) the candidates were found on
    _feat_target: tuple | None = None
    feat_detect_btn = None
    feat_height_spin = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services

    def _build_feature_controls(self, lay, *, fit_marker_btn) -> None:
        """Append step-h and the marker buttons to the SELECTION card layout.

        ``fit_marker_btn`` (Fit marker, owned by the u–v panel)
        sits first in the button row, next to Detect on face.
        """
        row = QHBoxLayout()
        row.addWidget(QLabel("step h (mm)"))
        self.feat_height_spin = QDoubleSpinBox()
        self.feat_height_spin.setRange(-50.0, 50.0)
        self.feat_height_spin.setDecimals(3)
        self.feat_height_spin.setSingleStep(0.05)
        self.feat_height_spin.setToolTip(
            "Signed height threshold relative to the local datum ring "
            "(settings.json [features] height_mm)."
        )
        self.feat_height_spin.valueChanged.connect(self._on_feature_height_changed)
        row.addWidget(self.feat_height_spin, stretch=1)
        lay.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(fit_marker_btn)
        self.feat_detect_btn = QPushButton("Detect on face")
        self.feat_detect_btn.setObjectName("secondaryBtn")
        self.feat_detect_btn.setToolTip(
            "Quick search of the active face for stickers of diameter Φ "
            "(review accept / reject). Its centres are less precise than Fit "
            "marker on selection; the Markers table marks them 'quick fit'."
        )
        self.feat_detect_btn.clicked.connect(lambda: self.win._guard(self._detect_features))
        row2.addWidget(self.feat_detect_btn)
        lay.addLayout(row2)

        self._feat_candidates: list[CircularFeatureFit] = []
        self._feat_highlight: int | None = None
        self._feat_cloud_cache: tuple | None = None
        self._feat_overlay_items: list = []
        self._feat_review: QDialog | None = None
        self._sync_feature_controls()

    # ------------------------------------------------------------------
    # settings / state
    # ------------------------------------------------------------------

    def _sync_feature_controls(self) -> None:
        if self.feat_height_spin is None:
            return
        self.feat_height_spin.blockSignals(True)
        self.feat_height_spin.setValue(float(self.win.settings.features.height_mm))
        self.feat_height_spin.blockSignals(False)
        self._sync_feature_buttons()

    def _on_feature_height_changed(self, value: float) -> None:
        self.win.settings.features = replace(self.win.settings.features, height_mm=float(value))
        self.win._set_settings_dirty(True)

    def _sync_feature_buttons(self) -> None:
        if self.feat_detect_btn is None:
            return
        g = self.win._active_group()
        ok = (
            g is not None
            and not self.win.uv_panel._residual_map_prefers_cylinder(g)
            and self.win.uv_panel._active_plane_entry() is not None
        )
        self.feat_detect_btn.setEnabled(ok)

    def _feature_params(self):
        return self.win.settings.features

    def _feature_diameter(self) -> float:
        return float(self.win.uv_diameter_mm_spin.value())

    def _feature_face(self, g: dict, p: dict, side: int):
        """``(frame, cloud)`` for the active face in its u–v map frame."""
        if self.win._aux(p).get("uv") is None and self.win.uv_panel._ensure_plane_uv(g, p) is None:
            raise UserError("u–v map missing; Fit the plane again first")
        basis = self.win._aux(p)["uv_basis"]
        plane = plane_from_json(p)
        center = np.asarray(basis["center"], dtype=np.float64)
        origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
        frame = FeatureFrame.from_axes(origin, basis["u"], basis["v"], side * plane.normal)
        slab = float(self._feature_params().slab_mm)
        key = (
            g["id"],
            int(p.get("plane_index", 0)),
            int(side),
            len(g["indices"]),
            tuple(np.round(plane.as_array(), 9)),
            tuple(np.round(origin, 6)),
            slab,
        )
        if self._feat_cloud_cache is None or self._feat_cloud_cache[0] != key:
            pts = self.win.full_points[g["indices"]]
            self._feat_cloud_cache = (key, FaceCloud(pts, frame, slab))
        return frame, self._feat_cloud_cache[1]

    def _with_feature_side(self, g: dict, p: dict, run):
        """Run ``run(cloud)`` with "up" on each side of the face; the better result wins.

        Both sides every time: a wrong side can still return poor candidates,
        so neither the first non-empty result nor a remembered side is enough.
        """
        tried = []
        for s in (1, -1):
            frame, cloud = self._feature_face(g, p, s)
            res = run(cloud)
            if res:
                tried.append((_result_rank(res), s, frame, res))
        if not tried:
            return None, 1, None
        _, s, frame, res = min(tried, key=lambda t: t[0])
        return res, s, frame

    def _feature_target(self) -> tuple[dict, dict]:
        g = self.win._active_group()
        if g is None or g.get("fit") is None:
            raise UserError("no fitted active group")
        if self.win.uv_panel._residual_map_prefers_cylinder(g):
            raise UserError("circular features need a plane face (not a cylinder map)")
        p = self.win.uv_panel._active_plane_entry()
        if p is None:
            raise UserError("no supporting plane; Fit a plane first")
        if self.win.full_points.size == 0 or len(g.get("indices", [])) == 0:
            raise UserError("no points loaded for this group")
        return g, p

    # ------------------------------------------------------------------
    # detection + review
    # ------------------------------------------------------------------

    def _existing_feature_uv(self, g: dict, p: dict, frame: FeatureFrame) -> np.ndarray:
        out = []
        for c in (g.get("fit") or {}).get("circles") or []:
            if int(c.get("support_plane_index", -1)) != int(p.get("plane_index", 0)):
                continue
            w = np.asarray(c["center"], dtype=np.float64) - frame.origin
            out.append((w @ frame.u, w @ frame.v))
        return np.asarray(out, dtype=np.float64).reshape(-1, 2)

    def _detect_features(self) -> None:
        g, p = self._feature_target()
        params = self._feature_params()
        diam = self._feature_diameter()
        self._clear_feature_candidates()  # closes the review of the previous ones
        self.win._status(f"detecting circular features (Φ {diam:.2f} mm) on {g['name']}/{plane_label(p)} ...")
        self.win._pump()

        def run(cloud):
            frame = cloud.frame
            return detect_circular_features(
                cloud, None, diam, params, exclude_uv=self._existing_feature_uv(g, p, frame)
            )

        found, side, _ = self._with_feature_side(g, p, run)
        if not found:
            self.win._status(f"no circular features found on {g['name']}/{plane_label(p)}")
            return
        self._feat_candidates = list(found)
        self._feat_side = side
        self._feat_target = (self.win._ms_current, g["id"], int(p.get("plane_index", 0)))
        self._draw_feature_overlay()
        n_ok = sum(1 for f in found if f.ok)
        self.win._status(
            f"{len(found)} candidate(s) on {g['name']}/{plane_label(p)} "
            f"({n_ok} without warnings, up = {'+' if side > 0 else '-'}normal); review and accept"
        )
        self._open_feature_review()

    def _open_feature_review(self) -> None:
        """A review of the current candidates; it lives as long as they do
        (:meth:`_clear_feature_candidates` closes it)."""
        self._close_feature_review()
        candidates = list(self._feat_candidates)
        dlg = QDialog(self.win)
        dlg.setWindowTitle("Circular feature candidates")
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        lay = QVBoxLayout(dlg)
        info = QLabel(
            "Checked rows are stored as circles (S001, …). Candidates without "
            "warnings are pre-checked. Select a row to highlight it on the map."
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        cols = ["", "#", "u", "v", "h µm", "σ µm", "mis %", "cov", "ring", "warnings"]
        table = QTableWidget(len(self._feat_candidates), len(cols), dlg)
        table.setHorizontalHeaderLabels(cols)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.verticalHeader().setVisible(False)
        for i, f in enumerate(self._feat_candidates):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if f.ok else Qt.Unchecked)
            table.setItem(i, 0, chk)
            vals = [
                f"{i + 1}",
                f"{f.center_uv[0]:.1f}",
                f"{f.center_uv[1]:.1f}",
                "" if f.feature_height_mm is None else f"{f.feature_height_mm*1e3:+.0f}",
                sigma_text(f.center_sigma_mm),
                f"{100*f.mismatch:.0f}",
                f"{f.feature_coverage:.2f}",
                f"{f.ring_coverage:.2f}",
                "; ".join(f.warnings),
            ]
            for j, txt in enumerate(vals, start=1):
                it = QTableWidgetItem(txt)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                table.setItem(i, j, it)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)

        def on_select():
            rows = table.selectionModel().selectedRows()
            self._feat_highlight = rows[0].row() if rows else None
            self._draw_feature_overlay()

        table.itemSelectionChanged.connect(on_select)
        lay.addWidget(table)

        btns = QHBoxLayout()
        acc = QPushButton("Accept checked")
        acc.setObjectName("primaryBtn")
        rej = QPushButton("Reject all")
        rej.setObjectName("secondaryBtn")
        btns.addStretch(1)
        btns.addWidget(rej)
        btns.addWidget(acc)
        lay.addLayout(btns)

        def accept():
            keep = [candidates[i] for i in range(table.rowCount()) if table.item(i, 0).checkState() == Qt.Checked]
            self._accept_feature_review(dlg, keep)

        acc.clicked.connect(accept)
        rej.clicked.connect(dlg.close)
        dlg.finished.connect(lambda _=0: self._on_feature_review_closed(dlg))
        dlg.resize(820, 360)
        self._feat_review = dlg
        dlg.show()

    def _accept_feature_review(self, dlg, keep) -> None:
        """Accept checked candidates; when refused (busy) the dialog stays open with them."""
        if self.win._guard(lambda: self._accept_feature_candidates(keep)):
            dlg.close()

    def _on_feature_review_closed(self, dlg) -> None:
        if self._feat_review is dlg:
            self._feat_review = None
            self._clear_feature_candidates()

    def _close_feature_review(self) -> None:
        dlg, self._feat_review = self._feat_review, None
        if dlg is not None:
            dlg.close()

    def _candidates_target(self) -> tuple[dict, dict]:
        """The group and plane the candidates were found on (not the active
        ones: the user may have selected another face meanwhile)."""
        sid, gid, plane_index = self._feat_target
        g = self.win._get_group(gid) if sid == self.win._ms_current else None
        p = None if g is None else next(
            (x for x in (g.get("fit") or {}).get("planes") or [] if int(x.get("plane_index", 0)) == plane_index), None
        )
        if p is None or len(g.get("indices", [])) == 0 or self.win.full_points.size == 0:
            raise UserError("the face these candidates were found on has changed; detect again")
        return g, p

    def _accept_feature_candidates(self, fits: list[CircularFeatureFit]) -> None:
        if not fits:
            self.win._status("no candidates accepted")
            return
        if self._feat_side is None or self._feat_target is None:
            raise UserError("no detection to accept; run Detect on face first")
        g, p = self._candidates_target()
        side = int(self._feat_side)
        stored = self._store_marker_circles(g, [self._feature_circle_entry(g, p, f, side, source="detect") for f in fits])
        if stored is None:
            return  # cancelled: the candidates stay for another try
        self._clear_feature_candidates()
        self.win._status(f"{g['name']}: stored {len(stored)} circle(s): {', '.join(circle_label(c) for c in stored)}")

    def _clear_feature_candidates(self) -> None:
        self._close_feature_review()
        self._feat_candidates = []
        self._feat_side = None  # the side and the face belong to the candidates
        self._feat_target = None
        self._feat_highlight = None
        self._draw_feature_overlay()

    # ------------------------------------------------------------------
    # storing
    # ------------------------------------------------------------------

    def _next_feature_name(self) -> str:
        used = 0
        for g in self.win.groups:
            for c in (g.get("fit") or {}).get("circles") or []:
                m = _FEATURE_NAME.match(str(c.get("name") or ""))
                if m:
                    used = max(used, int(m.group(1)))
        return f"S{used + 1:03d}"

    def _feature_circle_entry(
        self, g: dict, p: dict, fit: CircularFeatureFit, side: int, *, source: str
    ) -> dict:
        """A detected feature as a circle entry of ``g`` (named when stored)."""
        params = self._feature_params()
        entry = {
            **circle_to_json(fit.circle),
            "n_points": int(fit.n_band),
            "status": "ok" if fit.ok else "warn",
            "reasons": ["circular_feature", source],
            "support_plane_index": int(p.get("plane_index", 0)),
            "center_sigma_mm": fit.center_sigma_mm,
            "normal_offset_mm": fit.feature_height_mm,
            "feature_normal": [float(x) for x in fit.up_normal],
            "feature_quality": fit.metrics(),
            "feature_params": {
                **asdict(params),
                "diameter_mm": float(fit.circle.diameter_mm),
                "feature_side": int(side),
            },
        }
        # The marker point: the silver dot on the local face (stickers.marker_point).
        entry["dot"] = measure_marker_point(entry, self.win.full_points[g["indices"]])
        return entry

    def _same_marker_circles(self, center) -> list[tuple[dict, dict, float]]:
        """``(group, circle, distance)`` of the open scan's marker circles whose
        centre is within the duplicate distance of ``center``, nearest first."""
        limit = float(self.win.settings.markers.duplicate_mm)
        xyz = np.asarray(center, dtype=np.float64)
        out = []
        for g in self.win.groups:
            for c in (g.get("fit") or {}).get("circles") or []:
                if is_marker_circle(c):
                    d = float(np.linalg.norm(np.asarray(c["center"], dtype=np.float64) - xyz))
                    if d <= limit:
                        out.append((g, c, d))
        return sorted(out, key=lambda t: t[2])

    def _ask_replace_marker(self, text: str) -> bool:
        box = QMessageBox(self.win)
        box.setWindowTitle("Sticker already fitted")
        box.setText(text)
        replace_btn = box.addButton("Replace", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        box.exec()
        return box.clickedButton() is replace_btn

    def _store_marker_circles(self, g: dict, entries: list[dict]) -> list[dict] | None:
        """Store marker circle ``entries`` on ``g`` (Fit marker, Detect), the one
        place they are added.

        A sticker that already has a circle in this scan (centre within
        ``settings.markers.duplicate_mm``) is not fitted twice: the user is
        asked once to replace those circles (the new one keeps the old
        name) or to add nothing (returns None). Otherwise each gets the next
        automatic name. Returns the stored entries (with ``circle_index``).
        """
        same = [(e, self._same_marker_circles(e["center"])) for e in entries]
        hits = [(e, d) for e, d in same if d]
        if hits:
            lines = [
                f"{circle_label(d[0][1])} ({d[0][0]['name']}) is {d[0][2]:.2f} mm from the new circle"
                + (f" (and {len(d) - 1} more)" if len(d) > 1 else "")
                for _e, d in hits
            ]
            text = ("The same sticker already has a circle:\n\n" + "\n".join(lines)
                    + "\n\nReplace it (the new circle keeps its name), or add nothing?")
            if not self._ask_replace_marker(text):
                self.win._status("nothing stored: " + "; ".join(lines))
                return None
        old = {id(e): d for e, d in hits}
        stored = []
        with self.win.model.transaction():
            for original in entries:
                e = dict(original)
                gone = old.get(id(original), [])
                if gone:
                    e["name"] = gone[0][1].get("name")
                    e["name_auto"] = bool(gone[0][1].get("name_auto"))
                    for og, oc, _d in gone:
                        self.win._remove_entities(og["id"], "circle", [int(oc["circle_index"])])
                else:
                    e["name"], e["name_auto"] = self._next_feature_name(), True
                index = self.win._append_entity(g["id"], "circle", e)
                stored.append({**e, "circle_index": index})
            if stored:
                self.win.model.select(g["id"], "circle", stored[-1]["circle_index"])
        return stored

    # ------------------------------------------------------------------
    # overlay
    # ------------------------------------------------------------------

    def _remove_feature_overlay(self) -> None:
        for it in self._feat_overlay_items:
            try:
                self.win._uv_plot.removeItem(it)
            except Exception:
                pass
        self._feat_overlay_items = []

    def _draw_feature_overlay(self) -> None:
        if self.win._uv_plot is None:
            return
        import pyqtgraph as pg

        self._remove_feature_overlay()
        view = self.win._uv_view
        if view is None or view.get("kind") != "plane":
            return
        g = self.win._active_group()
        p = self.win.uv_panel._active_plane_entry()
        if g is None or p is None or self.win._aux(p).get("uv_basis") is None:
            return
        basis = self.win._aux(p)["uv_basis"]
        c0 = np.asarray(basis["center"], dtype=np.float64)
        bu = np.asarray(basis["u"], dtype=np.float64)
        bv = np.asarray(basis["v"], dtype=np.float64)
        t = np.linspace(0.0, 2 * np.pi, 73)

        def ring(cu, cv, r, pen, label=None, color="#1f7a1f"):
            curve = pg.PlotCurveItem(cu + r * np.cos(t), cv + r * np.sin(t), pen=pen)
            self.win._uv_plot.addItem(curve)
            self._feat_overlay_items.append(curve)
            if label:
                txt = pg.TextItem(label, color=color, anchor=(0.5, 1.2))
                txt.setPos(cu, cv + r)
                self.win._uv_plot.addItem(txt)
                self._feat_overlay_items.append(txt)

        for c in (g.get("fit") or {}).get("circles") or []:
            if int(c.get("support_plane_index", -1)) != int(p.get("plane_index", 0)):
                continue
            w = np.asarray(c["center"], dtype=np.float64) - c0
            warn = c.get("status") not in (None, "ok")
            color = "#a05a00" if warn else "#1f7a1f"
            ring(
                float(w @ bu),
                float(w @ bv),
                0.5 * float(c["diameter_mm"]),
                pg.mkPen(color, width=1.5),
                circle_label(c),
                color,
            )
        for i, f in enumerate(self._feat_candidates):
            hi = i == self._feat_highlight
            color = "#c0187a" if f.ok else "#7a7a7a"
            pen = pg.mkPen(color, width=3.0 if hi else 1.5, style=Qt.SolidLine if hi else Qt.DashLine)
            ring(float(f.center_uv[0]), float(f.center_uv[1]), 0.5 * f.circle.diameter_mm, pen, f"#{i + 1}", color)
