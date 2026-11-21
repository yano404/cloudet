"""Circular features on the residual u–v map: detect, review, click-fit.

A circular feature is a disc of diameter Φ (the Fix Φ field) that sits above
(protrusion, positive step height) or below (recess, negative) its face.
Accepted features are stored as circles on the supporting plane with their
quality metrics; ``normal_offset_mm`` holds the signed feature height.

The face normal of a fitted plane has no physical orientation, so each plane
keeps ``feature_side`` (+1 / -1): which side of the normal is "up" for step
heights. It is set by the first successful fit or detection on that face and
can be flipped by hand.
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
    fit_circular_feature,
)
from cloudet.project.schema import circle_to_json, plane_from_json
from cloudet.ui.plane_labels import circle_label, plane_label
from cloudet.ui.widgets import _make_collapsible_card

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
    parts.append(f"mis {100*float(q.get('mismatch', 0.0)):.0f}%")
    parts.append(
        f"cov {float(q.get('feature_coverage', 0.0)):.2f}/{float(q.get('ring_coverage', 0.0)):.2f}"
    )
    return "  ".join(parts)


def _result_rank(res) -> tuple:
    """Lower is better: a single fit, or a list of detected candidates."""
    fits = res if isinstance(res, list) else [res]
    n_ok = sum(1 for f in fits if f.ok)
    if isinstance(res, list):
        return (-n_ok, -len(fits), float(np.mean([f.mismatch for f in fits])))
    return (len(res.warnings), res.mismatch)


class CircularFeatureMixin:
    """CIRCULAR FEATURES card under the u–v map selection controls."""

    def _build_feature_card(self, lay) -> None:
        card, cl = _make_collapsible_card("CIRCULAR FEATURES")
        hint = QLabel(
            "Discs of diameter Φ that step up or down from the face. "
            "Step h > 0 finds protrusions (stickers), h < 0 recesses.\n"
            "Always uses the Φ value above as a fixed diameter; the Fix Φ "
            "checkbox only applies to Fit circle on selection."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        cl.addWidget(hint)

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
        self.feat_flip_btn = QPushButton("Flip face side")
        self.feat_flip_btn.setObjectName("secondaryBtn")
        self.feat_flip_btn.setToolTip(
            "Swap which side of this face counts as 'up' for step heights. "
            "Set automatically by the first successful fit on the face."
        )
        self.feat_flip_btn.clicked.connect(lambda: self._guard(self._flip_feature_side))
        row.addWidget(self.feat_flip_btn)
        cl.addLayout(row)

        row2 = QHBoxLayout()
        self.feat_click_btn = QPushButton("Click to fit")
        self.feat_click_btn.setObjectName("secondaryBtn")
        self.feat_click_btn.setCheckable(True)
        self.feat_click_btn.setToolTip(
            "While on, a plain click near a feature on the u–v map fits its centre "
            "by step classification and stores it as a circle (S001, …)."
        )
        row2.addWidget(self.feat_click_btn)
        self.feat_detect_btn = QPushButton("Detect on face")
        self.feat_detect_btn.setObjectName("primaryBtn")
        self.feat_detect_btn.setToolTip(
            "Search the active face for circular features of diameter Φ and "
            "list them for review (accept / reject)."
        )
        self.feat_detect_btn.clicked.connect(lambda: self._guard(self._detect_features))
        row2.addWidget(self.feat_detect_btn)
        cl.addLayout(row2)
        lay.addWidget(card)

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
        if not hasattr(self, "feat_height_spin"):
            return
        self.feat_height_spin.blockSignals(True)
        self.feat_height_spin.setValue(float(self.settings.features.height_mm))
        self.feat_height_spin.blockSignals(False)
        self._sync_feature_buttons()

    def _on_feature_height_changed(self, value: float) -> None:
        self.settings.features = replace(self.settings.features, height_mm=float(value))
        if hasattr(self, "_set_settings_dirty"):
            self._set_settings_dirty(True)

    def _sync_feature_buttons(self) -> None:
        if not hasattr(self, "feat_detect_btn"):
            return
        g = self._active_group()
        ok = (
            g is not None
            and not self._residual_map_prefers_cylinder(g)
            and self._active_plane_entry() is not None
        )
        for w in (self.feat_detect_btn, self.feat_click_btn, self.feat_flip_btn):
            w.setEnabled(ok)
        if not ok and self.feat_click_btn.isChecked():
            self.feat_click_btn.setChecked(False)

    def _feature_params(self):
        return self.settings.features

    def _feature_diameter(self) -> float:
        return float(self.uv_diameter_mm_spin.value())

    def _feature_face(self, g: dict, p: dict, side: int):
        """``(frame, cloud)`` for the active face in its u–v map frame."""
        if p.get("uv") is None and self._ensure_plane_uv(g, p) is None:
            raise ValueError("u–v map missing; Fit the plane again first")
        basis = p["uv_basis"]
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
            pts = self.full_points[g["indices"]]
            self._feat_cloud_cache = (key, FaceCloud(pts, frame, slab))
        return frame, self._feat_cloud_cache[1]

    def _with_feature_side(self, g: dict, p: dict, run):
        """Run ``run(cloud)`` on the stored face side, or on both if unset.

        With both sides, the result of better quality wins (a wrong side can
        still return a poor fit, so the first non-empty result is not enough).
        """
        stored = p.get("feature_side")
        if stored in (1, -1):
            frame, cloud = self._feature_face(g, p, int(stored))
            res = run(cloud)
            return (res or None), int(stored), frame, ""
        tried = []
        for s in (1, -1):
            frame, cloud = self._feature_face(g, p, s)
            res = run(cloud)
            if res:
                tried.append((_result_rank(res), s, frame, res))
        if not tried:
            return None, 1, None, ""
        _, s, frame, res = min(tried, key=lambda t: t[0])
        p["feature_side"] = s
        return res, s, frame, f" (face side set to {'+' if s > 0 else '-'}normal)"

    def _flip_feature_side(self) -> None:
        g, p = self._feature_target()
        p["feature_side"] = -int(p.get("feature_side") or 1)
        self._clear_feature_candidates()
        self._status(
            f"{g['name']}/{plane_label(p)}: face side now "
            f"{'+' if p['feature_side'] > 0 else '-'}normal"
        )

    def _feature_target(self) -> tuple[dict, dict]:
        g = self._active_group()
        if g is None or g.get("fit") is None:
            raise ValueError("no fitted active group")
        if self._residual_map_prefers_cylinder(g):
            raise ValueError("circular features need a plane face (not a cylinder map)")
        p = self._active_plane_entry()
        if p is None:
            raise ValueError("no supporting plane; Fit a plane first")
        if self.full_points.size == 0 or len(g.get("indices", [])) == 0:
            raise ValueError("no points loaded for this group")
        return g, p

    # ------------------------------------------------------------------
    # click-fit
    # ------------------------------------------------------------------

    def _on_uv_click(self, u: float, v: float) -> bool:
        btn = getattr(self, "feat_click_btn", None)
        if btn is None or not btn.isChecked() or not btn.isEnabled():
            return False
        self._guard(lambda: self._fit_feature_at(u, v))
        return True

    def _fit_feature_at(self, u: float, v: float) -> None:
        g, p = self._feature_target()
        params = self._feature_params()
        diam = self._feature_diameter()
        self._status(f"fitting circular feature near u={u:.1f} v={v:.1f} ...")
        QApplication.processEvents()
        fit, side, _, note = self._with_feature_side(
            g, p, lambda cloud: fit_circular_feature(cloud, None, (u, v), diam, params)
        )
        if fit is None:
            kind = "protrusion" if params.height_mm >= 0 else "recess"
            self._status(
                f"no {kind} of Φ {diam:.2f} mm (step {params.height_mm:+.2f} mm) "
                f"near u={u:.1f} v={v:.1f}"
            )
            return
        entry = self._append_feature_circle(g, p, fit, side, source="click")
        self._status(
            f"{g['name']}: {circle_label(entry)}  {feature_quality_text(entry)}"
            + (f"  ⚠ {'; '.join(fit.warnings)}" if fit.warnings else "")
            + note
        )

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
        old, self._feat_review = self._feat_review, None
        if old is not None:
            old.close()
        self._clear_feature_candidates()
        self._status(f"detecting circular features (Φ {diam:.2f} mm) on {g['name']}/{plane_label(p)} ...")
        QApplication.processEvents()

        def run(cloud):
            frame = cloud.frame
            return detect_circular_features(
                cloud, None, diam, params, exclude_uv=self._existing_feature_uv(g, p, frame)
            )

        found, side, _, note = self._with_feature_side(g, p, run)
        if not found:
            self._status(f"no circular features found on {g['name']}/{plane_label(p)}")
            return
        self._feat_candidates = list(found)
        self._feat_side = side
        self._draw_feature_overlay()
        n_ok = sum(1 for f in found if f.ok)
        self._status(
            f"{len(found)} candidate(s) on {g['name']}/{plane_label(p)} "
            f"({n_ok} without warnings){note}; review and accept"
        )
        self._open_feature_review()

    def _open_feature_review(self) -> None:
        old, self._feat_review = self._feat_review, None
        if old is not None:
            old.close()
        dlg = QDialog(self)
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
            keep = [
                self._feat_candidates[i]
                for i in range(table.rowCount())
                if table.item(i, 0).checkState() == Qt.Checked
            ]
            self._guard(lambda: self._accept_feature_candidates(keep))
            dlg.close()

        acc.clicked.connect(accept)
        rej.clicked.connect(dlg.close)
        dlg.finished.connect(lambda _=0: self._on_feature_review_closed(dlg))
        dlg.resize(820, 360)
        self._feat_review = dlg
        dlg.show()

    def _on_feature_review_closed(self, dlg) -> None:
        if self._feat_review is dlg:
            self._feat_review = None
            self._clear_feature_candidates()

    def _accept_feature_candidates(self, fits: list[CircularFeatureFit]) -> None:
        if not fits:
            self._status("no candidates accepted")
            return
        g, p = self._feature_target()
        side = int(getattr(self, "_feat_side", p.get("feature_side") or 1))
        names = [
            circle_label(self._append_feature_circle(g, p, f, side, source="detect", redraw=False))
            for f in fits
        ]
        self._clear_feature_candidates()
        self._refresh_after_feature_change()
        self._status(f"{g['name']}: stored {len(names)} circle(s): {', '.join(names)}")

    def _clear_feature_candidates(self) -> None:
        self._feat_candidates = []
        self._feat_highlight = None
        self._draw_feature_overlay()

    # ------------------------------------------------------------------
    # storing
    # ------------------------------------------------------------------

    def _next_feature_name(self) -> str:
        used = 0
        for g in self.groups:
            for c in (g.get("fit") or {}).get("circles") or []:
                m = _FEATURE_NAME.match(str(c.get("name") or ""))
                if m:
                    used = max(used, int(m.group(1)))
        return f"S{used + 1:03d}"

    def _append_feature_circle(
        self, g: dict, p: dict, fit: CircularFeatureFit, side: int, *, source: str, redraw: bool = True
    ) -> dict:
        params = self._feature_params()
        fitd = dict(g.get("fit") or {})
        fitd.setdefault("planes", [])
        existing = list(fitd.get("circles") or [])
        next_index = 0 if not existing else max(int(c.get("circle_index", 0)) for c in existing) + 1
        entry = {
            "circle_index": next_index,
            **circle_to_json(fit.circle),
            "name": self._next_feature_name(),
            "name_auto": True,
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
        existing.append(entry)
        fitd["circles"] = existing
        g["fit"] = fitd
        self._active_circle_index = next_index
        if redraw:
            self._refresh_after_feature_change()
        return entry

    def _refresh_after_feature_change(self) -> None:
        """Update tree and overlay without resetting the u–v map zoom."""
        vb = self._uv_plot.getViewBox() if self._uv_plot is not None else None
        rng = vb.viewRange() if vb is not None else None
        self._refresh_tree()
        if vb is not None and rng is not None:
            vb.setRange(xRange=rng[0], yRange=rng[1], padding=0.0)
        self._draw_feature_overlay()
        self._sync_action_states()

    # ------------------------------------------------------------------
    # overlay
    # ------------------------------------------------------------------

    def _remove_feature_overlay(self) -> None:
        for it in getattr(self, "_feat_overlay_items", []):
            try:
                self._uv_plot.removeItem(it)
            except Exception:
                pass
        self._feat_overlay_items = []

    def _draw_feature_overlay(self) -> None:
        if getattr(self, "_uv_plot", None) is None:
            return
        import pyqtgraph as pg

        self._remove_feature_overlay()
        view = getattr(self, "_uv_view", None)
        if view is None or view.get("kind") != "plane":
            return
        g = self._active_group()
        p = self._active_plane_entry()
        if g is None or p is None or p.get("uv_basis") is None:
            return
        basis = p["uv_basis"]
        c0 = np.asarray(basis["center"], dtype=np.float64)
        bu = np.asarray(basis["u"], dtype=np.float64)
        bv = np.asarray(basis["v"], dtype=np.float64)
        t = np.linspace(0.0, 2 * np.pi, 73)

        def ring(cu, cv, r, pen, label=None, color="#1f7a1f"):
            curve = pg.PlotCurveItem(cu + r * np.cos(t), cv + r * np.sin(t), pen=pen)
            self._uv_plot.addItem(curve)
            self._feat_overlay_items.append(curve)
            if label:
                txt = pg.TextItem(label, color=color, anchor=(0.5, 1.2))
                txt.setPos(cu, cv + r)
                self._uv_plot.addItem(txt)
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
        for i, f in enumerate(getattr(self, "_feat_candidates", [])):
            hi = i == self._feat_highlight
            color = "#c0187a" if f.ok else "#7a7a7a"
            pen = pg.mkPen(color, width=3.0 if hi else 1.5, style=Qt.SolidLine if hi else Qt.DashLine)
            ring(float(f.center_uv[0]), float(f.center_uv[1]), 0.5 * f.circle.diameter_mm, pen, f"#{i + 1}", color)
