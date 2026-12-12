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
from dataclasses import dataclass, replace

import numpy as np

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QMessageBox,
    QPushButton,
)
import pyqtgraph as pg

from cloudet.core.circle_feature import (
    CircleFeatureFit,
)
from cloudet.data.schema import plane_from_json
from cloudet.gui.mark.edit_state import entity_signature
from cloudet.gui.mark.detection_review import MarkerReview
from cloudet.gui.mark.marker_quality import feature_quality_text, sigma_text
from cloudet.gui.common.text import counted
from cloudet.mark.marker_detection import detect_markers, refit_marker_candidates
from cloudet.mark.stickers import is_marker_circle
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.mark.entity_labels import circle_label
__all__ = ["MarkerTools", "feature_quality_text", "sigma_text"]

_FEATURE_NAME = re.compile(r"^S(\d+)$")
_CANDIDATE_CIRCLE_COLOUR = "#c0187a"
_CANDIDATE_WARNING_COLOUR = "#7a7a7a"


@dataclass(frozen=True, eq=False)
class _DetectedFace:
    scan: str
    plane_id: int
    geometry: str
    points: np.ndarray
    indices: np.ndarray
    params: object
    diameter: float


class MarkerTools:
    """Circular-feature controls inside the Residuals SELECTION card (shared Φ)."""

    feat_detect_btn = None
    feat_height_spin = None

    def __init__(self, page, execute_steps, face):
        self.execute_steps = execute_steps
        self.face = face
        self.page = page  # the main window: shared state and services
        self._default_step_height = None
        self._feat_candidates: list[CircleFeatureFit] = []
        self._feat_highlight: int | None = None
        self._feat_overlay_items = []
        self._feat_review: MarkerReview | None = None
        self._feat_side: int | None = None
        self._feat_target: _DetectedFace | None = None

    def build_controls(self):
        """Return the Detect button and its step height editor."""
        self.feat_height_spin = QDoubleSpinBox()
        self.feat_height_spin.setRange(-50.0, 50.0)
        self.feat_height_spin.setDecimals(3)
        self.feat_height_spin.setSingleStep(0.05)
        self.feat_height_spin.setToolTip(
            "Signed height relative to the local datum ring for the next Detect on face."
        )
        self.feat_detect_btn = QPushButton("Detect on face")
        self.feat_detect_btn.setObjectName("secondaryBtn")
        self.feat_detect_btn.setToolTip(
            "Search the active face for stickers of diameter Φ (review accept / "
            "reject); each accepted one is rim-fitted from Detect's centre, as "
            "Fit marker does."
        )
        self.feat_detect_btn.clicked.connect(lambda: self.page.window().guard(self._detect_features, workspace="mark"))

        self.sync_feature_controls()
        return self.feat_height_spin, self.feat_detect_btn

    def sync_feature_controls(self) -> None:
        """Refresh the saved default while retaining an override for the next Detect."""
        editor = self.feat_height_spin
        if editor is None:
            return
        follows_default = self._default_step_height is None or editor.value() == self._default_step_height
        self._default_step_height = round(float(self.page.state.settings.features.height_mm), editor.decimals())
        if follows_default:
            self._restore_step_height()
        self.sync_feature_buttons()

    def _restore_step_height(self):
        with QSignalBlocker(self.feat_height_spin):
            self.feat_height_spin.setValue(self._default_step_height)

    def detection_inputs_changed(self, *_):
        """Refresh the live review when its detection parameters change."""
        if self._feat_review is not None:
            self.draw_feature_overlay()

    def sync_feature_buttons(self) -> None:
        if self.feat_detect_btn is None:
            return
        g = self.page.edits.active_plane()
        ok = (
            g is not None
            and self.face.active_plane_entry() is not None
        )
        self.feat_detect_btn.setEnabled(ok)

    def _feature_params(self):
        return self.page.state.settings.features

    def _feature_diameter(self) -> float:
        return float(self.face.controls.diameter.value())

    def _feature_target(self) -> tuple[dict, dict]:
        g = self.page.edits.active_plane()
        if g is None or g.get("fit") is None:
            raise UserError("no fitted active plane")
        p = self.face.active_plane_entry()
        if p is None:
            raise UserError("no supporting plane; Fit a plane first")
        if self.page.state.full_points.size == 0 or len(g.get("indices", [])) == 0:
            raise UserError("no points loaded for this plane")
        return g, p

    # ------------------------------------------------------------------
    # detection + review
    # ------------------------------------------------------------------

    def _detect_features(self) -> None:
        self.execute_steps(self._detection_steps())

    def _detection_steps(self):
        g, p = self._feature_target()
        params = replace(self._feature_params(), height_mm=float(self.feat_height_spin.value()))
        diam = self._feature_diameter()
        self._clear_feature_candidates()
        self.page.window().status(f"detecting circular features (Φ {diam:.2f} mm) on {g['name']} ...", workspace="mark")
        if self.page.edits.aux(p).get("uv") is None:
            uv = yield from self.face.cache.prepare(g, p)
            if uv is None:
                raise UserError("u–v map missing; Fit the plane again first")
        basis = dict(self.page.edits.aux(p)["uv_basis"])
        plane = plane_from_json(p)
        cloud, indices = self.page.state.full_points, g["indices"]
        centers = tuple(circle["center"] for circle in g["fit"].get("circles") or ())
        source = _DetectedFace(self.page.state.open_scan, g["id"], entity_signature(p),
                               cloud, indices, params, diam)
        try:
            detected = yield lambda: detect_markers(cloud[indices], plane, basis, centers, diam, params)
        finally:
            self._restore_step_height()
        found, side = detected.candidates, detected.side
        if not found:
            message = f"no circular features found on {g['name']}"
            if count := detected.already_registered:
                note = "already registered" if count == 1 else "all already registered"
                message = f"found {counted(count, 'circle')}, {note}"
            self.page.window().status(message, workspace="mark")
            return
        self._feat_candidates = list(found)
        self._feat_side = side
        self._feat_target = source
        self.draw_feature_overlay()
        n_ok = sum(1 for f in found if f.ok)
        self.page.window().status(
            f"{counted(len(found), 'candidate')} on {g['name']} "
            f"({n_ok} without warnings, up = {'+' if side > 0 else '-'}normal); review and accept", workspace="mark"
        )
        self._open_feature_review()

    def _open_feature_review(self) -> None:
        """Show a review of the current candidates until they are cleared."""
        self.close_review()
        dialog = MarkerReview(self.page, self._feat_candidates, self._highlight_candidate,
                              self._accept_feature_review)
        follow_button_colours(dialog)
        dialog.finished.connect(lambda: self._on_feature_review_closed(dialog))
        self._feat_review = dialog
        dialog.set_current(self._candidates_target() is not None)
        dialog.show()

    def _highlight_candidate(self, index):
        self._feat_highlight = index
        self.draw_feature_overlay()

    def _accept_feature_review(self, dlg, keep) -> None:
        """Accept checked candidates; when refused (busy) the dialog stays open with them."""
        self.page.window().guard(lambda: self.execute_steps(self._accept_review_steps(dlg, keep)), workspace="mark")

    def _accept_review_steps(self, dialog, candidates):
        try:
            yield from self._acceptance_steps(candidates)
        finally:
            if self._feat_review is dialog:
                self._clear_feature_candidates()

    def _on_feature_review_closed(self, dlg) -> None:
        if self._feat_review is dlg:
            self._feat_review = None
            self._clear_feature_candidates()

    def close_review(self) -> None:
        """Release the current review before Qt closes its widgets."""
        dlg, self._feat_review = self._feat_review, None
        if dlg is not None:
            dlg.close()

    def _candidates_target(self) -> tuple[dict, dict] | None:
        """The plane and plane the candidates were found on (not the active
        ones: the user may have selected another face meanwhile)."""
        source = self._feat_target
        if source is None:
            return None
        region = self.page.edits.get_plane(source.plane_id) if source.scan == self.page.state.open_scan else None
        geometry = None if region is None else (region.get("fit") or {}).get("plane")
        if (geometry is None or entity_signature(geometry) != source.geometry
                or self.page.state.full_points is not source.points or region["indices"] is not source.indices
                or replace(self._feature_params(), height_mm=source.params.height_mm) != source.params
                or self._feature_diameter() != source.diameter):
            return None
        return region, geometry

    def _acceptance_steps(self, fits):
        if not fits:
            self.page.window().status("no candidates accepted", workspace="mark")
            return
        if self._feat_side is None or self._feat_target is None:
            raise UserError("no detection to accept; run Detect on face first")
        target = self._candidates_target()
        if target is None:
            raise UserError("the face these candidates were found on has changed; detect again")
        region, support = target
        cloud, indices = self.page.state.full_points, region["indices"]
        plane = plane_from_json(support)
        features = self._feat_target.params
        max_move = float(self.page.state.settings.markers.rim_max_move_mm)
        entries, missed = yield lambda: refit_marker_candidates(
            cloud[indices], indices, plane, fits, features, max_move,
        )
        stored = self.store_marker_circles(region, entries) if entries else []
        if stored is None:
            return  # cancelled: the candidates stay for another try
        self._clear_feature_candidates()
        msg = f"{region['name']}: stored {len(stored)} circle(s)" + (
            f": {', '.join(circle_label(c) for c in stored)}" if stored else "")
        if missed:
            reasons = "; ".join(missed)
            msg += f"; {len(missed)} not stored, fit it by hand with Fit marker ({reasons})"
            self.page.window().job_queue.sequence.report_failure(f"Detect: {len(missed)} not stored", reasons)
        self.page.window().status(msg, workspace="mark")

    def reset_cloud_candidates(self):
        self._clear_feature_candidates()

    def _clear_feature_candidates(self) -> None:
        self.close_review()
        self._feat_candidates = []
        self._feat_side = None  # the side and the face belong to the candidates
        self._feat_target = None
        self._feat_highlight = None
        self.draw_feature_overlay()

    # ------------------------------------------------------------------
    # storing
    # ------------------------------------------------------------------

    def _next_feature_name(self) -> str:
        used = 0
        for g in self.page.edits.planes:
            for c in (g.get("fit") or {}).get("circles") or []:
                m = _FEATURE_NAME.match(str(c.get("name") or ""))
                if m:
                    used = max(used, int(m.group(1)))
        return f"S{used + 1:03d}"

    def _same_marker_circles(self, center) -> list[tuple[dict, dict, float]]:
        """``(plane, circle, distance)`` of the open scan's marker circles whose
        centre is within the duplicate distance of ``center``, nearest first."""
        limit = float(self.page.state.settings.markers.duplicate_mm)
        xyz = np.asarray(center, dtype=np.float64)
        out = []
        for g in self.page.edits.planes:
            for c in (g.get("fit") or {}).get("circles") or []:
                if is_marker_circle(c):
                    d = float(np.linalg.norm(np.asarray(c["center"], dtype=np.float64) - xyz))
                    if d <= limit:
                        out.append((g, c, d))
        return sorted(out, key=lambda t: t[2])

    def _ask_replace_marker(self, text: str) -> bool:
        box = QMessageBox(self.page)
        box.setWindowTitle("Sticker already fitted")
        box.setText(text)
        replace_btn = box.addButton("Replace", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        box.exec()
        return box.clickedButton() is replace_btn

    def store_marker_circles(self, g: dict, entries: list[dict]) -> list[dict] | None:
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
                self.page.window().status("nothing stored: " + "; ".join(lines), workspace="mark")
                return None
        old = {id(e): d for e, d in hits}
        stored = []
        with self.page.window().project_state.mark.transaction():
            for original in entries:
                e = dict(original)
                gone = old.get(id(original), [])
                if gone:
                    e["name"] = gone[0][1].get("name")
                    e["name_auto"] = bool(gone[0][1].get("name_auto"))
                    for og, oc, _d in gone:
                        self.page.edits.remove_entities(og["id"], "circle", [int(oc["circle_index"])])
                else:
                    e["name"], e["name_auto"] = self._next_feature_name(), True
                index = self.page.edits.append_entity(g["id"], "circle", e)
                stored.append({**e, "circle_index": index})
            if stored:
                self.page.window().project_state.mark.select(g["id"], "circle", stored[-1]["circle_index"])
        return stored

    # ------------------------------------------------------------------
    # overlay
    # ------------------------------------------------------------------

    def remove_feature_overlay(self) -> None:
        for it in self._feat_overlay_items:
            try:
                self.face.map_plot.removeItem(it)
            except Exception:
                pass
        self._feat_overlay_items = []

    def draw_feature_overlay(self) -> None:
        target = self._candidates_target()
        if self._feat_review is not None:
            self._feat_review.set_current(target is not None)
        if self.face.map_plot is None:
            return
        self.remove_feature_overlay()
        view = self.face.data
        if view is None or view.get("kind") != "plane":
            return
        g = self.page.edits.active_plane()
        p = self.face.active_plane_entry()
        if g is None or p is None or self.page.edits.aux(p).get("uv_basis") is None:
            return
        basis = self.page.edits.aux(p)["uv_basis"]
        c0 = np.asarray(basis["center"], dtype=np.float64)
        bu = np.asarray(basis["u"], dtype=np.float64)
        bv = np.asarray(basis["v"], dtype=np.float64)
        t = np.linspace(0.0, 2 * np.pi, 73)

        def ring(cu, cv, r, pen, label=None, color="#1f7a1f", *, selected=False):
            # A contrasting underlay keeps the selected rim readable over the residual colours.
            outline = pg.mkPen("white", width=5) if selected else None
            curve = pg.PlotCurveItem(cu + r * np.cos(t), cv + r * np.sin(t), pen=pen, shadowPen=outline)
            self.face.map_plot.addItem(curve)
            self._feat_overlay_items.append(curve)
            if label:
                txt = pg.TextItem(label, color=color, anchor=(0.5, 1.2))
                txt.setPos(cu, cv + r)
                self.face.map_plot.addItem(txt)
                self._feat_overlay_items.append(txt)

        for c in (g.get("fit") or {}).get("circles") or []:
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
        if target is None or target[0]["id"] != g["id"]:
            return
        for i, f in enumerate(self._feat_candidates):
            hi = i == self._feat_highlight
            color = _CANDIDATE_CIRCLE_COLOUR if hi or f.ok else _CANDIDATE_WARNING_COLOUR
            pen = pg.mkPen(color, width=3.0 if hi else 1.5, style=Qt.SolidLine if hi else Qt.DashLine)
            ring(float(f.center_uv[0]), float(f.center_uv[1]), 0.5 * f.circle.diameter_mm,
                 pen, f"#{i + 1}", color, selected=hi)
