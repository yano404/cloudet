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
from cloudet.core.text import counted
from cloudet.mark.marker_detection import detect_markers, refit_marker_candidates
from cloudet.mark.stickers import is_marker_circle
from cloudet.gui.common.errors import UserError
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
        self._candidates: list[CircleFeatureFit] = []
        self._highlighted_index: int | None = None
        self._overlay_items = []
        self._review_dialog: MarkerReview | None = None
        self._detection_side: int | None = None
        self._detected_face: _DetectedFace | None = None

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
        if self._review_dialog is not None:
            self.draw_feature_overlay()

    def sync_feature_buttons(self) -> None:
        """Enable detection when an editable region has a supporting plane."""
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
        region = self.page.edits.active_plane()
        if region is None or region.get("fit") is None:
            raise UserError("no fitted active plane")
        geometry = self.face.active_plane_entry()
        if geometry is None:
            raise UserError("no supporting plane; Fit a plane first")
        if self.page.state.full_points.size == 0 or len(region.get("indices", [])) == 0:
            raise UserError("no points loaded for this plane")
        return region, geometry

    # ------------------------------------------------------------------
    # detection + review
    # ------------------------------------------------------------------

    def _detect_features(self) -> None:
        self.execute_steps(self._detection_steps())

    def _detection_steps(self):
        region, geometry = self._feature_target()
        parameters = replace(self._feature_params(), height_mm=float(self.feat_height_spin.value()))
        diameter = self._feature_diameter()
        self._clear_feature_candidates()
        self.page.window().status(
            f"detecting circular features (Φ {diameter:.2f} mm) on {region['name']} ...", workspace="mark",
        )
        if self.page.edits.aux(geometry).get("uv") is None:
            residual_map = yield from self.face.residual_map.cache.prepare(region, geometry)
            if residual_map is None:
                raise UserError("u–v map missing; Fit the plane again first")
        basis = dict(self.page.edits.aux(geometry)["uv_basis"])
        plane = plane_from_json(geometry)
        cloud, indices = self.page.state.full_points, region["indices"]
        centers = tuple(circle["center"] for circle in region["fit"].get("circles") or ())
        source = _DetectedFace(self.page.state.open_scan, region["id"], entity_signature(geometry),
                               cloud, indices, parameters, diameter)
        try:
            detected = yield lambda: detect_markers(cloud[indices], plane, basis, centers, diameter, parameters)
        finally:
            self._restore_step_height()
        candidates, side = detected.candidates, detected.side
        if not candidates:
            message = f"no circular features found on {region['name']}"
            if count := detected.already_registered:
                note = "already registered" if count == 1 else "all already registered"
                message = f"found {counted(count, 'circle')}, {note}"
            self.page.window().status(message, workspace="mark")
            return
        self._candidates = list(candidates)
        self._detection_side = side
        self._detected_face = source
        self.draw_feature_overlay()
        without_warnings = sum(1 for candidate in candidates if candidate.ok)
        self.page.window().status(
            f"{counted(len(candidates), 'candidate')} on {region['name']} "
            f"({without_warnings} without warnings, up = {'+' if side > 0 else '-'}normal); review and accept",
            workspace="mark",
        )
        self._open_feature_review()

    def _open_feature_review(self) -> None:
        """Show a review of the current candidates until they are cleared."""
        self.close_review()
        dialog = MarkerReview(self.page, self._candidates, self._highlight_candidate,
                              self._accept_feature_review)
        dialog.finished.connect(lambda: self._on_feature_review_closed(dialog))
        self._review_dialog = dialog
        dialog.set_current(self._candidates_target() is not None)
        dialog.show()

    def _highlight_candidate(self, index):
        self._highlighted_index = index
        self.draw_feature_overlay()

    def _accept_feature_review(self, dialog, candidates) -> None:
        """Accept checked candidates; when refused (busy) the dialog stays open with them."""
        self.page.window().guard(
            lambda: self.execute_steps(self._accept_review_steps(dialog, candidates)), workspace="mark",
        )

    def _accept_review_steps(self, dialog, candidates):
        try:
            yield from self._acceptance_steps(candidates)
        finally:
            if self._review_dialog is dialog:
                self._clear_feature_candidates()

    def _on_feature_review_closed(self, dialog) -> None:
        if self._review_dialog is dialog:
            self._review_dialog = None
            self._clear_feature_candidates()

    def close_review(self) -> None:
        """Release the current review before Qt closes its widgets."""
        dialog, self._review_dialog = self._review_dialog, None
        if dialog is not None:
            dialog.close()

    def _candidates_target(self) -> tuple[dict, dict] | None:
        """Look up the region and fitted geometry used for detection if they still match."""
        source = self._detected_face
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
        if self._detection_side is None or self._detected_face is None:
            raise UserError("no detection to accept; run Detect on face first")
        target = self._candidates_target()
        if target is None:
            raise UserError("the face these candidates were found on has changed; detect again")
        region, support = target
        cloud, indices = self.page.state.full_points, region["indices"]
        plane = plane_from_json(support)
        features = self._detected_face.params
        max_move_mm = float(self.page.state.settings.markers.rim_max_move_mm)
        entries, missed = yield lambda: refit_marker_candidates(
            cloud[indices], indices, plane, fits, features, max_move_mm,
        )
        stored = self.store_marker_circles(region, entries) if entries else []
        if stored is None:
            return  # cancelled: the candidates stay for another try
        self._clear_feature_candidates()
        message = f"{region['name']}: stored {len(stored)} circle(s)" + (
            f": {', '.join(circle_label(circle) for circle in stored)}" if stored else "")
        if missed:
            reasons = "; ".join(missed)
            message += f"; {len(missed)} not stored ({reasons})"
            self.page.window().job_queue.sequence.report_failure(f"Detect: {len(missed)} not stored", reasons)
        self.page.window().status(message, workspace="mark")

    def reset_cloud_candidates(self):
        """Discard the review and its candidates when the scan changes."""
        self._clear_feature_candidates()

    def _clear_feature_candidates(self) -> None:
        self.close_review()
        self._candidates = []
        self._detection_side = None  # the side and the face belong to the candidates
        self._detected_face = None
        self._highlighted_index = None
        self.draw_feature_overlay()

    # ------------------------------------------------------------------
    # storing
    # ------------------------------------------------------------------

    def _next_feature_name(self) -> str:
        largest_number = 0
        for region in self.page.edits.planes:
            for circle in (region.get("fit") or {}).get("circles") or []:
                match = _FEATURE_NAME.match(str(circle.get("name") or ""))
                if match:
                    largest_number = max(largest_number, int(match.group(1)))
        return f"S{largest_number + 1:03d}"

    def _same_marker_circles(self, center) -> list[tuple[dict, dict, float]]:
        """``(plane, circle, distance)`` of the open scan's marker circles whose
        centre is within the duplicate distance of ``center``, nearest first."""
        limit_mm = float(self.page.state.settings.markers.duplicate_mm)
        candidate_center = np.asarray(center, dtype=np.float64)
        matches = []
        for region in self.page.edits.planes:
            for circle in (region.get("fit") or {}).get("circles") or []:
                if is_marker_circle(circle):
                    distance = float(np.linalg.norm(np.asarray(circle["center"], dtype=np.float64) - candidate_center))
                    if distance <= limit_mm:
                        matches.append((region, circle, distance))
        return sorted(matches, key=lambda match: match[2])

    def _ask_replace_marker(self, text: str) -> bool:
        box = QMessageBox(self.page)
        box.setWindowTitle("Sticker already fitted")
        box.setText(text)
        replace_button = box.addButton("Replace", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        self.page.window().dialogs.run(box)
        return box.clickedButton() is replace_button

    def store_marker_circles(self, g: dict, entries: list[dict]) -> list[dict] | None:
        """Store marker circle ``entries`` on ``g`` (Fit marker, Detect), the one
        place they are added.

        A sticker that already has a circle in this scan (centre within
        ``settings.markers.duplicate_mm``) is not fitted twice: the user is
        asked once to replace those circles (the new one keeps the old
        name) or to add nothing (returns None). Otherwise each gets the next
        automatic name. Returns the stored entries (with ``circle_index``).
        """
        same = [(entry, self._same_marker_circles(entry["center"])) for entry in entries]
        duplicates = [(entry, nearby) for entry, nearby in same if nearby]
        if duplicates:
            lines = [
                f"{circle_label(nearby[0][1])} ({nearby[0][0]['name']}) is {nearby[0][2]:.2f} mm from the new circle"
                + (f" (and {len(nearby) - 1} more)" if len(nearby) > 1 else "")
                for _entry, nearby in duplicates
            ]
            text = ("The same sticker already has a circle:\n\n" + "\n".join(lines)
                    + "\n\nReplace it (the new circle keeps its name), or add nothing?")
            if not self._ask_replace_marker(text):
                self.page.window().status("nothing stored: " + "; ".join(lines), workspace="mark")
                return None
        duplicates_by_entry = {id(entry): nearby for entry, nearby in duplicates}
        stored = []
        with self.page.window().project_state.mark.transaction():
            for original in entries:
                entry = dict(original)
                prior_circles = duplicates_by_entry.get(id(original), [])
                if prior_circles:
                    entry["name"] = prior_circles[0][1].get("name")
                    entry["name_auto"] = bool(prior_circles[0][1].get("name_auto"))
                    for prior_region, prior_circle, _distance in prior_circles:
                        self.page.edits.remove_entities(prior_region["id"], "circle", [int(prior_circle["circle_index"])])
                else:
                    entry["name"], entry["name_auto"] = self._next_feature_name(), True
                index = self.page.edits.append_entity(g["id"], "circle", entry)
                stored.append({**entry, "circle_index": index})
            if stored:
                self.page.window().project_state.mark.select(g["id"], "circle", stored[-1]["circle_index"])
        return stored

    # ------------------------------------------------------------------
    # overlay
    # ------------------------------------------------------------------

    def remove_feature_overlay(self) -> None:
        """Remove the sticker rims and captions from the residual plot."""
        for item in self._overlay_items:
            try:
                self.face.plots.map.removeItem(item)
            except Exception:
                pass
        self._overlay_items = []

    def draw_feature_overlay(self) -> None:
        """Draw fitted rims and any candidates for the displayed face."""
        target = self._candidates_target()
        if self._review_dialog is not None:
            self._review_dialog.set_current(target is not None)
        if self.face.plots.map is None:
            return
        self.remove_feature_overlay()
        if self.face.displayed_map is None:
            return
        region = self.page.edits.active_plane()
        geometry = self.face.active_plane_entry()
        if region is None or geometry is None or self.page.edits.aux(geometry).get("uv_basis") is None:
            return
        basis = self.page.edits.aux(geometry)["uv_basis"]
        basis_origin = np.asarray(basis["center"], dtype=np.float64)
        first_axis = np.asarray(basis["u"], dtype=np.float64)
        second_axis = np.asarray(basis["v"], dtype=np.float64)
        angles = np.linspace(0.0, 2 * np.pi, 73)

        def ring(center_u, center_v, radius, pen, label=None, color="#1f7a1f", *, selected=False):
            # A contrasting underlay keeps the selected rim readable over the residual colours.
            outline = pg.mkPen("white", width=5) if selected else None
            curve = pg.PlotCurveItem(
                center_u + radius * np.cos(angles), center_v + radius * np.sin(angles), pen=pen, shadowPen=outline,
            )
            self.face.plots.map.addItem(curve)
            self._overlay_items.append(curve)
            if label:
                caption = pg.TextItem(label, color=color, anchor=(0.5, 1.2))
                caption.setPos(center_u, center_v + radius)
                self.face.plots.map.addItem(caption)
                self._overlay_items.append(caption)

        for circle in (region.get("fit") or {}).get("circles") or []:
            relative_center = np.asarray(circle["center"], dtype=np.float64) - basis_origin
            has_warning = circle.get("status") not in (None, "ok")
            color = "#a05a00" if has_warning else "#1f7a1f"
            ring(
                float(relative_center @ first_axis),
                float(relative_center @ second_axis),
                0.5 * float(circle["diameter_mm"]),
                pg.mkPen(color, width=1.5),
                circle_label(circle),
                color,
            )
        if target is None or target[0]["id"] != region["id"]:
            return
        for i, candidate in enumerate(self._candidates):
            highlighted = i == self._highlighted_index
            color = _CANDIDATE_CIRCLE_COLOUR if highlighted or candidate.ok else _CANDIDATE_WARNING_COLOUR
            pen = pg.mkPen(color, width=3.0 if highlighted else 1.5, style=Qt.SolidLine if highlighted else Qt.DashLine)
            ring(float(candidate.center_uv[0]), float(candidate.center_uv[1]), 0.5 * candidate.circle.diameter_mm,
                 pen, f"#{i + 1}", color, selected=highlighted)
