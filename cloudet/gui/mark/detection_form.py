"""Structure the controls for local picking and face extraction."""

from __future__ import annotations

from dataclasses import replace
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel

from cloudet.core.picking import PickParams
from cloudet.gui.mark.settings_widgets import decimal_spin_box, integer_spin_box, setting_tip, settings_card, settings_label


class DetectionForm:
    """Build and read this part of the Mark settings form."""

    def __init__(self, settings):
        self._make_initial_plane_controls(settings)
        self._make_face_controls(settings)
        self._make_backend_controls(settings)
        self.card, self.layout = self._build_card()

    @property
    def controls(self):
        """Controls whose changes should mark this form as edited."""
        return (self.search_radius, self.local_distance, self.ransac_trials, self.minimum_neighbors, self.minimum_inliers,
                self.face_distance, self.connected_only, self.connectivity_cell, self.radius_step, self.maximum_steps,
                self.maximum_face_radius, self.ransac_backend, self.compute_backend)

    def _make_initial_plane_controls(self, detection) -> None:
        """DETECTION, stage 1: the controls of the initial plane near the click (PickParams)."""
        self.search_radius = decimal_spin_box(
            detection.local_radius_mm,
            tip_text=setting_tip(
                "Initial plane search radius",
                "Sets the radius around the clicked point used to collect points "
                "for the initial plane estimate.",
                "Initial plane near the click only",
                "local_radius_mm",
                larger="uses a wider neighborhood and may include nearby geometry",
                smaller="uses a more local neighborhood but may leave too few points",
            ),
        )
        self.search_radius.setSuffix(" mm")
        self.local_distance = decimal_spin_box(
            detection.local_distance_threshold_mm,
            tip_text=setting_tip(
                "Local RANSAC inlier distance",
                "During the initial RANSAC fit, a point is an inlier only when "
                "its distance from a trial plane is within this value.",
                "Initial RANSAC near the click; not full-face inclusion",
                "local_distance_threshold_mm",
                larger="accepts more local noise into the initial plane",
                smaller="requires a cleaner initial plane",
            ),
        )
        self.local_distance.setSuffix(" mm")
        self.ransac_trials = integer_spin_box(
            detection.local_ransac_iterations,
            tip_text=setting_tip(
                "RANSAC trials",
                "Number of random plane hypotheses tested during the initial fit.",
                "Initial RANSAC near the click",
                "local_ransac_iterations",
                larger="is slower but can be more robust",
                smaller="is faster but may miss the correct plane",
            ),
        )
        self.minimum_neighbors = integer_spin_box(
            detection.min_neighbor_points,
            tip_text=setting_tip(
                "Minimum nearby point count",
                "Rejects the pick when the initial search radius contains fewer "
                "points than this count.",
                "Initial neighborhood validation",
                "min_neighbor_points",
                larger="requires denser local data",
                smaller="allows picks in sparse areas",
            ),
        )
        self.minimum_inliers = integer_spin_box(
            detection.min_local_inliers,
            tip_text=setting_tip(
                "Minimum initial-plane inlier count",
                "Rejects the pick when initial RANSAC finds fewer plane inlier "
                "points than this count.",
                "Initial plane validation",
                "min_local_inliers",
                larger="requires stronger evidence for the initial plane",
                smaller="accepts initial planes supported by fewer points",
            ),
        )

    def _make_face_controls(self, detection) -> None:
        """DETECTION, stage 2: the controls of the full connected face."""
        self.face_distance = decimal_spin_box(
            detection.accumulate_threshold_mm,
            tip_text=setting_tip(
                "Face inclusion distance",
                "A point may join the selected face when its distance from the "
                "current fitted plane is within this value.",
                "Full-face expansion and repeated refitting; not initial RANSAC",
                "accumulate_threshold_mm",
                larger="includes more face points but may include nearby noise",
                smaller="produces a cleaner but possibly incomplete face",
            ),
        )
        self.face_distance.setSuffix(" mm")
        self.connected_only = QCheckBox("On")
        self.connected_only.setChecked(detection.connect)
        self.connected_only.setToolTip(
            setting_tip(
                "Connected surface only",
                "Keeps only the connected component containing the clicked face, "
                "preventing distant coplanar surfaces from joining the group.",
                "Full-face extraction",
                "connect",
            )
        )
        self.connectivity_cell = decimal_spin_box(
            detection.cell_size_mm,
            tip_text=setting_tip(
                "Connectivity cell size",
                "Cell size of the in-plane grid used to determine whether face "
                "points are spatially connected.",
                "Connected-component filtering during full-face extraction",
                "cell_size_mm",
                larger="bridges wider gaps and uses coarser connectivity",
                smaller="separates smaller gaps but is more sensitive to sparse data",
            ),
        )
        self.connectivity_cell.setSuffix(" mm")
        self.radius_step = decimal_spin_box(
            getattr(detection, "expand_step_mm", 25.0),
            tip_text=setting_tip(
                "Refinement radius step",
                "Amount added to the in-plane search radius before each plane "
                "refit. This lets a tilted initial plane correct gradually.",
                "Progressive full-face refinement",
                "expand_step_mm",
                larger="covers the face in fewer, coarser refinement steps",
                smaller="uses more gradual refinement steps",
            ),
        )
        self.radius_step.setSuffix(" mm")
        self.maximum_steps = integer_spin_box(
            getattr(detection, "max_expand_rounds", 40),
            tip_text=setting_tip(
                "Maximum refinement rounds",
                "Maximum number of expand-and-refit cycles allowed for one pick.",
                "Progressive full-face refinement",
                "max_expand_rounds",
                larger="allows refinement to continue farther",
                smaller="stops refinement sooner",
            ),
        )
        max_in = getattr(detection, "max_inplane_radius_mm", None)
        self.maximum_face_radius = decimal_spin_box(
            float(max_in) if max_in is not None else 0.0,
            tip_text=setting_tip(
                "Maximum face radius from click",
                "Optional hard limit on the in-plane distance from the clicked "
                "point to included face points. 0 means no radius limit.",
                "Full-face extraction",
                "max_inplane_radius_mm",
                larger="permits a larger face region",
                smaller="cuts the face off closer to the click",
            ),
        )
        self.maximum_face_radius.setSuffix(" mm")

    def _make_backend_controls(self, detection) -> None:
        """DETECTION: the RANSAC and compute backends."""
        self.ransac_backend = QComboBox()
        self.ransac_backend.addItem("built-in (GPU)", "seeded")
        self.ransac_backend.addItem("built-in (CPU)", "seeded_cpu")
        self.ransac_backend.addItem("open3d (CPU)", "open3d")
        ransac_raw = getattr(detection, "ransac_backend", "seeded")
        if ransac_raw == "numpy":
            ransac_raw = "seeded"
        idx = self.ransac_backend.findData(ransac_raw)
        self.ransac_backend.setCurrentIndex(idx if idx >= 0 else 0)
        self.ransac_backend.setToolTip(
            setting_tip(
                "RANSAC backend",
                "Built-in (GPU) uses cloudet's reproducible RANSAC and scores on "
                "the GPU when CuPy is available (falls back to CPU otherwise). "
                "Built-in (CPU) forces NumPy. Open3D uses segment_plane on CPU only. "
                "Independent of Compute backend (robust Fit / Pick distances / UV).",
                "Initial RANSAC near the click (and Fit seed when RANSAC runs)",
                "ransac_backend",
            )
        )
        self.compute_backend = QComboBox()
        self.compute_backend.addItems(["auto", "cupy", "numpy"])
        self.compute_backend.setCurrentText(
            getattr(detection, "compute_backend", "auto")
        )
        self.compute_backend.setToolTip(
            setting_tip(
                "Compute backend",
                "Chooses CPU (NumPy) or GPU (CuPy) for Fit, Pick distances, and "
                "residual u–v maps. auto uses CuPy when CUDA is available; cupy "
                "forces GPU even on small groups. RANSAC device is chosen "
                "separately under RANSAC backend.",
                "Fit, Pick, and residual QC (not RANSAC)",
                "compute_backend",
            )
        )

    def _build_card(self):
        """The DETECTION card with the rows of stages 1 and 2; returns (card, form)."""
        det_card, det_box, det_form = settings_card(
            "DETECTION",
            "P first estimates a plane near the click, then extracts the full "
            "connected face.",
        )
        initial_stage = QLabel("<b>1  INITIAL PLANE</b>  <small>NEAR CLICK</small>")
        initial_stage.setObjectName("sectionTitle")
        det_form.addRow(initial_stage)
        det_form.addRow(
            settings_label(
                "Initial plane search radius",
                self.search_radius.toolTip(),
            ),
            self.search_radius,
        )
        det_form.addRow(
            settings_label("Local RANSAC inlier distance", self.local_distance.toolTip()),
            self.local_distance,
        )
        det_form.addRow(
            settings_label("Minimum nearby point count", self.minimum_neighbors.toolTip()),
            self.minimum_neighbors,
        )
        det_form.addRow(
            settings_label(
                "Minimum initial-plane inlier count",
                self.minimum_inliers.toolTip(),
            ),
            self.minimum_inliers,
        )
        det_form.addRow(
            settings_label("RANSAC trials", self.ransac_trials.toolTip()),
            self.ransac_trials,
        )
        det_form.addRow(
            settings_label("RANSAC backend", self.ransac_backend.toolTip()),
            self.ransac_backend,
        )
        det_form.addRow(
            settings_label("Compute backend", self.compute_backend.toolTip()),
            self.compute_backend,
        )

        face_stage = QLabel(
            "<b>2  FACE EXTRACTION</b>  <small>FULL CONNECTED FACE</small>"
        )
        face_stage.setObjectName("sectionTitle")
        det_form.addRow(face_stage)
        det_form.addRow(
            settings_label("Face inclusion distance", self.face_distance.toolTip()),
            self.face_distance,
        )
        det_form.addRow(
            settings_label("Connected surface only", self.connected_only.toolTip()),
            self.connected_only,
        )
        det_form.addRow(
            settings_label("Connectivity cell size", self.connectivity_cell.toolTip()),
            self.connectivity_cell,
        )
        det_form.addRow(
            settings_label("Refinement radius step", self.radius_step.toolTip()),
            self.radius_step,
        )
        det_form.addRow(
            settings_label(
                "Maximum face radius from click",
                self.maximum_face_radius.toolTip(),
            ),
            self.maximum_face_radius,
        )
        det_form.addRow(
            settings_label("Maximum refinement rounds", self.maximum_steps.toolTip()),
            self.maximum_steps,
        )
        return det_card, det_form

    def read(self, current) -> PickParams:
        """Read the detection controls, retaining fields outside the form."""
        max_in = self.maximum_face_radius.value()
        # Fields not in the form (seed, refit rounds, ...) keep their values.
        return replace(
            current,
            local_radius_mm=self.search_radius.value(),
            local_distance_threshold_mm=self.local_distance.value(),
            local_ransac_iterations=self.ransac_trials.value(),
            min_neighbor_points=self.minimum_neighbors.value(),
            min_local_inliers=self.minimum_inliers.value(),
            accumulate_threshold_mm=self.face_distance.value(),
            connect=self.connected_only.isChecked(),
            cell_size_mm=self.connectivity_cell.value(),
            ransac_backend=self.ransac_backend.currentData() or "seeded",
            compute_backend=self.compute_backend.currentText(),
            expand_step_mm=self.radius_step.value(),
            max_expand_rounds=self.maximum_steps.value(),
            max_inplane_radius_mm=None if max_in <= 0 else max_in,
        )

    def write(self, detection):
        """Show the chosen detection values."""
        self.search_radius.setValue(detection.local_radius_mm)
        self.local_distance.setValue(detection.local_distance_threshold_mm)
        self.ransac_trials.setValue(detection.local_ransac_iterations)
        self.minimum_neighbors.setValue(detection.min_neighbor_points)
        self.minimum_inliers.setValue(detection.min_local_inliers)
        self.face_distance.setValue(detection.accumulate_threshold_mm)
        self.connected_only.setChecked(detection.connect)
        self.connectivity_cell.setValue(detection.cell_size_mm)
        self.radius_step.setValue(getattr(detection, "expand_step_mm", 25.0))
        self.maximum_steps.setValue(getattr(detection, "max_expand_rounds", 40))
        max_in = getattr(detection, "max_inplane_radius_mm", None)
        self.maximum_face_radius.setValue(float(max_in) if max_in is not None else 0.0)
        ransac_raw = getattr(detection, "ransac_backend", "seeded")
        if ransac_raw == "numpy":
            ransac_raw = "seeded"
        idx = self.ransac_backend.findData(ransac_raw)
        self.ransac_backend.setCurrentIndex(idx if idx >= 0 else 0)
        self.compute_backend.setCurrentText(getattr(detection, "compute_backend", "auto"))
