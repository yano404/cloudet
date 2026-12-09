"""The Settings tab of the Groups dock: the detection (pick / fit) and display settings, their help,
Apply and Save as Default."""

from __future__ import annotations

from dataclasses import replace as dataclass_replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.array_backend import set_default_backend
from cloudet.core.neighbors import resolve_display_backend
from cloudet.core.picking import PickParams
from cloudet.data.store import ViewSettings
from cloudet.mark.settings_apply import classify_settings_apply
from cloudet.ui.constants import SETTINGS_HELP_DEFAULT
from cloudet.ui.widgets import make_collapsible_card


# Settings-form building blocks (no state).

def _setting_tip(
    title: str,
    purpose: str,
    applies_to: str,
    key: str,
    *,
    larger: str = "",
    smaller: str = "",
) -> str:
    effect = ""
    if larger or smaller:
        effect = (
            "<p><b>Effect</b><br>"
            + (f"Larger: {larger}<br>" if larger else "")
            + (f"Smaller: {smaller}" if smaller else "")
            + "</p>"
        )
    return (
        "<div style='white-space: normal;'>"
        f"<b style='font-size: 13px;'>{title}</b>"
        f"<p><b>Purpose</b><br>{purpose}</p>"
        f"{effect}"
        f"<p><b>Applies to</b><br>{applies_to}</p>"
        f"<p style='color: #777;'>Internal name: <code>{key}</code></p>"
        "</div>"
    )


def decimal_spin_box(value, lo=0.0, hi=1e6, step=0.1, dec=3, tip_text=""):
    """Build a numeric setting editor with the specified precision and range."""
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(value)
    if tip_text:
        w.setToolTip(tip_text)
    return w


def _ispin(value, lo=0, hi=100_000_000, tip_text=""):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(int(value))
    if tip_text:
        w.setToolTip(tip_text)
    return w


def _settings_card(title: str, blurb: str = "") -> tuple[QFrame, QVBoxLayout, QFormLayout]:
    frame, vbox = make_collapsible_card(title)
    if blurb:
        note = QLabel(blurb)
        note.setObjectName("muted")
        note.setWordWrap(True)
        vbox.addWidget(note)
    form = QFormLayout()
    form.setLabelAlignment(Qt.AlignLeft)
    form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.DontWrapRows)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(4)
    vbox.addLayout(form)
    return frame, vbox, form


class SettingsPanel:
    """The settings form over ``win.settings`` (detection: PickParams; display: ViewSettings)."""

    use_wait_cursor = True
    native_settings_tooltips = False
    controls: tuple = ()  # every settings control (hover help, the dirty flag)

    def __init__(self, win):
        self.win = win  # the main window: shared state and services

    def build_tab(self) -> QWidget:
        """The Settings tab: DETECTION and DISPLAY cards, HELP, Apply / Save as Default."""
        sw = QWidget()
        swl = QVBoxLayout(sw)
        swl.setSpacing(8)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.NoFrame)
        settings_body = QWidget()
        settings_body_layout = QVBoxLayout(settings_body)
        settings_body_layout.setContentsMargins(0, 0, 0, 0)
        settings_body_layout.setSpacing(8)
        settings_scroll.setWidget(settings_body)
        swl.addWidget(settings_scroll, stretch=1)
        d, v = self.win.settings.detection, self.win.settings.view
        self._build_detection_card(settings_body_layout, d)
        self._build_display_card(settings_body_layout, v)
        settings_body_layout.addStretch()
        self.build_settings_help(swl)
        self._build_settings_buttons(swl)
        self._register_settings_controls()
        return sw

    def _settings_label(self, text: str, tip_text: str = "") -> QLabel:
        """A label of the shared settings label column (its help shown on hover)."""
        lbl = QLabel(text)
        # Every settings card uses one shared visual label column.
        lbl.setFixedWidth(205)
        lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        if tip_text:
            self.win._register_settings_help(lbl, tip_text)
        return lbl

    def _build_detection_card(self, settings_body_layout: QVBoxLayout, d) -> None:
        """DETECTION: the pick / fit settings (PickParams)."""
        self._make_initial_plane_controls(d)
        self._make_face_controls(d)
        self._make_backend_controls(d)
        det_card, det_form = self.detection_form()
        self._detection_cylinder_rows(det_form, d)
        settings_body_layout.addWidget(det_card)

    def _make_initial_plane_controls(self, d) -> None:
        """DETECTION, stage 1: the controls of the initial plane near the click (PickParams)."""
        self.s_radius = decimal_spin_box(
            d.local_radius_mm,
            tip_text=_setting_tip(
                "Initial plane search radius",
                "Sets the radius around the clicked point used to collect points "
                "for the initial plane estimate.",
                "Initial plane near the click only",
                "local_radius_mm",
                larger="uses a wider neighborhood and may include nearby geometry",
                smaller="uses a more local neighborhood but may leave too few points",
            ),
        )
        self.s_radius.setSuffix(" mm")
        self.s_locthr = decimal_spin_box(
            d.local_distance_threshold_mm,
            tip_text=_setting_tip(
                "Local RANSAC inlier distance",
                "During the initial RANSAC fit, a point is an inlier only when "
                "its distance from a trial plane is within this value.",
                "Initial RANSAC near the click; not full-face inclusion",
                "local_distance_threshold_mm",
                larger="accepts more local noise into the initial plane",
                smaller="requires a cleaner initial plane",
            ),
        )
        self.s_locthr.setSuffix(" mm")
        self.s_lociter = _ispin(
            d.local_ransac_iterations,
            tip_text=_setting_tip(
                "RANSAC trials",
                "Number of random plane hypotheses tested during the initial fit.",
                "Initial RANSAC near the click",
                "local_ransac_iterations",
                larger="is slower but can be more robust",
                smaller="is faster but may miss the correct plane",
            ),
        )
        self.s_minnb = _ispin(
            d.min_neighbor_points,
            tip_text=_setting_tip(
                "Minimum nearby point count",
                "Rejects the pick when the initial search radius contains fewer "
                "points than this count.",
                "Initial neighborhood validation",
                "min_neighbor_points",
                larger="requires denser local data",
                smaller="allows picks in sparse areas",
            ),
        )
        self.s_minin = _ispin(
            d.min_local_inliers,
            tip_text=_setting_tip(
                "Minimum initial-plane inlier count",
                "Rejects the pick when initial RANSAC finds fewer plane inlier "
                "points than this count.",
                "Initial plane validation",
                "min_local_inliers",
                larger="requires stronger evidence for the initial plane",
                smaller="accepts initial planes supported by fewer points",
            ),
        )

    def _make_face_controls(self, d) -> None:
        """DETECTION, stage 2: the controls of the full connected face."""
        self.s_accthr = decimal_spin_box(
            d.accumulate_threshold_mm,
            tip_text=_setting_tip(
                "Face inclusion distance",
                "A point may join the selected face when its distance from the "
                "current fitted plane is within this value.",
                "Full-face expansion and repeated refitting; not initial RANSAC",
                "accumulate_threshold_mm",
                larger="includes more face points but may include nearby noise",
                smaller="produces a cleaner but possibly incomplete face",
            ),
        )
        self.s_accthr.setSuffix(" mm")
        self.s_connect = QCheckBox("On")
        self.s_connect.setChecked(d.connect)
        self.s_connect.setToolTip(
            _setting_tip(
                "Connected surface only",
                "Keeps only the connected component containing the clicked face, "
                "preventing distant coplanar surfaces from joining the group.",
                "Full-face extraction",
                "connect",
            )
        )
        self.s_cell = decimal_spin_box(
            d.cell_size_mm,
            tip_text=_setting_tip(
                "Connectivity cell size",
                "Cell size of the in-plane grid used to determine whether face "
                "points are spatially connected.",
                "Connected-component filtering during full-face extraction",
                "cell_size_mm",
                larger="bridges wider gaps and uses coarser connectivity",
                smaller="separates smaller gaps but is more sensitive to sparse data",
            ),
        )
        self.s_cell.setSuffix(" mm")
        self.s_expand = decimal_spin_box(
            getattr(d, "expand_step_mm", 25.0),
            tip_text=_setting_tip(
                "Refinement radius step",
                "Amount added to the in-plane search radius before each plane "
                "refit. This lets a tilted initial plane correct gradually.",
                "Progressive full-face refinement",
                "expand_step_mm",
                larger="covers the face in fewer, coarser refinement steps",
                smaller="uses more gradual refinement steps",
            ),
        )
        self.s_expand.setSuffix(" mm")
        self.s_maxexp = _ispin(
            getattr(d, "max_expand_rounds", 40),
            tip_text=_setting_tip(
                "Maximum refinement rounds",
                "Maximum number of expand-and-refit cycles allowed for one pick.",
                "Progressive full-face refinement",
                "max_expand_rounds",
                larger="allows refinement to continue farther",
                smaller="stops refinement sooner",
            ),
        )
        max_in = getattr(d, "max_inplane_radius_mm", None)
        self.s_maxinplane = decimal_spin_box(
            float(max_in) if max_in is not None else 0.0,
            tip_text=_setting_tip(
                "Maximum face radius from click",
                "Optional hard limit on the in-plane distance from the clicked "
                "point to included face points. 0 means no radius limit.",
                "Full-face extraction",
                "max_inplane_radius_mm",
                larger="permits a larger face region",
                smaller="cuts the face off closer to the click",
            ),
        )
        self.s_maxinplane.setSuffix(" mm")

    def _make_backend_controls(self, d) -> None:
        """DETECTION: the RANSAC and compute backends."""
        self.s_backend = QComboBox()
        self.s_backend.addItem("built-in (GPU)", "seeded")
        self.s_backend.addItem("built-in (CPU)", "seeded_cpu")
        self.s_backend.addItem("open3d (CPU)", "open3d")
        ransac_raw = getattr(d, "ransac_backend", "seeded")
        if ransac_raw == "numpy":
            ransac_raw = "seeded"
        idx = self.s_backend.findData(ransac_raw)
        self.s_backend.setCurrentIndex(idx if idx >= 0 else 0)
        self.s_backend.setToolTip(
            _setting_tip(
                "RANSAC backend",
                "Built-in (GPU) uses cloudet's reproducible RANSAC and scores on "
                "the GPU when CuPy is available (falls back to CPU otherwise). "
                "Built-in (CPU) forces NumPy. Open3D uses segment_plane on CPU only. "
                "Independent of Compute backend (robust Fit / Pick distances / UV).",
                "Initial RANSAC near the click (and Fit seed when RANSAC runs)",
                "ransac_backend",
            )
        )
        self.s_compute_backend = QComboBox()
        self.s_compute_backend.addItems(["auto", "cupy", "numpy"])
        self.s_compute_backend.setCurrentText(
            getattr(d, "compute_backend", "auto")
        )
        self.s_compute_backend.setToolTip(
            _setting_tip(
                "Compute backend",
                "Chooses CPU (NumPy) or GPU (CuPy) for Fit, Pick distances, and "
                "residual u–v maps. auto uses CuPy when CUDA is available; cupy "
                "forces GPU even on small groups. RANSAC device is chosen "
                "separately under RANSAC backend.",
                "Fit, Pick, and residual QC (not RANSAC)",
                "compute_backend",
            )
        )

    def detection_form(self):
        """The DETECTION card with the rows of stages 1 and 2; returns (card, form)."""
        det_card, det_box, det_form = _settings_card(
            "DETECTION",
            "P first estimates a plane near the click, then extracts the full "
            "connected face.",
        )
        initial_stage = QLabel("<b>1  INITIAL PLANE</b>  <small>NEAR CLICK</small>")
        initial_stage.setObjectName("sectionTitle")
        det_form.addRow(initial_stage)
        det_form.addRow(
            self._settings_label(
                "Initial plane search radius",
                self.s_radius.toolTip(),
            ),
            self.s_radius,
        )
        det_form.addRow(
            self._settings_label("Local RANSAC inlier distance", self.s_locthr.toolTip()),
            self.s_locthr,
        )
        det_form.addRow(
            self._settings_label("Minimum nearby point count", self.s_minnb.toolTip()),
            self.s_minnb,
        )
        det_form.addRow(
            self._settings_label(
                "Minimum initial-plane inlier count",
                self.s_minin.toolTip(),
            ),
            self.s_minin,
        )
        det_form.addRow(
            self._settings_label("RANSAC trials", self.s_lociter.toolTip()),
            self.s_lociter,
        )
        det_form.addRow(
            self._settings_label("RANSAC backend", self.s_backend.toolTip()),
            self.s_backend,
        )
        det_form.addRow(
            self._settings_label("Compute backend", self.s_compute_backend.toolTip()),
            self.s_compute_backend,
        )

        face_stage = QLabel(
            "<b>2  FACE EXTRACTION</b>  <small>FULL CONNECTED FACE</small>"
        )
        face_stage.setObjectName("sectionTitle")
        det_form.addRow(face_stage)
        det_form.addRow(
            self._settings_label("Face inclusion distance", self.s_accthr.toolTip()),
            self.s_accthr,
        )
        det_form.addRow(
            self._settings_label("Connected surface only", self.s_connect.toolTip()),
            self.s_connect,
        )
        det_form.addRow(
            self._settings_label("Connectivity cell size", self.s_cell.toolTip()),
            self.s_cell,
        )
        det_form.addRow(
            self._settings_label("Refinement radius step", self.s_expand.toolTip()),
            self.s_expand,
        )
        det_form.addRow(
            self._settings_label(
                "Maximum face radius from click",
                self.s_maxinplane.toolTip(),
            ),
            self.s_maxinplane,
        )
        det_form.addRow(
            self._settings_label("Maximum refinement rounds", self.s_maxexp.toolTip()),
            self.s_maxexp,
        )
        return det_card, det_form

    def _detection_cylinder_rows(self, det_form, d) -> None:
        """DETECTION, stage 3: the cylinder shell controls and their rows."""
        cyl_stage = QLabel(
            "<b>3  CYLINDER SHELL</b>  <small>DUCT / PIPE PICK</small>"
        )
        cyl_stage.setObjectName("sectionTitle")
        det_form.addRow(cyl_stage)
        self.s_cyl_shell = decimal_spin_box(
            float(getattr(d, "cylinder_shell_half_width_mm", 0.0) or 0.0),
            tip_text=_setting_tip(
                "Cylinder shell ± (radial)",
                "Half-thickness of the radial band kept around the cylinder "
                "surface (|ρ − r| ≤ this value). 0 = auto "
                "(max(6 mm, 0.15·r)).",
                "Cylinder pick (3-point seed on circumference)",
                "cylinder_shell_half_width_mm",
                larger="includes thicker walls / more noise around the duct",
                smaller="keeps a thinner shell (cleaner but may miss sparse walls)",
            ),
        )
        self.s_cyl_shell.setSuffix(" mm")
        self.s_cyl_shell.setRange(0.0, 1.0e5)
        self.s_cyl_axial = decimal_spin_box(
            float(getattr(d, "cylinder_axial_half_length_mm", 0.0) or 0.0),
            tip_text=_setting_tip(
                "Cylinder axial half-length",
                "Half-length along the axis from the pick / seed anchor. "
                "0 = auto (max(40 mm, 1.0·r)).",
                "Cylinder pick (3-point seed on circumference)",
                "cylinder_axial_half_length_mm",
                larger="extends the group farther along the duct",
                smaller="limits the group to a shorter axial segment",
            ),
        )
        self.s_cyl_axial.setSuffix(" mm")
        self.s_cyl_axial.setRange(0.0, 1.0e5)
        det_form.addRow(
            self._settings_label("Cylinder shell ± (radial)", self.s_cyl_shell.toolTip()),
            self.s_cyl_shell,
        )
        det_form.addRow(
            self._settings_label("Cylinder axial half-length", self.s_cyl_axial.toolTip()),
            self.s_cyl_axial,
        )

    def _build_display_card(self, settings_body_layout: QVBoxLayout, v) -> None:
        """DISPLAY: view-only settings (ViewSettings)."""
        self._make_display_controls(v)
        view_card, _view_box, view_form = _settings_card(
            "DISPLAY",
            "View only. Does not change pick geometry or fit results.",
        )
        view_form.addRow(
            self._settings_label("Display voxel size", self.s_voxel.toolTip()),
            self.s_voxel,
        )
        view_form.addRow(
            self._settings_label("Maximum displayed points", self.s_maxdisp.toolTip()),
            self.s_maxdisp,
        )
        view_form.addRow(
            self._settings_label("Maximum points per overlay scan", self.s_maxoverlay.toolTip()),
            self.s_maxoverlay,
        )
        view_form.addRow(
            self._settings_label("Display downsampling method", self.s_ds_backend.toolTip()),
            self.s_ds_backend,
        )
        view_form.addRow(
            self._settings_label("Source cloud point size", self.s_ptsize.toolTip()),
            self.s_ptsize,
        )
        view_form.addRow(
            self._settings_label("Active group point size", self.s_active_pt.toolTip()),
            self.s_active_pt,
        )
        view_form.addRow(
            self._settings_label("Other groups point size", self.s_inactive_pt.toolTip()),
            self.s_inactive_pt,
        )
        settings_body_layout.addWidget(view_card)

    def _make_display_controls(self, v) -> None:
        """DISPLAY: the view-only controls (ViewSettings)."""
        self.s_voxel = decimal_spin_box(
            v.display_voxel_size_mm,
            tip_text=_setting_tip(
                "Display voxel size",
                "Sets display-only voxel spacing. Picking, fitting, and saving "
                "continue to use the full-resolution cloud. 0 disables the filter.",
                "3D display only",
                "display_voxel_size_mm",
                larger="draws fewer points and refreshes faster",
                smaller="draws a denser cloud and refreshes slower",
            ),
        )
        self.s_voxel.setSuffix(" mm")
        self.s_maxdisp = _ispin(
            v.display_max_points,
            lo=100_000,
            tip_text=_setting_tip(
                "Maximum displayed points",
                "Hard upper limit on the number of points uploaded for display.",
                "3D display only",
                "display_max_points",
                larger="shows a denser cloud but can slow interaction",
                smaller="improves interaction speed",
            ),
        )
        self.s_maxoverlay = _ispin(
            getattr(v, "overlay_max_points", 1_000_000),
            lo=10_000,
            tip_text=_setting_tip(
                "Maximum points per overlay scan",
                "Upper limit on the points drawn for each other scan shown with the open one.",
                "3D display only",
                "overlay_max_points",
                larger="shows overlays denser but slows switching and interaction",
                smaller="switches and rotates faster",
            ),
        )
        self.s_ds_backend = QComboBox()
        self.s_ds_backend.addItems(["auto", "cupy", "open3d", "numpy"])
        self.s_ds_backend.setCurrentText(
            getattr(v, "display_downsample_backend", "auto")
        )
        self.s_ds_backend.setToolTip(
            _setting_tip(
                "Display downsampling method",
                "Chooses how display points are thinned. auto uses CuPy when "
                "available, else NumPy; rendering remains in Qt / PyVista.",
                "3D display preparation only",
                "display_downsample_backend",
            )
        )
        self.s_ptsize = decimal_spin_box(
            v.base_point_size,
            lo=0.5,
            hi=20,
            step=0.5,
            dec=1,
            tip_text=_setting_tip(
                "Source cloud point size",
                "Controls the rendered point size of the original source cloud.",
                "3D display only",
                "base_point_size",
            ),
        )
        self.s_ptsize.setSuffix(" px")
        self.s_active_pt = decimal_spin_box(
            v.active_point_size,
            lo=0.5,
            hi=20,
            step=0.5,
            dec=1,
            tip_text=_setting_tip(
                "Active group point size",
                "Controls the rendered point size of the currently selected group.",
                "3D display only",
                "active_point_size",
            ),
        )
        self.s_active_pt.setSuffix(" px")
        self.s_inactive_pt = decimal_spin_box(
            v.inactive_point_size,
            lo=0.5,
            hi=20,
            step=0.5,
            dec=1,
            tip_text=_setting_tip(
                "Other groups point size",
                "Controls the rendered point size of groups that are not active.",
                "3D display only",
                "inactive_point_size",
            ),
        )
        self.s_inactive_pt.setSuffix(" px")

    def build_settings_help(self, swl: QVBoxLayout) -> None:
        """HELP: the text of the setting under the pointer."""
        help_card = QFrame()
        help_card.setObjectName("card")
        help_layout = QVBoxLayout(help_card)
        help_layout.setContentsMargins(10, 8, 10, 8)
        help_title = QLabel("HELP")
        help_title.setObjectName("sectionTitle")
        help_layout.addWidget(help_title)
        self.win.settings_help_label = QLabel(SETTINGS_HELP_DEFAULT)
        self.win.settings_help_label.setWordWrap(True)
        # Rich-text content has a different size hint for every setting.
        # Ignore that horizontal hint so hovering never resizes the dock.
        self.win.settings_help_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.win.settings_help_label.setMinimumWidth(0)
        self.win.settings_help_label.setMinimumHeight(125)
        self.win.settings_help_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        help_layout.addWidget(self.win.settings_help_label)
        swl.addWidget(help_card)

    def _build_settings_buttons(self, swl: QVBoxLayout) -> None:
        """Apply, Save as Default and the saved / unsaved label."""
        row = QHBoxLayout()
        self.win.apply_btn = QPushButton("Apply")
        self.win.apply_btn.setObjectName("primaryBtn")
        # Detection-only Apply must stay lightweight; WaitCursor is set
        # inside apply only when display rebuild is needed.
        self.win.apply_btn.clicked.connect(lambda: self.win.guard(self.apply, busy=False))
        row.addWidget(self.win.apply_btn)
        self.save_settings_btn = QPushButton("Save as Default")
        self.save_settings_btn.setObjectName("secondaryBtn")
        self.save_settings_btn.clicked.connect(lambda: self.win.guard(self.save_as_default, busy=False))
        row.addWidget(self.save_settings_btn)
        self.win.settings_dirty_label = QLabel("Saved")
        self.win.settings_dirty_label.setObjectName("muted")
        row.addWidget(self.win.settings_dirty_label)
        row.addStretch()
        swl.addLayout(row)

    def _register_settings_controls(self) -> None:
        """Hover help and the dirty flag for every settings control."""
        self.controls = [
            self.s_radius, self.s_locthr, self.s_lociter, self.s_minnb, self.s_minin,
            self.s_accthr, self.s_connect, self.s_cell, self.s_expand, self.s_maxexp,
            self.s_maxinplane, self.s_cyl_shell, self.s_cyl_axial,
            self.s_backend, self.s_compute_backend,
            self.s_voxel, self.s_maxdisp, self.s_maxoverlay,
            self.s_ds_backend, self.s_ptsize, self.s_active_pt, self.s_inactive_pt,
        ]
        for w in self.controls:
            help_text = w.toolTip()
            if help_text:
                self.win._register_settings_help(w, help_text)
                # Native Qt tooltips can appear on the wrong macOS display.
                if not self.native_settings_tooltips:
                    w.setToolTip("")
            if isinstance(w, (QDoubleSpinBox, QSpinBox)):
                w.valueChanged.connect(lambda *_: self.win.set_settings_dirty(True))
            elif isinstance(w, QCheckBox):
                w.toggled.connect(lambda *_: self.win.set_settings_dirty(True))
            elif isinstance(w, QComboBox):
                w.currentTextChanged.connect(lambda *_: self.win.set_settings_dirty(True))
        self.win.set_settings_dirty(False)

    def read_detection_form(self) -> PickParams:
        """Read the detection controls, retaining fields outside the form."""
        max_in = self.s_maxinplane.value()
        # Fields not in the form (seed, refit rounds, ...) keep their values.
        return dataclass_replace(
            self.win.settings.detection,
            local_radius_mm=self.s_radius.value(),
            local_distance_threshold_mm=self.s_locthr.value(),
            local_ransac_iterations=self.s_lociter.value(),
            min_neighbor_points=self.s_minnb.value(),
            min_local_inliers=self.s_minin.value(),
            accumulate_threshold_mm=self.s_accthr.value(),
            connect=self.s_connect.isChecked(),
            cell_size_mm=self.s_cell.value(),
            ransac_backend=self.s_backend.currentData() or "seeded",
            compute_backend=self.s_compute_backend.currentText(),
            expand_step_mm=self.s_expand.value(),
            max_expand_rounds=self.s_maxexp.value(),
            max_inplane_radius_mm=None if max_in <= 0 else max_in,
            cylinder_shell_half_width_mm=float(self.s_cyl_shell.value()),
            cylinder_axial_half_length_mm=float(self.s_cyl_axial.value()),
        )

    def read_view_form(self) -> ViewSettings:
        """Read the display controls, retaining fields outside the form."""
        # Fields not in the form (axis_*, cloud_cache_max_points, ...) keep their values.
        return dataclass_replace(
            self.win.settings.view,
            base_point_size=self.s_ptsize.value(),
            active_point_size=self.s_active_pt.value(),
            inactive_point_size=self.s_inactive_pt.value(),
            display_voxel_size_mm=self.s_voxel.value(),
            display_max_points=self.s_maxdisp.value(),
            overlay_max_points=self.s_maxoverlay.value(),
            display_downsample_backend=self.s_ds_backend.currentText(),
        )

    def apply(self) -> str:
        """Apply form values. Returns a short summary of what ran (for status)."""
        old_det = self.win.settings.detection
        old_view = self.win.settings.view
        new_det = self.read_detection_form()
        new_view = self.read_view_form()
        effects = classify_settings_apply(old_det, new_det, old_view, new_view)

        self.win.settings.detection = new_det
        self.win.settings.view = new_view
        set_default_backend(new_det.compute_backend)

        if effects.invalidate_grid:
            self.win.attach_to_cloud(self.win.full_points, grid=None)

        # Fast path: Detection (and/or axis-only view) — never touch the plotter.
        if not effects.refresh_display and not effects.update_point_sizes:
            if effects.detection_changed:
                parts = ["detection"]
                if effects.invalidate_grid:
                    parts.append("grid rebuild on next pick")
                summary = ", ".join(parts)
            elif effects.view_changed:
                summary = "view (no redraw)"
            else:
                summary = "unchanged"
            self.win.status(f"settings applied ({summary})")
            self.win.set_settings_dirty(False)
            return summary

        if effects.refresh_display:
            cursor = self.use_wait_cursor
            if cursor:
                QApplication.setOverrideCursor(Qt.WaitCursor)
            else:
                self.win.status_now("Refreshing the display — please wait …")
            try:
                backend = resolve_display_backend(
                    self.win.settings.view.display_downsample_backend
                )
                # display points of other settings are not used: made again, then drawn
                self.win.view_inputs_changed()
                self.win._update_source_meta()
                summary = (
                    f"display refreshed via {backend}; "
                    f"showing {self.win._n_displayed:,} pts"
                )
                self.win.status(f"settings applied ({summary})")
            finally:
                if cursor:
                    QApplication.restoreOverrideCursor()
            self.win.set_settings_dirty(False)
            return summary

        # Point sizes only: the view updates VTK properties; points are not re-uploaded.
        self.win.view_inputs_changed()
        summary = "point sizes updated"
        self.win.status(f"settings applied ({summary})")
        self.win.set_settings_dirty(False)
        return summary

    def save_as_default(self):
        summary = self.apply()
        # every section but the registration's (the Registration form saves that one, field by field): the new
        # window saves only the registration's, which stays as settings.json has it now
        from cloudet.data.store import SETTINGS_SECTIONS, save_settings_sections

        path = save_settings_sections(self.win.project_root or self.win.project_dir, self.win.settings,
                                      [s for s in SETTINGS_SECTIONS if s != "registration"], warn=self.win.status)
        self.win.status(f"saved settings to {path}  [{summary}]")
        self.win.set_settings_dirty(False)

    def write_form(self):
        """Push loaded settings into the Settings form without marking dirty."""
        d, v = self.win.settings.detection, self.win.settings.view
        controls = self.controls
        for w in controls:
            w.blockSignals(True)
        try:
            self.s_radius.setValue(d.local_radius_mm)
            self.s_locthr.setValue(d.local_distance_threshold_mm)
            self.s_lociter.setValue(d.local_ransac_iterations)
            self.s_minnb.setValue(d.min_neighbor_points)
            self.s_minin.setValue(d.min_local_inliers)
            self.s_accthr.setValue(d.accumulate_threshold_mm)
            self.s_connect.setChecked(d.connect)
            self.s_cell.setValue(d.cell_size_mm)
            self.s_expand.setValue(getattr(d, "expand_step_mm", 25.0))
            self.s_maxexp.setValue(getattr(d, "max_expand_rounds", 40))
            max_in = getattr(d, "max_inplane_radius_mm", None)
            self.s_maxinplane.setValue(float(max_in) if max_in is not None else 0.0)
            self.s_cyl_shell.setValue(
                float(getattr(d, "cylinder_shell_half_width_mm", 0.0) or 0.0)
            )
            self.s_cyl_axial.setValue(
                float(getattr(d, "cylinder_axial_half_length_mm", 0.0) or 0.0)
            )
            ransac_raw = getattr(d, "ransac_backend", "seeded")
            if ransac_raw == "numpy":
                ransac_raw = "seeded"
            idx = self.s_backend.findData(ransac_raw)
            self.s_backend.setCurrentIndex(idx if idx >= 0 else 0)
            self.s_voxel.setValue(v.display_voxel_size_mm)
            self.s_maxdisp.setValue(v.display_max_points)
            self.s_maxoverlay.setValue(int(getattr(v, "overlay_max_points", 1_000_000)))
            self.s_ds_backend.setCurrentText(
                getattr(v, "display_downsample_backend", "auto")
            )
            self.s_compute_backend.setCurrentText(
                getattr(d, "compute_backend", "auto")
            )
            self.s_ptsize.setValue(v.base_point_size)
            self.s_active_pt.setValue(v.active_point_size)
            self.s_inactive_pt.setValue(v.inactive_point_size)
        finally:
            for w in controls:
                w.blockSignals(False)
        self.win.feature_panel.sync_feature_controls()
        self.win.set_settings_dirty(False)
