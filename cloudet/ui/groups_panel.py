"""Groups dock, settings, pick/fit, project I/O, and tree UI."""

from __future__ import annotations

import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from dataclasses import replace as dataclass_replace

import numpy as np

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.array_backend import (
    cupy_unavailable_reason,
    device_name,
    resolve_compute_backend,
    set_default_backend,
)
from cloudet.fit.mainplane import MainPlaneParams, extract_main_plane
from cloudet.fit.multiplane import MultiPlaneParams, bimodality_flag, extract_planes
from cloudet.core.neighbors import (
    VoxelHashGrid,
    depth_layers_along_ray,
    display_xyz,
    resolve_display_backend,
)
from cloudet.fit.picking import (
    PickParams,
    pick_cylinder_region,
    pick_cylinder_region_from_cylinder,
    pick_plane_region,
    resolve_cylinder_shell_mm,
)
from cloudet.core.plane import Plane, mad_sigma
from cloudet.project.schema import (
    cylinder_to_json,
    plane_from_json,
    plane_to_json,
)
from cloudet.core.cylinder import cylinder_from_three_points, robust_fit_cylinder
from cloudet.core.plyio import read_ply_xyz
from cloudet.project import (
    ViewSettings,
    load_settings,
    load_manifest,
    save_settings,
)
from cloudet.project.spatial_cache import load_display_xyz, load_voxel_grid, save_display_xyz, save_voxel_grid
from cloudet.project.settings_apply import classify_settings_apply
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.constants import (
    CYLINDER_RANSAC_THRESHOLD_MM,
    DEPTH_TIP,
    FIT_MAX_THRESHOLD_MM,
    SETTINGS_HELP_DEFAULT,
)
from cloudet.ui.feature_panel import feature_quality_text
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.workers import Worker
from cloudet.ui.plane_labels import circle_label, plane_id_token, plane_label
from cloudet.ui.widgets import UI_STYLE, _make_collapsible_card, _reset_tree_widget
from cloudet.ui.view_coords import to_survey_point, to_view_point, to_view_points
from cloudet.ui.window_state import display_key


class _GridJob:
    """A spatial index wanted for one cloud array at one cell size."""

    __slots__ = ("points", "cell")

    def __init__(self, points: np.ndarray, cell: float):
        self.points = points
        self.cell = float(cell)

    def __eq__(self, other):
        return isinstance(other, _GridJob) and other.points is self.points and other.cell == self.cell

    def __hash__(self):
        return hash((id(self.points), self.cell))

    def __repr__(self):
        return f"_GridJob({len(self.points):,} pts, cell={self.cell:g})"


# What cloudet.fit.picking says when the clicked spot cannot seed a region
# (too few points around it, no inliers, nothing accumulated). Any other
# ValueError there (a LinAlgError, a shape error) is a bug and stays one.
_PICK_REFUSALS = re.compile(r"^(cylinder pick: )?too few |^accumulation selected no points")


@contextmanager
def _pick_refusal():
    """A pick on a spot that cannot seed a region is a refusal for the user."""
    try:
        yield
    except ValueError as e:
        if isinstance(e, np.linalg.LinAlgError) or not _PICK_REFUSALS.search(str(e)):
            raise
        raise UserError(f"nothing picked here: {e}") from e


class _GridWorker(Worker):
    """Build a :class:`VoxelHashGrid` off the UI thread; always reports once."""

    built = Signal(object, object, str)  # job, grid (None on error), error text

    def __init__(self, job: _GridJob, parent=None):
        super().__init__(parent)
        self.job = job

    def stop(self) -> None:
        """A build is one call and cannot be stopped; its result is dropped."""

    def run(self) -> None:
        try:
            grid, error = VoxelHashGrid(self.job.points, cell_size=self.job.cell), ""
        except Exception as e:  # reported on the UI thread
            report_exception(e, "spatial index")
            grid, error = None, f"{type(e).__name__}: {e}"
        self.built.emit(self.job, grid, error)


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

def _dspin(value, lo=0.0, hi=1e6, step=0.1, dec=3, tip_text=""):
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
    frame, vbox = _make_collapsible_card(title)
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



def _three_point_search(cyl0, seeds, det) -> tuple[float, float, float, np.ndarray]:
    """For a cylinder from three clicks: the shell's half width and half length, the radius of
    the ball the points are searched in, and its centre (the clicks' mean). The ball covers the
    radial shell and a short axial extent (not a huge radius that forces a full-cloud scan) and
    the span of the clicks."""
    local_r = float(det.local_radius_mm)
    half_w, half_len = resolve_cylinder_shell_mm(
        float(cyl0.radius_mm),
        shell_half_width_mm=float(det.cylinder_shell_half_width_mm) or None,
        axial_half_length_mm=float(det.cylinder_axial_half_length_mm) or None,
    )
    seed_radius_mm = float(np.hypot(float(cyl0.radius_mm) + half_w, half_len) + 5.0)
    seed_radius_mm = max(seed_radius_mm, 8.0 * local_r, 40.0)
    span = max(float(np.linalg.norm(seeds[i] - seeds[j])) for i, j in ((0, 1), (0, 2), (1, 2)))
    seed_radius_mm = max(seed_radius_mm, 0.5 * span + half_w)
    anchor = (seeds[0] + seeds[1] + seeds[2]) / 3.0
    return half_w, half_len, seed_radius_mm, anchor

class GroupsPanel:
    """Left dock: project, source, pick, groups tree, settings, fit/save."""

    _cyl_seed_points: tuple = ()
    _grid_thread: Any = None  # the one running _GridWorker, if any
    _grid_error: str = ""
    _pick_raw_hit: Any = None
    _settings_controls: tuple = ()
    project_label = None
    fit_kind_cb = None
    multiplane_cb = None
    diam_box = None
    diameter_fixed_cb = None
    diameter_mm_spin = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        # Spatial index builds cannot be stopped: run at most one at a time.
        self._grid_jobs = OneAtATime(self._start_grid_thread)
        # Depth-layer candidates for the last screen pick (front → back).
        self._pick_layers: list[dict] = []
        self._pick_layer_i: int = 0
        self._pick_replace_gid: int | None = None
        # Cylinder 3-point circumference seeds (survey XYZ), length 0–2 while pending.
        self._cyl_seed_points: list[np.ndarray] = []

    def _build_dock(self):
        dock = QDockWidget("Groups", self.win)
        dock.setObjectName("dockGroups")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        dock.setStyleSheet(UI_STYLE)
        tabs = QTabWidget()
        tabs.addTab(self._build_groups_tab(), "Groups")
        tabs.addTab(self._build_settings_tab(), "Settings")
        dock.setWidget(tabs)
        dock.setMinimumWidth(380)
        self.win.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.win.groups_dock = dock
        self.win._sync_action_states()

    def _build_groups_tab(self) -> QWidget:
        """The Groups tab: PROJECT, SOURCE, PICK and DEPTH cards, the group tree and its buttons."""
        gw = QWidget()
        gl = QVBoxLayout(gw)
        gl.setSpacing(8)
        self._build_project_card(gl)
        self._build_source_card(gl)
        self._build_pick_card(gl)
        self._build_depth_card(gl)
        self._build_group_list(gl)
        return gw

    def _build_project_card(self, gl: QVBoxLayout) -> None:
        """PROJECT: the project folder and the scan row."""
        project_card, pr_lay = _make_collapsible_card("PROJECT")
        self.win.project_card = project_card
        self.project_label = QLabel(self.win.project_dir.name)
        self.project_label.setWordWrap(True)
        self.project_label.setToolTip(str(self.win.project_dir.resolve()))
        pr_lay.addWidget(self.project_label)
        self.project_meta_label = QLabel(str(self.win.project_dir.resolve()))
        self.project_meta_label.setObjectName("muted")
        self.project_meta_label.setWordWrap(True)
        pr_lay.addWidget(self.project_meta_label)
        project_row = QHBoxLayout()
        self.browse_project_btn = QPushButton("Browse...")
        self.browse_project_btn.setObjectName("secondaryBtn")
        self.browse_project_btn.setToolTip(
            "Open a project folder, or choose an empty folder to start a new project "
            "(then add point clouds with Add scans)."
        )
        self.browse_project_btn.clicked.connect(
            lambda: self.win._guard(self._browse_project, busy=False)
        )
        project_row.addWidget(self.browse_project_btn)
        pr_lay.addLayout(project_row)
        self.win.scans_panel._build_scan_row(pr_lay)
        gl.addWidget(project_card)

    def _build_source_card(self, gl: QVBoxLayout) -> None:
        """SOURCE: the loaded cloud, Open and Load."""
        source_card, s_lay = _make_collapsible_card("SOURCE")
        self.win.cloud_label = QLabel("(no cloud loaded)")
        self.win.cloud_label.setWordWrap(True)
        s_lay.addWidget(self.win.cloud_label)
        self.win.source_meta_label = QLabel("0 pts displayed")
        self.win.source_meta_label.setObjectName("muted")
        s_lay.addWidget(self.win.source_meta_label)
        source_row = QHBoxLayout()
        self.open_cloud_btn = QPushButton("Open...")
        self.open_cloud_btn.setObjectName("secondaryBtn")
        self.open_cloud_btn.clicked.connect(self._browse_cloud)
        source_row.addWidget(self.open_cloud_btn)
        self.load_cloud_btn = QPushButton("Load")
        self.load_cloud_btn.setObjectName("primaryBtn")
        self.load_cloud_btn.clicked.connect(lambda: self.win._guard(self._load_cloud))
        source_row.addWidget(self.load_cloud_btn)
        s_lay.addLayout(source_row)
        gl.addWidget(source_card)
        self.win.source_card = source_card

    def _build_pick_card(self, gl: QVBoxLayout) -> None:
        """PICK: pick mode, auto-fit, fit kind and the cylinder diameter."""
        pick_card, p_lay = _make_collapsible_card("PICK")
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode"))
        self.mode_new_rb = QCheckBox("New")
        self.mode_append_rb = QCheckBox("Append")
        self.mode_group = QButtonGroup(self.win)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.mode_new_rb)
        self.mode_group.addButton(self.mode_append_rb)
        self.mode_new_rb.setChecked(True)
        self.mode_new_rb.toggled.connect(
            lambda checked: self.win.append_cb.setChecked(not checked)
        )
        self.mode_append_rb.toggled.connect(
            lambda checked: self.win.append_cb.setChecked(checked)
        )
        mode_row.addWidget(self.mode_new_rb)
        mode_row.addWidget(self.mode_append_rb)
        mode_row.addStretch()
        p_lay.addLayout(mode_row)

        self.win.append_cb = QCheckBox("Append picks to active group")
        self.win.append_cb.hide()
        self.win.append_cb.toggled.connect(
            lambda checked: (
                self.mode_append_rb.setChecked(checked),
                self.mode_new_rb.setChecked(not checked),
            )
        )
        p_lay.addWidget(self.win.append_cb)
        self.win.solo_cb = QCheckBox("Show only active group")
        self.win.solo_cb.toggled.connect(lambda _: self.win._view_inputs_changed())
        p_lay.addWidget(self.win.solo_cb)
        self.autofit_cb = QCheckBox("Auto-fit after pick")
        self.autofit_cb.setChecked(True)
        self.autofit_cb.setToolTip(
            "Run fit + QC right after each pick. Large faces can take a while; "
            "turn off for faster picking, then press Fit when ready."
        )
        p_lay.addWidget(self.autofit_cb)
        self.multiplane_cb = QCheckBox("Extract multiple planes (p0, p1, …)")
        self.multiplane_cb.setChecked(False)
        self.multiplane_cb.setToolTip(
            "Split one picked group into several planes (near-parallel faces). "
            "Each plane appears as p0, p1, … under the group and can be imported "
            "into Reduction as G6_p1, etc. Keep off for one-click one-face."
        )
        p_lay.addWidget(self.multiplane_cb)

        fit_kind_row = QHBoxLayout()
        fit_kind_row.addWidget(QLabel("Fit kind"))
        self.fit_kind_cb = QComboBox()
        self.fit_kind_cb.addItem("plane", "plane")
        self.fit_kind_cb.addItem("cylinder", "cylinder")
        self.fit_kind_cb.setToolTip(
            "Primitive for pick / Fit on the active group.\n\n"
            "• plane — planar face pick + UV QC; add markers from "
            "Residuals → select a rim band → Fit marker.\n\n"
            "• cylinder — click three non-collinear points on the circumference "
            "(same cross-section works best), then shell expand + refine. "
            "Optional Fix Φ recommended. Esc clears an in-progress seed."
        )
        self.fit_kind_cb.currentIndexChanged.connect(self._sync_fit_kind_widgets)
        fit_kind_row.addWidget(self.fit_kind_cb, stretch=1)
        p_lay.addLayout(fit_kind_row)

        self._build_diameter_box(p_lay)
        self._sync_fit_kind_widgets()

        self.snap_front_cb = QCheckBox("Pick nearer surface")
        self.snap_front_cb.setChecked(True)
        self.snap_front_cb.setToolTip(
            "Point clouds have visual gaps, so a pick can land on a farther "
            "surface. When on, re-snap to the nearer surface on the view ray. "
            "Use > / < after P to step farther / nearer."
        )
        p_lay.addWidget(self.snap_front_cb)
        gl.addWidget(pick_card)
        self.pick_card = pick_card


    def _build_diameter_box(self, p_lay) -> None:
        """PICK: the cylinder Fit diameter (Fix Φ, Φ) and its hint."""
        self.diam_box = QWidget()
        diam_box_lay = QVBoxLayout(self.diam_box)
        diam_box_lay.setContentsMargins(0, 0, 0, 0)
        diam_box_lay.setSpacing(4)
        diam_title = QLabel("DIAMETER (cylinder Fit)")
        diam_title.setObjectName("sectionTitle")
        diam_box_lay.addWidget(diam_title)
        self.diameter_fixed_cb = QCheckBox("Fix diameter Φ")
        self.diameter_fixed_cb.setChecked(False)
        self.diameter_fixed_cb.setToolTip(
            "Lock cylinder Φ to the value below (axis only). "
            "For markers / stickers, set Φ above Fit marker "
            "in the Residuals dock."
        )
        self.diameter_fixed_cb.toggled.connect(self._sync_fit_kind_widgets)
        diam_box_lay.addWidget(self.diameter_fixed_cb)
        diam_row = QHBoxLayout()
        diam_row.addWidget(QLabel("Φ (mm)"))
        self.diameter_mm_spin = QDoubleSpinBox()
        self.diameter_mm_spin.setRange(0.01, 1.0e6)
        self.diameter_mm_spin.setDecimals(3)
        self.diameter_mm_spin.setValue(80.0)
        self.diameter_mm_spin.setToolTip("Drawing diameter for cylinder Fit (mm)")
        diam_row.addWidget(self.diameter_mm_spin, stretch=1)
        diam_box_lay.addLayout(diam_row)
        cyl_hint = QLabel("Cylinder pick: P ×3 on circumference (Esc clears).")
        cyl_hint.setObjectName("muted")
        cyl_hint.setWordWrap(True)
        diam_box_lay.addWidget(cyl_hint)
        p_lay.addWidget(self.diam_box)
    def _build_depth_card(self, gl: QVBoxLayout) -> None:
        """DEPTH: stepping a pick nearer / farther on the view ray."""
        pick_badge = QLabel(" P  PICK ")
        pick_badge.setStyleSheet(
            "border: 1px solid palette(mid); border-radius: 4px; "
            "font-size: 10px; font-weight: 600;"
        )
        pick_badge.setToolTip("Hover the 3D view and press P")
        depth_card, depth_box = _make_collapsible_card(
            "DEPTH", header_extra=pick_badge
        )
        depth_card.setToolTip(DEPTH_TIP)
        depth_box.setSpacing(2)

        depth_row = QHBoxLayout()
        self.depth_prev_btn = QPushButton("<")
        self.depth_prev_btn.setObjectName("depthArrow")
        self.depth_prev_btn.setToolTip("Nearer surface on the view ray (key <)")
        self.depth_prev_btn.clicked.connect(
            lambda: self.win._guard(lambda: self._cycle_pick_depth(-1))
        )
        depth_row.addWidget(self.depth_prev_btn)
        self.depth_label = QLabel("— / —")
        self.depth_label.setObjectName("depthCount")
        self.depth_label.setAlignment(Qt.AlignCenter)
        self.depth_label.setToolTip(DEPTH_TIP)
        depth_row.addWidget(self.depth_label, stretch=1)
        self.depth_next_btn = QPushButton(">")
        self.depth_next_btn.setObjectName("depthArrow")
        self.depth_next_btn.setToolTip("Farther surface on the view ray (key >)")
        self.depth_next_btn.clicked.connect(
            lambda: self.win._guard(lambda: self._cycle_pick_depth(+1))
        )
        depth_row.addWidget(self.depth_next_btn)
        depth_box.addLayout(depth_row)
        self.depth_dots = QLabel("○")
        self.depth_dots.setObjectName("depthDots")
        self.depth_dots.setAlignment(Qt.AlignCenter)
        depth_box.addWidget(self.depth_dots)
        self.depth_meta = QLabel("P")
        self.depth_meta.setObjectName("depthMeta")
        self.depth_meta.setAlignment(Qt.AlignCenter)
        depth_box.addWidget(self.depth_meta)
        gl.addWidget(depth_card)
        self.depth_card = depth_card
        self._update_depth_controls()

    def _build_group_list(self, gl: QVBoxLayout) -> None:
        """GROUPS: the group tree, Fit / Fit All / Merge / Delete and Save All (in one box: Register
        hides it)."""
        box = QWidget()
        outer, gl = gl, QVBoxLayout(box)
        gl.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(box, stretch=1)
        self.group_list_box = box
        groups_hdr = QHBoxLayout()
        self.win.groups_title = QLabel("GROUPS")
        self.win.groups_title.setObjectName("sectionTitle")
        groups_hdr.addWidget(self.win.groups_title)
        groups_hdr.addStretch()
        self.win.group_count_label = QLabel("0")
        self.win.group_count_label.setObjectName("muted")
        groups_hdr.addWidget(self.win.group_count_label)
        gl.addLayout(groups_hdr)
        self.win.tree = QTreeWidget()
        self.win.tree.setHeaderLabels(["name", "geometry", "points", "quality"])
        self.win.tree.setColumnWidth(0, 100)
        self.win.tree.setColumnWidth(1, 320)
        self.win.tree.setToolTip(
            "Planes: n, d. Circles: Φ and center. Cylinders: Φ and axis."
        )
        self.win.tree.setAlternatingRowColors(True)
        self.win.tree.setMouseTracking(True)
        self.win.tree.viewport().setMouseTracking(True)
        self.win.tree.viewport().installEventFilter(self.win)
        self.win.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.win.tree.itemChanged.connect(self._on_item_changed)
        self.win.tree.currentItemChanged.connect(self._on_item_selected)
        gl.addWidget(self.win.tree, stretch=1)
        self.win.tree.itemSelectionChanged.connect(self.win._sync_action_states)

        toolbar = QGridLayout()
        toolbar.setHorizontalSpacing(6)
        self.win.fit_btn = QPushButton("Fit")
        self.win.fit_btn.setObjectName("primaryBtn")
        self.win.fit_btn.setToolTip(
            "Fit the active group (key F). Needed when Auto-fit after pick is off, "
            "or to re-fit after changing settings."
        )
        self.win.fit_btn.clicked.connect(lambda: self.win._guard(self._fit_active))
        toolbar.addWidget(self.win.fit_btn, 0, 0)
        self.win.fit_all_btn = QPushButton("Fit All")
        self.win.fit_all_btn.setObjectName("secondaryBtn")
        self.win.fit_all_btn.setToolTip("Fit every group (e.g. after changing fit settings).")
        self.win.fit_all_btn.clicked.connect(lambda: self.win._guard(self._fit_all))
        toolbar.addWidget(self.win.fit_all_btn, 0, 1)
        self.win.merge_btn = QPushButton("Merge")
        self.win.merge_btn.setObjectName("secondaryBtn")
        self.win.merge_btn.clicked.connect(lambda: self.win._guard(self._merge_selected))
        toolbar.addWidget(self.win.merge_btn, 0, 2)
        self.win.delete_btn = QPushButton("Delete")
        self.win.delete_btn.setObjectName("dangerBtn")
        self.win.delete_btn.setToolTip(
            "Delete the selected plane or circle, or the whole group if a "
            "group row is selected. Backspace does the same. Double-click a "
            "name to rename."
        )
        self.win.delete_btn.clicked.connect(lambda: self.win._guard(self._delete_active))
        toolbar.addWidget(self.win.delete_btn, 0, 3)
        gl.addLayout(toolbar)
        self.win.save_all_btn = QPushButton("Save All")
        self.win.save_all_btn.setObjectName("primaryBtn")
        self.win.save_all_btn.setToolTip(
            "Save groups for every dirty scan in this phase (Ctrl+S). "
            "In a multi-scan project, visited scans kept in the session are "
            "written too — not only the open one."
        )
        self.win.save_all_btn.clicked.connect(lambda: self.win._guard(self._save_all))
        gl.addWidget(self.win.save_all_btn)

    def _build_settings_tab(self) -> QWidget:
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
        self._build_settings_help(swl)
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
        det_card, det_form = self._detection_form_rows()
        self._detection_cylinder_rows(det_form, d)
        settings_body_layout.addWidget(det_card)

    def _make_initial_plane_controls(self, d) -> None:
        """DETECTION, stage 1: the controls of the initial plane near the click (PickParams)."""
        self.s_radius = _dspin(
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
        self.s_locthr = _dspin(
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
        self.s_accthr = _dspin(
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
        self.s_cell = _dspin(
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
        self.s_expand = _dspin(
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
        self.s_maxinplane = _dspin(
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

    def _detection_form_rows(self):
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
        self.s_cyl_shell = _dspin(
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
        self.s_cyl_axial = _dspin(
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
        self.s_voxel = _dspin(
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
        self.s_ptsize = _dspin(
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
        self.s_active_pt = _dspin(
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
        self.s_inactive_pt = _dspin(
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
    def _build_settings_help(self, swl: QVBoxLayout) -> None:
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
        # inside _apply_settings only when display rebuild is needed.
        self.win.apply_btn.clicked.connect(lambda: self.win._guard(self._apply_settings, busy=False))
        row.addWidget(self.win.apply_btn)
        self.save_settings_btn = QPushButton("Save as Default")
        self.save_settings_btn.setObjectName("secondaryBtn")
        self.save_settings_btn.clicked.connect(lambda: self.win._guard(self._save_settings, busy=False))
        row.addWidget(self.save_settings_btn)
        self.win.settings_dirty_label = QLabel("Saved")
        self.win.settings_dirty_label.setObjectName("muted")
        row.addWidget(self.win.settings_dirty_label)
        row.addStretch()
        swl.addLayout(row)

    def _register_settings_controls(self) -> None:
        """Hover help and the dirty flag for every settings control."""
        self._settings_controls = [
            self.s_radius, self.s_locthr, self.s_lociter, self.s_minnb, self.s_minin,
            self.s_accthr, self.s_connect, self.s_cell, self.s_expand, self.s_maxexp,
            self.s_maxinplane, self.s_cyl_shell, self.s_cyl_axial,
            self.s_backend, self.s_compute_backend,
            self.s_voxel, self.s_maxdisp, self.s_maxoverlay,
            self.s_ds_backend, self.s_ptsize, self.s_active_pt, self.s_inactive_pt,
        ]
        for w in self._settings_controls:
            help_text = w.toolTip()
            if help_text:
                self.win._register_settings_help(w, help_text)
                # Native Qt tooltips can appear on the wrong macOS display.
                w.setToolTip("")
            if isinstance(w, (QDoubleSpinBox, QSpinBox)):
                w.valueChanged.connect(lambda *_: self.win._set_settings_dirty(True))
            elif isinstance(w, QCheckBox):
                w.toggled.connect(lambda *_: self.win._set_settings_dirty(True))
            elif isinstance(w, QComboBox):
                w.currentTextChanged.connect(lambda *_: self.win._set_settings_dirty(True))
        self.win._set_settings_dirty(False)

    def _read_form_detection(self) -> PickParams:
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

    def _read_form_view(self) -> ViewSettings:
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

    # ------------------------------------------------------------------
    # settings
    # ------------------------------------------------------------------

    def _apply_settings(self) -> str:
        """Apply form values. Returns a short summary of what ran (for status)."""
        old_det = self.win.settings.detection
        old_view = self.win.settings.view
        new_det = self._read_form_detection()
        new_view = self._read_form_view()
        effects = classify_settings_apply(old_det, new_det, old_view, new_view)

        self.win.settings.detection = new_det
        self.win.settings.view = new_view
        set_default_backend(new_det.compute_backend)

        if effects.invalidate_grid:
            self.win._attach_to_cloud(self.win.full_points, grid=None)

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
            self.win._status(f"settings applied ({summary})")
            self.win._set_settings_dirty(False)
            return summary

        if effects.refresh_display:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                backend = resolve_display_backend(
                    self.win.settings.view.display_downsample_backend
                )
                # display points of other settings are not used: made again, then drawn
                self.win._view_inputs_changed()
                self.win._update_source_meta()
                summary = (
                    f"display refreshed via {backend}; "
                    f"showing {self.win._n_displayed:,} pts"
                )
                self.win._status(f"settings applied ({summary})")
            finally:
                QApplication.restoreOverrideCursor()
            self.win._set_settings_dirty(False)
            return summary

        # Point sizes only: the view updates VTK properties; points are not re-uploaded.
        self.win._view_inputs_changed()
        summary = "point sizes updated"
        self.win._status(f"settings applied ({summary})")
        self.win._set_settings_dirty(False)
        return summary

    def _save_settings(self):
        summary = self._apply_settings()
        path = save_settings(self.win._ms_root or self.win.project_dir, self.win.settings)
        self.win._status(f"saved settings to {path}  [{summary}]")
        self.win._set_settings_dirty(False)

    # ------------------------------------------------------------------
    # cloud
    # ------------------------------------------------------------------

    def update_project_labels(self):
        """Refresh the PROJECT card's labels (project, open scan, drawn points)."""
        if self.project_label is None:
            return
        resolved = str(self.win.project_dir.resolve())
        label = self.win.scans_panel._ms_project_label() or self.win.project_dir.name
        if self.win._ms_root is None:
            label = f"{label}{self.win.workspace_panel.title_suffix()}"
        self.project_label.setText(label)
        self.project_label.setToolTip(resolved)
        meta = resolved
        if self.win._ms_root is not None:
            # Multi-scan: the SOURCE card is hidden; show the open scan's cloud here.
            meta = str(self.win._ms_root.resolve())
            cloud = Path(self._source_cloud_path()).name if self._source_cloud_path() else ""
            if len(self.win.full_points):
                meta = (
                    f"{cloud}\n"
                    f"{len(self.win.full_points):,} pts loaded  |  {self.win._n_displayed:,} displayed"
                )
            elif cloud:
                meta = f"{cloud}\nindex only — Open to load the PLY"
        self.project_meta_label.setText(meta)
        self.project_meta_label.setToolTip(resolved)
        self.win.setWindowTitle(f"cloudet - {label}")

    def _write_form_from_settings(self):
        """Push loaded settings into the Settings form without marking dirty."""
        d, v = self.win.settings.detection, self.win.settings.view
        controls = self._settings_controls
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
        self.win.feature_panel._sync_feature_controls()
        self.win._set_settings_dirty(False)

    def _browse_project(self):
        path = QFileDialog.getExistingDirectory(
            self.win,
            "Open or create project folder",
            str(self.win.project_dir),
        )
        if not path:
            return
        self._set_project_dir(Path(path))

    def _set_project_dir(self, path: Path):
        path = Path(path).expanduser()
        if path.resolve() == self.win.project_dir.resolve():
            self.win._status(f"project already set to {path}")
            return
        unsaved = self.win._unsaved_scans()
        if unsaved:
            answer = QMessageBox.question(
                self.win,
                "Switch project?",
                f"Unsaved groups ({', '.join(unsaved[:6])}) will be lost.\n"
                "Save All first if you need them.\n\n"
                f"Switch to:\n{path}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        if not self.win.scans_panel._confirm_drop_reduction(f"Save them before switching to {path}?"):
            return
        if not self.win.scans_panel._confirm_drop_markers(f"Export them before switching to {path}?"):
            return

        path.mkdir(parents=True, exist_ok=True)
        with self.win._view_batch():  # prepared and drawn once, for the new project
            self.reset_scan_view()
            self.win._set_work_dir(path)
            self.win.settings = load_settings(self.win.project_dir, warn=self.win._status)
            set_default_backend(self.win.settings.detection.compute_backend)
            self._write_form_from_settings()
            self.win._view_inputs_changed()  # the display settings may differ
            self.win._attach_to_cloud(self.win.full_points, grid=None)  # cell size may differ

            # Prefer the cloud recorded in the new project's manifest when present.
            manifest = load_manifest(self.win.project_dir)
            src = (manifest or {}).get("source", {}).get("path", "")
            if src:
                self.win._set_cloud_source(src)

            self.win.scans_panel._ms_setup(self.win.project_dir)  # new model; a single-scan project opens its groups
            self.win._after_view_sync(self.update_project_labels)  # counts what is drawn
            self.win._rebuild_status_default()
            if self.win._ms_root is None:
                self.win._status(f"project set to {self.win.project_dir.resolve()}")

    def _browse_cloud(self):
        path, _ = QFileDialog.getOpenFileName(
            self.win, "Select point cloud", "",
            "Point clouds (*.ply);;All files (*)",
        )
        if path:
            self.win._set_cloud_source(path)

    def _load_cloud(self, *, ensure_grid: bool | None = None):
        path = self.win.cloud_edit_path.strip()
        if not path:
            raise UserError("no cloud file selected (Browse...)")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.win._status(f"loading {path} ...")
        self.win._pump()
        # refuses a cloud the groups do not fit; drawn when placed (or when a batch ends)
        self.win._set_cloud(read_ply_xyz(path), path=path)
        self.win.cloud_label.setText(Path(path).name)
        self.win.cloud_label.setToolTip(path)
        backend = resolve_display_backend(
            self.win.settings.view.display_downsample_backend
        )
        self.win._after_view_sync(self.win.plotter.reset_camera)
        self.win.uv_panel.show_uv_for_selection()

        def loaded() -> None:
            self.win._status(
                f"loaded {len(self.win.full_points):,} points "
                f"(displaying {self.win._n_displayed:,} via {backend})"
            )
            self.win._update_source_meta()

        self.win._after_view_sync(loaded)
        self.win._sync_action_states()
        # Multi-scan: build the pick index on first P (switching is mostly for
        # viewing). Single-scan still builds here so the first pick is snappy.
        if ensure_grid is None:
            ensure_grid = self.win._ms_root is None
        if ensure_grid:
            self._ensure_grid()

    def _source_cloud_path(self) -> str:
        return str(
            self.win.cloud_path or self.win.cloud_edit_path or ""
        ).strip()

    def _finish_background(self) -> None:
        """Drop wanted index builds and wait for a running one (window closing)."""
        self._grid_jobs.cancel()
        thread = self._grid_thread
        if thread is not None:
            thread.wait()

    def _cancel_grid_build(self) -> None:
        """Stop wanting a spatial index (the cloud is going away).

        A running build cannot be stopped: it finishes, its result is dropped,
        and no other build starts before it ends.
        """
        self._grid_jobs.cancel()

    def _grid_job(self) -> _GridJob:
        cell = VoxelHashGrid.cell_size_for_radius(self.win.settings.detection.local_radius_mm)
        return _GridJob(self.win.full_points, cell)

    def _grid_ready(self, job: _GridJob) -> bool:
        return self.win.grid is not None and self.win.grid.cell_size == job.cell

    def _grid_from_cache(self, job: _GridJob) -> bool:
        source = self._source_cloud_path()
        if not source:
            return False
        cached = load_voxel_grid(self.win.scans_panel.scan_cache_dir(), job.points, source, job.cell)
        if cached is None:
            return False
        self.win._attach_to_cloud(job.points, grid=cached)
        self.win._status("spatial index ready (cached)")
        return True

    def _schedule_grid_build(self) -> None:
        """Start a background spatial index after a cloud is opened (multi-scan)."""
        if len(self.win.full_points) == 0:
            return
        job = self._grid_job()
        if self._grid_ready(job) or self._grid_from_cache(job):
            return
        self.win._status(
            f"building spatial index in background "
            f"({len(job.points):,} pts, cell={job.cell:.1f} mm) ..."
        )
        self._grid_jobs.request(job)

    def _start_grid_thread(self, job: _GridJob) -> None:
        worker = _GridWorker(job, parent=self.win)
        worker.built.connect(self._on_grid_built)
        worker.finished.connect(worker.deleteLater)
        self._grid_thread = worker
        worker.start()

    def _on_grid_built(self, job: _GridJob, grid, error: str) -> None:
        self._grid_thread = None
        if not self._grid_jobs.done(job):  # may start the build that waited
            return
        if error:
            self._grid_error = error
            self.win._status(f"spatial index failed: {error}")
            return
        if not self.win._attach_to_cloud(job.points, grid=grid):
            return  # built for a cloud that is no longer open
        source = self._source_cloud_path()
        if source:
            try:
                save_voxel_grid(self.win.scans_panel.scan_cache_dir(), grid, source)
            except Exception as e:
                report_exception(e, "saving the spatial index")
        self.win._status("spatial index ready")

    def _ensure_grid(self) -> VoxelHashGrid:
        """The spatial index of the open cloud, waiting for (or starting) its build."""
        if len(self.win.full_points) == 0:
            raise UserError("no cloud loaded")
        job = self._grid_job()
        if self._grid_ready(job) or self._grid_from_cache(job):
            return self.win.grid
        self._grid_error = ""
        self._grid_jobs.request(job)
        self.win._status(
            f"building spatial index ({len(job.points):,} pts, "
            f"cell={job.cell:.1f} mm) — please wait ..."
        )
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            while not self._grid_ready(job) and self._grid_jobs.running is not None:
                self.win._pump()  # delivers the worker's result
                thread = self._grid_thread
                if thread is not None:
                    thread.wait(50)
        finally:
            QApplication.restoreOverrideCursor()
        if not self._grid_ready(job):
            raise RuntimeError(f"spatial index failed: {self._grid_error or 'cancelled'}")
        return self.win.grid

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------

    def _ensure_base_display_xyz(self) -> np.ndarray:
        if self.win._base_display_xyz is not None:
            return self.win._base_display_xyz
        v = self.win.settings.view
        voxel = float(v.display_voxel_size_mm)
        max_points = int(v.display_max_points)
        backend = v.display_downsample_backend
        source = self._source_cloud_path()
        cache_dir = self.win.scans_panel.scan_cache_dir()
        if source:
            cached = load_display_xyz(
                cache_dir,
                len(self.win.full_points),
                source,
                voxel_size=voxel,
                max_points=max_points,
                backend=backend,
            )
            if cached is not None:
                self.win._attach_to_cloud(self.win.full_points, display=cached, display_key=display_key(v))
                self.win._status("display ready (cached)")
                return self.win._base_display_xyz
        resolved = resolve_display_backend(backend)
        self.win._status(
            f"decimating {len(self.win.full_points):,} points for display "
            f"({resolved}) ..."
        )
        self.win._pump()
        xyz = display_xyz(
            self.win.full_points,
            voxel,
            max_points,
            backend=backend,
        )
        self.win._attach_to_cloud(self.win.full_points, display=xyz, display_key=display_key(v))
        if source:
            save_display_xyz(
                cache_dir,
                xyz,
                source,
                len(self.win.full_points),
                voxel_size=voxel,
                max_points=max_points,
                backend=backend,
            )
        return self.win._base_display_xyz

    def _camera_ray_through(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (camera_origin, unit direction toward ``world``)."""
        cam = np.asarray(self.win.plotter.camera_position[0], dtype=np.float64)
        world = np.asarray(world, dtype=np.float64)
        direction = world - cam
        n = float(np.linalg.norm(direction))
        if n == 0.0:
            # Fallback: camera look direction.
            focus = np.asarray(self.win.plotter.camera_position[1], dtype=np.float64)
            direction = focus - cam
            n = float(np.linalg.norm(direction)) or 1.0
        return cam, direction / n

    def _build_pick_layers(self, world: np.ndarray) -> list[dict]:
        """Depth layers along the camera ray, ordered front to back.

        The raw VTK hit is unreliable for point clouds: dots are rendered
        one pixel wide, so a click between them reports a surface further
        back. The hit still lies on the view ray, so re-clustering the
        cloud along that ray recovers the surface the user actually sees.
        """
        origin, direction = self._camera_ray_through(world)
        # The displayed (decimated) cloud is cheap enough to scan on every
        # pick, but decimation thins each surface, so the narrowest cylinder
        # may hold too few points to seed from. Widen only until the front
        # layer is solid: a wider cylinder also sweeps in neighbouring
        # geometry and invents surfaces that are not under the cursor.
        xyz = to_view_points(self.win._view_frame, self._ensure_base_display_xyz())
        base_r = max(self.win.settings.detection.local_radius_mm * 0.3, 2.0)
        best: list[dict] = []
        for scale in (1.0, 2.0, 4.0, 8.0):
            layers = depth_layers_along_ray(
                xyz,
                origin,
                direction,
                cylinder_radius_mm=base_r * scale,
                min_points=6,
            )
            if len(layers) > len(best):
                best = layers
            if layers and layers[0]["n_points"] >= 15:
                best = layers
                break
        if best:
            return best
        # Fall back to the raw VTK hit so picking still works.
        return [
            {
                "seed": np.asarray(world, dtype=np.float64),
                "depth_mm": 0.0,
                "n_points": 1,
            }
        ]

    def _on_pick(self, picked_point, *_):
        world = np.asarray(picked_point, dtype=np.float64)
        if self.win.review_panel.active():  # Register: a face to review (no group is made)
            self.win._guard(lambda: self.win.review_panel.pick_at(world))
            return
        if self.win.faces_panel.wants_pick():  # Measure's Faces dock selects a plane of any shown scan
            self.win._guard(lambda: self.win.faces_panel.pick_at(world), busy=False)
            return
        self.win._guard(lambda: self._start_pick_at(world))

    def _start_pick_at(self, world: np.ndarray):
        """Fresh screen pick: snap to the frontmost surface on the view ray."""
        if len(self.win.full_points) == 0:
            raise UserError("load a cloud first")
        wall_t0 = time.perf_counter()
        if self.snap_front_cb.isChecked():
            self._pick_layers = self._build_pick_layers(world)
        else:
            self._pick_layers = [
                {
                    "seed": np.asarray(world, dtype=np.float64),
                    "depth_mm": 0.0,
                    "n_points": 1,
                }
            ]
        self._pick_layer_i = 0  # frontmost = what the user sees
        self._pick_replace_gid = None
        self._pick_raw_hit = np.asarray(world, dtype=np.float64)
        if self._cylinder_3pt_active():
            self._handle_cylinder_3pt_pick(wall_t0=wall_t0, replace_last=False)
            return
        self._extract_at_current_layer(replace=False, wall_t0=wall_t0)

    def _cycle_pick_depth(self, delta: int):
        if not self._pick_layers:
            raise UserError("no depth candidates — press P to pick first")
        n = len(self._pick_layers)
        if n == 1:
            raise UserError(
                "only one surface on the view ray — nothing to step with < >"
            )
        new_i = int(np.clip(self._pick_layer_i + delta, 0, n - 1))
        if new_i == self._pick_layer_i:
            raise UserError(
                f"already at the {'nearest' if delta < 0 else 'farthest'} "
                f"surface ({n} candidates)"
            )
        self._pick_layer_i = new_i
        if self._cylinder_3pt_active() and self._cyl_seed_points:
            self._handle_cylinder_3pt_pick(wall_t0=None, replace_last=True)
            return
        self._extract_at_current_layer(replace=True)

    def _update_depth_controls(self):
        layers = self._pick_layers
        n = len(layers)
        i = self._pick_layer_i
        self._update_pick_hint(n)
        if n == 0:
            self.depth_label.setText("— / —")
            self.depth_dots.setText("○")
            self.depth_meta.setText("P")
            self.depth_label.setToolTip(DEPTH_TIP)
        elif n == 1:
            self.depth_label.setText("1 / 1")
            self.depth_dots.setText("●")
            self.depth_meta.setText("")
            self.depth_label.setToolTip(
                DEPTH_TIP
                + "\n\n"
                + f"1: {layers[0]['depth_mm']:.0f} mm from camera, "
                + f"{layers[0]['n_points']:,} pts"
            )
        else:
            gap = layers[i + 1]["depth_mm"] - layers[i]["depth_mm"] if i + 1 < n else None
            self.depth_label.setText(f"{i + 1} / {n}")
            self.depth_dots.setText("  ".join("●" if k == i else "○" for k in range(n)))
            self.depth_meta.setText("" if gap is None else f"+{gap:.0f} mm")
            self.depth_label.setToolTip(
                DEPTH_TIP
                + "\n\n"
                + "\n".join(
                    f"{k + 1}: {L['depth_mm']:.0f} mm from camera, "
                    f"{L['n_points']:,} pts"
                    + (" <- current" if k == i else "")
                    for k, L in enumerate(layers)
                )
            )
        self.depth_prev_btn.setEnabled(n > 1 and i > 0)
        self.depth_next_btn.setEnabled(n > 1 and i < n - 1)

    def _update_pick_hint(self, n_layers: int):
        """Keep the 3D overlay minimal until depth navigation is available."""
        if self._cylinder_3pt_active():
            n = len(self._cyl_seed_points or [])
            text = f"P : Cylinder seed {n}/3\nEsc : Clear"
            if n_layers > 1:
                text += "\n< : Nearer\n> : Farther"
        else:
            text = "P : Pick"
            if n_layers > 1:
                text += "\n< : Nearer\n> : Farther"
        actor = (getattr(self.win.plotter, "actors", None) or {}).get(
            "_point_picking_message"
        )
        if actor is not None:
            # add_text uses vtkCornerAnnotation; slot 2 is upper-left.
            actor.SetText(2, text)

    def _extract_at_current_layer(self, *, replace: bool, wall_t0: float | None = None):
        flow_t0 = wall_t0 if wall_t0 is not None else time.perf_counter()
        self._update_depth_controls()
        layer = self._pick_layers[self._pick_layer_i]
        world_view = np.asarray(layer["seed"], dtype=np.float64)
        n_layers = len(self._pick_layers)
        depth_tag = f"surface {self._pick_layer_i + 1}/{n_layers}"
        raw = self._pick_raw_hit
        if raw is not None:
            moved = float(np.linalg.norm(world_view - raw))
            if moved > 1.0:
                depth_tag += f", snapped {moved:.0f} mm nearer"
        if n_layers > 1:
            depth_tag += " (> farther / < nearer)"
        world = to_survey_point(self.win._view_frame, world_view)

        # Depth cycling replaces the group it just made (same id, no id burnt).
        reuse_gid = None
        if replace and self._pick_replace_gid is not None:
            if self.win._get_group(self._pick_replace_gid) is not None:
                reuse_gid = self._pick_replace_gid

        t_pick0 = time.perf_counter()
        depth_s = (t_pick0 - wall_t0) if wall_t0 is not None else None
        fit_kind = "plane"
        if self.fit_kind_cb is not None:
            fit_kind = str(self.fit_kind_cb.currentData() or "plane")
        # Cylinder: wide ball, then radial shell (not a plane slab).
        local_r = float(self.win.settings.detection.local_radius_mm)
        cyl_diam = None
        if fit_kind == "cylinder" and self.diameter_fixed_cb is not None:
            if self.diameter_fixed_cb.isChecked() and self.diameter_mm_spin is not None:
                cyl_diam = float(self.diameter_mm_spin.value())
        if fit_kind == "cylinder":
            seed_radius_mm = max(8.0 * local_r, 80.0)
            if cyl_diam is not None and cyl_diam > 0:
                seed_radius_mm = max(seed_radius_mm, float(cyl_diam) + 40.0)
        else:
            seed_radius_mm = local_r
        want_cell = VoxelHashGrid.cell_size_for_radius(local_r)
        had_grid = (
            self.win.grid is not None and self.win.grid.cell_size == want_cell
        )
        t_grid0 = time.perf_counter()
        grid = self._ensure_grid()
        grid_build_s = 0.0 if had_grid else time.perf_counter() - t_grid0
        if fit_kind == "cylinder":
            self.win._status(
                f"picking ({depth_tag}): cylinder shell seed "
                f"ball r≈{seed_radius_mm:.0f} mm"
                + (f", Φ={cyl_diam:.1f}" if cyl_diam else "")
                + " ..."
            )
        else:
            self.win._status(f"picking ({depth_tag}): local plane + refine ...")
        self.win._pump()
        t_query0 = time.perf_counter()
        nb = grid.radius_indices(world, seed_radius_mm)
        neighbor_query_s = time.perf_counter() - t_query0
        neighbor_s = grid_build_s + neighbor_query_s
        pick_detail: dict = {
            "grid_build_s": grid_build_s,
            "neighbor_query_s": neighbor_query_s,
            "neighbor_s": neighbor_s,
            "n_neighbors": len(nb),
            "seed_radius_mm": seed_radius_mm,
            "fit_kind": fit_kind,
        }
        compute = resolve_compute_backend(
            self.win.settings.detection.compute_backend, n_points=len(self.win.full_points)
        )
        points, det = self.win.full_points, self.win.settings.detection
        with _pick_refusal():  # computed off the UI thread (the window keeps painting)
            if fit_kind == "cylinder":
                indices, plane = self.win._compute_with_pump(lambda: pick_cylinder_region(
                    points,
                    world,
                    nb,
                    diameter_mm=cyl_diam,
                    shell_half_width_mm=float(det.cylinder_shell_half_width_mm) or None,
                    axial_half_length_mm=float(det.cylinder_axial_half_length_mm) or None,
                    timings=pick_detail,
                ))
            else:
                indices, plane = self.win._compute_with_pump(lambda: pick_plane_region(
                    points,
                    world,
                    nb,
                    det,
                    compute_backend=compute,
                    timings=pick_detail,
                ))
        pick_s = time.perf_counter() - t_pick0

        gid, action = self._store_picked(np.asarray(indices, dtype=np.int64), plane, world,
                                         replace=replace, reuse_gid=reuse_gid)
        g = self.win._get_group(gid)

        pts = self.win.full_points[g["indices"]]
        coarse_mad = float(mad_sigma(plane.signed_distances(pts)))
        coarse_msg = f"{action} | {depth_tag} | coarse mad≈{coarse_mad * 1e3:.0f} µm"
        self.win._status(coarse_msg)
        self.win._pump()

        if self.autofit_cb.isChecked():
            n_g = len(g["indices"])
            compute = resolve_compute_backend(
                self.win.settings.detection.compute_backend, n_points=n_g
            )
            self.win._status(f"{coarse_msg} → fitting {n_g:,} pts ({compute}) ...")
            self.win._pump()
            timing = self._fit_group(g, log=False)
            t_post0 = time.perf_counter()
            g = self.win._get_group(gid)
            timing["pick_s"] = pick_s
            if depth_s is not None:
                timing["depth_s"] = depth_s
            timing["post_s"] = time.perf_counter() - t_post0
            timing["wall_s"] = time.perf_counter() - flow_t0
            timing["pick_detail"] = pick_detail
            self.win._log_fit_timing(timing, kind="pick+fit")
            fit = g.get("fit") or {}
            fit_kind = timing.get("fit_kind") or "plane"
            if fit_kind == "cylinder" and fit.get("cylinders"):
                c = fit["cylinders"][0]
                detail = (
                    f"cyl Φ={float(c.get('diameter_mm', 0)):.3f}mm "
                    f"mad≈{float(c.get('mad_sigma_mm') or 0)*1e3:.0f}um {c.get('status')}"
                )
            else:
                planes = fit.get("planes") or []
                n_cir = len(fit.get("circles") or [])
                detail = (
                    f"{len(planes)} plane(s): "
                    + " | ".join(
                        f"p{p['plane_index']} {p['mad_sigma_mm']*1e3:.0f}um {p['status']}"
                        + (" BIMODAL" if p.get("bimodal") else "")
                        for p in planes
                    )
                )
                if n_cir:
                    detail += f" · {n_cir} circle(s)"
            self.win._status(
                f"{g['name']}: {detail} [{compute}, "
                f"{self.win._fit_timing_status(timing)}]  | {depth_tag}  |  fit.log"
            )
        else:
            timing = {
                "group": g["name"],
                "n_pts": len(g["indices"]),
                "compute": resolve_compute_backend(
                    self.win.settings.detection.compute_backend, n_points=len(g["indices"])
                ),
                "ransac_backend": self.win.settings.detection.ransac_backend,
                "multi": False,
                "fit_s": 0.0,
                "uv_s": 0.0,
                "total_s": 0.0,
                "pick_s": pick_s,
                "pick_detail": pick_detail,
                "planes": [],
            }
            if depth_s is not None:
                timing["depth_s"] = depth_s
            timing["wall_s"] = time.perf_counter() - flow_t0
            self.win._log_fit_timing(timing, kind="pick")
            self.win._status(
                f"{coarse_msg}  |  pick {pick_s:.2f}s"
                + (f" + depth {depth_s:.2f}s" if depth_s is not None else "")
                + f" = {timing['wall_s']:.2f}s  |  fit.log"
            )

    def _store_picked(self, indices, plane, world, *, replace: bool, reuse_gid) -> tuple[int, str]:
        """Store picked points: appended to the active group (Append), replacing the group a depth
        step made, or as a new group. Returns (group id, what was done)."""
        if (
            not replace
            and self.win.append_cb.isChecked()
            and self.win.active_group_id is not None
        ):
            old = self.win._active_group()
            gid = old["id"]
            merged = np.union1d(old["indices"], indices)
            self.win.model.update_group(
                gid, indices=merged, clicked=world, coarse_plane=plane.as_array(), fit=None
            )
            action = (
                f"appended {len(merged) - len(old['indices']):,} pts to {old['name']} "
                f"(total {len(merged):,})"
            )
            self._pick_replace_gid = None  # append is not depth-replaceable
        elif reuse_gid is not None:
            gid = reuse_gid
            self.win.model.update_group(
                gid, indices=indices, clicked=world, coarse_plane=plane.as_array(), fit=None
            )
            self.win.model.select(gid)
            action = f"replaced {self.win._get_group(gid)['name']} with {len(indices):,} points"
        else:
            gid = self.win.model.add_group(indices, clicked=world, coarse_plane=plane.as_array())
            self._pick_replace_gid = gid
            action = f"added {self.win._get_group(gid)['name']} with {len(indices):,} points"
        return gid, action

    def _handle_pick(self, world: np.ndarray):
        # Kept for compatibility with any external callers / tests.
        self._start_pick_at(world)

    def _sync_fit_kind_widgets(self):
        kind = "plane"
        if self.fit_kind_cb is not None:
            kind = str(self.fit_kind_cb.currentData() or "plane")
        is_cyl = kind == "cylinder"
        if self.diam_box is not None:
            self.diam_box.setVisible(is_cyl)
        if self.multiplane_cb is not None:
            self.multiplane_cb.setEnabled(kind == "plane")
        if not is_cyl:
            self._clear_cylinder_seeds(silent=True)

    def _cylinder_3pt_active(self) -> bool:
        """Cylinder pick is always 3-point seed on the circumference."""
        if self.fit_kind_cb is None:
            return False
        return str(self.fit_kind_cb.currentData() or "plane") == "cylinder"

    def _clear_cylinder_seeds(self, *, silent: bool = False):
        had = bool(self._cyl_seed_points)
        self._cyl_seed_points = []
        self._refresh_cylinder_seed_markers()
        if had and not silent:
            self.win._status("cylinder 3-point seed cleared (Esc)")

    def _refresh_cylinder_seed_markers(self):
        import pyvista as pv

        for i in range(3):
            name = f"cyl_seed_{i}"
            try:
                self.win.plotter.remove_actor(name, render=False)
            except Exception:
                pass
        seeds = self._cyl_seed_points or []
        if not seeds:
            self.win.plotter.render()
            return
        # Marker size ~2% of local pick radius, floored for visibility.
        r = max(2.0, 0.04 * float(self.win.settings.detection.local_radius_mm))
        colors = ("#e67e22", "#f39c12", "#d35400")
        for i, pt in enumerate(seeds):
            center = to_view_point(self.win._view_frame, pt).tolist()
            self.win.plotter.add_mesh(
                pv.Sphere(radius=r, center=center),
                color=colors[i % len(colors)],
                name=f"cyl_seed_{i}",
                pickable=False,
                reset_camera=False,
            )
        self.win.plotter.render()

    def _handle_cylinder_3pt_pick(
        self, *, wall_t0: float | None, replace_last: bool
    ):
        self._update_depth_controls()
        layer = self._pick_layers[self._pick_layer_i]
        world_view = np.asarray(layer["seed"], dtype=np.float64)
        world = to_survey_point(self.win._view_frame, world_view)
        n_layers = len(self._pick_layers)
        depth_tag = f"surface {self._pick_layer_i + 1}/{n_layers}"
        if n_layers > 1:
            depth_tag += " (> farther / < nearer)"

        self._cyl_seed_points = list(self._cyl_seed_points)
        if replace_last and self._cyl_seed_points:
            self._cyl_seed_points[-1] = np.asarray(world, dtype=np.float64).reshape(3)
        else:
            self._cyl_seed_points.append(
                np.asarray(world, dtype=np.float64).reshape(3)
            )

        n = len(self._cyl_seed_points)
        self._refresh_cylinder_seed_markers()
        if n < 3:
            self.win._status(
                f"cylinder seed {n}/3 on circumference ({depth_tag}) — "
                "P again; Esc to clear"
            )
            return

        # Third point: build axis + expand shell + fit.
        self._finish_cylinder_three_point(wall_t0=wall_t0, depth_tag=depth_tag)

    def _finish_cylinder_three_point(
        self, *, wall_t0: float | None, depth_tag: str
    ):
        flow_t0 = wall_t0 if wall_t0 is not None else time.perf_counter()
        seeds = [np.asarray(p, dtype=np.float64).reshape(3) for p in self._cyl_seed_points]
        if len(seeds) != 3:
            raise UserError("cylinder 3-point seed requires exactly 3 points")

        fixed = bool(self.diameter_fixed_cb.isChecked())
        diam = float(self.diameter_mm_spin.value()) if fixed else None
        cyl0 = cylinder_from_three_points(
            seeds[0],
            seeds[1],
            seeds[2],
            diameter_mm=diam,
            diameter_fixed=fixed,
        )
        if cyl0 is None:
            # Drop the last click so the user can retry without losing 1–2.
            self._cyl_seed_points = self._cyl_seed_points[:2]
            self._refresh_cylinder_seed_markers()
            raise UserError(
                "3 points are nearly collinear — pick a third point farther "
                "around the circumference (Esc clears all)"
            )

        half_w, half_len, seed_radius_mm, anchor = _three_point_search(cyl0, seeds, self.win.settings.detection)

        t_pick0 = time.perf_counter()
        depth_s = (t_pick0 - wall_t0) if wall_t0 is not None else None
        self.win._status(
            f"picking ({depth_tag}): cylinder from 3-point seed "
            f"Φ={cyl0.diameter_mm:.1f} mm ..."
        )
        self.win._pump()

        had_grid = self.win.grid is not None
        t_grid0 = time.perf_counter()
        grid = self._ensure_grid()
        grid_build_s = 0.0 if had_grid else time.perf_counter() - t_grid0
        t_query0 = time.perf_counter()
        nb = grid.radius_indices(anchor, seed_radius_mm)
        neighbor_query_s = time.perf_counter() - t_query0
        pick_detail: dict = {
            "grid_build_s": grid_build_s,
            "neighbor_query_s": neighbor_query_s,
            "neighbor_s": grid_build_s + neighbor_query_s,
            "n_neighbors": len(nb),
            "seed_radius_mm": seed_radius_mm,
            "fit_kind": "cylinder",
            "pick_mode": "cylinder_shell_3pt",
            "shell_half_width_mm": half_w,
            "axial_half_length_mm": half_len,
        }
        points = self.win.full_points
        with _pick_refusal():  # computed off the UI thread (the window keeps painting)
            indices, plane = self.win._compute_with_pump(lambda: pick_cylinder_region_from_cylinder(
                points,
                nb,
                cyl0,
                anchor=anchor,
                shell_half_width_mm=half_w,
                axial_half_length_mm=half_len,
                timings=pick_detail,
            ))
        pick_s = time.perf_counter() - t_pick0

        gid = self.win.model.add_group(
            indices,
            clicked=anchor,
            coarse_plane=plane.as_array(),
            extras={"_fit_cylinder_init": cyl0},
        )
        g = self.win._get_group(gid)
        self._pick_replace_gid = None
        action = f"added {g['name']} with {len(indices):,} points (3-pt seed)"

        # Clear seeds after a successful commit.
        self._cyl_seed_points = []
        self._refresh_cylinder_seed_markers()

        pts = self.win.full_points[g["indices"]]
        coarse_mad = float(mad_sigma(plane.signed_distances(pts)))
        coarse_msg = f"{action} | {depth_tag} | coarse mad≈{coarse_mad * 1e3:.0f} µm"
        self.win._status(coarse_msg)
        self.win._pump()

        if self.autofit_cb.isChecked():
            n_g = len(g["indices"])
            compute = resolve_compute_backend(
                self.win.settings.detection.compute_backend, n_points=n_g
            )
            self.win._status(f"{coarse_msg} → fitting {n_g:,} pts ({compute}) ...")
            self.win._pump()
            timing = self._fit_group(g, log=False)
            t_post0 = time.perf_counter()
            g = self.win._get_group(gid)
            timing["pick_s"] = pick_s
            if depth_s is not None:
                timing["depth_s"] = depth_s
            timing["post_s"] = time.perf_counter() - t_post0
            timing["wall_s"] = time.perf_counter() - flow_t0
            timing["pick_detail"] = pick_detail
            self.win._log_fit_timing(timing, kind="pick+fit")
            fit = g.get("fit") or {}
            c = (fit.get("cylinders") or [None])[0]
            if c:
                detail = (
                    f"cyl Φ={float(c.get('diameter_mm', 0)):.3f}mm "
                    f"mad≈{float(c.get('mad_sigma_mm') or 0)*1e3:.0f}um {c.get('status')}"
                )
            else:
                detail = "cylinder fit missing"
            self.win._status(
                f"{g['name']}: {detail} [{compute}, "
                f"{self.win._fit_timing_status(timing)}]  | {depth_tag}  |  fit.log"
            )
        else:
            timing = {
                "group": g["name"],
                "n_pts": len(g["indices"]),
                "compute": resolve_compute_backend(
                    self.win.settings.detection.compute_backend,
                    n_points=len(g["indices"]),
                ),
                "ransac_backend": self.win.settings.detection.ransac_backend,
                "multi": False,
                "fit_s": 0.0,
                "uv_s": 0.0,
                "total_s": 0.0,
                "pick_s": pick_s,
                "pick_detail": pick_detail,
                "planes": [],
                "fit_kind": "cylinder",
            }
            if depth_s is not None:
                timing["depth_s"] = depth_s
            timing["wall_s"] = time.perf_counter() - flow_t0
            self.win._log_fit_timing(timing, kind="pick")
            self.win._status(f"{coarse_msg}  |  autofit off")

    def _fit_group(self, g, *, log: bool = True) -> dict:
        """Fit group ``g`` as the Fit kind says (plane / cylinder); returns the timing record."""
        t0 = time.perf_counter()
        pts = self.win.full_points[g["indices"]]
        n_pts = len(pts)
        backend = self.win.settings.detection.ransac_backend
        compute = resolve_compute_backend(
            self.win.settings.detection.compute_backend, n_points=n_pts
        )
        kind = "plane"
        if self.fit_kind_cb is not None:
            kind = str(self.fit_kind_cb.currentData() or "plane")
        fit_one = self._fit_cylinder_group if kind == "cylinder" else self._fit_plane_group
        timing = fit_one(g, pts, t0=t0, n_pts=n_pts, backend=backend, compute=compute)
        if log:
            self.win._log_fit_timing(timing)
        return timing

    def _fit_cylinder_group(self, g, pts, *, t0, n_pts, backend, compute) -> dict:
        """Fit a cylinder to group ``g``'s points (off the UI thread), store it with its residual map."""
        fixed = bool(self.diameter_fixed_cb.isChecked())
        diam = float(self.diameter_mm_spin.value()) if fixed else None
        init = g.get("_fit_cylinder_init")
        # Adaptive radial threshold (plane's 0.5 mm ceiling is far too tight
        # for ducts). RANSAC boots at CYLINDER_DEFAULT_RANSAC_MM unless init.
        res = self.win._compute_with_pump(lambda: robust_fit_cylinder(
            pts,
            threshold=None,
            seed=0,
            init=init,
            diameter_mm=diam,
            diameter_fixed=fixed,
            ransac_iterations=1000,
        ))
        entry = {
            "cylinder_index": 0,
            **cylinder_to_json(res.cylinder),
            "n_points": int(res.n_inliers),
            "status": res.status,
            "reasons": list(res.reasons or []),
            "mad_sigma_mm": res.stats_inliers.get("mad_sigma"),
            "threshold_mm": res.threshold,
            "inlier_local": np.flatnonzero(res.inlier_mask).astype(np.int64),
        }
        fit = dict(g.get("fit") or {})
        # Keep planes key present so tree / UV helpers never KeyError.
        fit.setdefault("planes", [])
        fit["cylinders"] = [entry]
        fit.pop("circles", None)
        t_uv0 = time.perf_counter()
        try:  # the map from the fit's inliers (entry["inlier_local"]), drawn once the fit is stored
            self.win.uv_panel.ensure_uv(g, entry, "cylinder")
        except Exception as e:  # the fit is kept without its residual map
            report_exception(e, "cylinder residual map")
        with self.win.model.transaction():
            extras = self.win.model.group(g["id"]).extras
            self.win.model.update_group(
                g["id"], fit=fit,
                extras={k: v for k, v in extras.items() if k != "_fit_cylinder_init"},
            )
            if g["id"] == self.win.active_group_id:
                self.win.model.select(g["id"], "cylinder", int(entry.get("cylinder_index", 0)))
        t_end = time.perf_counter()
        timing = {
            "group": g["name"],
            "n_pts": n_pts,
            "compute": compute,
            "ransac_backend": backend,
            "multi": False,
            "fit_kind": "cylinder",
            "fit_s": t_uv0 - t0,
            "uv_s": t_end - t_uv0,
            "total_s": t_end - t0,
            "cylinders": fit["cylinders"],
            "ransac_boot_mm": CYLINDER_RANSAC_THRESHOLD_MM,
        }
        return timing

    def _fit_plane_group(self, g, pts, *, t0, n_pts, backend, compute) -> dict:
        """Fit the plane (or planes, multi-plane) of group ``g`` (off the UI thread), store them
        with their residual maps."""
        from dataclasses import replace

        multi = self.multiplane_cb.isChecked()
        if multi:
            mp = MultiPlaneParams()
            mp = MultiPlaneParams(
                plane=replace(
                    mp.plane,
                    ransac_backend=backend,
                    max_threshold_mm=FIT_MAX_THRESHOLD_MM,
                    compute_backend=compute,
                )
            )
            extracted = self.win._compute_with_pump(lambda: extract_planes(
                pts, mp, clicked=g["clicked"], coarse_plane=g["coarse_plane"]
            ))
        else:
            res = self.win._compute_with_pump(lambda: extract_main_plane(
                pts,
                MainPlaneParams(
                    ransac_backend=backend,
                    max_threshold_mm=FIT_MAX_THRESHOLD_MM,
                    compute_backend=compute,
                ),
                clicked=g["clicked"],
                coarse_plane=g["coarse_plane"],
            ))
            extracted = [{
                "plane_index": 0,
                "result": res,
                "mask": res.main_mask,
                "n_points": res.n_main,
                "bimodal": bool(
                    bimodality_flag(
                        res.plane.signed_distances(pts[res.main_mask]),
                        res.fit.stats_inliers["mad_sigma"],
                    )
                ),
            }]
        t_fit = time.perf_counter()
        fit = dict(g.get("fit") or {})
        fit["planes"] = [
            {
                "plane_index": p["plane_index"],
                **plane_to_json(p["result"].plane),
                "n_points": p["n_points"],
                "status": p["result"].status,
                "reasons": p["result"].reasons,
                "bimodal": p["bimodal"],
                "mad_sigma_mm": p["result"].fit.stats_inliers["mad_sigma"],
                "threshold_mm": p["result"].fit.threshold,
                "inlier_local": np.flatnonzero(p["mask"]).astype(np.int64),
            }
            for p in extracted
        ]
        # Keep UV-fitted circles; drop cylinder if switching back to plane.
        fit.setdefault("circles", list(fit.get("circles") or []))
        fit.pop("cylinders", None)
        for entry in fit["planes"]:  # their maps, drawn once the fit is stored
            self.win.uv_panel.ensure_uv(g, entry, "plane")
        with self.win.model.transaction():
            self.win.model.update_group(g["id"], fit=fit)
            if g["id"] == self.win.active_group_id:
                # The current plane goes back to the first one (p0).
                if self.win._tree_focus == "plane" and fit["planes"]:
                    self.win.model.select(g["id"], "plane", int(fit["planes"][0]["plane_index"]))
                else:
                    self.win.model.select(g["id"])
        t_end = time.perf_counter()
        timing = {
            "group": g["name"],
            "n_pts": n_pts,
            "compute": compute,
            "ransac_backend": backend,
            "multi": multi,
            "fit_kind": "plane",
            "fit_s": t_fit - t0,
            "uv_s": t_end - t_fit,
            "total_s": t_end - t0,
            "planes": fit["planes"],
        }
        return timing

    def _fit_active(self):
        g = self.win._active_group()
        if g is None:
            raise UserError("no active group")
        n_pts = len(g["indices"])
        compute = resolve_compute_backend(
            self.win.settings.detection.compute_backend, n_points=n_pts
        )
        wall_t0 = time.perf_counter()
        self.win._status(f"fitting {g['name']} ({n_pts:,} pts, {compute}) ...")
        self.win._pump()
        timing = self._fit_group(g, log=False)
        t_post0 = time.perf_counter()
        g = self.win._get_group(g["id"])
        timing["post_s"] = time.perf_counter() - t_post0
        timing["wall_s"] = time.perf_counter() - wall_t0
        self.win._log_fit_timing(timing)
        fit = g.get("fit") or {}
        fit_kind = timing.get("fit_kind") or "plane"
        if fit_kind == "cylinder" and fit.get("cylinders"):
            c = fit["cylinders"][0]
            detail = (
                f"cyl Φ={float(c.get('diameter_mm', 0)):.3f}mm "
                f"mad≈{float(c.get('mad_sigma_mm') or 0)*1e3:.0f}um {c.get('status')}"
            )
        else:
            planes = fit.get("planes") or []
            n_cir = len(fit.get("circles") or [])
            detail = (
                f"{len(planes)} plane(s): "
                + " | ".join(
                    f"p{p['plane_index']} {p['mad_sigma_mm']*1e3:.0f}um {p['status']}"
                    + (" BIMODAL" if p.get("bimodal") else "")
                    for p in planes
                )
            )
            if n_cir:
                detail += f" · {n_cir} circle(s)"
        self.win._status(
            f"{g['name']}: {detail} [{compute}, "
            f"{self.win._fit_timing_status(timing)}]  |  fit.log"
        )
        self.win._sync_action_states()

    def _fit_all(self):
        totals: list[dict] = []
        all_t0 = time.perf_counter()
        for g in self.win.groups:
            n_pts = len(g["indices"])
            compute = resolve_compute_backend(
                self.win.settings.detection.compute_backend, n_points=n_pts
            )
            self.win._status(f"fitting {g['name']} ({n_pts:,} pts, {compute}) ...")
            self.win._pump()
            wall_t0 = time.perf_counter()
            timing = self._fit_group(g, log=False)
            timing["wall_s"] = time.perf_counter() - wall_t0
            self.win._log_fit_timing(timing)
            totals.append(timing)
        total_s = sum(t["wall_s"] for t in totals)
        self.win._append_fit_log(
            f"fit_all  groups={len(totals)}  wall={total_s:.3f}s  "
            f"session={time.perf_counter() - all_t0:.3f}s"
        )
        self.win._status(
            f"fit all done ({len(totals)} groups, {total_s:.1f}s) — see fit.log"
        )
        self.win._sync_action_states()

    def _save_all(self):
        """Write every scan with unsaved groups (multi-scan: all scans of the phase).

        Groups of the open scan that have no fit yet are fitted first.
        """
        if self.win.model is None or self.win.model.open_sid is None:
            raise UserError("open a scan first")
        self._fit_unfitted_groups()
        if self.win._ms_root is not None:
            self.win.scans_panel._ms_save_all_scans()
            return
        if not self.win.model.is_dirty():
            self.win._status("nothing to save")
            return
        n = len(self.win.groups)
        self.win.model.save()
        self.win._status(f"saved {n} groups to {self.win.project_dir / 'groups'}")

    def _fit_unfitted_groups(self) -> None:
        if not len(self.win.full_points):
            return
        for g in self.win.groups:
            if g["fit"] is None:
                self.win._status(f"fitting {g['name']} ...")
                self.win._pump()
                self._fit_group(g)

    def _check_groups_fit_cloud(self) -> None:
        """Raise when the open scan's groups (changed under a loaded cloud) do not fit it."""
        misfit = self.win._cloud_misfit(int(len(self.win.full_points)))
        if misfit is not None:
            raise UserError(misfit)

    def _selected_group_ids(self) -> list[int]:
        ids: list[int] = []
        for item in self.win.tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data and data[0] in ("group", "plane") and data[1] not in ids:
                ids.append(data[1])
        return sorted(ids)

    def _merge_selected(self):
        """Fuse groups that cover one physical face into a single group."""
        ids = self._selected_group_ids()
        if len(ids) < 2:
            raise UserError(
                "select two or more groups in the tree (Ctrl/Shift+click) to merge"
            )
        target = self.win._get_group(ids[0])
        others = [g for g in (self.win._get_group(gid) for gid in ids[1:]) if g is not None]
        merged = target["indices"]
        for other in others:
            merged = np.union1d(merged, other["indices"])
        with self.win.model.transaction():
            self.win.model.update_group(target["id"], indices=merged, fit=None)
            self.win.model.delete_groups([g["id"] for g in others])
            self.win.model.select(target["id"])
        self.win._status(
            f"merged {len(ids)} groups into {target['name']} "
            f"({len(merged):,} pts) — press Fit to refit"
        )

    def _delete_active(self):
        if self.win.rd_tree is not None and self.win.rd_tree.hasFocus():
            self.win.reduction_panel._reduction_delete_selected()
            return
        plane_sel: list[tuple[int, int]] = []
        circle_sel: list[tuple[int, int]] = []
        group_sel: list[int] = []
        if self.win.tree is not None:
            for item in self.win.tree.selectedItems():
                data = item.data(0, Qt.UserRole)
                if not data:
                    continue
                if data[0] == "plane":
                    plane_sel.append((int(data[1]), int(data[2])))
                elif data[0] == "circle":
                    circle_sel.append((int(data[1]), int(data[2])))
                elif data[0] == "group":
                    group_sel.append(int(data[1]))
        if circle_sel:
            self._delete_circles(circle_sel)
            return
        if plane_sel:
            self._delete_planes(plane_sel)
            return
        gids = group_sel or (
            [self.win.active_group_id] if self.win.active_group_id is not None else []
        )
        if not gids:
            raise UserError("no active group")
        self._delete_groups(gids)

    def _delete_circles(self, targets: list[tuple[int, int]]):
        by_group: dict[int, set[int]] = {}
        for gid, ci in targets:
            by_group.setdefault(gid, set()).add(int(ci))
        labels = []
        with self.win.model.transaction():
            for gid, cis in by_group.items():
                g = self.win._get_group(gid)
                if g is None or not g.get("fit"):
                    continue
                gone = self.win._remove_entities(gid, "circle", sorted(cis))
                labels.extend(
                    f"{g['name']}/cir{int(c.get('circle_index', 0))}" for c in gone
                )
                if gone:
                    self.win.model.set_active(gid)
        if labels:
            self.win._status("deleted " + ", ".join(labels))

    def _delete_planes(self, targets: list[tuple[int, int]]):
        by_group: dict[int, set[int]] = {}
        for gid, pi in targets:
            by_group.setdefault(gid, set()).add(int(pi))
        labels = []
        with self.win.model.transaction():
            for gid, pis in by_group.items():
                g = self.win._get_group(gid)
                if g is None or not g.get("fit"):
                    continue
                gone = self.win._remove_entities(gid, "plane", sorted(pis))
                labels.extend(f"{g['name']}/{plane_label(p)}" for p in gone)
                if gone:
                    self.win.model.set_active(gid)
        if labels:
            self.win._status("deleted " + ", ".join(labels))

    def _delete_groups(self, gids: list[int]):
        gids = sorted({gid for gid in gids if self.win._get_group(gid) is not None})
        if not gids:
            raise UserError("no active group")
        names = [self.win._get_group(gid)["name"] for gid in gids]
        self.win.model.delete_groups(gids)
        self.win._status("deleted " + ", ".join(names))

    def reset_scan_view(self):
        """Forget per-scan drawing state before another scan (or project) is shown.

        Groups (the model) and reduction steps (kept per scan by
        ``enter_scan``) are not touched.
        """
        self.win.frame_panel.replace_view_frame(None)  # the 3D view follows its notification
        if self.win._reduction is not None:
            self.win.reduction_panel._clear_reduction_preview()
            self.win.reduction_panel._clear_reduction_actors()
            self.win.reduction_panel._clear_measure_overlays()

    # ------------------------------------------------------------------
    # tree
    # ------------------------------------------------------------------

    def refresh_tree(self):
        """Rebuild the group tree (the Browser in a multi-scan project) from the model; selection kept."""
        self.win.tree.blockSignals(True)
        _reset_tree_widget(self.win.tree)
        # Multi-scan Browser: one tree scan → group → plane/circle.
        open_parent = self._add_scan_items()
        for g in sorted(self.win.groups, key=lambda x: x["id"]):
            item = self._group_item(g)
            if open_parent is not None:
                open_parent.addChild(item)
            else:
                self.win.tree.addTopLevelItem(item)
            item.setExpanded(True)
        self.win.tree.blockSignals(False)
        self._restore_tree_selection()
        self.win._sync_action_states()
        self.win.reduction_panel.fill_bind_combo()
        # Marker table refresh is owned by switch / save paths — not every
        # tree rebuild (that was re-reading every scan's JSON twice).


    def _add_scan_items(self):
        """Multi-scan Browser: a row per scan (closed ones with their saved groups); returns the open scan's row."""
        open_parent = None
        multi = (
            self.win._ms_root is not None
            and self.win.browser_dock is not None
        )
        if multi:
            accent = None
            try:
                from cloudet.ui.workspace import WORKSPACE_INFO

                accent = WORKSPACE_INFO.get(self.win._ws_current, None)
            except Exception:
                accent = None
            # Use cached disk docs (invalidated on save / explicit Refresh).
            for sid in self.win.scans_panel.project_scan_ids():
                open_ = sid == self.win._ms_current
                detail = self.win.workspace_panel._ws_scan_info(sid)
                scan_item = QTreeWidgetItem(
                    [f"{sid}  (open)" if open_ else sid, detail, "", ""]
                )
                scan_item.setData(0, Qt.UserRole, ("scan", sid))
                scan_item.setFlags(
                    scan_item.flags()
                    & ~Qt.ItemIsUserCheckable
                    & ~Qt.ItemIsEditable
                )
                if open_:
                    f = scan_item.font(0)
                    f.setBold(True)
                    scan_item.setFont(0, f)
                    if accent is not None:
                        scan_item.setForeground(0, QColor(accent.color))
                    open_parent = scan_item
                else:
                    # Read-only preview from disk so counts are not the only cue.
                    self._ms_append_disk_groups(scan_item, sid)
                self.win.tree.addTopLevelItem(scan_item)
                if open_:
                    scan_item.setExpanded(True)

        return open_parent

    def _group_item(self, g) -> QTreeWidgetItem:
        """The row of group ``g`` with a child row per plane, cylinder and circle of its fit."""
        item = QTreeWidgetItem([g["name"], "", f"{len(g['indices']):,}", ""])
        item.setData(0, Qt.UserRole, ("group", g["id"]))
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
        item.setCheckState(0, Qt.Checked if g["visible"] else Qt.Unchecked)
        c = g["color"]
        item.setBackground(
            0, QColor.fromRgbF(float(c[0]), float(c[1]), float(c[2]))
        )
        # Keep name readable on saturated group colors.
        luminance = 0.299 * float(c[0]) + 0.587 * float(c[1]) + 0.114 * float(c[2])
        item.setForeground(
            0, QColor(0, 0, 0) if luminance > 0.55 else QColor(255, 255, 255)
        )
        if g["id"] == self.win.active_group_id:
            f = item.font(0)
            f.setBold(True)
            item.setFont(0, f)
        if g["fit"] is not None:
            fit = g["fit"] if isinstance(g["fit"], dict) else {}
            for p in fit.get("planes") or []:
                item.addChild(self._plane_item(g, p))
            for c_i, c in enumerate(fit.get("cylinders") or []):
                item.addChild(self._cylinder_item(g, c_i, c))
            for c_i, c in enumerate(fit.get("circles") or []):
                item.addChild(self._circle_item(g, c_i, c))
        return item

    def _plane_item(self, g, p) -> QTreeWidgetItem:
        """A plane's row: label, n and d (in the view frame when aligned), points, quality."""
        abcd = plane_from_json(p).as_array()
        # When Align Z is active, rewrite the plane equation into the
        # current view frame so n,d match what the user sees.
        if self.win._view_frame is not None:
            plane = Plane.from_array(abcd)
            plane = self.win._view_frame.apply_plane(plane)
            abcd = plane.as_array()
        label = plane_label(p)
        nxyz = (
            f"n=({abcd[0]:+.4f}, {abcd[1]:+.4f}, {abcd[2]:+.4f})  "
            f"d={abcd[3]:+.3f}"
        )
        qflag = "PASS" if p["status"] == "ok" else "WARN"
        quality = (
            f"{qflag}  {p['mad_sigma_mm']*1e3:.0f}um"
            + (" BIMODAL" if p.get("bimodal") else "")
        )
        if "selection_refit" in (p.get("reasons") or []):
            src = p.get("source_plane_index")
            src_p = self.win.uv_panel.find_plane(g, src) if src is not None else None
            src_label = plane_label(src_p) if src_p is not None else (
                f"p{src}" if src is not None else "selection"
            )
            quality += f"  ·  from {src_label}"
        child = QTreeWidgetItem(
            [label, nxyz, f"{p['n_points']:,}", quality]
        )
        child.setData(0, Qt.UserRole, ("plane", g["id"], p["plane_index"]))
        child.setFlags(
            (child.flags() | Qt.ItemIsEditable) & ~Qt.ItemIsUserCheckable
        )
        for col in range(4):
            child.setToolTip(col, nxyz)
        if qflag == "PASS":
            child.setForeground(3, QColor(31, 122, 31))
        else:
            child.setForeground(3, QColor(160, 90, 0))
        return child

    def _cylinder_item(self, g, c_i, c) -> QTreeWidgetItem:
        """A cylinder's row: Φ, axis point and direction (view frame when aligned), points, quality."""
        diam = float(c.get("diameter_mm", 0.0))
        mad = float(c.get("mad_sigma_mm") or 0.0)
        qflag = "PASS" if c.get("status") == "ok" else "WARN"
        quality = f"{qflag}  radial {mad*1e3:.0f}um"
        if c.get("diameter_fixed"):
            quality += "  Φ fixed"
        pt = np.asarray(c.get("point", [0, 0, 0]), dtype=np.float64).reshape(3)
        direction = np.asarray(
            c.get("direction", [0, 0, 1]), dtype=np.float64
        ).reshape(3)
        if self.win._view_frame is not None:
            pt = to_view_point(self.win._view_frame, pt)
            direction = self.win._view_frame.apply_direction(direction)
        geom = (
            f"Φ={diam:.3f}  "
            f"p=({pt[0]:+.1f}, {pt[1]:+.1f}, {pt[2]:+.1f})  "
            f"u=({direction[0]:+.3f}, {direction[1]:+.3f}, {direction[2]:+.3f})"
        )
        child = QTreeWidgetItem(
            [
                f"cyl{c.get('cylinder_index', c_i)}",
                geom,
                f"{int(c.get('n_points', 0)):,}",
                quality,
            ]
        )
        child.setData(
            0,
            Qt.UserRole,
            ("cylinder", g["id"], int(c.get("cylinder_index", c_i))),
        )
        child.setFlags(child.flags() & ~Qt.ItemIsUserCheckable)
        for col in range(4):
            child.setToolTip(col, geom)
        if qflag == "PASS":
            child.setForeground(3, QColor(31, 122, 31))
        else:
            child.setForeground(3, QColor(160, 90, 0))
        return child

    def _circle_item(self, g, c_i, c) -> QTreeWidgetItem:
        """A circle's row: label, Φ and centre (view frame when aligned), points, quality."""
        diam = float(c.get("diameter_mm", 0.0))
        mad = float(c.get("mad_sigma_mm") or 0.0)
        qflag = "PASS" if c.get("status") == "ok" else "WARN"
        feat_q = feature_quality_text(c)
        if feat_q is not None:
            quality = f"{qflag}  {feat_q}"
        else:
            quality = f"{qflag}  radial {mad*1e3:.0f}um"
            if c.get("diameter_fixed"):
                quality += "  Φ fixed"
            if c.get("center_sigma_mm") is not None:
                quality += f"  center σ {float(c['center_sigma_mm'])*1e3:.0f}um"
            if c.get("normal_offset_mm") is not None:
                quality += f"  h {float(c['normal_offset_mm'])*1e3:+.0f}um"
        feat_warn = (c.get("feature_quality") or {}).get("warnings") or []
        center = np.asarray(
            c.get("center", [0, 0, 0]), dtype=np.float64
        ).reshape(3)
        if self.win._view_frame is not None:
            center = to_view_point(self.win._view_frame, center)
        geom = (
            f"Φ={diam:.3f}  "
            f"c=({center[0]:+.3f}, {center[1]:+.3f}, {center[2]:+.3f})"
        )
        child = QTreeWidgetItem(
            [
                circle_label(c),
                geom,
                f"{int(c.get('n_points', 0)):,}",
                quality,
            ]
        )
        child.setData(
            0,
            Qt.UserRole,
            ("circle", g["id"], int(c.get("circle_index", c_i))),
        )
        child.setFlags(
            (child.flags() | Qt.ItemIsEditable) & ~Qt.ItemIsUserCheckable
        )
        for col in range(4):
            child.setToolTip(col, geom)
        if feat_warn:
            child.setToolTip(3, "\n".join(feat_warn))
        if (
            g["id"] == self.win.active_group_id
            and int(c.get("circle_index", c_i))
            == int(self.win._active_circle_index)
        ):
            f = child.font(0)
            f.setBold(True)
            child.setFont(0, f)
            child.setForeground(0, QColor(196, 92, 38))
        if qflag == "PASS":
            child.setForeground(3, QColor(31, 122, 31))
        else:
            child.setForeground(3, QColor(160, 90, 0))
        return child

    def _ms_append_disk_groups(self, scan_item: QTreeWidgetItem, sid: str) -> None:
        """Attach group names of a non-open scan (its edits if visited, else disk)."""
        for summary in self.win.model.summaries(sid):
            n_planes = len(summary.entities("plane"))
            n_circles = len(summary.entities("circle"))
            child = QTreeWidgetItem(
                [summary.name, f"{n_planes} faces · {n_circles} circles", "", ""]
            )
            child.setData(0, Qt.UserRole, ("disk_group", sid, summary.id))
            child.setFlags(
                child.flags() & ~Qt.ItemIsUserCheckable & ~Qt.ItemIsEditable
            )
            child.setForeground(0, QColor(120, 120, 120))
            # Plane/circle leaves appear after the scan is opened (live tree).
            scan_item.addChild(child)

    def _iter_group_tree_items(self):
        """Yield live group rows whether flat (single-scan) or under a scan parent."""
        for i in range(self.win.tree.topLevelItemCount()):
            item = self.win.tree.topLevelItem(i)
            data = item.data(0, Qt.UserRole)
            if data and data[0] == "scan":
                for j in range(item.childCount()):
                    ch = item.child(j)
                    cd = ch.data(0, Qt.UserRole)
                    if cd and cd[0] == "group":
                        yield ch
            elif data and data[0] == "group":
                yield item

    def _restore_tree_selection(self):
        """Select the model's current row (signals blocked: this is a redraw)."""
        gid = self.win.active_group_id
        if gid is None:
            return
        focus = self.win._tree_focus
        want = None if focus == "group" else int(getattr(self.win, f"_active_{focus}_index"))
        for item in self._iter_group_tree_items():
            data = item.data(0, Qt.UserRole)
            if not data or data[0] != "group" or data[1] != gid:
                continue
            chosen = item
            if want is not None:
                for j in range(item.childCount()):
                    ch = item.child(j)
                    cd = ch.data(0, Qt.UserRole)
                    if cd and cd[0] == focus and int(cd[2]) == want:
                        chosen = ch
                        break
            self.win.tree.blockSignals(True)
            try:
                self.win.tree.setCurrentItem(chosen)
            finally:
                self.win.tree.blockSignals(False)
            return

    def _on_item_selected(self, current, _prev):
        if current is None:
            self.win._sync_action_states()
            self.win.uv_panel.show_uv_for_selection()
            self.win.reduction_panel.fill_bind_combo()
            return
        data = current.data(0, Qt.UserRole)
        if data and data[0] in ("group", "plane", "circle", "cylinder"):
            gid = data[1]
            kind = data[0]
            index = None if kind == "group" else int(data[2])
            same = (
                gid == self.win.active_group_id
                and kind == self.win._tree_focus
                and (index is None or index == int(getattr(self.win, f"_active_{kind}_index")))
            )
            if not same:
                self.win.model.select(gid, kind, index)  # redraws
                return
        self.win._sync_action_states()
        self.win.reduction_panel.fill_bind_combo()

    def _rename_circle(self, text: str, group_id, circle_index: int):
        """Circle names are marker labels: the same sticker gets the same name in every scan."""
        g = self.win._get_group(group_id)
        c = None if g is None else self.win.model.group(group_id).entity("circle", circle_index)
        if c is None:
            return
        default = f"cir{circle_index}"
        new_name = text.strip().replace("/", "-") or default
        clash = [
            (other_g["name"], circle_label(o))
            for other_g in self.win.groups
            for o in ((other_g.get("fit") or {}).get("circles") or [])
            if o is not c and new_name != default and circle_label(o) == new_name
        ]
        if clash:
            self.win._status(f"name {new_name!r} already used on {clash[0][0]}")
            self.refresh_tree()
            return
        if new_name == circle_label(c):
            return
        self.win._set_entity(
            group_id, "circle", circle_index,
            name=None if new_name == default else new_name, name_auto=None,
        )
        self.win._status(f"circle {default} → {new_name}")

    def _rename_plane(self, text: str, group_id, plane_index: int):
        g = self.win._get_group(group_id)
        p = self.win.uv_panel.find_plane(g, plane_index)
        if g is None or p is None:
            return
        default = f"p{int(p.get('plane_index', 0))}"
        new_name = text.strip().replace("/", "-") or default
        for other in (g.get("fit") or {}).get("planes") or []:
            if other is not p and plane_label(other) == new_name:
                self.win._status(f"name {new_name!r} already used on {g['name']}")
                self.refresh_tree()
                return
        if new_name == plane_label(p):
            return
        self.win._set_entity(group_id, "plane", plane_index, name=None if new_name == default else new_name)

    def _on_item_changed(self, item, column):
        """Edits in the tree become model commands after the signal returns.

        The command redraws the tree, which must not happen while Qt is still
        delivering the edit of one of its rows.
        """
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        kind = data[0]
        text = item.text(0)  # the row may be gone when the deferred command runs
        if kind == "plane" and column == 0:
            gid, idx = data[1], int(data[2])
            QTimer.singleShot(0, lambda: self.win._guard(lambda: self._rename_plane(text, gid, idx), busy=False))
        elif kind == "plane" and column == 1:
            QTimer.singleShot(0, lambda: self.win._guard(self.refresh_tree, busy=False))  # not editable
        elif kind == "circle" and column == 0:
            gid, idx = data[1], int(data[2])
            QTimer.singleShot(0, lambda: self.win._guard(lambda: self._rename_circle(text, gid, idx), busy=False))
        elif kind == "group":
            gid = data[1]
            visible = item.checkState(0) == Qt.Checked
            new_name = text.strip()
            QTimer.singleShot(
                0, lambda: self.win._guard(lambda: self._edit_group_row(gid, visible, new_name), busy=False)
            )

    def _edit_group_row(self, gid: int, visible: bool, new_name: str) -> None:
        g = self.win._get_group(gid)
        if g is None:
            return
        with self.win.model.transaction():
            if visible != g["visible"]:
                self.win.model.set_hidden([gid], not visible)
            if new_name and new_name != g["name"]:
                self.win.model.update_group(gid, name=new_name)
