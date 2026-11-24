"""Reduction dock, measure dock, and interactive geometry reduction logic."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pyvista as pv

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QMessageBox,
    QAbstractItemView,
)

from cloudet.reduction.frame import (
    ALIGNED_ENTITY_IDS,
    ALIGNED_LABELS,
    ALIGNED_ORIGIN_ID,
    is_aligned_axis_id,
    is_aligned_id,
    is_aligned_origin_id,
    is_aligned_plane_id,
    transform_record,
)
from cloudet.reduction.geometry import (
    Line,
    axis_arrow_points,
    line_segment_points,
    plane_patch_corners,
    project_point_to_line,
    project_point_to_plane,
)
from cloudet.project.schema import (
    circle_from_json,
    cylinder_from_json,
    plane_from_json,
)
from cloudet.reduction import (
    ReductionSession,
    export_reduction_result,
    geometry_summary_path,
    load_recipe,
    preview_construct_step,
    scanned_circle_point_record,
    scanned_cylinder_line_record,
    scanned_plane_record,
    write_geometry_json,
    write_geometry_summary_json,
    write_recipe_json,
)
from cloudet.reduction.ops import (
    GUI_APPLY_LABELS,
    GUI_ID_PREFIX,
    GUI_MENU_ITEMS,
    GUI_PAGE_INDEX,
    MEASURE_MENU_ITEMS,
    MEASURE_OP_BY_KEY,
    REDUCTION_OP_BY_GUI,
    REDUCTION_OPS,
    build_construct_step,
    form_values_from_step,
)
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.constants import (
    RD_ALIGNED,
    RD_AXIS,
    RD_GUI_TO_RECIPE_OP,
    RD_KIND_LABEL,
    RD_MEASURE,
    RD_NORMAL,
    RD_PLANE_OFFSET,
    RD_PLANE_SCANNED,
    RD_POINT,
    RD_RECIPE_TO_GUI_OP,
    RD_SELECTED_RING,
)
from cloudet.ui.plane_labels import (
    circle_id_token,
    circle_label,
    cylinder_id_token,
    cylinder_label,
    plane_id_token,
    plane_label,
)
from cloudet.ui.widgets import UI_STYLE, _line_tube_mesh, _make_collapsible_card, _reset_combo, _reset_tree_widget
from cloudet.ui.view_coords import to_view_point, to_view_points


# Reduction dock building blocks (no state).

def _rd_form_page() -> tuple[QWidget, QFormLayout]:
    page = QWidget()
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(6)
    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setSpacing(4)
    outer.addLayout(form)
    outer.addStretch(1)
    return page, form


def _rd_mm_spin(lo: float, hi: float, value: float, *, decimals: int = 1) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(10.0 if decimals == 1 and hi >= 100 else 0.5)
    s.setSuffix(" mm")
    s.setValue(value)
    s.setMaximumWidth(110)
    return s


def _rd_mm_slider(lo: int, hi: int, value: int) -> QSlider:
    sl = QSlider(Qt.Horizontal)
    sl.setRange(lo, hi)
    sl.setValue(value)
    sl.setTickPosition(QSlider.TicksBelow)
    sl.setTickInterval(max(1, (hi - lo) // 4))
    return sl


def _rd_size_row(spin: QDoubleSpinBox, slider: QSlider) -> QWidget:
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(spin)
    row.addWidget(slider, stretch=1)
    return w


class ReductionPanel:
    """Reduction and Measure docks."""

    _rd_form_entity_id: str | None = None
    rd_stack = None
    rd_apply_btn = None
    rd_delete_btn = None
    rd_reset_size_btn = None
    rd_axis_diam_spin = None
    rd_axis_spin = None
    rd_bind_combo = None
    rd_export_frame_cb = None
    rd_id_edit = None
    rd_id_form = None
    rd_mode_update = None
    rd_offset_slider = None
    rd_op_combo = None
    rd_measure_a = None
    rd_measure_a_lbl = None
    rd_measure_add_btn = None
    rd_measure_b = None
    rd_measure_del_btn = None
    rd_measure_live = None
    rd_measure_op = None
    rd_patch_spin = None
    rd_point_spin = None
    rd_selection_label = None
    rd_size_hint = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        self._reduction_actor_names: list[str] = []
        self._reduction_measure_actor_names: list[str] = []
        self._rd_offset_sync = False
        self._rd_loading_step = False
        self._rd_form_entity_id: str | None = None

    # Reduction steps of the open scan are self._reduction; those of scans
    # visited earlier wait in _reduction_sessions, keyed (phase, scan id).
    _reduction_sessions: dict = {}  # replaced by a fresh dict per project
    _reduction_key = None
    _reduction_saved_fp = ""
    _reduction_folder = None
    """Reduction / measure docks and recipe-driven geometry construction."""

    def _build_reduction_dock(self):
        dock = QDockWidget("Reduction", self.win)
        dock.setObjectName("dockReduction")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )
        dock.setStyleSheet(UI_STYLE)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        title = QLabel("REDUCTION")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)

        hint = QLabel(
            "Choose an operation first. Only the controls for that step are shown."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self._build_operation_card(lay)
        self._build_reduction_display_card(lay)
        self._build_entities_card(lay)
        self._build_frame_card(lay)
        self._build_export_card(lay)

        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        dock.setWidget(scroll)
        dock.setMinimumWidth(340)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.reduction_dock = dock
        if self.win.uv_dock is not None:
            self.win.tabifyDockWidget(self.win.uv_dock, dock)
            self.win.uv_dock.raise_()

        self._rd_offset_sync = False
        self.win.frame_panel._reduction_fill_frame_yaw_ref()
        self._reduction_on_op_changed()
        self.win.frame_panel._update_frame_controls()

    def _build_operation_card(self, lay: QVBoxLayout) -> None:
        """OPERATION: the operation, its inputs (one page per operation), the mode and Apply."""
        op_card, op_lay = _make_collapsible_card("OPERATION", expanded=True)
        self.rd_op_combo = QComboBox()
        for label, key in GUI_MENU_ITEMS:
            self.rd_op_combo.addItem(label, key)
        self.rd_op_combo.currentIndexChanged.connect(self._reduction_on_op_changed)
        op_lay.addWidget(self.rd_op_combo)

        self.rd_stack = QStackedWidget()

        # Shared id field lives above the stack so every op can name the result.
        id_form = QFormLayout()
        id_form.setContentsMargins(0, 0, 0, 0)
        id_form.setSpacing(4)
        self.rd_id_edit = QLineEdit()
        self.rd_id_edit.setPlaceholderText("result id (optional, auto if empty)")
        id_form.addRow("New id", self.rd_id_edit)
        self.rd_id_form = id_form
        op_lay.addLayout(id_form)

        # page: bind
        bind_page, bind_form = _rd_form_page()
        self.rd_bind_combo = self._rd_entity_combo()
        bind_form.addRow("Groups fit", self.rd_bind_combo)
        self.rd_bind_hint = QLabel(
            "Choose a fitted Groups entity: plane (→ plane), "
            "cylinder axis (→ line), or circle center (→ point). "
            "Imported as G6_p0 / G6_cyl0 / G6_cir0 unless you set New id."
        )
        self.rd_bind_hint.setObjectName("muted")
        self.rd_bind_hint.setWordWrap(True)
        bind_page.layout().insertWidget(1, self.rd_bind_hint)
        self.rd_stack.addWidget(bind_page)  # index 0

        for op in REDUCTION_OPS:
            page, form = _rd_form_page()
            for field in op.operands:
                combo = self._rd_entity_combo()
                setattr(self, field.widget, combo)
                form.addRow(field.label, combo)
            for field in op.scalars:
                spin = QDoubleSpinBox()
                spin.setRange(field.minimum, field.maximum)
                spin.setDecimals(field.decimals)
                spin.setSingleStep(field.step)
                spin.setSuffix(field.suffix)
                spin.setValue(field.default)
                if op.gui_key == "offset":
                    spin.valueChanged.connect(self._reduction_on_offset_spin)
                else:
                    spin.valueChanged.connect(self._reduction_on_operand_combo)
                setattr(self, field.widget, spin)
                form.addRow(field.label, spin)
            if op.gui_key == "offset":
                self._reduction_attach_offset_slider(form)
            if op.hint:
                hint = QLabel(op.hint)
                hint.setObjectName("muted")
                hint.setWordWrap(True)
                setattr(self, f"rd_{op.gui_key}_hint", hint)
                page.layout().insertWidget(1, hint)
            self.rd_stack.addWidget(page)

        op_lay.addWidget(self.rd_stack)
        self._reduction_lock_operation_stack_height()

        mode_row = QHBoxLayout()
        self.rd_mode_group = QButtonGroup(self.win)
        self.rd_mode_update = QRadioButton("Update selected")
        self.rd_mode_new = QRadioButton("Create new")
        self.rd_mode_group.addButton(self.rd_mode_update, 0)
        self.rd_mode_group.addButton(self.rd_mode_new, 1)
        self.rd_mode_new.setChecked(True)
        self.rd_mode_group.idToggled.connect(self._reduction_on_mode_toggled)
        mode_row.addWidget(self.rd_mode_update)
        mode_row.addWidget(self.rd_mode_new)
        op_lay.addLayout(mode_row)

        self.rd_apply_btn = QPushButton("Apply")
        self.rd_apply_btn.setObjectName("primaryBtn")
        self.rd_apply_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_apply, busy=False)
        )
        op_lay.addWidget(self.rd_apply_btn)
        lay.addWidget(op_card)

    def _rd_entity_combo(self) -> QComboBox:
        """An operand combo box (a change re-reads the operands)."""
        c = QComboBox()
        c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(12)
        c.currentIndexChanged.connect(self._reduction_on_operand_combo)
        return c

    def _build_reduction_display_card(self, lay: QVBoxLayout) -> None:
        """DISPLAY: overlay sizes (spin box + slider per entity type)."""
        disp_card, disp_lay = _make_collapsible_card("DISPLAY", expanded=False)
        disp_form = QFormLayout()
        disp_form.setContentsMargins(0, 0, 0, 0)
        disp_form.setSpacing(4)
        self._rd_size_sync = False

        self._rd_size_loading = False
        self.rd_size_lbl = {
            "plane": QLabel("Plane"),
            "line": QLabel("Axis ±"),
            "line_diameter": QLabel("Axis ⌀"),
            "point": QLabel("Point"),
        }
        self.rd_patch_spin = _rd_mm_spin(10.0, 1.0e5, 200.0)
        self.rd_patch_slider = _rd_mm_slider(20, 2000, 200)
        self._rd_bind_size(self.rd_patch_spin, self.rd_patch_slider, kind="plane")
        disp_form.addRow(self.rd_size_lbl["plane"], _rd_size_row(self.rd_patch_spin, self.rd_patch_slider))

        self.rd_axis_spin = _rd_mm_spin(10.0, 1.0e5, 300.0)
        self.rd_axis_slider = _rd_mm_slider(20, 2000, 300)
        self._rd_bind_size(self.rd_axis_spin, self.rd_axis_slider, kind="line")
        disp_form.addRow(self.rd_size_lbl["line"], _rd_size_row(self.rd_axis_spin, self.rd_axis_slider))

        self.rd_axis_diam_spin = _rd_mm_spin(0.2, 50.0, 1.0, decimals=2)
        self.rd_axis_diam_spin.setSingleStep(0.1)
        self.rd_axis_diam_slider = _rd_mm_slider(2, 200, 10)  # 0.1 mm ticks → 1.0 mm
        self._rd_bind_size(
            self.rd_axis_diam_spin,
            self.rd_axis_diam_slider,
            kind="line_diameter",
            ticks_per_mm=10.0,
        )
        disp_form.addRow(
            self.rd_size_lbl["line_diameter"],
            _rd_size_row(self.rd_axis_diam_spin, self.rd_axis_diam_slider),
        )

        self.rd_point_spin = _rd_mm_spin(0.5, 1.0e4, 8.0, decimals=1)
        self.rd_point_spin.setSingleStep(0.5)
        self.rd_point_slider = _rd_mm_slider(5, 2000, 80)  # 0.1 mm ticks → 8.0 mm, max 200 mm
        self._rd_bind_size(self.rd_point_spin, self.rd_point_slider, kind="point", ticks_per_mm=10.0)
        disp_form.addRow(self.rd_size_lbl["point"], _rd_size_row(self.rd_point_spin, self.rd_point_slider))

        disp_lay.addLayout(disp_form)
        size_btn_row = QHBoxLayout()
        self.rd_size_hint = QLabel("No entity selected — sliders set the default size.")
        self.rd_size_hint.setObjectName("muted")
        self.rd_size_hint.setWordWrap(True)
        size_btn_row.addWidget(self.rd_size_hint, stretch=1)
        self.rd_reset_size_btn = QPushButton("Reset selected")
        self.rd_reset_size_btn.setObjectName("secondaryBtn")
        self.rd_reset_size_btn.setEnabled(False)
        self.rd_reset_size_btn.setToolTip(
            "Clear per-entity size so the selected items use the default again."
        )
        self.rd_reset_size_btn.clicked.connect(self._reduction_reset_selected_overlay)
        size_btn_row.addWidget(self.rd_reset_size_btn)
        disp_lay.addLayout(size_btn_row)
        rd_legend = QLabel(
            "Select an entity to size it alone. Empty selection edits defaults. "
            "Axis ± is half-length, Axis ⌀ is tube diameter. "
            "Blue = scanned plane, orange = offset, red = line, yellow = point."
        )
        rd_legend.setObjectName("muted")
        rd_legend.setWordWrap(True)
        disp_lay.addWidget(rd_legend)
        lay.addWidget(disp_card)

    def _rd_bind_size(self, spin: QDoubleSpinBox, slider: QSlider, *, kind: str, ticks_per_mm: float = 1.0):
        """Keep a size spin box and its slider in step; a change resizes the overlays of ``kind``."""
        def on_spin(val: float):
            if not self._rd_size_sync:
                self._rd_size_sync = True
                try:
                    ticks = int(round(float(val) * ticks_per_mm))
                    slider.setValue(max(slider.minimum(), min(slider.maximum(), ticks)))
                finally:
                    self._rd_size_sync = False
            if self._rd_size_loading:
                return
            eids = self._reduction_apply_overlay_size(kind, float(val))
            self._refresh_reduction_entity_overlays(eids, render=False)
            self._reduction_update_live_preview()

        def on_slider(ticks: int):
            if self._rd_size_sync:
                return
            val = float(ticks) / ticks_per_mm
            self._rd_size_sync = True
            try:
                spin.blockSignals(True)
                spin.setValue(val)
                spin.blockSignals(False)
            finally:
                self._rd_size_sync = False
            if self._rd_size_loading:
                return
            eids = self._reduction_apply_overlay_size(kind, val)
            self._refresh_reduction_entity_overlays(eids, render=False)
            self._reduction_update_live_preview()

        spin.valueChanged.connect(on_spin)
        slider.valueChanged.connect(on_slider)

    def _build_entities_card(self, lay: QVBoxLayout) -> None:
        """ENTITIES: the reduction's entities, Delete and Clear session."""
        tree_card, tree_lay = _make_collapsible_card("ENTITIES", expanded=True)
        self.rd_selection_label = QLabel("Operands: (none)")
        self.rd_selection_label.setObjectName("muted")
        self.rd_selection_label.setWordWrap(True)
        tree_lay.addWidget(self.rd_selection_label)
        self.win.rd_tree = QTreeWidget()
        self.win.rd_tree.setHeaderLabels(["id", "type", "size", "detail"])
        self.win.rd_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.win.rd_tree.setRootIsDecorated(False)
        self.win.rd_tree.setAlternatingRowColors(True)
        self.win.rd_tree.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.win.rd_tree.itemChanged.connect(self._on_reduction_item_changed)
        self.win.rd_tree.itemSelectionChanged.connect(self._sync_reduction_entity_actions)
        _esc = QShortcut(QKeySequence(Qt.Key_Escape), self.win.rd_tree)
        _esc.setContext(Qt.WidgetShortcut)
        _esc.activated.connect(self.win.rd_tree.clearSelection)
        tree_lay.addWidget(self.win.rd_tree)
        ent_btn_row = QHBoxLayout()
        self.rd_delete_btn = QPushButton("Delete")
        self.rd_delete_btn.setObjectName("dangerBtn")
        self.rd_delete_btn.setEnabled(False)
        self.rd_delete_btn.setToolTip(
            "Delete the selected entities and anything built from them. "
            "Double-click an id to rename. Backspace/Delete when the list is focused."
        )
        self.rd_delete_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_delete_selected, busy=False)
        )
        ent_btn_row.addWidget(self.rd_delete_btn)
        clear_btn = QPushButton("Clear session")
        clear_btn.setObjectName("dangerBtn")
        clear_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_clear, busy=False)
        )
        ent_btn_row.addWidget(clear_btn)
        tree_lay.addLayout(ent_btn_row)
        lay.addWidget(tree_card, stretch=1)

    def _build_frame_card(self, lay: QVBoxLayout) -> None:
        """FRAME: the display frame (axis, origin, +Z, XY), Align Z and Survey."""
        frame_card, frame_lay = _make_collapsible_card("FRAME", expanded=True)
        frame_form = QFormLayout()
        frame_form.setContentsMargins(0, 0, 0, 0)
        frame_form.setSpacing(4)
        self.win.rd_frame_axis = QComboBox()
        self.win.rd_frame_origin = QComboBox()
        for c in (self.win.rd_frame_axis, self.win.rd_frame_origin):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(12)
            c.currentIndexChanged.connect(self.win.frame_panel._on_frame_combo_changed)
        self.win.rd_frame_flip = QComboBox()
        self.win.rd_frame_flip.addItem("along axis", False)
        self.win.rd_frame_flip.addItem("flipped", True)
        self.win.rd_frame_flip.currentIndexChanged.connect(self.win.frame_panel._on_frame_combo_changed)
        self.win.rd_frame_yaw_to = QComboBox()
        self.win.rd_frame_yaw_to.addItem("(none)", None)
        self.win.rd_frame_yaw_to.addItem("→ +X", "x")
        self.win.rd_frame_yaw_to.addItem("→ −X", "-x")
        self.win.rd_frame_yaw_to.addItem("→ +Y", "y")
        self.win.rd_frame_yaw_to.addItem("→ −Y", "-y")
        self.win.rd_frame_yaw_to.currentIndexChanged.connect(self.win.frame_panel._on_frame_combo_changed)
        self.win.rd_frame_yaw_kind = QComboBox()
        self.win.rd_frame_yaw_kind.addItem("Line", "line")
        self.win.rd_frame_yaw_kind.addItem("Plane normal", "plane")
        self.win.rd_frame_yaw_kind.currentIndexChanged.connect(self.win.frame_panel._on_frame_yaw_kind_changed)
        self.win.rd_frame_yaw_ref = QComboBox()
        self.win.rd_frame_yaw_ref.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.win.rd_frame_yaw_ref.setMinimumContentsLength(12)
        self.win.rd_frame_yaw_ref.currentIndexChanged.connect(self.win.frame_panel._on_frame_combo_changed)
        frame_form.addRow("Axis", self.win.rd_frame_axis)
        frame_form.addRow("Origin", self.win.rd_frame_origin)
        frame_form.addRow("+Z", self.win.rd_frame_flip)
        frame_form.addRow("XY", self.win.rd_frame_yaw_to)
        frame_form.addRow("XY from", self.win.rd_frame_yaw_kind)
        frame_form.addRow("", self.win.rd_frame_yaw_ref)
        frame_lay.addLayout(frame_form)
        frame_btn_row = QHBoxLayout()
        self.win.rd_frame_align_btn = QPushButton("Align Z")
        self.win.rd_frame_align_btn.setObjectName("primaryBtn")
        self.win.rd_frame_align_btn.setEnabled(False)
        self.win.rd_frame_align_btn.setToolTip(
            "Show the cloud and overlays with this axis as global +Z "
            "and this origin at (0, 0, 0). Optionally map a line direction or "
            "plane normal (XY projection) onto ±X or ±Y. Survey data is not rewritten."
        )
        self.win.rd_frame_align_btn.clicked.connect(
            lambda: self.win._guard(self.win.frame_panel._frame_align, busy=False)
        )
        frame_btn_row.addWidget(self.win.rd_frame_align_btn)
        self.win.rd_frame_survey_btn = QPushButton("Survey")
        self.win.rd_frame_survey_btn.setObjectName("secondaryBtn")
        self.win.rd_frame_survey_btn.setEnabled(False)
        self.win.rd_frame_survey_btn.setToolTip("Return the 3D view to survey coordinates.")
        self.win.rd_frame_survey_btn.clicked.connect(
            lambda: self.win._guard(self.win.frame_panel._frame_survey, busy=False)
        )
        frame_btn_row.addWidget(self.win.rd_frame_survey_btn)
        frame_lay.addLayout(frame_btn_row)
        self.win.rd_frame_status = QLabel("frame: survey")
        self.win.rd_frame_status.setObjectName("muted")
        self.win.rd_frame_status.setWordWrap(True)
        frame_lay.addWidget(self.win.rd_frame_status)
        frame_hint = QLabel(
            "Display only. Groups, recipe, and Fit stay in survey coordinates. "
            "Reduction overlays and the Entities table follow this view. "
            "Picking still extracts from the original cloud."
        )
        frame_hint.setObjectName("muted")
        frame_hint.setWordWrap(True)
        frame_lay.addWidget(frame_hint)
        lay.addWidget(frame_card)

    def _build_export_card(self, lay: QVBoxLayout) -> None:
        """EXPORT: aligned-frame option, Load / Save recipe, Export geometry."""
        exp_card, exp_lay = _make_collapsible_card("EXPORT", expanded=True)
        self.rd_export_frame_cb = QCheckBox("Also write aligned-frame coordinates")
        self.rd_export_frame_cb.setChecked(True)
        self.rd_export_frame_cb.setToolTip(
            "When FRAME axis and origin are set, geometry.json keeps survey numbers "
            "and adds an aligned copy under \"aligned\" plus the frame pose. "
            "Align Z is not required for export (same rule as cloudet reduce). "
            "Off: survey coordinates only. The recipe is never transformed."
        )
        exp_lay.addWidget(self.rd_export_frame_cb)
        exp_row = QHBoxLayout()
        load_recipe_btn = QPushButton("Load recipe…")
        load_recipe_btn.setObjectName("secondaryBtn")
        load_recipe_btn.setToolTip(
            "Replace this session with a saved recipe.json. "
            "FRAME axis/origin are restored if saved; Align Z is not applied. "
            "Opening a project also restores project_dir/recipe.json when groups load."
        )
        load_recipe_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_load_recipe, busy=False)
        )
        exp_row.addWidget(load_recipe_btn)
        save_recipe_btn = QPushButton("Save recipe…")
        save_recipe_btn.setObjectName("secondaryBtn")
        save_recipe_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_save_recipe, busy=False)
        )
        exp_row.addWidget(save_recipe_btn)
        save_geom_btn = QPushButton("Export geometry…")
        save_geom_btn.setObjectName("primaryBtn")
        save_geom_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_export_geometry, busy=False)
        )
        exp_row.addWidget(save_geom_btn)
        exp_lay.addLayout(exp_row)
        lay.addWidget(exp_card)

    def _build_measure_dock(self):
        dock = QDockWidget("Measure", self.win)
        dock.setObjectName("dockMeasure")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )
        dock.setStyleSheet(UI_STYLE)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        title = QLabel("MEASURE")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        hint = QLabel(
            "Read distances and angles from Reduction entities. "
            "Add measurement stores the pair in the recipe; values are recomputed."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self.rd_measure_op = QComboBox()
        for label, key in MEASURE_MENU_ITEMS:
            self.rd_measure_op.addItem(label, key)
        self.rd_measure_op.currentIndexChanged.connect(self._reduction_on_measure_op)
        lay.addWidget(self.rd_measure_op)

        meas_form = QFormLayout()
        meas_form.setContentsMargins(0, 0, 0, 0)
        meas_form.setSpacing(4)
        self.rd_measure_a = QComboBox()
        self.rd_measure_b = QComboBox()
        for c in (self.rd_measure_a, self.rd_measure_b):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(12)
            c.currentIndexChanged.connect(self._reduction_update_live_measure)
        self.rd_measure_a_lbl = QLabel("Point A")
        self.rd_measure_b_lbl = QLabel("Point B")
        meas_form.addRow(self.rd_measure_a_lbl, self.rd_measure_a)
        meas_form.addRow(self.rd_measure_b_lbl, self.rd_measure_b)
        lay.addLayout(meas_form)

        self.rd_measure_live = QLabel("—")
        self.rd_measure_live.setObjectName("muted")
        self.rd_measure_live.setWordWrap(True)
        lay.addWidget(self.rd_measure_live)

        self.rd_measure_add_btn = QPushButton("Add measurement")
        self.rd_measure_add_btn.setObjectName("primaryBtn")
        self.rd_measure_add_btn.setEnabled(False)
        self.rd_measure_add_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_add_measure, busy=False)
        )
        lay.addWidget(self.rd_measure_add_btn)

        self.win.rd_measure_tree = QTreeWidget()
        self.win.rd_measure_tree.setHeaderLabels(["id", "type", "value", "of"])
        self.win.rd_measure_tree.setRootIsDecorated(False)
        self.win.rd_measure_tree.setAlternatingRowColors(True)
        self.win.rd_measure_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.win.rd_measure_tree.itemSelectionChanged.connect(
            self._sync_measure_delete_enabled
        )
        lay.addWidget(self.win.rd_measure_tree, stretch=1)

        self.rd_measure_del_btn = QPushButton("Delete")
        self.rd_measure_del_btn.setObjectName("dangerBtn")
        self.rd_measure_del_btn.setEnabled(False)
        self.rd_measure_del_btn.clicked.connect(
            lambda: self.win._guard(self._reduction_delete_measures, busy=False)
        )
        lay.addWidget(self.rd_measure_del_btn)

        meas_hint = QLabel(
            "Distances in mm (always ≥ 0). Angles in degrees (0–90): "
            "line–plane is 0° if parallel to the plane, 90° if perpendicular."
        )
        meas_hint.setObjectName("muted")
        meas_hint.setWordWrap(True)
        lay.addWidget(meas_hint)

        dock.setWidget(w)
        dock.setMinimumWidth(340)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.measure_dock = dock
        if self.win.uv_dock is not None:
            self.win.tabifyDockWidget(self.win.uv_dock, dock)
        elif self.win.reduction_dock is not None:
            self.win.tabifyDockWidget(self.win.reduction_dock, dock)

        self._reduction_on_measure_op()
    def _reduction_new_id(self, prefix: str) -> str:
        typed = self.rd_id_edit.text().strip() if self.rd_id_edit is not None else ""
        if typed:
            if typed in self.win._reduction.ids():
                raise UserError(f"id {typed!r} already exists")
            return typed
        return self.win._reduction.unique_id(prefix)

    def _reduction_combo_id(self, combo: QComboBox | None) -> str | None:
        if combo is None or combo.currentIndex() < 0:
            return None
        data = combo.currentData()
        if data is None:
            return None
        return str(data)

    def _reduction_fill_combo(
        self,
        combo: QComboBox,
        *,
        kind: str | None = None,
        keep: str | None = None,
        placeholder: str = "(choose)",
        allowed: set[str] | None = None,
        include_aligned: bool = True,
    ) -> None:
        ids = self.win._reduction.ids(kind=kind) if kind else self.win._reduction.ids()
        if allowed is not None:
            ids = [eid for eid in ids if eid in allowed]
        combo.blockSignals(True)
        _reset_combo(combo)
        combo.addItem(placeholder, None)
        if include_aligned and kind in ("line", "plane", "point"):
            extras = self.win._reduction.available_aligned_ids(
                kind=kind, before=None if allowed is None else allowed
            )
            for eid in ALIGNED_ENTITY_IDS:
                if eid not in extras:
                    continue
                combo.addItem(ALIGNED_LABELS.get(eid, eid), eid)
        for eid in ids:
            tag = RD_KIND_LABEL.get(self.win._reduction.kind_of(eid), "")
            combo.addItem(f"{eid}  ({tag})" if tag else eid, eid)
        if keep:
            idx = combo.findData(keep)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _reduction_fill_bind_combo(self) -> None:
        if self.rd_bind_combo is None:
            return
        keep = self._reduction_combo_id(self.rd_bind_combo)
        combo = self.rd_bind_combo
        combo.blockSignals(True)
        _reset_combo(combo)
        combo.addItem("(choose a fitted Groups entity)", None)
        for g in self.win.groups:
            fit = g.get("fit") or {}
            for p in fit.get("planes") or []:
                pi = int(p.get("plane_index", 0))
                key = f"plane:{g['id']}:{pi}"
                combo.addItem(f"{g['name']}/{plane_label(p)}", key)
            for c in fit.get("cylinders") or []:
                ci = int(c.get("cylinder_index", 0))
                key = f"cylinder:{g['id']}:{ci}"
                diam = float(c.get("diameter_mm", 0.0))
                combo.addItem(
                    f"{g['name']}/{cylinder_label(c)}  Φ{diam:.1f}",
                    key,
                )
            for c in fit.get("circles") or []:
                ci = int(c.get("circle_index", 0))
                key = f"circle:{g['id']}:{ci}"
                diam = float(c.get("diameter_mm", 0.0))
                combo.addItem(
                    f"{g['name']}/{circle_label(c)}  Φ{diam:.1f}",
                    key,
                )
        if keep:
            # Accept legacy "gid:plane_index" keys as plane:…
            if keep.count(":") == 1 and not keep.startswith(
                ("plane:", "cylinder:", "circle:")
            ):
                keep = f"plane:{keep}"
            idx = combo.findData(keep)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _reduction_refresh_operand_combos(
        self,
        *,
        rename: tuple[str, str] | None = None,
        include_frame: bool = True,
    ) -> None:
        self._reduction_fill_bind_combo()
        keep = {
            field.widget: self._reduction_combo_id(getattr(self, field.widget, None))
            for op in REDUCTION_OPS
            for field in op.operands
        }
        keep.update(
            {
                "frame_axis": self._reduction_combo_id(
                    self.win.rd_frame_axis
                ),
                "frame_origin": self._reduction_combo_id(
                    self.win.rd_frame_origin
                ),
                "frame_yaw": self._reduction_combo_id(
                    self.win.rd_frame_yaw_ref
                ),
                "measure_a": self._reduction_combo_id(
                    self.rd_measure_a
                ),
                "measure_b": self._reduction_combo_id(
                    self.rd_measure_b
                ),
            }
        )
        if rename:
            old, new = rename
            keep = {k: (new if v == old else v) for k, v in keep.items()}
        allowed = self._reduction_operand_allowlist()
        fill_kw = {"allowed": allowed} if allowed is not None else {}
        for op in REDUCTION_OPS:
            for field in op.operands:
                combo = getattr(self, field.widget, None)
                if combo is None:
                    continue
                self._reduction_fill_combo(
                    combo, kind=field.kind, keep=keep.get(field.widget), **fill_kw
                )
        if include_frame and self.win.rd_frame_axis is not None:
            self._reduction_fill_combo(
                self.win.rd_frame_axis,
                kind="line",
                keep=keep.get("frame_axis"),
                include_aligned=False,
            )
            self._reduction_fill_combo(
                self.win.rd_frame_origin,
                kind="point",
                keep=keep.get("frame_origin"),
                include_aligned=False,
            )
            if self.win.rd_frame_yaw_ref is not None:
                spec = self.win._reduction.frame_spec or {}
                yaw_kind = "plane" if spec.get("yaw_plane") else "line"
                idx = self.win.rd_frame_yaw_kind.findData(yaw_kind)
                if idx >= 0:
                    self.win.rd_frame_yaw_kind.blockSignals(True)
                    self.win.rd_frame_yaw_kind.setCurrentIndex(idx)
                    self.win.rd_frame_yaw_kind.blockSignals(False)
                self.win.frame_panel._reduction_fill_frame_yaw_ref(keep=keep.get("frame_yaw"))
            if rename and self.win._view_frame is not None:
                old, new = rename
                self.win.frame_panel._replace_view_frame(self.win._view_frame.relabel(old, new))
            self.win.frame_panel._sync_frame_align_enabled()
        if self.rd_measure_a is not None:
            kinds, _labels = self._measure_operand_meta()
            self._reduction_fill_combo(
                self.rd_measure_a, kind=kinds[0], keep=keep.get("measure_a")
            )
            self._reduction_fill_combo(
                self.rd_measure_b, kind=kinds[1], keep=keep.get("measure_b")
            )
            self._reduction_update_live_measure()

    def _reduction_selected_ids(self) -> list[str]:
        """Operand ids for the current operation (from OPERATION combos)."""
        op = self._reduction_current_op()
        op_def = REDUCTION_OP_BY_GUI.get(op)
        if op_def is None:
            return []
        ids: list[str] = []
        for field in op_def.operands:
            eid = self._reduction_combo_id(getattr(self, field.widget, None))
            if eid:
                ids.append(eid)
        return ids

    def _reduction_current_op(self) -> str:
        if self.rd_op_combo is None:
            return "bind"
        return str(self.rd_op_combo.currentData())

    def _reduction_editing_id(self) -> str | None:
        """Construct entity id when ENTITIES has exactly one construct selected."""
        ids = self._reduction_tree_selected_ids()
        if len(ids) != 1:
            return None
        eid = ids[0]
        step = self.win._reduction.construct_step(eid)
        if step is None:
            return None
        if step.get("op") not in RD_RECIPE_TO_GUI_OP:
            return None
        return eid

    def _reduction_operand_allowlist(self) -> set[str] | None:
        if not self._reduction_is_update_mode():
            return None
        eid = self._reduction_editing_id()
        if eid is None:
            return None
        allowed = self.win._reduction.operand_ids_before(eid)
        allowed.update(self.win._reduction.available_aligned_ids(before=allowed))
        return allowed

    def _reduction_set_combo(self, combo: QComboBox | None, eid: str | None) -> None:
        if combo is None:
            return
        combo.blockSignals(True)
        idx = combo.findData(eid) if eid else -1
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def _reduction_sync_apply_button(self) -> None:
        update_mode = self._reduction_is_update_mode()
        editing = update_mode and self._reduction_editing_id() is not None
        op = self._reduction_current_op()
        show_id = True
        if self.rd_id_edit is not None:
            self.rd_id_edit.setVisible(show_id)
            self.rd_id_edit.setEnabled((not editing) or op == "bind")
            label = None
            if self.rd_id_form is not None:
                label = self.rd_id_form.labelForField(self.rd_id_edit)
            if label is not None:
                label.setVisible(show_id)
        if self.rd_mode_update is not None:
            self.rd_mode_update.setEnabled(
                self._reduction_editing_id() is not None and op != "bind"
            )
        if self.rd_op_combo is not None:
            self.rd_op_combo.setEnabled(not editing)
        if self.rd_apply_btn is None:
            return
        if editing and op != "bind":
            self.rd_apply_btn.setText("Update")
            return
        self.rd_apply_btn.setText(GUI_APPLY_LABELS.get(op, "Apply"))

    def _reduction_sync_operation_from_selection(self) -> None:
        eid = self._reduction_editing_id()
        if self.rd_mode_update is not None:
            if eid is not None:
                self.rd_mode_update.setChecked(True)
            else:
                self.rd_mode_new.setChecked(True)
        if eid == self._rd_form_entity_id:
            self._reduction_sync_apply_button()
            return
        self._rd_form_entity_id = eid
        if eid is None:
            self._reduction_sync_apply_button()
            return
        step = self.win._reduction.construct_step(eid)
        if step is None:
            self._reduction_sync_apply_button()
            return
        self._reduction_load_step_into_form(step)
        self._reduction_sync_apply_button()

    def _reduction_read_operand_values(self, op_def) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        for field in op_def.operands:
            combo = getattr(self, field.widget, None)
            out[field.widget] = self._reduction_combo_id(combo)
        return out

    def _reduction_read_scalar_values(self, op_def) -> dict[str, float]:
        out: dict[str, float] = {}
        for field in op_def.scalars:
            widget = getattr(self, field.widget, None)
            if widget is not None:
                out[field.widget] = float(widget.value())
        return out

    def _reduction_apply_form_values(
        self,
        gui_key: str,
        operand_values: dict[str, str | None],
        scalar_values: dict[str, float],
    ) -> None:
        op_def = REDUCTION_OP_BY_GUI[gui_key]
        for field in op_def.operands:
            self._reduction_set_combo(
                getattr(self, field.widget, None),
                operand_values.get(field.widget),
            )
        for field in op_def.scalars:
            widget = getattr(self, field.widget, None)
            if widget is not None:
                widget.setValue(float(scalar_values.get(field.widget, 0.0)))

    def _reduction_load_step_into_form(self, step: dict) -> None:
        gui_key, operands, scalars = form_values_from_step(step)
        if gui_key is None or self.rd_op_combo is None:
            return
        self._rd_loading_step = True
        try:
            idx = self.rd_op_combo.findData(gui_key)
            if idx >= 0:
                self.rd_op_combo.setCurrentIndex(idx)
            self._reduction_refresh_operand_combos()
            self._reduction_apply_form_values(gui_key, operands, scalars)
        finally:
            self._rd_loading_step = False
        self._reduction_update_selection_label()
        self._refresh_reduction_actors()
        self._reduction_update_live_preview()

    def _reduction_step_from_form(self, entity_id: str) -> dict:
        op = self._reduction_current_op()
        op_def = REDUCTION_OP_BY_GUI.get(op)
        if op_def is None:
            raise ValueError(f"cannot update with operation {op!r}")
        return build_construct_step(
            op_def,
            entity_id,
            operand_values=self._reduction_read_operand_values(op_def),
            scalar_values=self._reduction_read_scalar_values(op_def),
        )

    def _reduction_on_op_changed(self, *_args):
        op = self._reduction_current_op()
        page = GUI_PAGE_INDEX.get(op, 0)
        if self.rd_stack is not None:
            self.rd_stack.setCurrentIndex(page)
        self._reduction_sync_apply_button()
        self._reduction_refresh_operand_combos()
        self._reduction_update_selection_label()
        if self._rd_loading_step:
            return
        self._refresh_reduction_actors()
        self._reduction_update_live_preview()

    def _reduction_lock_operation_stack_height(self) -> None:
        """Keep OPERATION card height stable across operation switches."""
        if self.rd_stack is None:
            return
        stack = self.rd_stack
        count = stack.count()
        if count <= 0:
            return
        old_idx = stack.currentIndex()
        max_h = 0
        for i in range(count):
            stack.setCurrentIndex(i)
            page = stack.widget(i)
            if page is None:
                continue
            page_h = page.sizeHint().height()
            if page_h > max_h:
                max_h = page_h
        stack.setCurrentIndex(old_idx)
        if max_h > 0:
            stack.setFixedHeight(max_h)

    def _reduction_is_update_mode(self) -> bool:
        return self.rd_mode_update is not None and self.rd_mode_update.isChecked()

    def _reduction_on_mode_toggled(self, _id, _checked):
        self._reduction_sync_apply_button()
        self._reduction_refresh_operand_combos()
        self._reduction_update_selection_label()
        self._refresh_reduction_actors()
        self._reduction_update_live_preview()

    def _reduction_on_operand_combo(self, *_args):
        if self._rd_loading_step:
            return
        self._reduction_update_selection_label()
        self._reduction_sync_size_controls_from_selection()
        self._refresh_reduction_actors()
        self._reduction_update_live_preview()

    def _reduction_on_selection_changed(self):
        self._reduction_on_operand_combo()

    def _reduction_update_selection_label(self):
        if self.rd_selection_label is None:
            return
        ids = self._reduction_selected_ids()
        if not ids:
            self.rd_selection_label.setText("Operands: (none)")
            return
        parts = []
        for eid in ids:
            kind = self.win._reduction.kind_of(eid)
            name = ALIGNED_LABELS.get(eid, eid)
            tag = RD_KIND_LABEL.get(kind, kind)
            parts.append(f"{name} [{tag}]")
        self.rd_selection_label.setText("Operands: " + ", ".join(parts))

    def _reduction_entity_color(self, eid: str, *, selected: bool) -> str:
        if is_aligned_id(eid):
            base = RD_ALIGNED.get(eid, RD_AXIS)
            if selected:
                return "#ffffff" if self.win._reduction.kind_of(eid) == "line" else base
            return base
        kind = self.win._reduction.kind_of(eid)
        if kind == "plane":
            rec = self.win._reduction.record_of(eid)
            base = RD_PLANE_SCANNED if rec.get("provenance") == "scanned" else RD_PLANE_OFFSET
        elif kind == "line":
            base = RD_AXIS
        else:
            base = RD_POINT
        if selected:
            return "#ffffff" if kind == "line" else base
        return base

    def _reduction_attach_offset_slider(self, form: QFormLayout) -> None:
        """Offset-only extra: a ±500 mm slider beside the distance spin."""
        self.rd_offset_slider = QSlider(Qt.Horizontal)
        self.rd_offset_slider.setRange(-5000, 5000)
        self.rd_offset_slider.setValue(120)
        self.rd_offset_slider.setTickPosition(QSlider.TicksBelow)
        self.rd_offset_slider.setTickInterval(1000)
        self.rd_offset_slider.valueChanged.connect(self._reduction_on_offset_slider)
        form.addRow("", self.rd_offset_slider)
        self.rd_offset_range_label = QLabel(
            "slider ±500 mm (0.1 mm steps). Preview updates live."
        )
        self.rd_offset_range_label.setObjectName("muted")
        form.addRow("", self.rd_offset_range_label)

    def _reduction_on_offset_spin(self, value: float):
        if self._rd_offset_sync:
            return
        self._rd_offset_sync = True
        try:
            # Keep slider in ±500 mm window when possible.
            ticks = int(round(float(value) * 10.0))
            if self.rd_offset_slider is not None:
                lo = self.rd_offset_slider.minimum()
                hi = self.rd_offset_slider.maximum()
                self.rd_offset_slider.setValue(max(lo, min(hi, ticks)))
        finally:
            self._rd_offset_sync = False
        if not self._rd_loading_step:
            self._reduction_update_live_preview()

    def _reduction_on_offset_slider(self, ticks: int):
        if self._rd_offset_sync:
            return
        self._rd_offset_sync = True
        try:
            float(ticks) / 10.0  # the spin box this used to update no longer exists
        finally:
            self._rd_offset_sync = False
        self._reduction_update_live_preview()

    def _clear_reduction_preview(self):
        for name in (
            "rd_preview_offset",
            "rd_preview_offset_e",
            "rd_preview_axis",
            "rd_preview_point",
            "rd_preview_end0",
            "rd_preview_end1",
        ):
            self.win.plotter.remove_actor(name, render=False)

    def _reduction_preview_step(self):
        op = self._reduction_current_op()
        if op not in GUI_ID_PREFIX:
            return None
        return preview_construct_step(
            self.win._reduction,
            self._reduction_step_from_form("__preview__"),
        )

    def _reduction_update_live_preview(self):
        self._clear_reduction_preview()
        try:
            preview = self._reduction_preview_step()
            if preview is None:
                self.win.plotter.render()
                return
            self._reduction_draw_preview(preview)
        except (ValueError, KeyError, TypeError) as e:
            self.win._status(f"preview: {e}")
        except Exception as e:
            report_exception(e, "reduction preview")
        self.win.plotter.render()

    def _reduction_draw_preview(self, preview) -> None:
        if preview.kind == "plane" and preview.plane is not None:
            corners = plane_patch_corners(
                preview.plane,
                center=preview.anchor,
                size_mm=preview.overlay_mm,
            )
            corners = to_view_points(self.win._view_frame, corners)
            faces = np.array([3, 0, 1, 2, 3, 0, 2, 3], dtype=np.int64)
            mesh = pv.PolyData(corners, faces=faces)
            self.win.plotter.add_mesh(
                mesh,
                name="rd_preview_offset",
                color="#2ecc71",
                opacity=0.45,
                reset_camera=False,
                pickable=False,
                render=False,
            )
            self.win.plotter.add_mesh(
                mesh,
                name="rd_preview_offset_e",
                style="wireframe",
                color="#27ae60",
                line_width=2,
                reset_camera=False,
                pickable=False,
                render=False,
            )
            return
        if preview.kind == "line" and preview.line is not None:
            center = preview.anchor if preview.anchor is not None else preview.line.point
            seg = line_segment_points(
                preview.line,
                half_length_mm=float(preview.overlay_mm),
                center=center,
            )
            seg = to_view_points(self.win._view_frame, seg)
            self.win.plotter.add_mesh(
                _line_tube_mesh(seg[0], seg[1], preview.overlay_width_mm),
                name="rd_preview_axis",
                color="#2ecc71",
                reset_camera=False,
                pickable=False,
                render=False,
            )
            return
        if preview.kind == "point" and preview.point is not None:
            if preview.segment_ends is not None:
                end_a, end_b = preview.segment_ends
                diam = float(
                    preview.overlay_width_mm
                    or self.win._reduction.display_default_mm.get("line_diameter", 1.0)
                )
                self.win.plotter.add_mesh(
                    _line_tube_mesh(
                        to_view_point(self.win._view_frame, end_a),
                        to_view_point(self.win._view_frame, end_b),
                        diam,
                    ),
                    name="rd_preview_axis",
                    color="#2ecc71",
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
                for i, pt in enumerate((end_a, end_b)):
                    self.win.plotter.add_mesh(
                        pv.Sphere(
                            radius=max(
                                float(self.win._reduction.display_default_mm.get("point", 4.0)),
                                0.5,
                            ),
                            center=to_view_point(self.win._view_frame, pt).tolist(),
                        ),
                        name=f"rd_preview_end{i}",
                        color="#27ae60",
                        reset_camera=False,
                        pickable=False,
                        render=False,
                    )
            r = max(float(self.win._reduction.display_default_mm.get("point", 4.0)), 0.5)
            self.win.plotter.add_mesh(
                pv.Sphere(radius=r * 1.4, center=to_view_point(self.win._view_frame, preview.point).tolist()),
                name="rd_preview_point",
                color="#2ecc71",
                reset_camera=False,
                pickable=False,
                render=False,
            )
            return

    def _reduction_apply(self):
        eid = self._reduction_editing_id()
        op = self._reduction_current_op()
        if self._reduction_is_update_mode() and eid is not None and op != "bind":
            self._reduction_update_step(eid)
            return
        if op == "bind":
            self._reduction_bind_active()
            return
        prefix = GUI_ID_PREFIX.get(op, "entity")
        entity_id = self._reduction_new_id(prefix)
        step = self._reduction_step_from_form(entity_id)
        self.win._reduction.apply_step(step)
        self._reduction_after_create(step)

    def _reduction_after_create(self, step: dict) -> None:
        entity_id = str(step["id"])
        self.rd_id_edit.clear()
        self._clear_reduction_preview()
        self._refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self._refresh_reduction_actors()
        self.win._status(f"created {entity_id}")

    def _reduction_status_with_replay(self, message: str) -> None:
        warnings = list(self.win._reduction.replay_warnings)
        if warnings:
            message = f"{message}  ({'; '.join(warnings)})"
        self.win._status(message)

    def _reduction_update_step(self, entity_id: str) -> None:
        existing = self.win._reduction.construct_step(entity_id)
        step = self._reduction_step_from_form(entity_id)
        if existing is not None and str(existing.get("op") or "") != str(step.get("op") or ""):
            raise UserError(
                f"cannot change operation of {entity_id!r} while updating; "
                "switch to Create new to make a different kind of entity"
            )
        self.win._reduction.replace_construct_step(entity_id, step)
        self._rd_form_entity_id = entity_id
        self._reduction_refresh_view()
        self._reduction_status_with_replay(f"updated {entity_id}")

    def _reduction_anchor_for_group(self, g: dict) -> np.ndarray:
        if g.get("clicked") is not None:
            return np.asarray(g["clicked"], dtype=np.float64).reshape(3)
        idx = g.get("indices")
        if idx is not None and len(idx) and self.win.full_points.size:
            return np.mean(self.win.full_points[idx], axis=0)
        return np.zeros(3, dtype=np.float64)

    def _reduction_bind_active(self):
        key = self._reduction_combo_id(self.rd_bind_combo)
        if not key:
            raise UserError("choose a Groups fit entity")
        # Keys: "plane:{gid}:{index}" | "cylinder:…" | "circle:…"
        # Legacy plane keys were "{gid}:{index}".
        parts = str(key).split(":")
        if len(parts) == 2:
            kind, gid_s, idx_s = "plane", parts[0], parts[1]
        elif len(parts) == 3:
            kind, gid_s, idx_s = parts[0], parts[1], parts[2]
        else:
            raise ValueError(f"bad Groups fit key: {key!r}")
        kind = kind.lower()
        g = self.win._get_group(int(gid_s))
        if g is None or g.get("fit") is None:
            raise UserError("that Groups fit is no longer available; Fit again")
        idx = int(idx_s or 0)
        fit = g["fit"]
        quality_keys = (
            "status",
            "mad_sigma_mm",
            "threshold_mm",
            "n_points",
            "bimodal",
            "reasons",
        )

        if kind == "plane":
            planes = fit.get("planes") or []
            p = next((x for x in planes if int(x.get("plane_index", 0)) == idx), None)
            if p is None:
                raise UserError(f"no plane_index={idx} on {g['name']}")
            alias = self.rd_id_edit.text().strip() or f"{g['name']}_{plane_id_token(p)}"
            plane = plane_from_json(p)
            quality = {k: p.get(k) for k in quality_keys if p.get(k) is not None}
            self.win._reduction.bind_scanned(
                alias,
                plane,
                group_name=str(g["name"]),
                group_id=int(g["id"]),
                plane_index=idx,
                quality=quality,
                anchor=self._reduction_anchor_for_group(g),
            )
            tag = f"{g['name']} / p{idx}"
        elif kind == "cylinder":
            cylinders = fit.get("cylinders") or []
            c = next(
                (x for x in cylinders if int(x.get("cylinder_index", 0)) == idx),
                None,
            )
            if c is None:
                raise UserError(f"no cylinder_index={idx} on {g['name']}")
            alias = (
                self.rd_id_edit.text().strip()
                or f"{g['name']}_{cylinder_id_token(c)}"
            )
            cyl = cylinder_from_json(c)
            line = Line(point=cyl.point, direction=cyl.direction)
            quality = {k: c.get(k) for k in quality_keys if c.get(k) is not None}
            self.win._reduction.bind_scanned_line(
                alias,
                line,
                group_name=str(g["name"]),
                group_id=int(g["id"]),
                cylinder_index=idx,
                diameter_mm=float(cyl.diameter_mm),
                diameter_fixed=bool(cyl.diameter_fixed),
                quality=quality,
                anchor=np.asarray(cyl.point, dtype=np.float64),
            )
            tag = f"{g['name']} / cyl{idx}"
        elif kind == "circle":
            circles = fit.get("circles") or []
            c = next(
                (x for x in circles if int(x.get("circle_index", 0)) == idx),
                None,
            )
            if c is None:
                raise UserError(f"no circle_index={idx} on {g['name']}")
            alias = (
                self.rd_id_edit.text().strip() or f"{g['name']}_{circle_id_token(c)}"
            )
            cir = circle_from_json(c)
            quality = {k: c.get(k) for k in quality_keys if c.get(k) is not None}
            self.win._reduction.bind_scanned_point(
                alias,
                cir.center,
                group_name=str(g["name"]),
                group_id=int(g["id"]),
                circle_index=idx,
                diameter_mm=float(cir.diameter_mm),
                diameter_fixed=bool(cir.diameter_fixed),
                normal=cir.normal,
                quality=quality,
            )
            tag = f"{g['name']} / cir{idx}"
        else:
            raise ValueError(f"unsupported Groups fit kind {kind!r}")

        self.rd_id_edit.clear()
        self._refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self._refresh_reduction_actors()
        self._reduction_status_with_replay(f"imported {alias!r} ← {tag}")

    def _reduction_clear(self):
        self.win._reduction.clear()
        if self.win._view_frame is not None:
            self.win.frame_panel._set_view_frame(None, reset_camera=False)
        self._reduction_refresh_view()
        self.win.frame_panel._reduction_restore_frame_combos()
        self.win._status("reduction session cleared")

    def _reduction_refresh_view(self):
        self._clear_reduction_preview()
        self._refresh_reduction_tree()
        self._refresh_measure_tree()
        self._reduction_refresh_operand_combos()
        self._refresh_reduction_actors()

    def _measure_operand_meta(self) -> tuple[tuple[str, str], tuple[str, str]]:
        op = self.rd_measure_op.currentData() if self.rd_measure_op is not None else None
        measure = MEASURE_OP_BY_KEY.get(op)
        if measure is None:
            return (("point", "point"), ("Point A", "Point B"))
        return (
            (measure.operands[0].kind, measure.operands[1].kind),
            (measure.operands[0].label, measure.operands[1].label),
        )

    def _measure_operand_keys(self) -> tuple[str, str]:
        op = self.rd_measure_op.currentData() if self.rd_measure_op is not None else None
        measure = MEASURE_OP_BY_KEY.get(op)
        if measure is None:
            return ("a", "b")
        return (measure.operands[0].key, measure.operands[1].key)

    def _reduction_on_measure_op(self, *_args) -> None:
        kinds, labels = self._measure_operand_meta()
        if self.rd_measure_a_lbl is not None:
            self.rd_measure_a_lbl.setText(labels[0])
            self.rd_measure_b_lbl.setText(labels[1])
        if self.rd_measure_a is not None:
            self._reduction_fill_combo(self.rd_measure_a, kind=kinds[0])
            self._reduction_fill_combo(self.rd_measure_b, kind=kinds[1])
        self._reduction_update_live_measure()

    def _measure_live_spec(self) -> dict | None:
        if self.rd_measure_op is None:
            return None
        op = self.rd_measure_op.currentData()
        a = self._reduction_combo_id(self.rd_measure_a)
        b = self._reduction_combo_id(self.rd_measure_b)
        if not op or not a or not b:
            return None
        ka, kb = self._measure_operand_keys()
        return {"id": "_live", "op": op, ka: a, kb: b}

    def _format_measure_value(self, rec: dict) -> str:
        v = float(rec["value"])
        unit = rec.get("unit", "mm")
        if unit == "deg":
            return f"{v:.3f}°"
        return f"{v:.3f} mm"

    def _reduction_update_live_measure(self, *_args) -> None:
        if self.rd_measure_live is None:
            return
        spec = self._measure_live_spec()
        ok = False
        text = "choose two operands"
        if spec is not None:
            try:
                rec = self.win._reduction.evaluate_measure(spec)
                text = self._format_measure_value(rec)
                ok = True
            except (KeyError, ValueError, TypeError) as e:
                text = str(e)
        self.rd_measure_live.setText(text)
        if self.rd_measure_add_btn is not None:
            self.rd_measure_add_btn.setEnabled(ok)
        self._refresh_measure_overlays(render=True)

    def _reduction_add_measure(self) -> None:
        spec = self._measure_live_spec()
        if spec is None:
            raise UserError("choose two operands")
        spec = dict(spec)
        spec.pop("id", None)
        mid = self.win._reduction.add_measure(spec)
        self._refresh_measure_tree()
        self._refresh_measure_overlays(render=True)
        rec = self.win._reduction.evaluate_measure(
            next(m for m in self.win._reduction.measures if m["id"] == mid)
        )
        self.win._status(f"measure {mid}: {self._format_measure_value(rec)}")

    def _sync_measure_delete_enabled(self) -> None:
        if self.rd_measure_del_btn is None:
            return
        n = 0
        if self.win.rd_measure_tree is not None:
            n = len(self.win.rd_measure_tree.selectedItems())
        self.rd_measure_del_btn.setEnabled(n > 0)

    def _reduction_delete_measures(self) -> None:
        ids = []
        for item in self.win.rd_measure_tree.selectedItems():
            mid = item.data(0, Qt.UserRole)
            if mid:
                ids.append(str(mid))
        if not ids:
            raise UserError("select a measurement to delete")
        for mid in ids:
            self.win._reduction.remove_measure(mid)
        self._refresh_measure_tree()
        self._refresh_measure_overlays(render=True)
        self.win._status("deleted " + ", ".join(ids))

    def _refresh_measure_tree(self) -> None:
        if self.win.rd_measure_tree is None:
            return
        prev = {
            str(item.data(0, Qt.UserRole))
            for item in self.win.rd_measure_tree.selectedItems()
            if item.data(0, Qt.UserRole)
        }
        self.win.rd_measure_tree.blockSignals(True)
        _reset_tree_widget(self.win.rd_measure_tree)
        labels = {
            "distance_points": "point - point",
            "distance_point_plane": "point - plane",
            "distance_point_line": "point - line",
            "angle_planes": "plane - plane",
            "angle_lines": "line - line",
            "angle_line_plane": "line - plane",
        }
        for spec in self.win._reduction.measures:
            try:
                rec = self.win._reduction.evaluate_measure(spec)
                val = self._format_measure_value(rec)
            except (KeyError, ValueError, TypeError):
                rec = spec
                val = "—"
            keys = [k for k in ("a", "b", "point", "plane", "line") if spec.get(k)]
            of = " · ".join(str(spec[k]) for k in keys)
            item = QTreeWidgetItem(
                [spec["id"], labels.get(spec["op"], spec["op"]), val, of]
            )
            item.setData(0, Qt.UserRole, spec["id"])
            self.win.rd_measure_tree.addTopLevelItem(item)
            if spec["id"] in prev:
                item.setSelected(True)
        self.win.rd_measure_tree.blockSignals(False)
        self.win.rd_measure_tree.resizeColumnToContents(0)
        self.win.rd_measure_tree.resizeColumnToContents(1)
        self._sync_measure_delete_enabled()

    def _clear_measure_overlays(self) -> None:
        for name in self._reduction_measure_actor_names:
            self.win.plotter.remove_actor(name, render=False)
        self._reduction_measure_actor_names = []

    def _measure_segment_survey(self, spec: dict):
        op = spec["op"]
        if op == "distance_points":
            return self.win._reduction.point(spec["a"]), self.win._reduction.point(spec["b"])
        if op == "distance_point_plane":
            p = self.win._reduction.point(spec["point"])
            foot = project_point_to_plane(p, self.win._reduction.plane(spec["plane"]))
            return p, foot
        if op == "distance_point_line":
            p = self.win._reduction.point(spec["point"])
            foot = project_point_to_line(p, self.win._reduction.line(spec["line"]))
            return p, foot
        return None

    def _add_measure_segment(self, name: str, p0, p1, *, color: str, diameter: float) -> None:
        seg = to_view_points(self.win._view_frame, np.stack([p0, p1], axis=0))
        if float(np.linalg.norm(seg[1] - seg[0])) < 1e-9:
            return
        mesh = _line_tube_mesh(seg[0], seg[1], diameter)
        self.win.plotter.add_mesh(
            mesh,
            name=name,
            color=color,
            reset_camera=False,
            pickable=False,
            render=False,
        )
        self._reduction_measure_actor_names.append(name)

    def _refresh_measure_overlays(self, *, render: bool = True) -> None:
        if self.win.plotter is None:
            return
        self._clear_measure_overlays()
        diam = float(self.win._reduction.display_default_mm.get("line_diameter", 1.0))
        for spec in self.win._reduction.measures:
            try:
                ends = self._measure_segment_survey(spec)
            except (KeyError, ValueError, TypeError):
                continue
            if ends is None:
                continue
            self._add_measure_segment(
                f"rd_meas_{spec['id']}", ends[0], ends[1], color=RD_MEASURE, diameter=diam
            )
        live = self._measure_live_spec()
        if live is not None:
            try:
                ends = self._measure_segment_survey(live)
            except (KeyError, ValueError, TypeError):
                ends = None
            if ends is not None:
                self._add_measure_segment(
                    "rd_meas_live", ends[0], ends[1], color="#2ecc71", diameter=diam * 1.2
                )
        if render:
            self.win.plotter.render()

    def _reduction_try_bind_face(self, alias: str, spec: dict):
        """Resolve a recipe face from in-memory Groups, or None to use disk."""
        if not isinstance(spec, dict):
            raise UserError(f"faces.{alias}: expected object, got {type(spec).__name__}")
        src = spec.get("from", "group")
        if src != "group":
            raise UserError(f"faces.{alias}: unsupported from={src!r}")
        name = spec.get("name")
        group_id = spec.get("group_id")
        if name is not None and group_id is not None:
            raise UserError(f"faces.{alias}: provide name or group_id, not both")
        if name is None and group_id is None:
            raise UserError(f"faces.{alias}: need name or group_id")
        g = None
        if name is not None:
            matches = [x for x in self.win.groups if str(x["name"]) == str(name)]
            if len(matches) > 1:
                raise UserError(f"faces.{alias}: multiple groups named {name!r}")
            if len(matches) == 1:
                g = matches[0]
        else:
            g = self.win._get_group(int(group_id))
        if g is None or not g.get("fit"):
            return None

        kind = str(spec.get("kind", "plane")).lower()
        if kind in ("", "face"):
            kind = "plane"
        quality_keys = (
            "status",
            "mad_sigma_mm",
            "threshold_mm",
            "n_points",
            "bimodal",
            "reasons",
        )
        anchor = self._reduction_anchor_for_group(g)

        if kind == "plane":
            plane_index = int(spec.get("plane_index", 0))
            planes = g["fit"].get("planes") or []
            p = next(
                (x for x in planes if int(x.get("plane_index", 0)) == plane_index),
                None,
            )
            if p is None:
                raise KeyError(
                    f"faces.{alias}: no plane_index={plane_index} on {g['name']}"
                )
            plane = plane_from_json(p)
            record = scanned_plane_record(
                plane,
                group_id=int(g["id"]),
                group_name=str(g["name"]),
                plane_index=plane_index,
                quality={k: p.get(k) for k in quality_keys if p.get(k) is not None},
            )
            return plane, record, anchor

        if kind == "cylinder":
            cylinder_index = int(spec.get("cylinder_index", 0))
            cylinders = g["fit"].get("cylinders") or []
            c = next(
                (
                    x
                    for x in cylinders
                    if int(x.get("cylinder_index", 0)) == cylinder_index
                ),
                None,
            )
            if c is None:
                raise KeyError(
                    f"faces.{alias}: no cylinder_index={cylinder_index} on {g['name']}"
                )
            cyl = cylinder_from_json(c)
            if "diameter_mm" in spec:
                from cloudet.core.cylinder import Cylinder

                cyl = Cylinder(
                    point=cyl.point,
                    direction=cyl.direction,
                    diameter_mm=float(spec["diameter_mm"]),
                    diameter_fixed=bool(spec.get("diameter_fixed", True)),
                )
            line = Line(point=cyl.point, direction=cyl.direction)
            record = scanned_cylinder_line_record(
                cyl,
                group_id=int(g["id"]),
                group_name=str(g["name"]),
                cylinder_index=cylinder_index,
                quality={k: c.get(k) for k in quality_keys if c.get(k) is not None},
            )
            return "line", line, record, np.asarray(cyl.point, dtype=np.float64)

        if kind == "circle":
            circle_index = int(spec.get("circle_index", 0))
            circles = g["fit"].get("circles") or []
            c = next(
                (x for x in circles if int(x.get("circle_index", 0)) == circle_index),
                None,
            )
            if c is None:
                raise KeyError(
                    f"faces.{alias}: no circle_index={circle_index} on {g['name']}"
                )
            cir = circle_from_json(c)
            if "diameter_mm" in spec:
                from cloudet.core.circle import Circle

                cir = Circle(
                    center=cir.center,
                    normal=cir.normal,
                    diameter_mm=float(spec["diameter_mm"]),
                    diameter_fixed=bool(spec.get("diameter_fixed", True)),
                )
            record = scanned_circle_point_record(
                cir,
                group_id=int(g["id"]),
                group_name=str(g["name"]),
                circle_index=circle_index,
                quality={k: c.get(k) for k in quality_keys if c.get(k) is not None},
            )
            return (
                "point",
                np.asarray(cir.center, dtype=np.float64),
                record,
                np.asarray(cir.center, dtype=np.float64),
            )

        raise UserError(
            f"faces.{alias}: unsupported kind={kind!r} (use plane, cylinder, or circle)"
        )

    # ------------------------------------------------------------------
    # one reduction session per scan
    # ------------------------------------------------------------------

    def _reduction_fingerprint(self, session=None) -> str:
        session = session or self.win._reduction
        if not session.ids():
            return ""
        try:
            recipe = session.to_recipe()
        except ValueError:  # nothing bound to scanned faces: no recipe can be written
            return json.dumps(sorted(session.ids()))
        return json.dumps(recipe, sort_keys=True, default=str)

    def _reduction_enter_scan(self, key) -> str:
        """Show the reduction steps of ``key`` (phase, scan) in the open folder.

        The session left there on the last visit comes back as it was (saved
        or not); a first visit reads ``recipe.json``. Returns a status note.
        """
        if self._reduction_key is not None and self._reduction_key != key:
            self._reduction_sessions[self._reduction_key] = (
                self.win._reduction, self._reduction_saved_fp, self._reduction_folder,
            )
        kept = self._reduction_sessions.pop(key, None)
        self._reduction_key = key
        if kept is not None:
            self.win._reduction, self._reduction_saved_fp, self._reduction_folder = kept
            self._reduction_refresh_view()
            self.win.frame_panel._reduction_restore_frame_combos()
            return ""
        self.win._reduction = ReductionSession()
        self._reduction_folder = self.win.project_dir
        note = ""
        recipe = self.win.project_dir / "recipe.json"
        if recipe.is_file():
            try:
                n_ent = self._reduction_load_recipe_path(recipe, confirm=False)
                note = f", recipe.json ({n_ent} entities)"
            except Exception as e:
                report_exception(e, "reading recipe.json")
                note = f", recipe.json skipped ({e})"
        self._reduction_refresh_view()
        self._reduction_saved_fp = self._reduction_fingerprint()
        return note

    def _reduction_forget_sessions(self) -> None:
        """A new project: no session of the old one is kept."""
        self._reduction_sessions = {}
        self._reduction_key = None

    def _reduction_unsaved(self) -> list:
        """(key, session, folder) of every scan whose steps differ from its recipe.json."""
        out = []
        if self._reduction_key is not None and self._reduction_fingerprint() != self._reduction_saved_fp:
            out.append((self._reduction_key, self.win._reduction, self._reduction_folder))
        for key, (session, saved_fp, folder) in self._reduction_sessions.items():
            if self._reduction_fingerprint(session) != saved_fp:
                out.append((key, session, folder))
        return out

    def _reduction_save_unsaved(self) -> None:
        """Write the unsaved sessions to their scans' ``recipe.json``."""
        self.win.frame_panel._reduction_capture_frame_spec()
        for key, session, folder in self._reduction_unsaved():
            write_recipe_json(Path(folder) / "recipe.json", session.to_recipe())
            fp = self._reduction_fingerprint(session)
            if key == self._reduction_key:
                self._reduction_saved_fp = fp
            else:
                self._reduction_sessions[key] = (session, fp, folder)

    def _reduction_load_recipe_path(self, path: str | Path, *, confirm: bool = True) -> int:
        path = Path(path)
        if confirm and self.win._reduction.ids():
            answer = QMessageBox.question(
                self.win,
                "Load recipe?",
                "This replaces the current reduction session.\n\n"
                f"Load:\n{path}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return 0
        recipe = load_recipe(path)
        self.win._reduction.apply_recipe(
            recipe,
            project_dir=self.win.project_dir,
            bind_face=self._reduction_try_bind_face,
        )
        if self.win._view_frame is not None:
            self.win.frame_panel._set_view_frame(None, reset_camera=False)
        self._reduction_refresh_view()
        self.win.frame_panel._reduction_restore_frame_combos()
        return len(self.win._reduction.ids())

    def _reduction_load_recipe(self):
        path, _ = QFileDialog.getOpenFileName(
            self.win,
            "Load reduction recipe",
            str(self.win.project_dir / "recipe.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        n = self._reduction_load_recipe_path(path, confirm=True)
        if n:
            if self.win.reduction_dock is not None:
                self.win.reduction_dock.raise_()
            self.win._status(f"loaded recipe → {path}  ({n} entities)")

    def _reduction_save_recipe(self):
        if not self.win._reduction.bound_faces:
            raise UserError("nothing to save: import a scanned face first (Import)")
        self.win.frame_panel._reduction_capture_frame_spec()
        recipe = self.win._reduction.to_recipe()
        path, _ = QFileDialog.getSaveFileName(
            self.win,
            "Save reduction recipe",
            str(self.win.project_dir / "recipe.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        write_recipe_json(path, recipe)
        if self._reduction_folder is not None and Path(path).resolve() == (Path(self._reduction_folder) / "recipe.json").resolve():
            self._reduction_saved_fp = self._reduction_fingerprint()
        self.win._status(f"saved recipe → {path}")

    def _reduction_export_geometry(self):
        if not self.win._reduction.bound_faces:
            raise UserError("nothing to export: import a scanned face first (Import)")
        self.win.frame_panel._reduction_capture_frame_spec()
        want_aligned = bool(
            self.rd_export_frame_cb and self.rd_export_frame_cb.isChecked()
        )
        aligned_frame = self.win._reduction.rigid_frame() if want_aligned else None
        result = export_reduction_result(
            self.win._reduction,
            source_project=str(self.win.project_dir.resolve()),
            aligned_frame=aligned_frame,
        )
        path, _ = QFileDialog.getSaveFileName(
            self.win,
            "Export geometry.json",
            str(self.win.project_dir / "geometry.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        write_geometry_json(path, result)
        summary_path = geometry_summary_path(path)
        write_geometry_summary_json(summary_path, result)
        # Also write recipe beside it for reproducibility.
        recipe_path = Path(path).with_name(
            Path(path).stem + "_recipe.json"
            if Path(path).name == "geometry.json"
            else Path(path).stem + ".recipe.json"
        )
        self.win.frame_panel._reduction_capture_frame_spec()
        write_recipe_json(recipe_path, self.win._reduction.to_recipe())
        if want_aligned and result.aligned is not None:
            frame_note = ", survey + aligned"
        elif want_aligned:
            frame_note = ", survey (set FRAME axis and origin for aligned)"
        else:
            frame_note = ", survey only"
        self.win._status(
            f"exported {path} + {summary_path.name}  "
            f"({len(result.planes)} planes, "
            f"{len(result.lines)} lines, {len(result.points)} points{frame_note})"
        )

    def _refresh_reduction_tree(self):
        if self.win.rd_tree is None:
            return
        prev_tree = set(self._reduction_tree_selected_ids())
        prev_sel = set(self._reduction_selected_ids())
        self.win.rd_tree.blockSignals(True)
        _reset_tree_widget(self.win.rd_tree)
        bold = QFont()
        bold.setBold(True)
        for eid in self.win._reduction.ids():
            kind = self.win._reduction.kind_of(eid)
            rec = self.win._reduction.record_of(eid)
            type_label = RD_KIND_LABEL.get(kind, kind)
            size_txt = f"{self.win._reduction.overlay_mm(eid):g}"
            item = QTreeWidgetItem([eid, type_label, size_txt, self._reduction_detail_text(eid)])
            item.setData(0, Qt.UserRole, eid)
            item.setFlags(
                item.flags()
                | Qt.ItemIsUserCheckable
                | Qt.ItemIsEnabled
                | Qt.ItemIsEditable
                | Qt.ItemIsSelectable
            )
            item.setCheckState(
                0,
                Qt.Checked if self.win._reduction.visible.get(eid, True) else Qt.Unchecked,
            )
            # Type column colour hint.
            if kind == "plane":
                tint = QColor(RD_PLANE_SCANNED if rec.get("provenance") == "scanned" else RD_PLANE_OFFSET)
            elif kind == "line":
                tint = QColor(RD_AXIS)
            else:
                tint = QColor(RD_POINT)
            item.setForeground(1, tint)
            if eid in prev_sel:
                item.setFont(0, bold)
                item.setFont(1, bold)
                item.setFont(2, bold)
                item.setFont(3, bold)
                for col in range(4):
                    item.setBackground(col, QColor("#e8f0fe"))
            self.win.rd_tree.addTopLevelItem(item)
            if eid in prev_tree:
                item.setSelected(True)
        muted = QColor("#8b919a")
        italic = QFont()
        italic.setItalic(True)
        for eid in self._reduction_aligned_entity_ids():
            label = ALIGNED_LABELS.get(eid, eid)
            kind_tag = "origin" if is_aligned_origin_id(eid) else (
                "axis" if is_aligned_axis_id(eid) else "plane"
            )
            item = QTreeWidgetItem([label, kind_tag, "—", "FRAME triad"])
            item.setData(0, Qt.UserRole, eid)
            item.setFlags(
                Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
            )
            item.setCheckState(
                0,
                Qt.Checked if self.win._reduction.visible.get(eid, True) else Qt.Unchecked,
            )
            item.setForeground(0, muted)
            item.setForeground(1, QColor(RD_ALIGNED.get(eid, RD_AXIS)))
            item.setForeground(2, muted)
            item.setForeground(3, muted)
            for col in range(4):
                item.setFont(col, italic)
            if eid in prev_sel:
                for col in range(4):
                    item.setBackground(col, QColor("#e8f0fe"))
            self.win.rd_tree.addTopLevelItem(item)
            if eid in prev_tree:
                item.setSelected(True)
        self.win.rd_tree.blockSignals(False)
        self.win.rd_tree.resizeColumnToContents(0)
        self.win.rd_tree.resizeColumnToContents(1)
        self._reduction_update_selection_label()
        self._sync_reduction_entity_actions()

    def _on_reduction_item_changed(self, item: QTreeWidgetItem, column: int):
        eid = item.data(0, Qt.UserRole)
        if not eid:
            return
        eid = str(eid)
        if column == 2:
            if eid not in self.win._reduction.ids():
                return
            raw = item.text(2).strip().replace("mm", "")
            try:
                size = float(raw)
            except ValueError:
                self.win.rd_tree.blockSignals(True)
                item.setText(2, f"{self.win._reduction.overlay_mm(eid):g}")
                self.win.rd_tree.blockSignals(False)
                self.win._status("size must be a number (mm)")
                return
            if size <= 0:
                self.win.rd_tree.blockSignals(True)
                item.setText(2, f"{self.win._reduction.overlay_mm(eid):g}")
                self.win.rd_tree.blockSignals(False)
                return
            self.win._reduction.set_overlay_mm(eid, size)
            self._reduction_sync_size_controls_from_selection()
            self._refresh_reduction_entity_overlays([eid])
            return
        if column in (1, 3):
            self.win.rd_tree.blockSignals(True)
            if is_aligned_id(eid):
                if is_aligned_origin_id(eid):
                    item.setText(1, "origin")
                elif is_aligned_axis_id(eid):
                    item.setText(1, "axis")
                else:
                    item.setText(1, "plane")
                item.setText(3, "FRAME triad")
            elif eid in self.win._reduction.ids():
                kind = self.win._reduction.kind_of(eid)
                if column == 1:
                    item.setText(1, RD_KIND_LABEL.get(kind, kind))
                else:
                    item.setText(3, self._reduction_detail_text(eid))
            self.win.rd_tree.blockSignals(False)
            return
        if column != 0:
            return
        vis = item.checkState(0) == Qt.Checked
        was_vis = self.win._reduction.visible.get(eid, True)
        if is_aligned_id(eid):
            self.win._reduction.visible[eid] = vis
            if vis != was_vis:
                self._apply_reduction_entity_visibility(eid, vis)
            return
        if eid in self.win._reduction.ids():
            self.win._reduction.visible[eid] = vis
        new_id = item.text(0).strip()
        if new_id != eid:
            try:
                self.win._reduction.rename(eid, new_id)
            except (KeyError, ValueError) as e:
                self.win.rd_tree.blockSignals(True)
                item.setText(0, eid)
                self.win.rd_tree.blockSignals(False)
                self.win._status(str(e))
                return
            item.setData(0, Qt.UserRole, new_id)
            self._reduction_refresh_operand_combos(rename=(eid, new_id))
            self.win._status(f"renamed {eid!r} → {new_id!r}")
            self._refresh_reduction_actors()
            return
        if vis != was_vis:
            self._apply_reduction_entity_visibility(eid, vis)

    def _sync_reduction_entity_actions(self):
        if self.rd_delete_btn is None:
            return
        real = [
            eid
            for eid in self._reduction_tree_selected_ids()
            if eid in self.win._reduction.ids()
        ]
        self.rd_delete_btn.setEnabled(bool(real))
        if self.rd_reset_size_btn is not None:
            has_size = bool(
                self._reduction_size_targets("plane")
                or self._reduction_size_targets("line")
                or self._reduction_size_targets("point")
            )
            self.rd_reset_size_btn.setEnabled(has_size)
        self._reduction_sync_size_controls_from_selection()
        self._reduction_sync_operation_from_selection()
        self._refresh_reduction_entity_overlays(self._reduction_overlay_ids())

    def _reduction_size_spin(self, kind: str) -> QDoubleSpinBox | None:
        return {
            "plane": self.rd_patch_spin,
            "line": self.rd_axis_spin,
            "line_diameter": self.rd_axis_diam_spin,
            "point": self.rd_point_spin,
        }.get(kind)

    def _reduction_size_targets(self, kind: str) -> list[str]:
        """Entities the DISPLAY slider should edit for ``kind`` (plane/line/point)."""
        def take(ids: list[str]) -> list[str]:
            return [
                eid
                for eid in ids
                if eid in self.win._reduction.ids() and self.win._reduction.kind_of(eid) == kind
            ]

        tree = take(self._reduction_tree_selected_ids())
        if tree:
            return tree
        return take(self._reduction_selected_ids())

    def _reduction_apply_overlay_size(self, kind: str, size_mm: float) -> list[str]:
        size_mm = float(size_mm)
        entity_kind = "line" if kind == "line_diameter" else kind
        targets = self._reduction_size_targets(entity_kind)
        if targets:
            for eid in targets:
                if kind == "line_diameter":
                    self.win._reduction.set_overlay_width_mm(eid, size_mm)
                else:
                    self.win._reduction.set_overlay_mm(eid, size_mm)
            if kind != "line_diameter":
                self._reduction_update_tree_size_cells(targets)
            return targets
        self.win._reduction.display_default_mm[kind] = size_mm
        if kind == "line_diameter":
            return [
                eid
                for eid in self.win._reduction.ids()
                if self.win._reduction.kind_of(eid) == "line"
                and eid not in self.win._reduction.display_width_mm
            ]
        affected = [
            eid
            for eid in self.win._reduction.ids()
            if self.win._reduction.kind_of(eid) == kind
            and eid not in self.win._reduction.display_mm
        ]
        self._reduction_update_tree_size_cells(affected)
        return affected

    def _reduction_reset_selected_overlay(self):
        ids = self._reduction_size_targets("plane")
        ids += [e for e in self._reduction_size_targets("line") if e not in ids]
        ids += [e for e in self._reduction_size_targets("point") if e not in ids]
        if not ids:
            ids = self._reduction_tree_selected_ids()
        for eid in ids:
            self.win._reduction.clear_overlay_mm(eid)
            self.win._reduction.clear_overlay_width_mm(eid)
        self._reduction_update_tree_size_cells(ids)
        self._reduction_sync_size_controls_from_selection()
        self._refresh_reduction_entity_overlays(ids)
        if ids:
            self.win._status("reset overlay size for " + ", ".join(ids))

    def _reduction_update_tree_size_cells(self, eids: list[str] | None = None):
        if self.win.rd_tree is None:
            return
        want = None if eids is None else set(eids)
        self.win.rd_tree.blockSignals(True)
        for i in range(self.win.rd_tree.topLevelItemCount()):
            item = self.win.rd_tree.topLevelItem(i)
            eid = item.data(0, Qt.UserRole)
            if not eid or (want is not None and str(eid) not in want):
                continue
            if str(eid) in self.win._reduction.ids():
                item.setText(2, f"{self.win._reduction.overlay_mm(str(eid)):g}")
        self.win.rd_tree.blockSignals(False)

    def _reduction_sync_size_controls_from_selection(self):
        if self.rd_patch_spin is None:
            return
        by_kind = {
            "plane": self._reduction_size_targets("plane"),
            "line": self._reduction_size_targets("line"),
            "point": self._reduction_size_targets("point"),
        }
        by_kind["line_diameter"] = by_kind["line"]
        labels = {
            "plane": "Plane",
            "line": "Axis ±",
            "line_diameter": "Axis ⌀",
            "point": "Point",
        }
        self._rd_size_loading = True
        try:
            for kind, eids in by_kind.items():
                spin = self._reduction_size_spin(kind)
                lbl = (self.rd_size_lbl or {}).get(kind)
                if not eids:
                    key = kind
                    fallback = 1.0 if kind == "line_diameter" else 200.0
                    val = float(self.win._reduction.display_default_mm.get(key, fallback))
                    if spin is not None:
                        spin.setValue(val)
                    if lbl is not None:
                        lbl.setText(f"{labels[kind]}  (default)")
                    continue
                if kind == "line_diameter":
                    sizes = [self.win._reduction.overlay_width_mm(e) for e in eids]
                else:
                    sizes = [self.win._reduction.overlay_mm(e) for e in eids]
                if spin is not None and len(set(round(s, 4) for s in sizes)) == 1:
                    spin.setValue(sizes[0])
                if lbl is not None:
                    if len(eids) == 1:
                        lbl.setText(f"{labels[kind]}  ·  {eids[0]}")
                    else:
                        lbl.setText(f"{labels[kind]}  ·  {len(eids)} selected")
        finally:
            self._rd_size_loading = False
        if self.rd_size_hint is not None:
            if any(by_kind[k] for k in ("plane", "line", "point")):
                self.rd_size_hint.setText(
                    "Sliders change the selected entity. Reset selected restores the default."
                )
            else:
                self.rd_size_hint.setText(
                    "No entity selected — sliders set the default size."
                )

    def _reduction_tree_selected_ids(self) -> list[str]:
        ids: list[str] = []
        if self.win.rd_tree is None:
            return ids
        for item in self.win.rd_tree.selectedItems():
            eid = item.data(0, Qt.UserRole)
            if eid and str(eid) not in ids:
                ids.append(str(eid))
        return ids

    def _reduction_aligned_entity_ids(self) -> list[str]:
        """FRAME triad ids shown as virtual ENTITIES rows."""
        available = self.win._reduction.available_aligned_ids()
        return [eid for eid in ALIGNED_ENTITY_IDS if eid in available]

    def _reduction_aligned_axis_ids(self) -> list[str]:
        return [
            eid
            for eid in self._reduction_aligned_entity_ids()
            if is_aligned_axis_id(eid)
        ]

    def _reduction_overlay_ids(self) -> list[str]:
        return list(self.win._reduction.ids()) + self._reduction_aligned_entity_ids()

    def _reduction_has_overlay(self, eid: str) -> bool:
        return eid in self.win._reduction.ids() or eid in self._reduction_aligned_entity_ids()

    def _reduction_overlay_selected_ids(self) -> set[str]:
        return set(self._reduction_selected_ids()) | set(
            self._reduction_tree_selected_ids()
        )

    def _reduction_delete_selected(self):
        ids = self._reduction_tree_selected_ids()
        if not ids:
            raise UserError("select an entity in the list to delete")
        real = [eid for eid in ids if eid in self.win._reduction.ids()]
        if not real:
            raise UserError("aligned entities cannot be renamed or deleted")
        removed: list[str] = []
        for eid in real:
            removed.extend(self.win._reduction.remove(eid))
        # Unique, keep order
        seen: set[str] = set()
        ordered = []
        for eid in removed:
            if eid not in seen:
                seen.add(eid)
                ordered.append(eid)
        self._refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self._clear_reduction_preview()
        self._refresh_reduction_actors()
        if ordered:
            self.win._status("deleted " + ", ".join(ordered))

    def _reduction_detail_text(self, eid: str) -> str:
        rec = self.win._reduction.record_of(eid)
        kind = self.win._reduction.kind_of(eid)
        if self.win._view_frame is not None:
            rec = transform_record(kind, rec, self.win._view_frame)
        if kind == "plane" and "distance_mm" in rec:
            return f"offset {rec['distance_mm']:g} mm"
        if kind == "line":
            d = rec.get("direction") or [0, 0, 0]
            return f"dir ({d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f})"
        if kind == "point":
            xyz = rec.get("xyz") or [0, 0, 0]
            return f"({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) mm"
        return str(rec.get("provenance", ""))

    def _reduction_actor_name(self, entity_id: str) -> str:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in entity_id)
        return f"rd_{safe}"

    def _clear_reduction_actors(self):
        for name in self._reduction_actor_names:
            self.win.plotter.remove_actor(name, render=False)
        self._reduction_actor_names = []

    def _reduction_label_position(self, eid: str) -> np.ndarray:
        if is_aligned_axis_id(eid):
            line = self.win._reduction.line(eid)
            return axis_arrow_points(line, self.win._reduction.overlay_mm(eid))[1]
        if is_aligned_origin_id(eid):
            return self.win._reduction.point(eid)
        if is_aligned_plane_id(eid):
            plane = self.win._reduction.plane(eid)
            origin = self.win._reduction.point(ALIGNED_ORIGIN_ID)
            size = self.win._reduction.overlay_mm(eid)
            return origin + plane.normal * (size * 0.08)
        kind = self.win._reduction.kind_of(eid)
        anchor = self.win._reduction.anchors.get(eid)
        size = self.win._reduction.overlay_mm(eid)
        if kind == "plane":
            plane = self.win._reduction.plane(eid)
            center = anchor if anchor is not None else -plane.d * plane.normal
            center = center - plane.signed_distances(center.reshape(1, 3))[0] * plane.normal
            return center + plane.normal * (size * 0.08)
        if kind == "line":
            line = self.win._reduction.line(eid)
            seg = line_segment_points(line, half_length_mm=size, center=anchor)
            return 0.5 * (seg[0] + seg[1])
        return self.win._reduction.point(eid)

    def _reduction_point_radius_mm(self, eid: str | None = None) -> float:
        if eid is not None and eid in self.win._reduction.ids():
            return max(self.win._reduction.overlay_mm(eid), 0.5)
        return max(float(self.win._reduction.display_default_mm.get("point", 4.0)), 0.5)

    def _reduction_entity_actor_names(self, eid: str) -> list[str]:
        name = self._reduction_actor_name(eid)
        want = {
            name,
            f"{name}_e",
            f"{name}_n",
            f"{name}_ring",
            f"{name}_cap0",
            f"{name}_cap1",
            f"{name}_tip",
        }
        return [n for n in self._reduction_actor_names if n in want]

    def _remove_reduction_entity_overlay(self, eid: str) -> None:
        names = self._reduction_entity_actor_names(eid)
        for n in names:
            self.win.plotter.remove_actor(n, render=False)
        drop = set(names)
        self._reduction_actor_names = [n for n in self._reduction_actor_names if n not in drop]

    def _add_aligned_axis_overlay(self, eid: str, *, selected: bool) -> None:
        """RGB arrow from FRAME origin along the view +X/+Y/+Z direction."""
        line = self.win._reduction.line(eid)
        length = max(self.win._reduction.overlay_mm(eid), 1.0)
        origin, tip = axis_arrow_points(line, length)
        origin_v = to_view_point(self.win._view_frame, origin)
        tip_v = to_view_point(self.win._view_frame, tip)
        d = tip_v - origin_v
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return
        d = d / n
        tip_len = max(0.16 * n, 8.0)
        if tip_len > 0.4 * n:
            tip_len = 0.4 * n
        shaft_end = tip_v - tip_len * d
        diam = self.win._reduction.overlay_width_mm(eid)
        if selected:
            diam *= 1.35
        color = RD_ALIGNED.get(eid, RD_AXIS)
        name = self._reduction_actor_name(eid)
        self.win.plotter.add_mesh(
            _line_tube_mesh(origin_v, shaft_end, diam),
            name=name,
            color=color,
            reset_camera=False,
            pickable=False,
            render=False,
        )
        self._reduction_actor_names.append(name)
        cone = pv.Cone(
            center=(tip_v - 0.5 * tip_len * d).tolist(),
            direction=d.tolist(),
            height=float(tip_len),
            radius=max(1.1 * diam, 0.4),
            resolution=16,
        )
        tname = name + "_tip"
        self.win.plotter.add_mesh(
            cone,
            name=tname,
            color=color,
            reset_camera=False,
            pickable=False,
            render=False,
        )
        self._reduction_actor_names.append(tname)
        if selected:
            cap = pv.Sphere(
                radius=max(0.7 * diam, 0.5),
                center=tip_v.tolist(),
            )
            cname = name + "_cap0"
            self.win.plotter.add_mesh(
                cap,
                name=cname,
                color=RD_SELECTED_RING,
                reset_camera=False,
                pickable=False,
                render=False,
            )
            self._reduction_actor_names.append(cname)

    def _add_aligned_origin_overlay(self, eid: str, *, selected: bool) -> None:
        pt = to_view_point(self.win._view_frame, self.win._reduction.point(eid))
        r = max(self.win._reduction.overlay_mm(eid), 6.0)
        if selected:
            r *= 1.4
        name = self._reduction_actor_name(eid)
        mesh = pv.Sphere(radius=r, center=pt.tolist())
        self.win.plotter.add_mesh(
            mesh,
            name=name,
            color=RD_ALIGNED.get(eid, RD_POINT),
            reset_camera=False,
            pickable=False,
            render=False,
        )
        self._reduction_actor_names.append(name)
        if selected:
            ring = pv.Sphere(radius=r * 1.35, center=pt.tolist())
            rname = name + "_ring"
            self.win.plotter.add_mesh(
                ring,
                name=rname,
                style="wireframe",
                color=RD_SELECTED_RING,
                line_width=2,
                reset_camera=False,
                pickable=False,
                render=False,
            )
            self._reduction_actor_names.append(rname)

    def _add_aligned_plane_overlay(self, eid: str, *, selected: bool) -> None:
        plane = self.win._reduction.plane(eid)
        origin = self.win._reduction.point(ALIGNED_ORIGIN_ID)
        size = max(self.win._reduction.overlay_mm(eid), 1.0)
        corners_s = plane_patch_corners(plane, center=origin, size_mm=size)
        corners = to_view_points(self.win._view_frame, corners_s)
        faces = np.array([3, 0, 1, 2, 3, 0, 2, 3], dtype=np.int64)
        mesh = pv.PolyData(corners, faces=faces)
        color = RD_ALIGNED.get(eid, RD_PLANE_OFFSET)
        opacity = 0.40 if selected else 0.22
        lw = 4 if selected else 2
        name = self._reduction_actor_name(eid)
        self.win.plotter.add_mesh(
            mesh,
            name=name,
            color=color,
            opacity=opacity,
            reset_camera=False,
            pickable=False,
            render=False,
        )
        edge_name = name + "_e"
        edge_color = RD_SELECTED_RING if selected else color
        self.win.plotter.add_mesh(
            mesh,
            name=edge_name,
            style="wireframe",
            color=edge_color,
            line_width=lw,
            reset_camera=False,
            pickable=False,
            render=False,
        )
        self._reduction_actor_names.extend([name, edge_name])

    def _add_reduction_entity_overlay(self, eid: str, *, selected: bool) -> None:
        if is_aligned_id(eid):
            try:
                if is_aligned_axis_id(eid):
                    self._add_aligned_axis_overlay(eid, selected=selected)
                elif is_aligned_plane_id(eid):
                    self._add_aligned_plane_overlay(eid, selected=selected)
                else:
                    self._add_aligned_origin_overlay(eid, selected=selected)
            except Exception as e:
                report_exception(e, "aligned overlay")
            return
        kind = self.win._reduction.kind_of(eid)
        name = self._reduction_actor_name(eid)
        anchor = self.win._reduction.anchors.get(eid)
        size = self.win._reduction.overlay_mm(eid)
        try:
            if kind == "plane":
                plane = self.win._reduction.plane(eid)
                corners_s = plane_patch_corners(
                    plane, center=anchor, size_mm=size
                )
                corners = to_view_points(self.win._view_frame, corners_s)
                faces = np.array([3, 0, 1, 2, 3, 0, 2, 3], dtype=np.int64)
                mesh = pv.PolyData(corners, faces=faces)
                rec = self.win._reduction.record_of(eid)
                color = (
                    RD_PLANE_SCANNED
                    if rec.get("provenance") == "scanned"
                    else RD_PLANE_OFFSET
                )
                opacity = 0.55 if selected else 0.35
                lw = 4 if selected else 2
                self.win.plotter.add_mesh(
                    mesh,
                    name=name,
                    color=color,
                    opacity=opacity,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
                edge_name = name + "_e"
                edge_color = RD_SELECTED_RING if selected else color
                self.win.plotter.add_mesh(
                    mesh,
                    name=edge_name,
                    style="wireframe",
                    color=edge_color,
                    line_width=lw,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
                self._reduction_actor_names.extend([name, edge_name])
                center = corners.mean(axis=0)
                tip = to_view_point(self.win._view_frame, 
                    corners_s.mean(axis=0) + plane.normal * (size * 0.2)
                )
                nar = pv.Line(center, tip)
                nname = name + "_n"
                self.win.plotter.add_mesh(
                    nar,
                    name=nname,
                    color=RD_NORMAL if not selected else "#ffffff",
                    line_width=3 if selected else 2,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
                self._reduction_actor_names.append(nname)
            elif kind == "line":
                line = self.win._reduction.line(eid)
                seg = line_segment_points(
                    line, half_length_mm=size, center=anchor
                )
                seg = to_view_points(self.win._view_frame, seg)
                diam = self.win._reduction.overlay_width_mm(eid)
                if selected:
                    diam *= 1.25
                mesh = _line_tube_mesh(seg[0], seg[1], diam)
                self.win.plotter.add_mesh(
                    mesh,
                    name=name,
                    color=RD_AXIS,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
                self._reduction_actor_names.append(name)
                if selected:
                    cap_r = max(0.5 * self.win._reduction.overlay_width_mm(eid) * 1.6, 0.4)
                    for i, pt in enumerate(seg):
                        cap = pv.Sphere(
                            radius=cap_r, center=pt.tolist()
                        )
                        cname = f"{name}_cap{i}"
                        self.win.plotter.add_mesh(
                            cap,
                            name=cname,
                            color=RD_SELECTED_RING,
                            reset_camera=False,
                            pickable=False,
                            render=False,
                        )
                        self._reduction_actor_names.append(cname)
            elif kind == "point":
                pt = to_view_point(self.win._view_frame, self.win._reduction.point(eid))
                r = size * (1.4 if selected else 1.0)
                mesh = pv.Sphere(radius=r, center=pt.tolist())
                self.win.plotter.add_mesh(
                    mesh,
                    name=name,
                    color=RD_POINT,
                    reset_camera=False,
                    pickable=False,
                    render=False,
                )
                self._reduction_actor_names.append(name)
                if selected:
                    ring = pv.Sphere(radius=r * 1.35, center=pt.tolist())
                    rname = name + "_ring"
                    self.win.plotter.add_mesh(
                        ring,
                        name=rname,
                        style="wireframe",
                        color=RD_SELECTED_RING,
                        line_width=2,
                        reset_camera=False,
                        pickable=False,
                        render=False,
                    )
                    self._reduction_actor_names.append(rname)
        except Exception as e:
            report_exception(e, "reduction overlay")

    def _refresh_reduction_entity_overlays(
        self, eids: list[str], *, render: bool = True
    ) -> None:
        """Rebuild overlays for ``eids`` only; leave the rest in place."""
        if not eids:
            if render:
                self.win.plotter.render()
            return
        selected = set(self._reduction_overlay_selected_ids())
        for eid in eids:
            self._remove_reduction_entity_overlay(eid)
            if self._reduction_has_overlay(eid) and self.win._reduction.visible.get(eid, True):
                self._add_reduction_entity_overlay(eid, selected=eid in selected)
        self._refresh_reduction_labels(render=False)
        if render:
            self.win.plotter.render()

    def _refresh_reduction_labels(self, *, render: bool = True) -> None:
        self.win.plotter.remove_actor("rd_labels", render=False)
        self._reduction_actor_names = [
            n for n in self._reduction_actor_names if n != "rd_labels"
        ]
        label_pts: list[np.ndarray] = []
        label_text: list[str] = []
        for eid in self._reduction_overlay_ids():
            if not self.win._reduction.visible.get(eid, True):
                continue
            try:
                label_pts.append(self._reduction_label_position(eid))
                label_text.append(ALIGNED_LABELS.get(eid, eid))
            except Exception as e:
                report_exception(e, "reduction label")
        if label_pts:
            pts = to_view_points(self.win._view_frame, np.stack(label_pts, axis=0))
            self.win.plotter.add_point_labels(
                pts,
                label_text,
                name="rd_labels",
                font_size=14,
                point_size=0,
                shape_opacity=0.75,
                fill_shape=True,
                reset_camera=False,
                pickable=False,
                render=False,
            )
            self._reduction_actor_names.append("rd_labels")
        if render:
            self.win.plotter.render()

    def _apply_reduction_entity_visibility(self, eid: str, visible: bool) -> None:
        """Show or hide one overlay without rebuilding the rest."""
        names = self._reduction_entity_actor_names(eid)
        actors = getattr(self.win.plotter, "actors", None) or {}
        if visible and not names:
            selected = eid in self._reduction_overlay_selected_ids()
            self._add_reduction_entity_overlay(eid, selected=selected)
            self._refresh_reduction_labels(render=True)
            return
        for n in names:
            actor = actors.get(n)
            if actor is not None:
                actor.SetVisibility(1 if visible else 0)
        self._refresh_reduction_labels(render=True)

    def _refresh_reduction_actors(self, *, render: bool = True):
        self._clear_reduction_actors()
        selected = self._reduction_overlay_selected_ids()
        for eid in self._reduction_overlay_ids():
            if not self.win._reduction.visible.get(eid, True):
                continue
            self._add_reduction_entity_overlay(eid, selected=eid in selected)
        self._refresh_reduction_labels(render=False)
        self._refresh_measure_overlays(render=False)
        if render:
            self.win.plotter.render()
