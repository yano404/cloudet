"""The per-scan Reduce dock: the OPERATION card, the ENTITIES table, overlay sizes, export, and one
reduction session per scan (the 3D drawing is :mod:`cloudet.ui.reduction_overlays`, the Measure dock
:mod:`cloudet.ui.measure_panel`)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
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
    is_aligned_axis_id,
    is_aligned_id,
    is_aligned_origin_id,
    transform_record,
)
from cloudet.reduction.bind import FaceRefused, bind_fit, face_from_groups, fit_entry, parse_fit_key
from cloudet.reduction import (
    ReductionSession,
    export_reduction_result,
    geometry_summary_path,
    load_recipe,
    preview_construct_step,
    write_geometry_json,
    write_geometry_summary_json,
    write_recipe_json,
)
from cloudet.reduction.ops import (
    GUI_APPLY_LABELS,
    GUI_ID_PREFIX,
    GUI_MENU_ITEMS,
    GUI_PAGE_INDEX,
    REDUCTION_OP_BY_GUI,
    REDUCTION_OPS,
    build_construct_step,
    form_values_from_step,
)
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.constants import (
    RD_ALIGNED,
    RD_AXIS,
    RD_KIND_LABEL,
    RD_PLANE_OFFSET,
    RD_PLANE_SCANNED,
    RD_POINT,
    RD_RECIPE_TO_GUI_OP,
)
from cloudet.ui.plane_labels import (
    circle_id_token,
    circle_label,
    cylinder_id_token,
    cylinder_label,
    plane_id_token,
    plane_label,
)
from cloudet.ui.widgets import UI_STYLE, make_collapsible_card, reset_combo, reset_tree_widget, combo_id
from cloudet.ui.reduction_overlays import ReductionOverlays, aligned_entity_ids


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
    """The Reduce dock and the open scan's reduction session (``win.reduction``)."""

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
    rd_patch_spin = None
    rd_point_spin = None
    rd_selection_label = None
    rd_size_hint = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        self.overlays = ReductionOverlays(win)  # the entities and the preview in the 3D view
        self._rd_offset_sync = False
        self._rd_loading_step = False
        self._rd_form_entity_id: str | None = None

    # Reduction steps of the open scan are self.reduction; those of scans
    # visited earlier wait in _reduction_sessions, keyed (phase, scan id).
    _reduction_sessions: dict = {}  # replaced by a fresh dict per project
    _reduction_key = None
    _reduction_saved_fp = ""
    _reduction_folder = None
    _unreadable_recipes: set = set()  # recipe.json files that could not be read (kept, not overwritten)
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
        self.win.frame_panel.build_frame_card(lay)
        self._build_export_card(lay)
        self.win.across_scans_panel.build_card(lay)  # multi-scan projects only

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
        self.win.frame_panel.fill_frame_yaw_ref()
        self._reduction_on_op_changed()
        self.win.frame_panel.update_frame_controls()

    def _build_operation_card(self, lay: QVBoxLayout) -> None:
        """OPERATION: the operation, its inputs (one page per operation), the mode and Apply."""
        op_card, op_lay = make_collapsible_card("OPERATION", expanded=True)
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
            lambda: self.win.guard(self._reduction_apply, busy=False)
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
        disp_card, disp_lay = make_collapsible_card("DISPLAY", expanded=False)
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
            self.reduction_update_live_preview()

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
            self.reduction_update_live_preview()

        spin.valueChanged.connect(on_spin)
        slider.valueChanged.connect(on_slider)

    def _build_entities_card(self, lay: QVBoxLayout) -> None:
        """ENTITIES: the reduction's entities, Delete and Clear session."""
        tree_card, tree_lay = make_collapsible_card("ENTITIES", expanded=True)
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
            lambda: self.win.guard(self.reduction_delete_selected, busy=False)
        )
        ent_btn_row.addWidget(self.rd_delete_btn)
        clear_btn = QPushButton("Clear session")
        clear_btn.setObjectName("dangerBtn")
        clear_btn.clicked.connect(
            lambda: self.win.guard(self._reduction_clear, busy=False)
        )
        ent_btn_row.addWidget(clear_btn)
        tree_lay.addLayout(ent_btn_row)
        lay.addWidget(tree_card, stretch=1)

    def _build_export_card(self, lay: QVBoxLayout) -> None:
        """EXPORT: aligned-frame option, Load / Save recipe, Export geometry."""
        exp_card, exp_lay = make_collapsible_card("EXPORT", expanded=True)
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
            lambda: self.win.guard(self._reduction_load_recipe, busy=False)
        )
        exp_row.addWidget(load_recipe_btn)
        save_recipe_btn = QPushButton("Save recipe…")
        save_recipe_btn.setObjectName("secondaryBtn")
        save_recipe_btn.clicked.connect(
            lambda: self.win.guard(self._reduction_save_recipe, busy=False)
        )
        exp_row.addWidget(save_recipe_btn)
        save_geom_btn = QPushButton("Export geometry…")
        save_geom_btn.setObjectName("primaryBtn")
        save_geom_btn.clicked.connect(
            lambda: self.win.guard(self._reduction_export_geometry, busy=False)
        )
        exp_row.addWidget(save_geom_btn)
        exp_lay.addLayout(exp_row)
        lay.addWidget(exp_card)

    def _reduction_new_id(self, prefix: str) -> str:
        typed = self.rd_id_edit.text().strip() if self.rd_id_edit is not None else ""
        if typed:
            if typed in self.win.reduction.ids():
                raise UserError(f"id {typed!r} already exists")
            return typed
        return self.win.reduction.unique_id(prefix)

    def reduction_fill_combo(
        self,
        combo: QComboBox,
        *,
        kind: str | None = None,
        keep: str | None = None,
        placeholder: str = "(choose)",
        allowed: set[str] | None = None,
        include_aligned: bool = True,
    ) -> None:
        ids = self.win.reduction.ids(kind=kind) if kind else self.win.reduction.ids()
        if allowed is not None:
            ids = [eid for eid in ids if eid in allowed]
        combo.blockSignals(True)
        reset_combo(combo)
        combo.addItem(placeholder, None)
        if include_aligned and kind in ("line", "plane", "point"):
            extras = self.win.reduction.available_aligned_ids(
                kind=kind, before=None if allowed is None else allowed
            )
            for eid in ALIGNED_ENTITY_IDS:
                if eid not in extras:
                    continue
                combo.addItem(ALIGNED_LABELS.get(eid, eid), eid)
        for eid in ids:
            tag = RD_KIND_LABEL.get(self.win.reduction.kind_of(eid), "")
            combo.addItem(f"{eid}  ({tag})" if tag else eid, eid)
        if keep:
            idx = combo.findData(keep)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def fill_bind_combo(self) -> None:
        """Refill Reduction's "Groups fit" choices with the fitted planes, cylinder axes and circle centres of the open scan."""
        if self.rd_bind_combo is None:
            return
        keep = combo_id(self.rd_bind_combo)
        combo = self.rd_bind_combo
        combo.blockSignals(True)
        reset_combo(combo)
        combo.addItem("(choose a fitted Groups entity)", None)
        for name, n, ks in self._named_faces():  # Measure: the groups over the scans, by name (D64); their
            for k in ks:  # planes p0, p1… as group_plane (f1682aa's G6_p1; D94)
                combo.addItem(f"{name}/p{k}  (over {n} scan{'s' if n != 1 else ''})", f"face:{name}:{k}")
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
        self.fill_bind_combo()
        keep = {
            field.widget: combo_id(getattr(self, field.widget, None))
            for op in REDUCTION_OPS
            for field in op.operands
        }
        keep.update(
            {
                "frame_axis": combo_id(
                    self.win.rd_frame_axis
                ),
                "frame_origin": combo_id(
                    self.win.rd_frame_origin
                ),
                "frame_yaw": combo_id(
                    self.win.rd_frame_yaw_ref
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
                self.reduction_fill_combo(
                    combo, kind=field.kind, keep=keep.get(field.widget), **fill_kw
                )
        if include_frame and self.win.rd_frame_axis is not None:
            self.reduction_fill_combo(
                self.win.rd_frame_axis,
                kind="line",
                keep=keep.get("frame_axis"),
                include_aligned=False,
            )
            self.reduction_fill_combo(
                self.win.rd_frame_origin,
                kind="point",
                keep=keep.get("frame_origin"),
                include_aligned=False,
            )
            if self.win.rd_frame_yaw_ref is not None:
                spec = self.win.reduction.frame_spec or {}
                yaw_kind = "plane" if spec.get("yaw_plane") else "line"
                idx = self.win.rd_frame_yaw_kind.findData(yaw_kind)
                if idx >= 0:
                    self.win.rd_frame_yaw_kind.blockSignals(True)
                    self.win.rd_frame_yaw_kind.setCurrentIndex(idx)
                    self.win.rd_frame_yaw_kind.blockSignals(False)
                self.win.frame_panel.fill_frame_yaw_ref(keep=keep.get("frame_yaw"))
            if rename and self.win.view_frame is not None:
                old, new = rename
                self.win.frame_panel.replace_view_frame(self.win.view_frame.relabel(old, new))
            self.win.frame_panel.sync_frame_align_enabled()
        self.win.measure_panel.refill_operands(rename=rename)

    def _reduction_selected_ids(self) -> list[str]:
        """Operand ids for the current operation (from OPERATION combos) the session still has (a combo
        keeps its choice until it is refilled, also after Clear session or Delete)."""
        op = self._reduction_current_op()
        op_def = REDUCTION_OP_BY_GUI.get(op)
        if op_def is None:
            return []
        known = set(self.win.reduction.ids()) | self.win.reduction.available_aligned_ids()
        ids: list[str] = []
        for field in op_def.operands:
            eid = combo_id(getattr(self, field.widget, None))
            if eid and eid in known:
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
        step = self.win.reduction.construct_step(eid)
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
        allowed = self.win.reduction.operand_ids_before(eid)
        allowed.update(self.win.reduction.available_aligned_ids(before=allowed))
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
        step = self.win.reduction.construct_step(eid)
        if step is None:
            self._reduction_sync_apply_button()
            return
        self._reduction_load_step_into_form(step)
        self._reduction_sync_apply_button()

    def _reduction_read_operand_values(self, op_def) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        for field in op_def.operands:
            combo = getattr(self, field.widget, None)
            out[field.widget] = combo_id(combo)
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
        self.refresh_reduction_actors()
        self.reduction_update_live_preview()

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
        self.refresh_reduction_actors()
        self.reduction_update_live_preview()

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
        self.refresh_reduction_actors()
        self.reduction_update_live_preview()

    def _reduction_on_operand_combo(self, *_args):
        if self._rd_loading_step:
            return
        self._reduction_update_selection_label()
        self._reduction_sync_size_controls_from_selection()
        self.refresh_reduction_actors()
        self.reduction_update_live_preview()

    def _reduction_update_selection_label(self):
        if self.rd_selection_label is None:
            return
        ids = self._reduction_selected_ids()
        if not ids:
            self.rd_selection_label.setText("Operands: (none)")
            return
        parts = []
        for eid in ids:
            kind = self.win.reduction.kind_of(eid)
            name = ALIGNED_LABELS.get(eid, eid)
            tag = RD_KIND_LABEL.get(kind, kind)
            parts.append(f"{name} [{tag}]")
        self.rd_selection_label.setText("Operands: " + ", ".join(parts))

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
            self.reduction_update_live_preview()

    def _reduction_on_offset_slider(self, ticks: int):
        """The ±500 mm slider sets the offset's distance (0.1 mm a tick); the spin box redraws the preview."""
        if self._rd_offset_sync:
            return
        self._rd_offset_sync = True
        try:
            self.rd_offset_spin.setValue(float(ticks) / 10.0)
        finally:
            self._rd_offset_sync = False
        if not self._rd_loading_step:
            self.reduction_update_live_preview()

    def clear_reduction_preview(self):
        self.overlays.clear_preview()

    def _reduction_preview_step(self):
        op = self._reduction_current_op()
        if op not in GUI_ID_PREFIX:
            return None
        return preview_construct_step(
            self.win.reduction,
            self._reduction_step_from_form("__preview__"),
        )

    def reduction_update_live_preview(self):
        self.clear_reduction_preview()
        try:
            preview = self._reduction_preview_step()
            if preview is None:
                self.win.plotter.render()
                return
            self.overlays.draw_preview(preview)
        except (ValueError, KeyError, TypeError) as e:
            self.win.status(f"preview: {e}")
        except Exception as e:
            report_exception(e, "reduction preview")
        self.win.plotter.render()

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
        self.win.reduction.apply_step(step)
        self._reduction_after_create(step)

    def _reduction_after_create(self, step: dict) -> None:
        entity_id = str(step["id"])
        self.rd_id_edit.clear()
        self.clear_reduction_preview()
        self.refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self.refresh_reduction_actors()
        self.win.status(f"created {entity_id}")

    def _reduction_status_with_replay(self, message: str) -> None:
        warnings = list(self.win.reduction.replay_warnings)
        if warnings:
            message = f"{message}  ({'; '.join(warnings)})"
        self.win.status(message)

    def _reduction_update_step(self, entity_id: str) -> None:
        existing = self.win.reduction.construct_step(entity_id)
        step = self._reduction_step_from_form(entity_id)
        if existing is not None and str(existing.get("op") or "") != str(step.get("op") or ""):
            raise UserError(
                f"cannot change operation of {entity_id!r} while updating; "
                "switch to Create new to make a different kind of entity"
            )
        self.win.reduction.replace_construct_step(entity_id, step)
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
        """Import the fit chosen in "Groups fit" (a plane, a cylinder's axis or a circle's centre)."""
        key = combo_id(self.rd_bind_combo)
        if not key:
            raise UserError("choose a Groups fit entity")
        if key.startswith("face:"):
            name, _, k = key[len("face:"):].rpartition(":")
            self._bind_named(name, self.rd_id_edit.text().strip() or f"{name}_p{int(k)}", plane=int(k))
            return
        if self._holds_registered() and not self._scan_is_frame():
            raise UserError("the steps are in the registered frame (named faces): the open scan's own fits are "
                            "in its frame; name its face instead (P, then Save picked face)")
        others = self._frame_scans() - {self.win.open_scan}
        if others:  # one project's steps, each scan in its own frame: not mixed (D78)
            raise UserError(f"the steps hold fits of {', '.join(sorted(others))} (its own frame): another scan's fits "
                            "cannot join them; name the faces instead (P, then Save picked face)")
        kind, gid, idx = parse_fit_key(key)
        g = self.win.get_group(gid)
        if g is None or g.get("fit") is None:
            raise UserError("that Groups fit is no longer available; Fit again")
        entry = fit_entry(g, kind, idx)
        if entry is None:
            raise UserError(f"no {kind}_index={idx} on {g['name']}")
        token = {"plane": plane_id_token, "cylinder": cylinder_id_token, "circle": circle_id_token}[kind](entry)
        alias = self.rd_id_edit.text().strip() or f"{g['name']}_{token}"
        tag = bind_fit(self.win.reduction, g, kind, idx, alias,
                       anchor=self._reduction_anchor_for_group(g) if kind == "plane" else None)
        if self.win.open_scan is not None:  # the frame its values are in (checked when the recipe is read)
            self.win.reduction._face_specs[alias]["frame_scan"] = str(self.win.open_scan)
        self.rd_id_edit.clear()
        self.refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self.refresh_reduction_actors()
        self._reduction_status_with_replay(f"imported {alias!r} ← {tag}")

    def _reduction_clear(self):
        self.win.reduction.clear()
        if self.win.view_frame is not None:
            self.win.frame_panel.set_view_frame(None, reset_camera=False)
        self._reduction_refresh_view()
        self.win.frame_panel.restore_frame_combos()
        self.win.status("reduction session cleared")

    def _reduction_refresh_view(self):
        self.clear_reduction_preview()
        self.refresh_reduction_tree()
        self.win.measure_panel.refresh_tree()
        self._reduction_refresh_operand_combos()
        self.refresh_reduction_actors()

    # ------------------------------------------------------------------ named faces (Measure, every scan)

    def _named_faces(self) -> list[tuple[str, int, list[int]]]:
        """(name, number of scans, its planes) of measure/faces.json, in Measure; [] elsewhere or when
        unreadable."""
        if self.win.workspace != "measure" or self.win.project_root is None:
            return []
        from cloudet.registration.named_faces import load_faces

        try:
            faces = load_faces(self.win.project_root)
        except (OSError, ValueError, KeyError):
            return []
        from cloudet.registration.named_faces import face_planes

        return [(n, len({m.scan for m in faces.faces[n]}), face_planes(faces, n)) for n in faces.names()]

    def _holds_registered(self) -> bool:
        """Whether the session has faces in the registered frame (faces naming scans)."""
        specs = self.win.reduction._face_specs if self.win.reduction is not None else {}
        return any(isinstance(s, dict) and ("scans" in s or "scan" in s or "face" in s) for s in specs.values())

    def _frame_scans(self) -> set:
        """The scans whose own fits the steps hold (their frames)."""
        specs = self.win.reduction._face_specs if self.win.reduction is not None else {}
        return {str(s["frame_scan"]) for s in specs.values() if isinstance(s, dict) and s.get("frame_scan")}

    def _holds_scan_frame(self) -> bool:
        specs = self.win.reduction._face_specs if self.win.reduction is not None else {}
        return any(isinstance(s, dict) and not ("scans" in s or "scan" in s or "face" in s) for s in specs.values())

    def _scan_is_frame(self) -> bool:
        """The open scan's frame is the registered one (a lone scan without a registration)."""
        from cloudet.registration.propagate import lone_scan

        return self.win.project_root is not None and lone_scan(self.win.project_root) == self.win.open_scan

    def _bind_named(self, name: str, alias: str = "", *, quiet: bool = False, plane: int = 0) -> None:
        """Bind the named face ``name`` (its plane p``plane``) as ``alias`` (default: the name): its scans'
        planes merged by GLS with the registration's covariance; the recipe keeps it by name (D64) and plane."""
        from cloudet.reduction.multiscan import named_face_plane
        from cloudet.registration.named_faces import face_spec, load_faces

        if self._holds_scan_frame() and not self._scan_is_frame():
            raise UserError("the steps hold the open scan's own fits (its frame): a named face is in the "
                            "registered frame; clear the steps first")
        root = Path(self.win.project_root)
        dirty = self.win.model.dirty_sids(phase="measure")
        if dirty:
            raise UserError(f"save the Measure groups of {', '.join(dirty)} first: the faces are read as saved")
        alias = alias or name
        try:
            spec = face_spec(load_faces(root), name, plane)
        except KeyError as e:
            raise UserError(f"{name}: {e}") from e
        self.win.status(f"merging {name}/p{plane} over its scans ...")
        k = plane
        try:
            plane, rec = self.win.compute_with_pump(lambda: named_face_plane(root, name, plane=k))
        except (KeyError, ValueError) as e:
            raise UserError(f"{name}: {e}") from e
        sig = rec.get("sigma") or {}
        quality = {"n_points": int(sum(o.get("n_points", 0) for o in rec.get("observations") or [])),
                   "scans": [o["scan"] for o in rec.get("observations") or []]}
        ref = sig.get("reference_point")
        self.win.reduction.bind_scanned(alias, plane, group_name=name, group_id=-1, quality=quality,
                                        anchor=None if ref is None else np.asarray(ref, dtype=np.float64),
                                        face_spec=spec)
        if quiet:
            return
        self.rd_id_edit.clear()
        self.refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self.refresh_reduction_actors()
        tot = sig.get("total_mm")
        self._reduction_status_with_replay(
            f"imported {alias!r} ← face {name!r} ({', '.join(quality['scans'])}"
            + (f"; 1σ {tot * 1e3:.0f} µm" if tot is not None else "") + ")")

    def face_renamed(self, old: str, new: str) -> None:
        """A named face renamed: the steps' faces that name it name the new one (and are read again)."""
        if self.win.reduction is None:
            return
        hit = False
        for spec in self.win.reduction._face_specs.values():
            if isinstance(spec, dict) and spec.get("face") == old:
                spec["face"] = new
                hit = True
        self.faces_changed({new} if hit else set())

    def faces_changed(self, names: set) -> None:
        """Named faces saved again, renamed or deleted (Faces dock): the steps using them are recomputed
        from the faces as saved now (D65); a face that is gone stays as it was, said in the status."""
        from cloudet.registration.named_faces import load_faces

        self.fill_bind_combo()
        if self.win.reduction is None or self.win.project_root is None:
            return
        faces = load_faces(self.win.project_root)
        redone, gone, failed = [], [], {}
        for alias, spec in list(self.win.reduction._face_specs.items()):
            name = spec.get("face") if isinstance(spec, dict) else None
            if name not in names:
                continue
            if name in faces.faces:
                try:  # each alone: one that cannot be made again does not stop the others (D79)
                    self._bind_named(name, alias, quiet=True, plane=int(spec.get("plane", 0)))
                    redone.append(alias)
                except UserError as e:
                    failed[alias] = str(e)
            else:
                gone.append(alias)
        if not redone and not gone and not failed:
            return
        self._reduction_refresh_view()
        self.win.across_scans_panel.set_result(None)
        self.win.status("the faces are saved; recomputed: " + (", ".join(redone) or "none")
                        + (f"; no longer named (kept as they were): {', '.join(gone)}" if gone else "")
                        + ("; NOT recomputed (kept as they were, out of date): "
                           + "; ".join(f"{a}: {why}" for a, why in failed.items()) if failed else ""))

    def _reduction_try_bind_face(self, alias: str, spec: dict):
        """A recipe face from the groups in memory, or None to read the saved ones
        (:func:`cloudet.reduction.bind.face_from_groups`); a face naming scans (or a named face): its
        scans' planes merged in the registered frame."""
        if isinstance(spec, dict) and ("scan" in spec or "scans" in spec or "face" in spec):
            from cloudet.project.schema import MULTISCAN_RECIPE_VERSION, plane_from_json
            from cloudet.reduction.multiscan import run_multiscan_reduction

            root = Path(self.win.project_root)
            one = {"version": MULTISCAN_RECIPE_VERSION, "units": "mm", "faces": {alias: dict(spec)},
                   "construct": [], "export": [alias]}
            try:
                res = self.win.compute_with_pump(lambda: run_multiscan_reduction(root, one))
            except (KeyError, ValueError) as e:
                raise UserError(f"faces.{alias}: {e}") from e
            rec = res.planes[alias]
            ref = (rec.get("sigma") or {}).get("reference_point")
            return ("plane", plane_from_json(rec),
                    {"group_name": spec.get("face") or alias, "group_id": -1, "plane_index": 0,
                     "quality": {"scans": [o["scan"] for o in rec.get("observations") or []]}},
                    None if ref is None else np.asarray(ref, dtype=np.float64))
        frame = spec.get("frame_scan") if isinstance(spec, dict) else None
        if frame and frame != self.win.open_scan:
            raise UserError(f"faces.{alias} is a fit of {frame} (its own frame): open {frame} to read these steps")
        try:
            return face_from_groups(alias, spec, self.win.groups, self._reduction_anchor_for_group)
        except FaceRefused as e:  # the recipe names what is not here; other errors are bugs
            raise UserError(str(e)) from e

    # ------------------------------------------------------------------
    # one reduction session per scan
    # ------------------------------------------------------------------

    def _reduction_fingerprint(self, session=None) -> str:
        session = session or self.win.reduction
        if not session.ids():
            return ""
        try:
            recipe = session.to_recipe()
        except ValueError:  # nothing bound to scanned faces: no recipe can be written
            return json.dumps(sorted(session.ids()))
        return json.dumps(recipe, sort_keys=True, default=str)

    def _reduction_dir(self) -> Path:
        """Where the reduction's recipe and geometry go: its folder (created when written)."""
        d = Path(self._reduction_folder) if self._reduction_folder is not None else self.win.project_dir
        d.mkdir(parents=True, exist_ok=True)
        return d

    def enter_project(self) -> str:
        """The project's reduction (Measure: built from the named faces, every scan alike), kept in
        ``reduction/recipe.json`` and left as it is when another scan is opened (D59)."""
        return self.enter_scan(("project", str(self.win.project_root)), folder=Path(self.win.project_root) / "reduction")

    def enter_scan(self, key, folder: Path | None = None) -> str:
        """Show the reduction steps of ``key`` kept in ``folder`` (default: the open folder).

        The session left there on the last visit comes back as it was (saved
        or not); a first visit reads ``recipe.json``. Returns a status note.
        """
        if key == self._reduction_key and self.win.reduction is not None:
            return ""  # the same reduction: nothing to change
        if self._reduction_key is not None and self._reduction_key != key:
            self._reduction_sessions[self._reduction_key] = (
                self.win.reduction, self._reduction_saved_fp, self._reduction_folder,
            )
        kept = self._reduction_sessions.pop(key, None)
        self._reduction_key = key
        if kept is not None:
            self.win.reduction, self._reduction_saved_fp, self._reduction_folder = kept
            self.win.signals.notify(self.win.signals.reduction_changed)
            self._reduction_refresh_view()
            self.win.frame_panel.restore_frame_combos()
            return ""
        self.win.reduction = ReductionSession()
        self.win.signals.notify(self.win.signals.reduction_changed)
        self._reduction_folder = Path(folder) if folder is not None else self.win.project_dir
        note = ""
        recipe = self._reduction_folder / "recipe.json"
        if recipe.is_file():
            try:
                n_ent = self._reduction_load_recipe_path(recipe, confirm=False)
                note = f", recipe.json ({n_ent} entities)"
            except Exception as e:
                if not isinstance(e, (json.JSONDecodeError, UnicodeDecodeError, UserError)):
                    report_exception(e, "reading recipe.json")  # a file that is not JSON is not a bug
                note = f", recipe.json skipped ({e})"
                self._unreadable_recipes = self._unreadable_recipes | {recipe.resolve()}
        self._reduction_refresh_view()
        self._reduction_saved_fp = self._reduction_fingerprint()
        return note

    def _write_recipe(self, path: Path, recipe: dict) -> None:
        """Write ``recipe`` to ``path``; a recipe.json that could not be read when the scan was opened is
        first kept beside it (``recipe.unreadable-<time>.json``), not overwritten."""
        path = Path(path)
        if path.resolve() in self._unreadable_recipes and path.is_file():
            kept = path.with_name(f"recipe.unreadable-{time.strftime('%Y%m%d-%H%M%S')}.json")
            path.replace(kept)
            self._unreadable_recipes = self._unreadable_recipes - {path.resolve()}
            self.win.status(f"the unreadable {path.name} was kept as {kept.name}")
        write_recipe_json(path, recipe)

    def reduction_forget_sessions(self) -> None:
        """A new project: no session of the old one is kept."""
        self._reduction_sessions = {}
        self._reduction_key = None

    def reduction_unsaved(self) -> list:
        """(key, session, folder) of every scan whose steps differ from its recipe.json."""
        out = []
        if self._reduction_key is not None and self._reduction_fingerprint() != self._reduction_saved_fp:
            out.append((self._reduction_key, self.win.reduction, self._reduction_folder))
        for key, (session, saved_fp, folder) in self._reduction_sessions.items():
            if self._reduction_fingerprint(session) != saved_fp:
                out.append((key, session, folder))
        return out

    def reduction_save_unsaved(self) -> None:
        """Write the unsaved sessions to their scans' ``recipe.json``."""
        self.win.frame_panel.capture_frame_spec()
        for key, session, folder in self.reduction_unsaved():
            self._write_recipe(Path(folder) / "recipe.json", session.to_recipe())
            fp = self._reduction_fingerprint(session)
            if key == self._reduction_key:
                self._reduction_saved_fp = fp
            else:
                self._reduction_sessions[key] = (session, fp, folder)

    def _reduction_load_recipe_path(self, path: str | Path, *, confirm: bool = True) -> int:
        path = Path(path)
        if confirm and self.win.reduction.ids():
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
        self.win.reduction.apply_recipe(
            recipe,
            project_dir=self.win.project_dir,
            bind_face=self._reduction_try_bind_face,
        )
        if self.win.view_frame is not None:
            self.win.frame_panel.set_view_frame(None, reset_camera=False)
        self._reduction_refresh_view()
        self.win.frame_panel.restore_frame_combos()
        return len(self.win.reduction.ids())

    def _reduction_load_recipe(self):
        path, _ = QFileDialog.getOpenFileName(
            self.win,
            "Load reduction recipe",
            str(self._reduction_dir() / "recipe.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        n = self._reduction_load_recipe_path(path, confirm=True)
        if n:
            if self.win.reduction_dock is not None:
                self.win.reduction_dock.raise_()
            self.win.status(f"loaded recipe → {path}  ({n} entities)")

    def _reduction_save_recipe(self):
        if not self.win.reduction.bound_faces:
            raise UserError("nothing to save: import a scanned face first (Import)")
        self.win.frame_panel.capture_frame_spec()
        recipe = self.win.reduction.to_recipe()
        path, _ = QFileDialog.getSaveFileName(
            self.win,
            "Save reduction recipe",
            str(self._reduction_dir() / "recipe.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        self._write_recipe(Path(path), recipe)
        if self._reduction_folder is not None and Path(path).resolve() == (Path(self._reduction_folder) / "recipe.json").resolve():
            self._reduction_saved_fp = self._reduction_fingerprint()
        self.win.status(f"saved recipe → {path}")

    def _reduction_export_geometry(self):
        if not self.win.reduction.bound_faces:
            raise UserError("nothing to export: import a scanned face first (Import)")
        self.win.frame_panel.capture_frame_spec()
        want_aligned = bool(
            self.rd_export_frame_cb and self.rd_export_frame_cb.isChecked()
        )
        aligned_frame = self.win.reduction.rigid_frame() if want_aligned else None
        result = export_reduction_result(
            self.win.reduction,
            source_project=str(Path(self.win.project_root).resolve()),
            aligned_frame=aligned_frame,
        )
        path, _ = QFileDialog.getSaveFileName(
            self.win,
            "Export geometry.json",
            str(self._reduction_dir() / "geometry.json"),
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
        self.win.frame_panel.capture_frame_spec()
        write_recipe_json(recipe_path, self.win.reduction.to_recipe())
        if want_aligned and result.aligned is not None:
            frame_note = ", survey + aligned"
        elif want_aligned:
            frame_note = ", survey (set FRAME axis and origin for aligned)"
        else:
            frame_note = ", survey only"
        self.win.status(
            f"exported {path} + {summary_path.name}  "
            f"({len(result.planes)} planes, "
            f"{len(result.lines)} lines, {len(result.points)} points{frame_note})"
        )

    def refresh_reduction_tree(self):
        """Rebuild the ENTITIES table from the reduction session (in the view frame when aligned)."""
        if self.win.rd_tree is None:
            return
        prev_tree = set(self._reduction_tree_selected_ids())
        prev_sel = set(self._reduction_selected_ids())
        self.win.rd_tree.blockSignals(True)
        reset_tree_widget(self.win.rd_tree)
        bold = QFont()
        bold.setBold(True)
        for eid in self.win.reduction.ids():
            kind = self.win.reduction.kind_of(eid)
            rec = self.win.reduction.record_of(eid)
            type_label = RD_KIND_LABEL.get(kind, kind)
            size_txt = f"{self.win.reduction.overlay_mm(eid):g}"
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
                Qt.Checked if self.win.reduction.visible.get(eid, True) else Qt.Unchecked,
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
                Qt.Checked if self.win.reduction.visible.get(eid, True) else Qt.Unchecked,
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
            if eid not in self.win.reduction.ids():
                return
            raw = item.text(2).strip().replace("mm", "")
            try:
                size = float(raw)
            except ValueError:
                self.win.rd_tree.blockSignals(True)
                item.setText(2, f"{self.win.reduction.overlay_mm(eid):g}")
                self.win.rd_tree.blockSignals(False)
                self.win.status("size must be a number (mm)")
                return
            if size <= 0:
                self.win.rd_tree.blockSignals(True)
                item.setText(2, f"{self.win.reduction.overlay_mm(eid):g}")
                self.win.rd_tree.blockSignals(False)
                return
            self.win.reduction.set_overlay_mm(eid, size)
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
            elif eid in self.win.reduction.ids():
                kind = self.win.reduction.kind_of(eid)
                if column == 1:
                    item.setText(1, RD_KIND_LABEL.get(kind, kind))
                else:
                    item.setText(3, self._reduction_detail_text(eid))
            self.win.rd_tree.blockSignals(False)
            return
        if column != 0:
            return
        vis = item.checkState(0) == Qt.Checked
        was_vis = self.win.reduction.visible.get(eid, True)
        if is_aligned_id(eid):
            self.win.reduction.visible[eid] = vis
            if vis != was_vis:
                self._apply_reduction_entity_visibility(eid, vis)
            return
        if eid in self.win.reduction.ids():
            self.win.reduction.visible[eid] = vis
        new_id = item.text(0).strip()
        if new_id != eid:
            try:
                self.win.reduction.rename(eid, new_id)
            except (KeyError, ValueError) as e:
                self.win.rd_tree.blockSignals(True)
                item.setText(0, eid)
                self.win.rd_tree.blockSignals(False)
                self.win.status(str(e))
                return
            item.setData(0, Qt.UserRole, new_id)
            self._reduction_refresh_operand_combos(rename=(eid, new_id))
            self.win.status(f"renamed {eid!r} → {new_id!r}")
            self.refresh_reduction_actors()
            return
        if vis != was_vis:
            self._apply_reduction_entity_visibility(eid, vis)

    def _sync_reduction_entity_actions(self):
        if self.rd_delete_btn is None:
            return
        real = [
            eid
            for eid in self._reduction_tree_selected_ids()
            if eid in self.win.reduction.ids()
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
        self._refresh_reduction_entity_overlays(self.overlays.overlay_ids())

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
                if eid in self.win.reduction.ids() and self.win.reduction.kind_of(eid) == kind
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
                    self.win.reduction.set_overlay_width_mm(eid, size_mm)
                else:
                    self.win.reduction.set_overlay_mm(eid, size_mm)
            if kind != "line_diameter":
                self._reduction_update_tree_size_cells(targets)
            return targets
        self.win.reduction.display_default_mm[kind] = size_mm
        if kind == "line_diameter":
            return [
                eid
                for eid in self.win.reduction.ids()
                if self.win.reduction.kind_of(eid) == "line"
                and eid not in self.win.reduction.display_width_mm
            ]
        affected = [
            eid
            for eid in self.win.reduction.ids()
            if self.win.reduction.kind_of(eid) == kind
            and eid not in self.win.reduction.display_mm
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
            self.win.reduction.clear_overlay_mm(eid)
            self.win.reduction.clear_overlay_width_mm(eid)
        self._reduction_update_tree_size_cells(ids)
        self._reduction_sync_size_controls_from_selection()
        self._refresh_reduction_entity_overlays(ids)
        if ids:
            self.win.status("reset overlay size for " + ", ".join(ids))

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
            if str(eid) in self.win.reduction.ids():
                item.setText(2, f"{self.win.reduction.overlay_mm(str(eid)):g}")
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
                    val = float(self.win.reduction.display_default_mm.get(key, fallback))
                    if spin is not None:
                        spin.setValue(val)
                    if lbl is not None:
                        lbl.setText(f"{labels[kind]}  (default)")
                    continue
                if kind == "line_diameter":
                    sizes = [self.win.reduction.overlay_width_mm(e) for e in eids]
                else:
                    sizes = [self.win.reduction.overlay_mm(e) for e in eids]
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
        return aligned_entity_ids(self.win.reduction)

    def _reduction_overlay_selected_ids(self) -> set[str]:
        return set(self._reduction_selected_ids()) | set(
            self._reduction_tree_selected_ids()
        )

    def reduction_delete_selected(self):
        ids = self._reduction_tree_selected_ids()
        if not ids:
            raise UserError("select an entity in the list to delete")
        real = [eid for eid in ids if eid in self.win.reduction.ids()]
        if not real:
            raise UserError("aligned entities cannot be renamed or deleted")
        removed: list[str] = []
        for eid in real:
            removed.extend(self.win.reduction.remove(eid))
        # Unique, keep order
        seen: set[str] = set()
        ordered = []
        for eid in removed:
            if eid not in seen:
                seen.add(eid)
                ordered.append(eid)
        self.refresh_reduction_tree()
        self._reduction_refresh_operand_combos()
        self.clear_reduction_preview()
        self.refresh_reduction_actors()
        if ordered:
            self.win.status("deleted " + ", ".join(ordered))

    def _reduction_detail_text(self, eid: str) -> str:
        rec = self.win.reduction.record_of(eid)
        kind = self.win.reduction.kind_of(eid)
        if self.win.view_frame is not None:
            rec = transform_record(kind, rec, self.win.view_frame)
        if kind == "plane" and "distance_mm" in rec:
            return f"offset {rec['distance_mm']:g} mm"
        if kind == "line":
            d = rec.get("direction") or [0, 0, 0]
            return f"dir ({d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f})"
        if kind == "point":
            xyz = rec.get("xyz") or [0, 0, 0]
            return f"({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) mm"
        return str(rec.get("provenance", ""))

    def clear_reduction_actors(self):
        self.overlays.clear()

    def _refresh_reduction_entity_overlays(self, eids: list[str], *, render: bool = True) -> None:
        """Rebuild the overlays of ``eids`` only; leave the rest in place."""
        self.overlays.redraw(eids, self._reduction_overlay_selected_ids(), render=render)

    def _apply_reduction_entity_visibility(self, eid: str, visible: bool) -> None:
        """Show or hide one overlay without rebuilding the rest."""
        self.overlays.set_visible(eid, visible, self._reduction_overlay_selected_ids())

    def refresh_reduction_actors(self, *, render: bool = True):
        """Redraw every reduction entity's overlay and the measures in the 3D view (``render``: render now)."""
        self.overlays.redraw_all(self._reduction_overlay_selected_ids())
        self.win.measure_panel.refresh_overlays(render=False)
        if render:
            self.win.plotter.render()

