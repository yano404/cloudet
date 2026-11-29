"""The Measure dock: distances and angles between the reduction's entities, kept in its recipe, and
their segments in the 3D view."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.reduction.geometry import project_point_to_line, project_point_to_plane
from cloudet.reduction.ops import MEASURE_MENU_ITEMS, MEASURE_OP_BY_KEY
from cloudet.ui.constants import RD_MEASURE
from cloudet.ui.errors import UserError
from cloudet.ui.view_coords import to_view_points
from cloudet.ui.widgets import UI_STYLE, combo_id, line_tube_mesh, reset_tree_widget

# The tree's "type" column.
_OP_LABELS = {
    "distance_points": "point - point",
    "distance_point_plane": "point - plane",
    "distance_point_line": "point - line",
    "angle_planes": "plane - plane",
    "angle_lines": "line - line",
    "angle_line_plane": "line - plane",
}


def format_measure_value(rec: dict) -> str:
    """A measure's value with its unit (mm, or degrees)."""
    v = float(rec["value"])
    return f"{v:.3f}°" if rec.get("unit", "mm") == "deg" else f"{v:.3f} mm"


class MeasurePanel:
    """The Measure dock over the open scan's reduction session (``win.reduction``)."""

    rd_measure_op = None
    rd_measure_a = None
    rd_measure_a_lbl = None
    rd_measure_b = None
    rd_measure_b_lbl = None
    rd_measure_live = None
    rd_measure_add_btn = None
    rd_measure_del_btn = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        self._actor_names: list[str] = []

    # ------------------------------------------------------------------ the dock

    def build_dock(self) -> None:
        dock = QDockWidget("Dimensions", self.win)
        dock.setObjectName("dockMeasure")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)
        title = QLabel("DIMENSIONS")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        hint = QLabel("Read distances and angles from Reduction entities. "
                      "Add measurement stores the pair in the recipe; values are recomputed.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self.rd_measure_op = QComboBox()
        for label, key in MEASURE_MENU_ITEMS:
            self.rd_measure_op.addItem(label, key)
        self.rd_measure_op.currentIndexChanged.connect(self._on_op)
        lay.addWidget(self.rd_measure_op)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        self.rd_measure_a = QComboBox()
        self.rd_measure_b = QComboBox()
        for c in (self.rd_measure_a, self.rd_measure_b):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(12)
            c.currentIndexChanged.connect(self.update_live)
        self.rd_measure_a_lbl = QLabel("Point A")
        self.rd_measure_b_lbl = QLabel("Point B")
        form.addRow(self.rd_measure_a_lbl, self.rd_measure_a)
        form.addRow(self.rd_measure_b_lbl, self.rd_measure_b)
        lay.addLayout(form)

        self.rd_measure_live = QLabel("—")
        self.rd_measure_live.setObjectName("muted")
        self.rd_measure_live.setWordWrap(True)
        lay.addWidget(self.rd_measure_live)

        self.rd_measure_add_btn = QPushButton("Add measurement")
        self.rd_measure_add_btn.setObjectName("primaryBtn")
        self.rd_measure_add_btn.setEnabled(False)
        self.rd_measure_add_btn.clicked.connect(lambda: self.win.guard(self._add, busy=False))
        lay.addWidget(self.rd_measure_add_btn)

        tree = QTreeWidget()
        tree.setHeaderLabels(["id", "type", "value", "of"])
        tree.setRootIsDecorated(False)
        tree.setAlternatingRowColors(True)
        tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        tree.itemSelectionChanged.connect(self._sync_delete_enabled)
        self.win.rd_measure_tree = tree
        lay.addWidget(tree, stretch=1)

        self.rd_measure_del_btn = QPushButton("Delete")
        self.rd_measure_del_btn.setObjectName("dangerBtn")
        self.rd_measure_del_btn.setEnabled(False)
        self.rd_measure_del_btn.clicked.connect(lambda: self.win.guard(self.delete_selected, busy=False))
        lay.addWidget(self.rd_measure_del_btn)

        meas_hint = QLabel("Distances in mm (always ≥ 0). Angles in degrees (0–90): "
                           "line–plane is 0° if parallel to the plane, 90° if perpendicular.")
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
        self._on_op()

    # ------------------------------------------------------------------ the operation and its operands

    def _measure(self):
        return MEASURE_OP_BY_KEY.get(self.rd_measure_op.currentData() if self.rd_measure_op is not None else None)

    def _operand_kinds(self) -> tuple[str, str]:
        m = self._measure()
        return ("point", "point") if m is None else (m.operands[0].kind, m.operands[1].kind)

    def _on_op(self, *_args) -> None:
        m = self._measure()
        if self.rd_measure_a_lbl is not None:
            labels = ("Point A", "Point B") if m is None else (m.operands[0].label, m.operands[1].label)
            self.rd_measure_a_lbl.setText(labels[0])
            self.rd_measure_b_lbl.setText(labels[1])
        self.refill_operands(keep=False)

    def refill_operands(self, *, keep: bool = True, rename: tuple[str, str] | None = None) -> None:
        """Refill the two operand combos from the session (``keep``: the choices that still exist;
        ``rename``: an entity renamed old → new)."""
        if self.rd_measure_a is None:
            return
        kinds = self._operand_kinds()
        for combo, kind in zip((self.rd_measure_a, self.rd_measure_b), kinds):
            was = combo_id(combo) if keep else None
            if rename and was == rename[0]:
                was = rename[1]
            self.win.reduction_panel.reduction_fill_combo(combo, kind=kind, keep=was)
        self.update_live()

    def _live_spec(self) -> dict | None:
        m = self._measure()
        a, b = combo_id(self.rd_measure_a), combo_id(self.rd_measure_b)
        if m is None or not a or not b:
            return None
        return {"id": "_live", "op": m.op, m.operands[0].key: a, m.operands[1].key: b}

    def update_live(self, *_args) -> None:
        """The value of the two chosen operands, and Add enabled when there is one."""
        if self.rd_measure_live is None:
            return
        spec = self._live_spec()
        ok, text = False, "choose two operands"
        if spec is not None:
            try:
                text, ok = format_measure_value(self.win.reduction.evaluate_measure(spec)), True
            except (KeyError, ValueError, TypeError) as e:
                text = str(e)
        self.rd_measure_live.setText(text)
        if self.rd_measure_add_btn is not None:
            self.rd_measure_add_btn.setEnabled(ok)
        self.refresh_overlays(render=True)

    # ------------------------------------------------------------------ the measures

    def _add(self) -> None:
        spec = self._live_spec()
        if spec is None:
            raise UserError("choose two operands")
        spec = {k: v for k, v in spec.items() if k != "id"}
        mid = self.win.reduction.add_measure(spec)
        self.refresh_tree()
        self.refresh_overlays(render=True)
        rec = self.win.reduction.evaluate_measure(next(m for m in self.win.reduction.measures if m["id"] == mid))
        self.win.status(f"measure {mid}: {format_measure_value(rec)}")

    def _sync_delete_enabled(self) -> None:
        if self.rd_measure_del_btn is None:
            return
        tree = self.win.rd_measure_tree
        self.rd_measure_del_btn.setEnabled(tree is not None and bool(tree.selectedItems()))

    def delete_selected(self) -> None:
        """Delete the measures selected in the tree."""
        ids = [str(mid) for item in self.win.rd_measure_tree.selectedItems() if (mid := item.data(0, Qt.UserRole))]
        if not ids:
            raise UserError("select a measurement to delete")
        for mid in ids:
            self.win.reduction.remove_measure(mid)
        self.refresh_tree()
        self.refresh_overlays(render=True)
        self.win.status("deleted " + ", ".join(ids))

    def refresh_tree(self) -> None:
        """Rebuild the measures' table from the session (the selection kept)."""
        tree = self.win.rd_measure_tree
        if tree is None:
            return
        prev = {str(item.data(0, Qt.UserRole)) for item in tree.selectedItems() if item.data(0, Qt.UserRole)}
        tree.blockSignals(True)
        reset_tree_widget(tree)
        for spec in self.win.reduction.measures:
            try:
                val = format_measure_value(self.win.reduction.evaluate_measure(spec))
            except (KeyError, ValueError, TypeError):
                val = "—"
            of = " · ".join(str(spec[k]) for k in ("a", "b", "point", "plane", "line") if spec.get(k))
            item = QTreeWidgetItem([spec["id"], _OP_LABELS.get(spec["op"], spec["op"]), val, of])
            item.setData(0, Qt.UserRole, spec["id"])
            tree.addTopLevelItem(item)
            if spec["id"] in prev:
                item.setSelected(True)
        tree.blockSignals(False)
        tree.resizeColumnToContents(0)
        tree.resizeColumnToContents(1)
        self._sync_delete_enabled()

    # ------------------------------------------------------------------ the 3D view

    def clear_overlays(self) -> None:
        for name in self._actor_names:
            self.win.plotter.remove_actor(name, render=False)
        self._actor_names = []

    def _segment(self, spec: dict):
        """A distance's two ends (survey frame), None for an angle."""
        r, op = self.win.reduction, spec["op"]
        if op == "distance_points":
            return r.point(spec["a"]), r.point(spec["b"])
        if op == "distance_point_plane":
            p = r.point(spec["point"])
            return p, project_point_to_plane(p, r.plane(spec["plane"]))
        if op == "distance_point_line":
            p = r.point(spec["point"])
            return p, project_point_to_line(p, r.line(spec["line"]))
        return None

    def _add_segment(self, name: str, spec: dict, *, color: str, diameter: float) -> None:
        try:
            ends = self._segment(spec)
        except (KeyError, ValueError, TypeError):
            return
        if ends is None:
            return
        seg = to_view_points(self.win.view_frame, np.stack(ends, axis=0))
        if float(np.linalg.norm(seg[1] - seg[0])) < 1e-9:
            return
        self.win.plotter.add_mesh(line_tube_mesh(seg[0], seg[1], diameter), name=name, color=color,
                                  reset_camera=False, pickable=False, render=False)
        self._actor_names.append(name)

    def refresh_overlays(self, *, render: bool = True) -> None:
        """Draw each distance as a segment, and the one being chosen in green."""
        if self.win.plotter is None:
            return
        self.clear_overlays()
        diam = float(self.win.reduction.display_default_mm.get("line_diameter", 1.0))
        for spec in self.win.reduction.measures:
            self._add_segment(f"rd_meas_{spec['id']}", spec, color=RD_MEASURE, diameter=diam)
        live = self._live_spec()
        if live is not None:
            self._add_segment("rd_meas_live", live, color="#2ecc71", diameter=diam * 1.2)
        if render:
            self.win.plotter.render()
