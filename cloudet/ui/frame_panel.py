"""Display-only view frame (Align Z) helpers."""

from __future__ import annotations
from typing import Any


from PySide6.QtWidgets import QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from cloudet.measure.frame import RigidFrame
from cloudet.measure.reduction_session import build_frame_spec
from cloudet.ui.errors import UserError
from cloudet.gui.common.widgets import make_collapsible_card, combo_id


class FramePanel:
    """Survey ↔ view coordinate transforms and Align Z controls."""

    _axes_widget: Any = None

    def build_frame_card(self, lay: QVBoxLayout) -> None:
        """Add the FRAME card (display frame: axis, origin, +Z, XY; Align Z, Survey) to ``lay``
        (the Reduction dock places it among its cards; this panel handles its controls)."""
        frame_card, frame_lay = make_collapsible_card("FRAME", expanded=True)
        frame_form = QFormLayout()
        frame_form.setContentsMargins(0, 0, 0, 0)
        frame_form.setSpacing(4)
        self.win.rd_frame_axis = QComboBox()
        self.win.rd_frame_origin = QComboBox()
        for c in (self.win.rd_frame_axis, self.win.rd_frame_origin):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(12)
            c.currentIndexChanged.connect(self._on_frame_combo_changed)
        self.win.rd_frame_flip = QComboBox()
        self.win.rd_frame_flip.addItem("along axis", False)
        self.win.rd_frame_flip.addItem("flipped", True)
        self.win.rd_frame_flip.currentIndexChanged.connect(self._on_frame_combo_changed)
        self.win.rd_frame_yaw_to = QComboBox()
        self.win.rd_frame_yaw_to.addItem("(none)", None)
        self.win.rd_frame_yaw_to.addItem("→ +X", "x")
        self.win.rd_frame_yaw_to.addItem("→ −X", "-x")
        self.win.rd_frame_yaw_to.addItem("→ +Y", "y")
        self.win.rd_frame_yaw_to.addItem("→ −Y", "-y")
        self.win.rd_frame_yaw_to.currentIndexChanged.connect(self._on_frame_combo_changed)
        self.win.rd_frame_yaw_kind = QComboBox()
        self.win.rd_frame_yaw_kind.addItem("Line", "line")
        self.win.rd_frame_yaw_kind.addItem("Plane normal", "plane")
        self.win.rd_frame_yaw_kind.currentIndexChanged.connect(self._on_frame_yaw_kind_changed)
        self.win.rd_frame_yaw_ref = QComboBox()
        self.win.rd_frame_yaw_ref.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.win.rd_frame_yaw_ref.setMinimumContentsLength(12)
        self.win.rd_frame_yaw_ref.currentIndexChanged.connect(self._on_frame_combo_changed)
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
            lambda: self.win.guard(self._frame_align, busy=False)
        )
        frame_btn_row.addWidget(self.win.rd_frame_align_btn)
        self.win.rd_frame_survey_btn = QPushButton("Survey")
        self.win.rd_frame_survey_btn.setObjectName("secondaryBtn")
        self.win.rd_frame_survey_btn.setEnabled(False)
        self.win.rd_frame_survey_btn.setToolTip("Return the 3D view to survey coordinates.")
        self.win.rd_frame_survey_btn.clicked.connect(
            lambda: self.win.guard(self._frame_survey, busy=False)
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

    def __init__(self, win, *, show_frame_overlay=True):
        self.show_frame_overlay = show_frame_overlay
        self.win = win  # the main window: shared state and services

    def install_axes(self):
        self._axes_widget = self.win.plotter.add_axes()

    def _frame_yaw_kind(self) -> str:
        if self.win.rd_frame_yaw_kind is None:
            return "line"
        kind = self.win.rd_frame_yaw_kind.currentData()
        return str(kind or "line")

    def fill_frame_yaw_ref(self, *, keep: str | None = None) -> None:
        """Refill the FRAME "XY from" reference combo with the reduction's lines or planes (per the
        chosen kind), keeping ``keep`` (or the current choice) when it is still there."""
        if self.win.rd_frame_yaw_ref is None:
            return
        kind = self._frame_yaw_kind()
        self.win.reduction_panel.reduction_fill_combo(
            self.win.rd_frame_yaw_ref,
            kind=kind,
            keep=keep,
            include_aligned=False,
        )

    def _on_frame_yaw_kind_changed(self, *_args) -> None:
        keep = combo_id(self.win.rd_frame_yaw_ref)
        self.fill_frame_yaw_ref(keep=keep)
        self._on_frame_combo_changed()

    def _on_frame_combo_changed(self, *_args) -> None:
        self.sync_frame_align_enabled()
        self.capture_frame_spec()
        if self.win.rd_tree is not None:
            self.win.reduction_panel.refresh_reduction_tree()
            self.win.reduction_panel.refresh_reduction_actors()

    def capture_frame_spec(self) -> None:
        """Store the FRAME card's choices as the reduction session's ``frame_spec`` (None without axis and origin)."""
        axis = combo_id(self.win.rd_frame_axis)
        origin = combo_id(self.win.rd_frame_origin)
        if not axis or not origin:
            self.win.reduction.frame_spec = None
            return
        flip = False
        if self.win.rd_frame_flip is not None:
            flip = bool(self.win.rd_frame_flip.currentData())
        yaw_to = None
        if self.win.rd_frame_yaw_to is not None:
            yaw_to = self.win.rd_frame_yaw_to.currentData()
        yaw_ref = combo_id(self.win.rd_frame_yaw_ref)
        if yaw_to and yaw_ref:
            self.win.reduction.frame_spec = build_frame_spec(
                axis=axis,
                origin=origin,
                flip_z=flip,
                yaw_to=str(yaw_to),
                yaw_kind=self._frame_yaw_kind(),
                yaw_ref=yaw_ref,
            )
        else:
            self.win.reduction.frame_spec = build_frame_spec(
                axis=axis,
                origin=origin,
                flip_z=flip,
            )

    def restore_frame_combos(self) -> None:
        """Set the FRAME card's combos from the reduction session's ``frame_spec`` (signals blocked)."""
        if self.win.rd_frame_axis is None:
            return
        spec = self.win.reduction.frame_spec
        for combo, key in (
            (self.win.rd_frame_axis, "axis"),
            (self.win.rd_frame_origin, "origin"),
        ):
            combo.blockSignals(True)
            if spec:
                idx = combo.findData(spec.get(key))
                combo.setCurrentIndex(idx if idx >= 0 else 0)
            elif combo.count():
                combo.setCurrentIndex(0)
            combo.blockSignals(False)
        if self.win.rd_frame_flip is not None:
            self.win.rd_frame_flip.blockSignals(True)
            if spec:
                idx = self.win.rd_frame_flip.findData(bool(spec.get("flip_z", False)))
                self.win.rd_frame_flip.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.win.rd_frame_flip.setCurrentIndex(0)
            self.win.rd_frame_flip.blockSignals(False)
        if self.win.rd_frame_yaw_to is not None:
            self.win.rd_frame_yaw_to.blockSignals(True)
            if spec and spec.get("yaw_to"):
                idx = self.win.rd_frame_yaw_to.findData(spec.get("yaw_to"))
                self.win.rd_frame_yaw_to.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.win.rd_frame_yaw_to.setCurrentIndex(0)
            self.win.rd_frame_yaw_to.blockSignals(False)
        yaw_kind = "line"
        yaw_keep = None
        if spec:
            if spec.get("yaw_plane"):
                yaw_kind = "plane"
                yaw_keep = spec.get("yaw_plane")
            elif spec.get("yaw_line"):
                yaw_kind = "line"
                yaw_keep = spec.get("yaw_line")
        if self.win.rd_frame_yaw_kind is not None:
            self.win.rd_frame_yaw_kind.blockSignals(True)
            idx = self.win.rd_frame_yaw_kind.findData(yaw_kind)
            self.win.rd_frame_yaw_kind.setCurrentIndex(idx if idx >= 0 else 0)
            self.win.rd_frame_yaw_kind.blockSignals(False)
        if self.win.rd_frame_yaw_ref is not None:
            self.fill_frame_yaw_ref(keep=yaw_keep)
        self.sync_frame_align_enabled()

    def sync_frame_align_enabled(self) -> None:
        """Enable Align Z when the FRAME card's choices make a frame."""
        if self.win.rd_frame_align_btn is None:
            return
        axis = combo_id(self.win.rd_frame_axis)
        origin = combo_id(self.win.rd_frame_origin)
        ok = bool(axis and origin)
        yaw_to = None
        if self.win.rd_frame_yaw_to is not None:
            yaw_to = self.win.rd_frame_yaw_to.currentData()
        if self.win.rd_frame_yaw_kind is not None:
            enabled = bool(yaw_to)
            self.win.rd_frame_yaw_kind.setEnabled(enabled)
        if self.win.rd_frame_yaw_ref is not None:
            self.win.rd_frame_yaw_ref.setEnabled(bool(yaw_to))
        if yaw_to:
            yaw_ref = combo_id(self.win.rd_frame_yaw_ref)
            ok = ok and bool(yaw_ref)
        self.win.rd_frame_align_btn.setEnabled(ok)

    def _place_orientation_axes(self) -> None:
        """Lift the corner triad so the frame label fits underneath."""
        widget = self._axes_widget
        if widget is None:
            return
        try:
            widget.SetViewport(0.0, 0.08, 0.2, 0.28)
        except Exception:
            pass

    def _refresh_frame_overlay(self) -> None:
        """Draw the current frame name under the orientation axes."""
        if not self.show_frame_overlay or self.win.plotter is None:
            return
        text = self.win._frame_status_text()
        try:
            self.win.plotter.add_text(
                text,
                name="frame_overlay",
                position=(0.02, 0.012),
                font_size=10,
                color="#333333",
                viewport=True,
                render=False,
            )
        except TypeError:
            self.win.plotter.add_text(
                text,
                name="frame_overlay",
                position="lower_left",
                font_size=10,
                color="#333333",
            )

    def update_frame_controls(self) -> None:
        """Refresh the FRAME card's status text, buttons and frame overlay."""
        if self.win.rd_frame_status is not None:
            self.win.rd_frame_status.setText(self.win._frame_status_text())
        if self.win.rd_frame_survey_btn is not None:
            self.win.rd_frame_survey_btn.setEnabled(self.win.view_frame is not None)
        self.sync_frame_align_enabled()
        self._refresh_frame_overlay()

    def _refresh_aligned_view(self, *, reset_camera: bool = False) -> None:
        """What depends on the view frame besides the 3D view's cloud, groups, outline and
        overlays (those follow replace_view_frame's notification)."""
        # Keep group plane n,d readable in the current view coordinate system.
        # DISPLAY-only transforms change how the plane equation should be shown.
        if self.win.tree is not None:
            self.win.groups_panel.refresh_tree()
        if self.win.rd_tree is not None:
            self.win.reduction_panel.refresh_reduction_tree()
            self.win.reduction_panel.refresh_reduction_actors(render=False)
            self.win.reduction_panel.reduction_update_live_preview()
        if reset_camera:
            self.win.after_view_sync(self.win.plotter.reset_camera)
        self.win.plotter.render()

    def replace_view_frame(self, frame: RigidFrame | None) -> None:
        """The only writer of ``view_frame`` (controls and status follow)."""
        self.win.view_frame = frame
        self.update_frame_controls()
        self.win._rebuild_status_default()
        self.win.view_inputs_changed()

    def set_view_frame(self, frame: RigidFrame | None, *, reset_camera: bool = True) -> None:
        """Show the view in ``frame`` (None: survey coordinates) and redraw what depends on it."""
        with self.win._rendering_held():
            self.replace_view_frame(frame)
            self._refresh_aligned_view(reset_camera=reset_camera)

    def _frame_align(self) -> None:
        self.capture_frame_spec()
        axis_id = combo_id(self.win.rd_frame_axis)
        origin_id = combo_id(self.win.rd_frame_origin)
        if not axis_id or not origin_id:
            raise UserError("choose an axis and an origin")
        yaw_to = None
        if self.win.rd_frame_yaw_to is not None:
            yaw_to = self.win.rd_frame_yaw_to.currentData()
        if yaw_to and not combo_id(self.win.rd_frame_yaw_ref):
            raise UserError("choose a line or plane for XY")
        frame = self.win.reduction.rigid_frame()
        if frame is None:
            raise UserError("choose an axis and an origin")
        self.set_view_frame(frame, reset_camera=True)
        self.win.status(self.win._frame_status_text())

    def _frame_survey(self) -> None:
        if self.win.view_frame is None:
            return
        self.set_view_frame(None, reset_camera=True)
        self.win.status("frame: survey")
