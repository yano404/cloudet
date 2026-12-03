"""Adapters for the reused Face map and marker controls in the Mark workspace."""

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QToolButton
from shiboken6 import isValid

from cloudet.app2.face_markers import FaceMarkers
from cloudet.app2.plot_settings import PlotSettings
from cloudet.ui.feature_panel import CircularFeaturePanel
from cloudet.ui.uv_panel import UvPanel
from cloudet.ui.widgets import make_collapsible_card

__all__ = ["MarkFace", "MarkFeatures"]


class MarkFeatures(CircularFeaturePanel):
    def _accept_feature_review(self, dialog, keep):
        # An accepted edit can close and delete the candidate dialog during a pump.
        if self.win.guard(lambda: self._accept_feature_candidates(keep)) and isValid(dialog):
            dialog.close()


class MarkFace(UvPanel):
    refit_card = None
    face_markers = None
    _region_selected = False
    def add_display_settings(self, content):
        display = next(b.parentWidget() for b in content.findChildren(QToolButton, "sectionTitle")
                       if b.text() == "DISPLAY")
        self._display_bin = self.uv_bin_mm_spin.value()
        self.uv_bin_mm_spin.setKeyboardTracking(False)
        self.uv_bin_mm_spin.installEventFilter(self.win)
        self.uv_bin_mm_spin.lineEdit().installEventFilter(self.win)
        form = QFormLayout()
        form.addRow("Bin size", self.uv_bin_mm_spin)
        form.addRow("Range ±", self.uv_range_spin)
        self.uv_apply_display_btn.hide()
        self.uv_apply_display_btn.deleteLater()
        display.hide()
        display.deleteLater()
        self._uv_glw.setToolTip("Wheel: zoom. Drag: pan. Cmd/Ctrl+drag: select a region.")
        self.display_settings = PlotSettings(self._uv_glw, "Map display", form)
        self.display_settings.popup.dismissed.connect(self.commit_bin)
        self._display_timer = QTimer(self.win)
        self._display_timer.setSingleShot(True)
        self._display_timer.timeout.connect(self._apply_display_when_idle)
        self.uv_range_spin.valueChanged.connect(self._range_changed)

    def add_marker_controls(self, content):
        self.refit_card = next(b for b in content.findChildren(QToolButton, "sectionTitle")
                               if b.text() == "SELECTION")
        self.refit_card.setText("REFIT A REGION")
        self.refit_card.setToolTip("Cmd/Ctrl+drag on the map to select a region.")
        refit = self.uv_refit_btn.parentWidget().layout()
        hint = refit.itemAt(0).widget()
        hint.hide()
        card, marker_controls = make_collapsible_card("MARKERS ON THIS FACE")
        settings = QHBoxLayout()
        settings.addItem(refit.takeAt(2))  # Φ
        settings.addItem(refit.takeAt(2))  # step h
        marker_controls.addLayout(settings)
        marker_controls.addItem(refit.takeAt(2))  # Fit marker, Detect on face
        self.face_markers = FaceMarkers(self)
        marker_controls.addWidget(self.face_markers, 1)
        body = content.layout()
        body.insertWidget(body.indexOf(self.refit_card.parentWidget()), card, 1)
        self.refit_card.setChecked(False)

    def show_uv_for_selection(self):
        super().show_uv_for_selection()
        self.refresh_markers()

    def refresh_markers(self):
        if self.face_markers is not None:
            self.face_markers.refresh()

    def _on_uv_click(self, u, v):
        if super()._on_uv_click(u, v):
            return True
        return bool(self._uv_current and self.face_markers is not None and self.face_markers.choose_at(u, v))

    def _clear_uv_plot(self, *args, **kwargs):
        super()._clear_uv_plot(*args, **kwargs)
        self._show_region_card(False)

    def _sync_uv_action_buttons(self):
        super()._sync_uv_action_buttons()
        self._show_region_card(self._uv_current and self._uv_rect is not None)

    def _show_region_card(self, selected):
        if self.refit_card is not None and selected != self._region_selected:
            self.refit_card.setChecked(selected)
        self._region_selected = selected

    def _uv_bin_mm_value(self):
        if hasattr(self, "_display_bin"):
            return self._display_bin
        return super()._uv_bin_mm_value()

    def commit_bin(self):
        self.uv_bin_mm_spin.interpretText()
        value = self.uv_bin_mm_spin.value()
        if value != self._display_bin:
            self._display_bin = value
            self.request_display()

    def display_key(self, watched, event):
        if (event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and hasattr(self, "display_settings") and self.display_settings.popup.isVisible()
                and watched in (self.uv_bin_mm_spin, self.uv_bin_mm_spin.lineEdit())):
            self.commit_bin()
            return True
        return False

    def _range_changed(self):
        target = self._uv_target()
        if self._uv_current and not isinstance(target, str):
            _, entry, kind = target
            limit = self._cylinder_vlim_mm(entry) if kind == "cylinder" else self._uv_vlim_mm()
            self._uv_img.setLevels((-limit * 1000, limit * 1000))
            self._uv_cbar.setLevels((-limit * 1000, limit * 1000))
        self.request_display()

    def request_display(self):
        self._display_timer.start(0)

    def _apply_display_when_idle(self):
        if self.win.closed:
            return
        if self.win.pumping:
            self._display_timer.start(30)
            return
        if not isinstance(self._uv_target(), str):
            self.win.guard(self._apply_uv_display_settings)
