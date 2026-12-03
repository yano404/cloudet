"""Adapters for the reused Face map and marker controls in the Mark workspace."""

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtWidgets import QFormLayout, QLabel, QToolButton

from cloudet.app2.plot_settings import PlotSettings
from cloudet.ui.uv_panel import UvPanel

__all__ = ["MarkFace"]


class MarkFace(UvPanel):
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
        hint = next(b.parentWidget().findChild(QLabel, "muted")
                    for b in content.findChildren(QToolButton, "sectionTitle") if b.text() == "SELECTION")
        self._uv_glw.setToolTip("Wheel: zoom. Drag: pan. Cmd/Ctrl+drag: select a region.")
        hint.hide()
        self.display_settings = PlotSettings(self._uv_glw, "Map display", form)
        self.display_settings.popup.dismissed.connect(self.commit_bin)
        self._display_timer = QTimer(self.win)
        self._display_timer.setSingleShot(True)
        self._display_timer.timeout.connect(self._apply_display_when_idle)
        self.uv_range_spin.valueChanged.connect(self.request_display)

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
