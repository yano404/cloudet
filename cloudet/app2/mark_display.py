"""Move the appearance settings of Mark's 3D view to its gear."""

from dataclasses import replace

from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel

from cloudet.app2.plot_settings import PlotSettings
from cloudet.ui.settings_panel import SettingsPanel

__all__ = ["MarkDisplay"]


class MarkDisplay(SettingsPanel):
    def move_point_sizes(self, header):
        self.point_sizes = {
            "base_point_size": self.s_ptsize,
            "active_point_size": self.s_active_pt,
            "inactive_point_size": self.s_inactive_pt,
        }
        form = QFormLayout()
        old_form = self.s_ptsize.parentWidget().findChild(QFormLayout)
        for label, control in zip(("Source cloud", "Active group", "Other groups"), self.point_sizes.values()):
            old_label = old_form.takeRow(control).labelItem.widget()
            self.win._settings_help_targets.pop(old_label, None)
            old_label.hide()
            old_label.deleteLater()
            tip = self.win._settings_help_targets.pop(control, "")
            control.removeEventFilter(self.win)
            control.setToolTip(tip)
            form.addRow(label, control)
            control.valueChanged.connect(self._apply_point_sizes)
        self.plot_settings = PlotSettings(header, "3D point sizes", form, overlay=False)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 4, 0)
        hint = QLabel("P : Pick")
        hint.setContentsMargins(6, 0, 0, 0)
        layout.addWidget(hint)
        layout.addStretch()
        layout.addWidget(self.plot_settings)

    def _apply_point_sizes(self):
        # Leave any staged detection and downsampling controls to Settings → Apply.
        values = {name: control.value() for name, control in self.point_sizes.items()}
        self.win.settings.view = replace(self.win.settings.view, **values)
        self.win.view_inputs_changed()
