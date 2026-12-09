"""Move the appearance settings of Mark's 3D view to its gear."""

from dataclasses import fields, replace

from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QPushButton

from cloudet.app2.plot_settings import PlotSettings
from cloudet.data.store import CloudetSettings, save_settings_changes
from cloudet.ui.settings_panel import SettingsPanel, decimal_spin_box

MARK_SETTINGS_HELP = """
<div>
<b>SETTINGS WORKFLOW</b>
<p>
1. Press <b>P</b> to test a pick with the current values.<br>
2. Change Detection only when face extraction needs adjustment.<br>
3. Change Display to improve view density or interaction speed.<br>
4. Press <b>Apply</b> to use and save the changes in this project.
</p>
<span style='color: #777;'>Hover a setting for what it controls.</span>
</div>
"""

__all__ = ["MarkDisplay"]


class MarkDisplay(SettingsPanel):
    use_wait_cursor = False
    native_settings_tooltips = True

    def __init__(self, win):
        super().__init__(win)
        self.applied_form = None
        self.applied_settings = None
        self.applying = None

    def build_tab(self):
        tab = super().build_tab()
        self.applied_form = self._form()
        self.applied_settings = replace(self.win.settings)
        return tab

    def detection_form(self):
        card, form = super().detection_form()
        tip = f"Default: {CloudetSettings().markers.centre_warning_mm:g} mm"
        self.sticker_centre_warning = decimal_spin_box(self.win.settings.markers.centre_warning_mm, dec=2, tip_text=tip)
        label = self._settings_label("Warn when the two sticker centres differ by more than", tip)
        label.setWordWrap(True)
        self.sticker_centre_warning.setSuffix(" mm")
        self.sticker_centre_warning.valueChanged.connect(lambda *_: self.win.set_settings_dirty(True))
        form.addRow(label, self.sticker_centre_warning)
        return card, form

    def build_settings_help(self, layout):
        super().build_settings_help(layout)
        self.win.settings_help_label.setText(MARK_SETTINGS_HELP)

    def _build_settings_buttons(self, layout):
        row = QHBoxLayout()
        self.restore_btn = QPushButton("Restore defaults")
        self.restore_btn.clicked.connect(lambda: self.win.guard(self.restore, busy=False))
        row.addWidget(self.restore_btn)
        self.win.apply_btn = QPushButton("Apply")
        self.win.apply_btn.setObjectName("primaryBtn")
        self.win.apply_btn.clicked.connect(lambda: self.win.guard(self.apply, busy=False))
        row.addWidget(self.win.apply_btn)
        self.win.settings_dirty_label = QLabel("")
        self.win.settings_dirty_label.setObjectName("muted")
        row.addWidget(self.win.settings_dirty_label)
        row.addStretch()
        layout.addLayout(row)

    def _form(self):
        markers = replace(self.win.settings.markers, centre_warning_mm=self.sticker_centre_warning.value())
        return super().read_detection_form(), super().read_view_form(), markers

    def changed_fields(self):
        if self.applied_form is None:
            return {}, {}, {}
        return tuple({f.name: getattr(new, f.name) for f in fields(new)
                      if getattr(old, f.name) != getattr(new, f.name)}
                     for old, new in zip(self.applied_form, self._form()))

    def write_form(self):
        super().write_form()
        self.sticker_centre_warning.setValue(self.win.settings.markers.centre_warning_mm)
        self.applied_form = self._form()
        self.applied_settings = replace(self.win.settings)
        self.win.set_settings_dirty(False)

    def restore(self):
        settings = self.win.settings
        try:
            defaults = CloudetSettings()
            self.win.settings = replace(settings, detection=defaults.detection, view=defaults.view)
            super().write_form()
            self.sticker_centre_warning.setValue(defaults.markers.centre_warning_mm)
        finally:
            self.win.settings = settings
        self.win.set_settings_dirty(True)

    def read_detection_form(self):
        return super().read_detection_form() if self.applying is None else self.applying.detection

    def read_view_form(self):
        return super().read_view_form() if self.applying is None else self.applying.view

    def apply(self):
        self.win.status_now("Applying Mark settings …")
        detection, view, markers = self.changed_fields()
        root = self.win.project_root or self.win.project_dir
        current = self.applied_settings
        after = replace(current, detection=replace(current.detection, **detection),
                        view=replace(current.view, **view), markers=replace(current.markers, **markers))
        self.applying = save_settings_changes(root, current, after, warn=self.win.status,
                                              sections=("detection", "view", "markers"))
        try:
            summary = super().apply()
            self.win.settings.markers = self.applying.markers
            self.win.outer.project_state.update(settings=self.applying)
            if markers:
                self.win.scans_panel.refresh_marker_rows(reload_disk=False, clouds=False)
                old = current.markers.centre_warning_mm
                new = self.applying.markers.centre_warning_mm
                message = f"sticker centre warning {old:g} → {new:g} mm: Markers updates the warnings"
                summary = message if summary == "unchanged" else f"{summary} · {message}"
            self.write_form()
        finally:
            self.applying = None
        self.win.status(f"settings applied and saved (settings.json) · {summary}")
        return summary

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
            tip = self.win._settings_help_targets.pop(control, control.toolTip())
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
