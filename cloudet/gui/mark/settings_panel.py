"""Apply the Mark form without overwriting settings saved elsewhere."""

from contextlib import ExitStack
from dataclasses import fields, replace

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from cloudet.core.array_backend import set_default_backend
from cloudet.core.neighbors import resolve_display_backend
from cloudet.data.store import CloudetSettings, save_settings_changes
from cloudet.data.spatial_cache import display_key
from cloudet.gui.common.plot_settings import PlotSettings
from cloudet.gui.mark.cloud_access import display_cloud
from cloudet.gui.mark.detection_form import DetectionForm
from cloudet.gui.mark.display_form import DisplayForm
from cloudet.gui.mark.settings_widgets import decimal_spin_box, settings_label
from cloudet.mark.settings_apply import classify_settings_apply


_SETTINGS_HELP = """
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


class MarkSettings:
    """Settings form and 3D display controls for the Mark workspace."""

    def __init__(self, host):
        self.host = host
        self.applied_form = None
        self.applied_settings = None

    def build_tab(self):
        """Build the editable sections above their fixed instructions and actions."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        form_layout = QVBoxLayout(body)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)
        scroll.setWidget(body)
        layout.addWidget(scroll, stretch=1)

        settings = self.host.settings
        self.detection = DetectionForm(settings.detection)
        self.display = DisplayForm(settings.view)
        self.s_radius = self.detection.search_radius
        self.s_ptsize = self.display.source_point_size
        self.s_voxel = self.display.voxel_size
        self._add_centre_warning()
        form_layout.addWidget(self.detection.card)
        form_layout.addWidget(self.display.card)
        form_layout.addStretch()
        self._build_help(layout)
        self._build_actions(layout)
        self._observe_controls()
        self.applied_form = self._form()
        self.applied_settings = replace(settings)
        return page

    def _add_centre_warning(self):
        tip = f"Default: {CloudetSettings().markers.centre_warning_mm:g} mm"
        value = self.host.settings.markers.centre_warning_mm
        self.sticker_centre_warning = decimal_spin_box(value, dec=2, tip_text=tip)
        self.sticker_centre_warning.setSuffix(" mm")
        label = settings_label("Warn when the two sticker centres differ by more than", tip)
        label.setWordWrap(True)
        self.detection.layout.addRow(label, self.sticker_centre_warning)

    def _build_help(self, layout):
        card = QFrame()
        card.setObjectName("card")
        help_layout = QVBoxLayout(card)
        help_layout.setContentsMargins(10, 8, 10, 8)
        title = QLabel("HELP")
        title.setObjectName("sectionTitle")
        help_layout.addWidget(title)
        instructions = QLabel(_SETTINGS_HELP)
        instructions.setWordWrap(True)
        instructions.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        instructions.setMinimumWidth(0)
        instructions.setMinimumHeight(125)
        instructions.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        help_layout.addWidget(instructions)
        self.host.settings_help_label = instructions
        layout.addWidget(card)

    def _build_actions(self, layout):
        row = QHBoxLayout()
        self.restore_btn = QPushButton("Restore defaults")
        self.restore_btn.clicked.connect(lambda: self.host.guard(self.restore, busy=False))
        row.addWidget(self.restore_btn)
        self.host.apply_btn = QPushButton("Apply")
        self.host.apply_btn.setObjectName("primaryBtn")
        self.host.apply_btn.clicked.connect(lambda: self.host.guard(self.apply, busy=False))
        row.addWidget(self.host.apply_btn)
        self.host.settings_dirty_label = QLabel("")
        self.host.settings_dirty_label.setObjectName("muted")
        row.addWidget(self.host.settings_dirty_label)
        row.addStretch()
        layout.addLayout(row)

    def _observe_controls(self):
        self.controls = (*self.detection.controls, *self.display.controls, self.sticker_centre_warning)
        for control in self.controls:
            if isinstance(control, QCheckBox):
                changed = control.toggled
            elif isinstance(control, QComboBox):
                changed = control.currentTextChanged
            else:
                changed = control.valueChanged
            changed.connect(lambda *_: self.host.set_settings_dirty(True))
        self.host.set_settings_dirty(False)

    def _form(self):
        current = self.host.settings
        markers = replace(current.markers, centre_warning_mm=self.sticker_centre_warning.value())
        return self.detection.read(current.detection), self.read_view_form(), markers

    def read_view_form(self):
        """Read the display editors, retaining view options outside Settings."""
        return self.display.read(self.host.settings.view)

    def changed_fields(self):
        """Return field-level changes for Detection, Display and the sticker warning."""
        if self.applied_form is None:
            return {}, {}, {}
        return tuple({field.name: getattr(current, field.name) for field in fields(current)
                      if getattr(previous, field.name) != getattr(current, field.name)}
                     for previous, current in zip(self.applied_form, self._form()))

    def _write_values(self, settings):
        with ExitStack() as blockers:
            for control in self.controls:
                blockers.enter_context(QSignalBlocker(control))
            self.detection.write(settings.detection)
            self.display.write(settings.view)
            self.sticker_centre_warning.setValue(settings.markers.centre_warning_mm)
        self.host.feature_panel.sync_feature_controls()

    def write_form(self):
        """Replace the draft and record the new settings it was read from."""
        self._write_values(self.host.settings)
        self.applied_form = self._form()
        self.applied_settings = replace(self.host.settings)
        self.host.set_settings_dirty(False)

    def restore(self):
        """Put defaults in the controls for the user to apply later."""
        self._write_values(CloudetSettings())
        self.host.set_settings_dirty(True)

    def apply(self):
        """Save only this form's edited fields and update the necessary views."""
        self.host.run_mark_operation(self._apply_steps())

    def _apply_steps(self):
        host = self.host
        host.status_now("Applying Mark settings …")
        detection, view, markers = self.changed_fields()
        current = self.applied_settings
        after = replace(current, detection=replace(current.detection, **detection),
                        view=replace(current.view, **view), markers=replace(current.markers, **markers))
        saved = save_settings_changes(host.project_root or host.project_dir, current, after, warn=host.status,
                                     sections=("detection", "view", "markers"))
        summary = yield from self._apply_display_effects(saved)
        host.settings.markers = saved.markers
        host.outer.project_state.update(settings=saved)
        if markers:
            host.scans_panel.refresh_marker_rows(reload_disk=False, clouds=False)
            old = current.markers.centre_warning_mm
            new = saved.markers.centre_warning_mm
            message = f"sticker centre warning {old:g} → {new:g} mm: Markers updates the warnings"
            summary = message if summary == "unchanged" else f"{summary} · {message}"
        self.write_form()
        host.status(f"settings applied and saved (settings.json) · {summary}")
        return summary

    def _apply_display_effects(self, saved):
        host = self.host
        effects = classify_settings_apply(host.settings.detection, saved.detection, host.settings.view, saved.view)
        host.settings.detection = saved.detection
        host.settings.view = saved.view
        set_default_backend(saved.detection.compute_backend)
        if effects.invalidate_grid:
            host.attach_to_cloud(host.full_points, grid=None)
        if effects.refresh_display:
            host.status_now("Refreshing the display — please wait …")
            backend = resolve_display_backend(saved.view.display_downsample_backend)
            if len(host.full_points) and host.base_display_xyz is None:
                points, source = host.full_points, host.groups_panel.source_cloud_path()
                cache = host.scans_panel.scan_cache_dir()
                configuration = display_key(saved.view)
                display = yield lambda: display_cloud(points, source, cache, configuration)
                host.attach_to_cloud(points, display=display, display_key=configuration)
            else:
                host.view_inputs_changed()
            host.refresh_source_metadata()
            summary = f"display refreshed via {backend}; showing {host.display_point_count:,} pts"
        elif effects.update_point_sizes:
            host.view_inputs_changed()
            summary = "point sizes updated"
        elif effects.detection_changed:
            summary = "detection, grid rebuild on next pick" if effects.invalidate_grid else "detection"
        elif effects.view_changed:
            summary = "view (no redraw)"
        else:
            summary = "unchanged"
        host.status(f"settings applied ({summary})")
        host.set_settings_dirty(False)
        return summary

    def move_point_sizes(self, header):
        """Place the existing point-size editors in the gear above the 3D view."""
        self.point_sizes = self.display.point_sizes
        form = QFormLayout()
        original = self.s_ptsize.parentWidget().findChild(QFormLayout)
        for label, control in zip(("Source cloud", "Active group", "Other groups"), self.point_sizes.values()):
            old_label = original.takeRow(control).labelItem.widget()
            old_label.hide()
            old_label.deleteLater()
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
        # Staged detection and downsampling controls still take effect only on Apply.
        values = {name: control.value() for name, control in self.point_sizes.items()}
        self.host.settings.view = replace(self.host.settings.view, **values)
        self.host.view_inputs_changed()
