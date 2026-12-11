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
from cloudet.data.display_points import prepare_display_points
from cloudet.data.spatial_cache import display_key
from cloudet.data.settings import CloudetSettings
from cloudet.gui.common.plot_settings import PlotSettings
from cloudet.gui.common.settings_draft import SettingsDraft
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
        self.draft = SettingsDraft()
        self.widget = self._build_tab()

    def _build_tab(self):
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

        settings = self.host.state.settings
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
        self.draft.record(replace(settings), self._form())
        return page

    def _add_centre_warning(self):
        tip = f"Default: {CloudetSettings().markers.centre_warning_mm:g} mm"
        value = self.host.state.settings.markers.centre_warning_mm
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
        self.settings_help_label = instructions
        layout.addWidget(card)

    def _build_actions(self, layout):
        row = QHBoxLayout()
        self.restore_btn = QPushButton("Restore defaults")
        self.restore_btn.clicked.connect(lambda: self.host.window().guard(self.restore, workspace="mark"))
        row.addWidget(self.restore_btn)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("primaryBtn")
        self.apply_btn.clicked.connect(lambda: self.host.window().guard(self.apply, workspace="mark"))
        row.addWidget(self.apply_btn)
        self.settings_dirty_label = QLabel("")
        self.settings_dirty_label.setObjectName("muted")
        row.addWidget(self.settings_dirty_label)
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
            changed.connect(self.changed)
        self._show_pending("")

    def _form(self):
        current = self.host.state.settings
        markers = replace(current.markers, centre_warning_mm=self.sticker_centre_warning.value())
        sections = {"detection": self.detection.read(current.detection), "view": self.read_view_form(), "markers": markers}
        return {name: {field.name: getattr(values, field.name) for field in fields(values)}
                for name, values in sections.items()}

    def read_view_form(self):
        """Read the display editors, retaining view options outside Settings."""
        return self.display.read(self.host.state.settings.view)

    def changed(self, *_):
        """Show how many draft edits would be saved by Apply."""
        patch = self.draft.changes(self._form())
        self._show_pending(patch.pending_text())

    def _show_pending(self, message):
        self.settings_dirty_label.setText(message)
        self.apply_btn.setEnabled(bool(message))

    def _write_values(self, settings):
        with ExitStack() as blockers:
            for control in self.controls:
                blockers.enter_context(QSignalBlocker(control))
            self.detection.write(settings.detection)
            self.display.write(settings.view)
            self.sticker_centre_warning.setValue(settings.markers.centre_warning_mm)
        self.host.uv_panel.features.sync_feature_controls()

    def write_form(self):
        """Replace the draft and record the new settings it was read from."""
        self._write_values(self.host.state.settings)
        self.draft.record(replace(self.host.state.settings), self._form())
        self._show_pending("")

    def restore(self):
        """Put defaults in the controls for the user to apply later."""
        self._write_values(CloudetSettings())
        self.changed()

    def apply(self):
        """Save only this form's edited fields and update the necessary views."""
        self.host.run_mark_operation(self._apply_steps())

    def _apply_steps(self):
        host = self.host
        host.window().status_now("Applying Mark settings …", workspace="mark")
        patch = self.draft.changes(self._form())
        current = self.draft.saved
        saved = host.window().files.save_settings_patch(
            current, patch, warn=lambda message: host.window().status(message, workspace="mark"),
        )
        host.window().files.publish_settings(saved)
        summary = yield from self._apply_display_effects(saved)
        host.state.settings.markers = saved.markers
        if patch.sections.get("markers"):
            host.stickers.refresh_marker_rows(reload_disk=False)
            old = current.markers.centre_warning_mm
            new = saved.markers.centre_warning_mm
            message = f"sticker centre warning {old:g} → {new:g} mm: Markers updates the warnings"
            summary = message if summary == "unchanged" else f"{summary} · {message}"
        self.write_form()
        host.window().status(f"settings applied and saved (settings.json) · {summary}", workspace="mark")
        return summary

    def _apply_display_effects(self, saved):
        host = self.host
        effects = classify_settings_apply(host.state.settings.detection, saved.detection, host.state.settings.view, saved.view)
        host.state.settings.detection = saved.detection
        host.state.settings.view = saved.view
        set_default_backend(saved.detection.compute_backend)
        if effects.invalidate_grid:
            host.state.attach_to_cloud(host.state.full_points, grid=None)
        if effects.refresh_display:
            host.window().status_now("Refreshing the display — please wait …", workspace="mark")
            backend = resolve_display_backend(saved.view.display_downsample_backend)
            if len(host.state.full_points) and host.state.base_display_xyz is None:
                points, source = host.state.full_points, host.groups_panel.cloud.source_cloud_path()
                cache = host.scans_panel.scan_cache_dir()
                configuration = display_key(saved.view)
                display = yield lambda: prepare_display_points(cache, source, len(points), lambda: points, configuration).points
                host.state.attach_to_cloud(points, display=display, display_key=configuration)
            else:
                host.state.view_inputs_changed()
            summary = f"display refreshed via {backend}; showing {host.state.display_point_count:,} pts"
        elif effects.update_point_sizes:
            host.state.view_inputs_changed()
            summary = "point sizes updated"
        elif effects.detection_changed:
            summary = "detection, grid rebuild on next pick" if effects.invalidate_grid else "detection"
        elif effects.view_changed:
            summary = "view (no redraw)"
        else:
            summary = "unchanged"
        host.window().status(f"settings applied ({summary})", workspace="mark")
        self._show_pending("")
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
        self.host.state.settings.view = replace(self.host.state.settings.view, **values)
        self.host.state.view_inputs_changed()
