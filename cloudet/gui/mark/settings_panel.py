"""Apply the Mark form without overwriting settings saved elsewhere."""

from contextlib import ExitStack
from dataclasses import fields, replace

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from math import isclose

from cloudet.data.settings import CloudetSettings
from cloudet.gui.common.settings_draft import SettingsDraft
from cloudet.gui.mark.detection_form import DetectionForm
from cloudet.gui.mark.settings_widgets import decimal_spin_box, settings_label


_SETTINGS_HELP = """
<div>
<b>SETTINGS WORKFLOW</b>
<p>
1. Press <b>P</b> to test a pick with the current values.<br>
2. Change Detection only when face extraction needs adjustment.<br>
3. Press <b>Apply</b> to use and save the changes in this project.
</p>
<span style='color: #777;'>Hover a setting for what it controls.</span>
</div>
"""


class MarkSettings:
    """Edit the project settings used for Mark calculations."""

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
        self.s_radius = self.detection.search_radius
        self._add_marker_settings()
        form_layout.addWidget(self.detection.card)
        form_layout.addStretch()
        self._build_help(layout)
        self._build_actions(layout)
        self._observe_controls()
        self.draft.record(replace(settings), self._form())
        return page

    def _add_marker_settings(self):
        height_tip = f"Default: {CloudetSettings().features.height_mm:g} mm"
        self.feature_height = decimal_spin_box(
            self.host.state.settings.features.height_mm, lo=-50.0, hi=50.0, step=0.05, tip_text=height_tip,
        )
        self.feature_height.setSuffix(" mm")
        label = settings_label("Default step height for Detect on face", height_tip)
        label.setWordWrap(True)
        self.detection.layout.addRow(label, self.feature_height)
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
        self.controls = (*self.detection.controls, self.feature_height, self.sticker_centre_warning)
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
        features = replace(current.features, height_mm=self.feature_height.value())
        sections = {"detection": self.detection.read(current.detection), "features": features, "markers": markers}
        return {name: {field.name: getattr(values, field.name) for field in fields(values)}
                for name, values in sections.items()}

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
            self.feature_height.setValue(settings.features.height_mm)
            self.sticker_centre_warning.setValue(settings.markers.centre_warning_mm)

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
        host = self.host
        host.window().status_now("Applying Mark settings …", workspace="mark")
        patch = self.draft.changes(self._form())
        current = self.draft.saved
        saved = host.window().files.save_settings_patch(
            current, patch, warn=lambda message: host.window().status(message, workspace="mark"),
        )
        host.window().files.publish_settings(saved)
        summary = self._apply_detection(saved)
        host.state.settings.markers = saved.markers
        host.state.settings.features = saved.features
        if "features" in patch.sections:
            host.uv_panel.features.sync_feature_controls()
            height_message = f"default step height {saved.features.height_mm:g} mm"
            summary = height_message if summary == "unchanged" else f"{summary} · {height_message}"
        if patch.sections.get("markers"):
            host.stickers.refresh_marker_rows(reload_disk=False)
            old = current.markers.centre_warning_mm
            new = saved.markers.centre_warning_mm
            message = f"sticker centre warning {old:g} → {new:g} mm: Markers updates the warnings"
            summary = message if summary == "unchanged" else f"{summary} · {message}"
        self.write_form()
        host.window().status(f"settings applied and saved (settings.json) · {summary}", workspace="mark")
        return summary

    def _apply_detection(self, saved):
        host = self.host
        previous = host.state.settings.detection
        host.state.settings.detection = saved.detection
        if not isclose(previous.local_radius_mm, saved.detection.local_radius_mm, rel_tol=1e-9, abs_tol=1e-9):
            host.state.attach_to_cloud(host.state.full_points, grid=None)
            return "detection, grid rebuild on next pick"
        return "detection" if previous != saved.detection else "unchanged"
