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
from cloudet.gui.common.settings_draft import SettingsForm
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

    def __init__(self, page):
        self.page = page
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

        settings = self.page.state.settings
        self.detection = DetectionForm(settings.detection)
        self.s_radius = self.detection.search_radius
        self._add_marker_settings()
        self._add_merge_setting()
        form_layout.addWidget(self.detection.card)
        form_layout.addStretch()
        self._build_help(layout)
        self._build_actions(layout)
        self._observe_controls()
        self.form = SettingsForm(lambda: self.page.window().files, self._form, self._write_values,
                                 self.apply_btn, self.settings_dirty_label)
        self.form.load(replace(settings))
        return page

    def _add_marker_settings(self):
        height_tip = f"Default: {CloudetSettings().features.height_mm:g} mm"
        self.feature_height = decimal_spin_box(
            self.page.state.settings.features.height_mm, lo=-50.0, hi=50.0, step=0.05, tip_text=height_tip,
        )
        self.feature_height.setSuffix(" mm")
        label = settings_label("Default step height for Detect on face", height_tip)
        label.setWordWrap(True)
        self.detection.layout.addRow(label, self.feature_height)
        tip = f"Default: {CloudetSettings().markers.centre_warning_mm:g} mm"
        value = self.page.state.settings.markers.centre_warning_mm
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

    def _add_merge_setting(self):
        value = self.page.state.settings.rules.mark_merge_opening_mm
        default = CloudetSettings().rules.mark_merge_opening_mm
        tip = (f"Default: {default:g} mm\n"
               "The uncertainty covers the fit from sampled points, without a surface roughness term.")
        self.merge_opening = decimal_spin_box(value, dec=3, tip_text=tip)
        self.merge_opening.setSuffix(" mm")
        label = settings_label("Confirm Merge if opening − 2σ exceeds", tip)
        label.setWordWrap(True)
        self.detection.layout.addRow(label, self.merge_opening)

    def _build_actions(self, layout):
        row = QHBoxLayout()
        self.restore_btn = QPushButton("Restore defaults")
        self.restore_btn.clicked.connect(lambda: self.page.window().guard(self.restore, workspace="mark"))
        row.addWidget(self.restore_btn)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("primaryBtn")
        self.apply_btn.clicked.connect(lambda: self.page.window().guard(self.apply, workspace="mark"))
        row.addWidget(self.apply_btn)
        self.settings_dirty_label = QLabel("")
        self.settings_dirty_label.setObjectName("muted")
        row.addWidget(self.settings_dirty_label)
        row.addStretch()
        layout.addLayout(row)

    def _observe_controls(self):
        self.controls = (*self.detection.controls, self.feature_height, self.sticker_centre_warning, self.merge_opening)
        for control in self.controls:
            if isinstance(control, QCheckBox):
                changed = control.toggled
            elif isinstance(control, QComboBox):
                changed = control.currentTextChanged
            else:
                changed = control.valueChanged
            changed.connect(self.changed)

    def _form(self):
        current = self.page.state.settings
        markers = replace(current.markers, centre_warning_mm=self.sticker_centre_warning.value())
        features = replace(current.features, height_mm=self.feature_height.value())
        sections = {"detection": self.detection.read(current.detection), "features": features, "markers": markers}
        fields_by_section = {name: {field.name: getattr(values, field.name) for field in fields(values)}
                             for name, values in sections.items()}
        fields_by_section["rules"] = {"mark_merge_opening_mm": self.merge_opening.value()}
        return fields_by_section

    def changed(self, *_):
        """Show how many draft edits would be saved by Apply."""
        self.form.changed()

    def _write_values(self, settings):
        with ExitStack() as blockers:
            for control in self.controls:
                blockers.enter_context(QSignalBlocker(control))
            self.detection.write(settings.detection)
            self.feature_height.setValue(settings.features.height_mm)
            self.sticker_centre_warning.setValue(settings.markers.centre_warning_mm)
            self.merge_opening.setValue(settings.rules.mark_merge_opening_mm)

    def write_form(self):
        """Replace the draft and record the new settings it was read from."""
        self.form.load(replace(self.page.state.settings))

    def restore(self):
        """Put defaults in the controls for the user to apply later."""
        self.form.restore(CloudetSettings())

    def apply(self):
        """Save only this form's edited fields and update the necessary views."""
        page = self.page
        page.window().status_now("Applying Mark settings …", workspace="mark")
        applied = self.form.save(warn=lambda message: page.window().status(message, workspace="mark"))
        patch, current, saved = applied.patch, applied.before, applied.saved
        page.window().files.publish_settings(saved)
        summary = self._apply_detection(saved)
        page.state.settings.markers = saved.markers
        page.state.settings.features = saved.features
        page.state.settings.rules = saved.rules
        if "features" in patch.sections:
            page.face.features.sync_feature_controls()
            height_message = f"default step height {saved.features.height_mm:g} mm"
            summary = height_message if summary == "unchanged" else f"{summary} · {height_message}"
        if patch.sections.get("markers"):
            page.stickers.refresh_marker_rows(reload_disk=False)
            old = current.markers.centre_warning_mm
            new = saved.markers.centre_warning_mm
            message = f"sticker centre warning {old:g} → {new:g} mm: Markers updates the warnings"
            summary = message if summary == "unchanged" else f"{summary} · {message}"
        self.write_form()
        page.window().status(f"settings applied and saved (settings.json) · {summary}", workspace="mark")
        return summary

    def _apply_detection(self, saved):
        page = self.page
        previous = page.state.settings.detection
        page.state.settings.detection = saved.detection
        if not isclose(previous.local_radius_mm, saved.detection.local_radius_mm, rel_tol=1e-9, abs_tol=1e-9):
            page.state.attach_to_cloud(page.state.full_points, grid=None)
            return "detection, grid rebuild on next pick"
        return "detection" if previous != saved.detection else "unchanged"
