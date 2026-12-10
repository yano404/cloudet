"""Build the Face cards and its map display editors."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)

from cloudet.gui.common.plot_settings import PlotSettings
from cloudet.gui.mark.face_map_cache import FaceMapSettings
from cloudet.gui.mark.face_markers import FaceMarkers
from cloudet.gui.mark.marker_view_glyphs import FaceViewLegend


_FIT_STYLE = """
    QPushButton#secondaryBtn:hover:enabled {
        border-color: palette(dark);
    }
    QPushButton#secondaryBtn:checked:enabled {
        background: palette(highlight);
        border-color: palette(highlight);
        color: palette(highlighted-text);
    }
"""


def _card(title):
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(8, 4, 8, 4)
    layout.setSpacing(3)
    heading = QLabel(title)
    heading.setObjectName("sectionTitle")
    layout.addWidget(heading)
    body = QWidget(card)
    contents = QVBoxLayout(body)
    contents.setContentsMargins(0, 0, 0, 0)
    contents.setSpacing(6)
    layout.addWidget(body)
    return card, contents


def _button(text, tooltip, action):
    button = QPushButton(text)
    button.setObjectName("secondaryBtn")
    button.setToolTip(tooltip)
    button.setEnabled(False)
    button.clicked.connect(action)
    return button


class FaceControls:
    """Create the Face actions and reflect the editable state of its map."""

    def __init__(self, face, dock, features):
        self.face = face
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        fit, actions = _card("FIT")
        fit.setStyleSheet(_FIT_STYLE)
        actions.setSpacing(3)
        self.diameter = self._diameter_spin()
        self.diameter.valueChanged.connect(features.detection_inputs_changed)
        self.fit_marker = _button("Fit marker", "Press, then click near a marker centre on the map. Esc cancels.",
                                  face.toggle_marker_fit)
        self.fit_marker.setCheckable(True)
        self.fit_plane = _button("Fit plane in region", "Fit a plane to the points in the region. The original plane is kept.",
                                 face.fit_region_plane)
        self.fit_region = _button("Fit marker in region", "Fit the marker rim using only points in the selected region.",
                                  face.fit_region_marker)
        self.clear = _button("Clear region", "Clear the selected region.", face.clear_region_command)
        self.undo = _button("Undo plane in region", "Remove the last plane fitted in a region and return to the previous plane.",
                            face.undo_region_plane)
        QShortcut(QKeySequence(Qt.Key_Escape), dock, lambda: self.fit_marker.setChecked(False),
                  context=Qt.WidgetWithChildrenShortcut)
        self._marker_rows(actions, features, self.diameter)
        self.region_hint = QLabel()
        self.region_hint.setObjectName("muted")
        self.region_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        actions.addWidget(self.region_hint)
        region_row = QHBoxLayout()
        region_row.addWidget(self.fit_region)
        region_row.addWidget(self.fit_plane)
        actions.addLayout(region_row)
        clear_row = QHBoxLayout()
        clear_row.addWidget(self.clear)
        clear_row.addWidget(self.undo)
        clear_row.addStretch()
        actions.addLayout(clear_row)
        layout.addWidget(fit)

        markers, contents = _card("MARKERS ON THIS FACE")
        self.markers = FaceMarkers(face)
        contents.addWidget(self.markers)
        contents.addWidget(FaceViewLegend())
        layout.addWidget(markers)

    @staticmethod
    def _diameter_spin():
        diameter = QDoubleSpinBox()
        diameter.setRange(0.01, 1.0e6)
        diameter.setDecimals(3)
        diameter.setValue(20.32)
        diameter.setToolTip("Marker / sticker drawing diameter (mm). Fit marker and Detect on face always lock Φ to this value.")
        return diameter

    def _marker_rows(self, layout, features, diameter):
        # Use the same editors for detection and fitting.
        height, detect = features.build_controls()
        diameter_row = QHBoxLayout()
        diameter_row.setSpacing(0)
        diameter_row.addWidget(QLabel("Φ (mm)"))
        diameter_row.addWidget(diameter, stretch=1)
        height_row = QHBoxLayout()
        height_row.setSpacing(0)
        height_row.addWidget(QLabel("step h (mm)"))
        height_row.addWidget(height, stretch=1)
        settings = QHBoxLayout()
        settings.addLayout(diameter_row)
        settings.addLayout(height_row)
        layout.addLayout(settings)
        buttons = QHBoxLayout()
        buttons.addWidget(detect)
        buttons.addWidget(self.fit_marker)
        layout.addLayout(buttons)

    def sync(self, *, current, region, count, error, can_undo):
        """Enable only the actions that have a suitable face or region."""
        self.fit_marker.setEnabled(current)
        if not current:
            self.fit_marker.setChecked(False)
        selected = current and region is not None
        for control in (self.fit_region, self.fit_plane):
            control.setEnabled(selected and error is None)
        self.clear.setEnabled(selected)
        self.undo.setEnabled(can_undo)
        if selected:
            u0, u1, v0, v1 = region
            detail = ("calculation failed" if error is not None else
                      "counting points …" if count is None else f"{count:,} points")
            self.region_hint.setText(f"region: {abs(u1-u0):.1f} × {abs(v1-v0):.1f} mm · {detail}")
        else:
            self.region_hint.setText("region: none · Cmd/Ctrl+drag on the map")
        self.region_hint.setToolTip(error or "")


class MapDisplay:
    """Edit the plot's bin size and range, committing typed bin values once."""

    def __init__(self, plot, request_update, range_changed):
        defaults = FaceMapSettings()
        self.bin_mm = QDoubleSpinBox()
        self.bin_mm.setRange(0.1, 20.0)
        self.bin_mm.setDecimals(2)
        self.bin_mm.setSingleStep(0.1)
        self.bin_mm.setValue(defaults.bin_mm)
        self.bin_mm.setSuffix(" mm")
        self.bin_mm.setToolTip(
            "Target residual-map bin pitch (mm per pixel) in the face plane "
            "(u–v). Smaller = finer; the grid is clamped to 8…1024 bins per axis on huge / tiny faces."
        )
        self.bin_mm.setKeyboardTracking(False)
        self._committed_bin = self.bin_mm.value()
        self._request_update = request_update
        self.range_um = QDoubleSpinBox()
        self.range_um.setRange(50.0, 5000.0)
        self.range_um.setDecimals(0)
        self.range_um.setSingleStep(50.0)
        self.range_um.setValue(defaults.range_mm * 1e3)
        self.range_um.setSuffix(" µm")
        self.range_um.setToolTip(
            "Colorbar / histogram half-range (±), and the height band of points "
            "shown on the plane residual map (stickers sit above the fit inliers). "
            "Does not change the plane fit. Raise for taller features."
        )
        form = QFormLayout()
        form.addRow("Bin size", self.bin_mm)
        form.addRow("Range ±", self.range_um)
        plot.setToolTip("Wheel: zoom. Drag: pan. Cmd/Ctrl+drag: select a region.")
        self.gear = PlotSettings(plot, "Map display", form)
        self.gear.popup.dismissed.connect(self.commit_bin)
        self.range_um.valueChanged.connect(lambda _value: range_changed(self.settings()))

    def settings(self):
        """Return the settings that the next map may use."""
        return FaceMapSettings(self._committed_bin, float(self.range_um.value()) * 1e-3)

    def commit_bin(self):
        """Read the typed bin size and request a map only when it changed."""
        self.bin_mm.interpretText()
        value = self.bin_mm.value()
        if value != self._committed_bin:
            self._committed_bin = value
            self._request_update()

    def handle_key(self, watched, event):
        """Commit Return in the bin field without closing the gear."""
        if (event.type() == event.Type.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and self.gear.popup.isVisible() and watched in (self.bin_mm, self.bin_mm.lineEdit())):
            self.commit_bin()
            return True
        return False
