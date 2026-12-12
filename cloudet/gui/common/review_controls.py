"""Construct the controls above the local overlap plots."""

from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QPushButton, QWidget

from cloudet.gui.common.plot_settings import PlotSettings
from cloudet.register.constants import PLANE_STEPS_UM, ZOOMS

CONTROL_TEXT = "QComboBox, QCheckBox, QLabel, QPushButton, QDoubleSpinBox { font-size: 11px; }"


def _scale_combo(initial):
    combo = QComboBox()
    for scale in ZOOMS:
        combo.addItem(f"×{scale}", scale)
    combo.setCurrentIndex(combo.findData(initial))
    combo.setToolTip("Heights magnified k times in the zoomed view")
    return combo


def _grid_step_combo():
    combo = QComboBox()
    combo.addItem("auto", None)
    for step in PLANE_STEPS_UM:
        combo.addItem(f"{step:g} µm", step)
    combo.setToolTip("The height grid's spacing (auto: from the heights and k)")
    return combo


def _length_editor(value, minimum, maximum, step, tooltip):
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(1)
    spin.setSuffix(" mm")
    spin.setValue(value)
    spin.setToolTip(tooltip)
    return spin


class ReviewControls:
    """Group zoom, map and section controls with their corresponding plots."""

    def __init__(self, view, plots, data, guard):
        self.k_combo = _scale_combo(data.k)
        self.k_combo.currentIndexChanged.connect(lambda _: guard(lambda: view.set_height_scale(self.k_combo.currentData())))
        self.planes = QCheckBox("height grid")
        self.planes.setChecked(data.show_planes)
        self.planes.setToolTip("Thin planes parallel to the face's plane at round heights (0 darker), each "
                               "labelled in µm: read a scan's height, and its tilt, against them")
        self.planes.toggled.connect(lambda on: guard(lambda: view.set_height_grid(on)))
        self.grid_step = _grid_step_combo()
        self.grid_step.currentIndexChanged.connect(lambda _: guard(lambda: view.set_grid_step(self.grid_step.currentData())))
        self.bins = QCheckBox("Bin medians")
        self.bins.setToolTip("Also draw each 5 mm bin's median height as a square")
        self.bins.toggled.connect(lambda on: guard(lambda: view.set_bin_medians(on)))
        self.zoom_header, self.zoom_settings = self._zoom_header()

        self.map_combo = QComboBox()
        self.map_combo.addItem("scans", "scans")
        self.map_combo.addItem("gaps", "gaps")
        self.map_combo.setToolTip("scans: where each scan's points are (its pick, or its points on the face), in its "
                                  "colour; gaps: how far the scans lie apart in each bin (max − min), or the chosen "
                                  "scan's gaps to the others")
        self.map_combo.currentIndexChanged.connect(lambda _: guard(lambda: view.set_map_mode(self.map_combo.currentData())))
        self.map_header = self._map_header(view.step, guard)
        projection = QFormLayout()
        projection.addRow("Show", self.map_combo)
        self.map_settings = PlotSettings(plots.proj_plot, "Map display", projection)

        self.band_spin = _length_editor(data.band_mm, 0.1, 20.0, 0.5,
                                       "The sections show every scan's points within this distance of their lines")
        self.band_spin.valueChanged.connect(lambda value: guard(lambda: view.set_section_band(value)))
        self.smooth_spin = _length_editor(data.smooth_mm, 0.5, 100.0, 1.0,
                                         "Each scan's line in the sections: the moving median of its points over this "
                                         "length along the line")
        self.smooth_spin.valueChanged.connect(lambda value: guard(lambda: view.set_median_length(value)))
        sections = QFormLayout()
        sections.addRow("Section sampling width ±", self.band_spin)
        sections.addRow("Median length", self.smooth_spin)
        self.section_settings = PlotSettings(plots.section_plot, "Section display (u and v)", sections)
        for spin in (self.band_spin, self.smooth_spin):
            spin.ensurePolished()
            spin.setMinimumWidth(spin.sizeHint().width())

    def _zoom_header(self):
        header = QWidget()
        header.setObjectName("zoomControls")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addStretch(1)
        layout.addSpacing(2)
        header.setStyleSheet(CONTROL_TEXT)
        form = QFormLayout()
        form.addRow("Height scale", self.k_combo)
        form.addRow(self.planes)
        form.addRow("Grid spacing", self.grid_step)
        form.addRow(self.bins)
        settings = PlotSettings(header, "Zoom display", form, overlay=False)
        layout.addWidget(settings)
        return header, settings

    def _map_header(self, move, guard):
        header = QWidget()
        header.setObjectName("mapControls")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addStretch(1)
        for text, axis, direction, tip in (("▲", "v", +1, "Move the horizontal line 5 mm up"),
                                          ("▼", "v", -1, "Move the horizontal line 5 mm down"),
                                          ("◀", "u", -1, "Move the vertical line 5 mm left"),
                                          ("▶", "u", +1, "Move the vertical line 5 mm right")):
            button = QPushButton(text)
            button.setFixedWidth(26)
            button.setToolTip(tip)
            button.clicked.connect(lambda _, a=axis, d=direction: guard(lambda: move(a, d)))
            layout.addWidget(button)
        header.setStyleSheet(CONTROL_TEXT)
        return header

    def dismiss(self, *_):
        """Close floating settings when the dock moves."""
        for gear in (self.zoom_settings, self.map_settings, self.section_settings):
            gear.popup.hide()
