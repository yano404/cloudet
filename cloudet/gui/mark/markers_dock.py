"""Show the Markers table, export options, and related actions."""

from dataclasses import dataclass
from typing import Callable

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from cloudet.gui.common.widgets import UI_STYLE
from cloudet.gui.mark.marker_observations import ALL_CLASSES, MarkerObservations


@dataclass(frozen=True)
class MarkerActions:
    """Commands invoked by the table without needing access to the project model."""

    open_row: Callable
    refresh: Callable
    measure: Callable
    export: Callable
    options_changed: Callable
    class_changed: Callable
    show_warnings: Callable
    scan_filter_changed: Callable
    enter_observations: Callable | None = None


class MarkersDock(QDockWidget):
    """Build the marker observations and controls for a scan workspace."""

    def __init__(self, parent, commands):
        has_manual_entry = commands.enter_observations is not None
        super().__init__("Markers" if has_manual_entry else "Markers of this scan", parent)
        self._manual = has_manual_entry
        self.setObjectName("dockMarkers")
        self.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.setStyleSheet(UI_STYLE)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        if self._manual:
            heading = QLabel("MARKERS")
            heading.setObjectName("sectionTitle")
            layout.addWidget(heading)
        layout.addLayout(self._summary(commands))
        layout.addLayout(self._filters(commands))
        tooltip = (
            "Double-click: a sticker opens its scan and circle; another class opens Enter markers… at that row."
            if self._manual else "Double-click a sticker to open its scan and circle."
        )
        self.table = MarkerObservations(on_open=commands.open_row, tooltip=tooltip)
        if not self._manual:
            self.table.model().layoutChanged.connect(commands.scan_filter_changed)
        layout.addWidget(self.table, stretch=1)
        layout.addLayout(self._buttons(commands))
        self.setWidget(page)
        self.setMinimumWidth(340)

    def _summary(self, commands):
        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        self.warnings = QPushButton("Warnings…")
        self.warnings.setObjectName("secondaryBtn")
        self.warnings.setEnabled(False)
        self.warnings.setToolTip("The export's warnings (stickers fitted twice, names that disagree, circles not "
                                 "exported or exported with warnings). Each row's Status has its own.")
        self.warnings.clicked.connect(commands.show_warnings)
        row = QHBoxLayout()
        row.addWidget(self.summary, stretch=1)
        row.addWidget(self.warnings)
        return row

    def _filters(self, commands):
        row = QHBoxLayout()
        row.addWidget(QLabel("Φ (mm)"))
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0.0, 500.0)
        self.diameter.setDecimals(2)
        self.diameter.setValue(20.32)
        self.diameter.setToolTip("Only circular features of this diameter are exported (0 = any).")
        row.addWidget(self.diameter)
        row.addWidget(QLabel("σ (mm)"))
        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0.001, 10.0)
        self.sigma.setDecimals(3)
        self.sigma.setSingleStep(0.01)
        self.sigma.setValue(0.1)
        self.sigma.setToolTip("A-priori sticker noise per coordinate written to markers.json.")
        row.addWidget(self.sigma)
        self.include_warned = QCheckBox("include warned")
        self.include_warned.setToolTip("Also export circles whose fit has quality warnings.")
        row.addWidget(self.include_warned)
        row.addStretch()
        row.addWidget(QLabel("Class"))
        self.classes = QComboBox()
        self.classes.addItem(ALL_CLASSES)
        self.classes.setToolTip("Show the markers of one class (sticker, cone, …) or all.")
        self.classes.currentIndexChanged.connect(commands.class_changed)
        row.addWidget(self.classes)
        self.diameter.valueChanged.connect(commands.options_changed)
        self.sigma.valueChanged.connect(commands.options_changed)
        self.include_warned.toggled.connect(commands.options_changed)
        if not self._manual:
            self.all_scans = QCheckBox("all scans")
            self.all_scans.toggled.connect(commands.scan_filter_changed)
            row.addWidget(self.all_scans)
        return row

    def _buttons(self, commands):
        buttons = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.setObjectName("secondaryBtn")
        refresh.clicked.connect(commands.refresh)
        buttons.addWidget(refresh)
        if self._manual:
            enter = QPushButton("Enter markers…")
            enter.setObjectName("secondaryBtn")
            enter.setToolTip(
                "Type, paste or read (CSV) marker observations measured outside the point clouds, "
                "e.g. contact-probe cones, in each scan's frame. Saved to registration/markers.json "
                "(stickers are kept; previous file → .bak)."
            )
            enter.clicked.connect(commands.enter_observations)
            buttons.addWidget(enter)
        self.measure = QPushButton("Measure marker points")
        self.measure.setObjectName("secondaryBtn")
        self.measure.setToolTip(
            "Open scan: measure every sticker's marker point from the scan's points: the local face "
            "around it (ring 1.3–2.1 R) and the height of its silver dot above it (within 3 mm). "
            "Circles made before that have none and are not exported. Save the scan to keep it."
        )
        self.measure.clicked.connect(commands.measure)
        buttons.addWidget(self.measure)
        self.export = QPushButton("Export markers…")
        self.export.setObjectName("primaryBtn")
        if self._manual:
            self.export.setToolTip(
                "Write the markers to registration/markers.json: the exported circles of all scans as "
                "stickers, and the hand-entered markers (Enter markers…) as they are in the table "
                "(previous file → .bak). Saving the scans (Ctrl+S) writes the same, without asking; this button "
                "asks first and lists what is not written."
            )
        else:
            self.export.setToolTip(
                "Write the stickers from all scans to registration/markers.json and keep the cones. "
                "This button previews the export and lists what cannot be written."
            )
        self.export.clicked.connect(commands.export)
        buttons.addWidget(self.export)
        return buttons
