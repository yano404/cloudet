"""Edit display and performance preferences without a project."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QStackedWidget, QStyle, QToolBar, QVBoxLayout, QWidget,
)

from cloudet.core.array_backend import cupy_available

from .point_sizes import PointSizes
from .preferences import CACHE_FIELD, COMPUTE_CHOICES, COMPUTE_FIELD, DISPLAY_FIELDS, DOWNSAMPLING_CHOICES, POINT_SIZE_FIELDS


class PreferencesDialog(QDialog):
    """Provide two pages of immediately applied local settings."""

    def __init__(self, preferences, parent):
        super().__init__(parent)
        self.preferences = preferences
        self.setWindowTitle("Settings")
        layout = QVBoxLayout(self)
        self.pages = QStackedWidget()
        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        group = QActionGroup(self)
        layout.addWidget(toolbar)
        layout.addWidget(self.pages, 1)
        self._add_page(toolbar, group, "3D display", QStyle.SP_DesktopIcon, self._display_page())
        self._add_page(toolbar, group, "Performance", QStyle.SP_ComputerIcon, self._performance_page())
        group.actions()[0].setChecked(True)
        self.preferences.changed.connect(self._reload)
        self._reload()

    def _add_page(self, toolbar, group, title, icon, widget):
        index = self.pages.addWidget(widget)
        action = toolbar.addAction(self.style().standardIcon(icon), title)
        action.setCheckable(True)
        group.addAction(action)
        action.triggered.connect(lambda _checked=False: self.pages.setCurrentIndex(index))

    def _display_page(self):
        page, layout = self._page()
        self.sizes = PointSizes(self.preferences.view, self.preferences.update)
        layout.addWidget(self._group("Point size when a scan opens", self.sizes.form,
                         "The gear in each 3D view still changes the size right away."))
        form = QFormLayout()
        self.voxel_size = QDoubleSpinBox()
        self.voxel_size.setRange(0, 1000)
        self.voxel_size.setDecimals(3)
        self.voxel_size.setSuffix(" mm")
        self.voxel_size.valueChanged.connect(lambda value: self.preferences.update(display_voxel_size_mm=value))
        form.addRow("Display voxel size", self.voxel_size)
        self.open_limit = self._point_limit(form, "Maximum points for the open scan", "display_max_points", 100_000)
        self.placed_limit = self._point_limit(form, "Maximum points per placed scan", "overlay_max_points", 10_000)
        self.placed_limit.setToolTip("Register and Measure draw every placed scan with this limit.")
        self.downsampling = self._choice(form, "Downsampling method", "display_downsample_backend", DOWNSAMPLING_CHOICES)
        self._show_gpu_availability(self.downsampling)
        layout.addWidget(self._group("Points drawn", form, "Register and Measure draw every placed scan with this limit."))
        self._footer(layout, (*POINT_SIZE_FIELDS, *DISPLAY_FIELDS))
        return page

    def _performance_page(self):
        page, layout = self._page()
        form = QFormLayout()
        self.compute = self._choice(form, "Compute on", COMPUTE_FIELD, COMPUTE_CHOICES)
        self._show_gpu_availability(self.compute)
        form.addRow(self._description("The one used is saved with each result."))
        self.cache_limit = self._point_limit(form, "Keep scans in memory up to", CACHE_FIELD, 0)
        self.cache_limit.setSuffix(" points")
        form.addRow(self._description("Speeds up switching scans in Mark. Uses more memory."))
        layout.addLayout(form)
        self._footer(layout, (COMPUTE_FIELD, CACHE_FIELD))
        return page

    @staticmethod
    def _page():
        page = QWidget()
        return page, QVBoxLayout(page)

    @staticmethod
    def _description(text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setObjectName("muted")
        return label

    def _group(self, title, form, description):
        group = QFrame()
        group.setObjectName("card")
        layout = QVBoxLayout(group)
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        layout.addLayout(form)
        layout.addWidget(self._description(description))
        return group

    def _point_limit(self, form, label, name, minimum):
        editor = QSpinBox()
        editor.setRange(minimum, 200_000_000)
        editor.setGroupSeparatorShown(True)
        editor.valueChanged.connect(lambda value: self.preferences.update(**{name: value}))
        form.addRow(label, editor)
        return editor

    def _choice(self, form, label, name, values):
        editor = QComboBox()
        for text, value in values.items():
            editor.addItem(text, value)
        editor.currentIndexChanged.connect(lambda _index: self.preferences.update(**{name: editor.currentData()}))
        form.addRow(label, editor)
        return editor

    @staticmethod
    def _show_gpu_availability(editor):
        if not cupy_available():
            entry = editor.model().item(editor.findData("cupy"))
            entry.setEnabled(False)
            entry.setToolTip("GPU requires a supported CUDA device and CuPy.")

    def _footer(self, layout, names):
        layout.addStretch()
        row = QHBoxLayout()
        row.addWidget(self._description("This Mac only. Changes apply right away."), 1)
        restore = QPushButton("Restore defaults")
        restore.clicked.connect(lambda: self.preferences.restore(names))
        row.addWidget(restore)
        layout.addLayout(row)

    def _reload(self, *_):
        view = self.preferences.view
        self.sizes.show_values(view)
        numbers = ((self.voxel_size, view.display_voxel_size_mm),
                   (self.open_limit, view.display_max_points), (self.placed_limit, view.overlay_max_points),
                   (self.cache_limit, view.cloud_cache_max_points))
        choices = ((self.downsampling, view.display_downsample_backend), (self.compute, self.preferences.compute_backend))
        for editor, value in numbers:
            with QSignalBlocker(editor):
                editor.setValue(value)
        for editor, value in choices:
            with QSignalBlocker(editor):
                editor.setCurrentIndex(editor.findData(value))
