"""Edit display and performance preferences without a project."""

from PySide6.QtCore import QSignalBlocker, QRectF, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QImage, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDialog, QDoubleSpinBox, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSpinBox, QStackedWidget,
    QStyle, QStyleOptionFocusRect, QStyleOptionToolButton, QToolButton, QVBoxLayout, QWidget,
)

from cloudet.core.array_backend import cupy_available

from .appearance import DIFFERENCE_COLOURS, difference_colormap
from .icons import chip_icon, cube_icon
from .point_sizes import PointSizes
from .preferences import (
    CACHE_FIELD, COMPUTE_CHOICES, COMPUTE_FIELD, DIFFERENCE_COLOURS_FIELD, DISPLAY_FIELDS,
    DOWNSAMPLING_CHOICES, POINT_SIZE_FIELDS,
)
from .widgets import muted_label


_WINDOW_WIDTH_PX = 542  # Space for long setting names and aligned descriptions.
_TOOL_ICON_PX = 22  # Keep toolbar symbols readable above their labels.
_PAGE_BUTTON_SPACE_PX = 22  # Separate the two preference pages.
_PAGE_CORNER_PX = 8  # Round the selected page indicator.
_PAGE_HIGHLIGHT_ALPHA = 30  # A faint tint in light and dark palettes.
_DIVIDER_HEIGHT_PX = 1  # A quiet edge between the page selector and its fields.
_COLOUR_BAR_HEIGHT_PX = 12  # Make the gradient legible above its labels.
_COLOUR_BAR_SAMPLES = 256  # Use the same colour resolution as the plots.


class PreferencesDialog(QDialog):
    """Provide two pages of immediately applied local settings."""

    def __init__(self, preferences, parent):
        super().__init__(parent)
        self.preferences = preferences
        self.setBackgroundRole(QPalette.Base)
        self.setAutoFillBackground(True)
        self.setMinimumWidth(_WINDOW_WIDTH_PX)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pages = _PreferencePages()
        toolbar_row = QHBoxLayout()
        toolbar_row.setSpacing(_PAGE_BUTTON_SPACE_PX)
        margin = layout.spacing()
        toolbar_row.setContentsMargins(0, margin, 0, margin)
        toolbar_row.addStretch()
        layout.addLayout(toolbar_row)
        divider = QFrame(self)
        divider.setFixedHeight(_DIVIDER_HEIGHT_PX)
        divider.setBackgroundRole(QPalette.Midlight)
        divider.setAutoFillBackground(True)
        layout.addWidget(divider)
        layout.addWidget(self.pages, 1)
        self._actions = QActionGroup(self)
        colour = self.palette().color(QPalette.ButtonText)
        self._add_page(toolbar_row, "3D display", cube_icon(colour), self._display_page())
        self._add_page(toolbar_row, "Performance", chip_icon(colour), self._performance_page())
        toolbar_row.addStretch()
        self.resize(self.sizeHint().expandedTo(QSize(_WINDOW_WIDTH_PX, 0)))
        self.pages.currentChanged.connect(self._select_page)
        self._select_page(0)
        self.preferences.changed.connect(self._reload)
        self._reload()

    def _add_page(self, toolbar_row, title, icon, widget):
        index = self.pages.addWidget(widget)
        action = QAction(icon, title, self)
        action.setCheckable(True)
        self._actions.addAction(action)
        button = _PageButton(action)
        toolbar_row.addWidget(button)
        action.triggered.connect(lambda _checked=False: self.pages.setCurrentIndex(index))

    def _select_page(self, index):
        action = self._actions.actions()[index]
        action.setChecked(True)
        self.setWindowTitle(action.text())
        self.pages.updateGeometry()
        self.layout().invalidate()
        self.layout().activate()
        outside = self.layout().totalMinimumSize().height() - self.pages.minimumSizeHint().height()
        self.resize(self.width(), outside + self.pages.sizeHint().height())

    def _display_page(self):
        page, layout, form = self._page()
        form.heading("Point size when a scan opens")
        self.sizes = PointSizes(self.preferences.view, self.preferences.update, add_row=form.field)
        form.note("The gear in each 3D view still changes the size right away.")

        form.heading("Points drawn", spaced=True)
        self.voxel_size = _DisplayVoxelSize()
        self.voxel_size.setRange(0, 1000)
        self.voxel_size.setDecimals(3)
        self.voxel_size.valueChanged.connect(lambda value: self.preferences.update(display_voxel_size_mm=value))
        form.field("Display voxel size", self.voxel_size, "mm")
        self.open_limit = self._point_limit(form, "Maximum points for the open scan", "display_max_points", 100_000)
        self.placed_limit = self._point_limit(form, "Maximum points per placed scan", "overlay_max_points", 10_000)
        form.note("Register and Measure draw every placed scan with this limit.")
        self.downsampling = self._choice(form, "Downsampling method", "display_downsample_backend", DOWNSAMPLING_CHOICES)
        self._show_gpu_availability(self.downsampling)
        form.heading("Difference maps", spaced=True)
        self.difference_colours = self._choice(form, "Colours", DIFFERENCE_COLOURS_FIELD,
                                               {name: name for name in DIFFERENCE_COLOURS})
        self._add_difference_preview(form)
        form.note("Mark, Register and Measure use these colours for every difference map.")
        self._footer(layout, (*POINT_SIZE_FIELDS, *DISPLAY_FIELDS, DIFFERENCE_COLOURS_FIELD))
        return page

    def _add_difference_preview(self, form):
        preview = QWidget()
        layout = QVBoxLayout(preview)
        layout.setContentsMargins(0, 0, 0, 0)
        self.difference_preview = QLabel()
        self.difference_preview.setScaledContents(True)
        self.difference_preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.difference_preview.setFixedHeight(_COLOUR_BAR_HEIGHT_PX)
        layout.addWidget(self.difference_preview)
        labels = QHBoxLayout()
        for text, alignment in (("−", Qt.AlignLeft), ("0", Qt.AlignHCenter), ("+", Qt.AlignRight)):
            label = muted_label(text)
            label.setAlignment(alignment)
            labels.addWidget(label, 1)
        layout.addLayout(labels)
        form.below_field(preview)

    def _show_difference_preview(self, colours):
        pixels = difference_colormap(colours).getLookupTable(nPts=_COLOUR_BAR_SAMPLES, alpha=True)
        rgba = pixels.tobytes()
        strip = QImage(rgba, len(pixels), 1, len(rgba), QImage.Format_RGBA8888)
        self.difference_preview.setPixmap(QPixmap.fromImage(strip.scaled(len(pixels), _COLOUR_BAR_HEIGHT_PX)))

    def _performance_page(self):
        page, layout, form = self._page()
        self.compute = self._choice(form, "Compute on", COMPUTE_FIELD, COMPUTE_CHOICES)
        self._show_gpu_availability(self.compute)
        form.note("Auto, CPU, or GPU. The one used is saved with each result.")
        self.cache_limit = self._point_limit(form, "Keep scans in memory up to", CACHE_FIELD, 0, "points")
        form.note("Speeds up switching scans in Mark. Uses more memory.")
        self._footer(layout, (COMPUTE_FIELD, CACHE_FIELD))
        return page

    def _page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 16, 22, 18)
        form = _PreferencesForm()
        layout.addLayout(form)
        return page, layout, form

    def _point_limit(self, form, label, name, minimum, unit=""):
        editor = QSpinBox()
        editor.setRange(minimum, 200_000_000)
        editor.setGroupSeparatorShown(True)
        editor.valueChanged.connect(lambda value: self.preferences.update(**{name: value}))
        form.field(label, editor, unit)
        return editor

    def _choice(self, form, label, name, values):
        editor = QComboBox()
        for text, value in values.items():
            editor.addItem(text, value)
        editor.currentIndexChanged.connect(lambda _index: self.preferences.update(**{name: editor.currentData()}))
        form.field(label, editor)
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
        row.addStretch(1)
        restore = QPushButton("Restore defaults")
        restore.setAutoDefault(False)
        restore.clicked.connect(lambda: self.preferences.restore(names))
        row.addWidget(restore)
        layout.addLayout(row)

    def _reload(self, *_):
        view = self.preferences.view
        self.sizes.show_values(view)
        numbers = ((self.voxel_size, view.display_voxel_size_mm),
                   (self.open_limit, view.display_max_points), (self.placed_limit, view.overlay_max_points),
                   (self.cache_limit, view.cloud_cache_max_points))
        colours = self.preferences.difference_colours
        choices = ((self.downsampling, view.display_downsample_backend), (self.compute, self.preferences.compute_backend),
                   (self.difference_colours, colours))
        for editor, value in numbers:
            with QSignalBlocker(editor):
                editor.setValue(value)
        for editor, value in choices:
            with QSignalBlocker(editor):
                editor.setCurrentIndex(editor.findData(value))
        self._show_difference_preview(colours)


class _PreferencePages(QStackedWidget):
    """Use the selected page's height when the toolbar changes pages."""

    def sizeHint(self):  # noqa: N802 (Qt)
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self):  # noqa: N802 (Qt)
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()


class _PageButton(QToolButton):
    """Use the native toolbar label with a tint behind the selected page."""

    def __init__(self, action):
        super().__init__()
        self.setDefaultAction(action)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QSize(_TOOL_ICON_PX, _TOOL_ICON_PX))
        self.setFocusPolicy(Qt.StrongFocus)

    def paintEvent(self, _event):  # noqa: N802 (Qt)
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        painter = QPainter(self)
        try:
            if self.isChecked():
                painter.setRenderHint(QPainter.Antialiasing)
                tint = option.palette.color(QPalette.WindowText)
                tint.setAlpha(_PAGE_HIGHLIGHT_ALPHA)
                painter.setPen(Qt.NoPen)
                painter.setBrush(tint)
                painter.drawRoundedRect(QRectF(option.rect), _PAGE_CORNER_PX, _PAGE_CORNER_PX)
            self.style().drawControl(QStyle.CE_ToolButtonLabel, option, painter, self)
            if self.hasFocus() and option.state & QStyle.State_KeyboardFocusChange:
                focus = QStyleOptionFocusRect()
                focus.initFrom(self)
                self.style().drawPrimitive(QStyle.PE_FrameFocusRect, focus, painter, self)
        finally:
            painter.end()


class _PreferencesForm(QGridLayout):
    """Align setting names, editors, units and descriptions across a page."""

    def __init__(self):
        super().__init__()
        self._next_row = 0
        self.setColumnStretch(0, 1)
        self.setColumnStretch(1, 1)

    def _row(self):
        row = self._next_row
        self._next_row += 1
        return row

    def heading(self, text, *, spaced=False):
        """Place a plain heading above a group of settings."""
        if spaced:
            self.setRowMinimumHeight(self._row(), self.verticalSpacing())
        self.addWidget(muted_label(text), self._row(), 0, 1, 2)

    def field(self, name, editor, unit=""):
        """Add an editor, keeping its unit outside the editable text."""
        row = self._row()
        if isinstance(editor, QAbstractSpinBox):
            editor.setButtonSymbols(QAbstractSpinBox.NoButtons)
        label = QLabel(name)
        label.setBuddy(editor)
        self.addWidget(label, row, 0, Qt.AlignRight | Qt.AlignVCenter)
        field = QHBoxLayout()
        field.addWidget(editor)
        if unit:
            field.addWidget(muted_label(unit))
        field.addStretch()
        self.addLayout(field, row, 1)

    def note(self, text):
        """Explain the preceding setting from the field column onward."""
        label = muted_label(text)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.below_field(label)

    def below_field(self, widget):
        """Align supplementary content with the editors."""
        self.addWidget(widget, self._row(), 1)


class _DisplayVoxelSize(QDoubleSpinBox):
    def textFromValue(self, value):  # noqa: N802 (Qt)
        """Show at least one decimal place while retaining the saved precision."""
        text = super().textFromValue(value)
        locale = self.locale()
        zero = locale.zeroDigit()
        whole, separator, fractional = text.partition(locale.decimalPoint())
        return whole + separator + (fractional.rstrip(zero) or zero) if separator else text
