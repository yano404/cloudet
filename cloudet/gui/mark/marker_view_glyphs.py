"""Draw the two occupancy rings in the face table and its key."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QLabel, QStyle, QStyledItemDelegate

from cloudet.core.constants import ANNULUS_RADIAL_CELLS, ANNULUS_SECTORS


BANDS_ROLE = Qt.UserRole + 5
SECTOR_DEGREES = 360 // ANNULUS_SECTORS
_LEGEND_BANDS = ((0,) * 6 + (2,) * 4 + (ANNULUS_RADIAL_CELLS,) * 14, (ANNULUS_RADIAL_CELLS,) * ANNULUS_SECTORS)


class MarkerViewDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        """Draw the standard item background and the available occupancy rings."""
        self.initStyleOption(option, index)
        style = option.widget.style()
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        bands = index.data(BANDS_ROLE)
        if bands is None:
            return
        _paint_view(painter, QRectF(option.rect), bands)


def _paint_view(painter, rect, bands):
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.translate(rect.center())
    scale = min(rect.width(), rect.height()) / 4.6
    painter.scale(scale, scale)
    for counts, inner, window, color in zip(bands, (0.6, 1.3), (1.0, 2.1), ("#205f9e", "#4e5660")):
        inner_box = QRectF(-inner, -inner, 2 * inner, 2 * inner)
        outer_box = QRectF(-window, -window, 2 * window, 2 * window)
        for sector, count in enumerate(counts):
            # Qt angles run CCW from right, with positive v pointing up as in the map.
            start = -180 + sector * SECTOR_DEGREES
            path = QPainterPath()
            path.arcMoveTo(outer_box, start)
            path.arcTo(outer_box, start, SECTOR_DEGREES)
            path.arcTo(inner_box, start + SECTOR_DEGREES, -SECTOR_DEGREES)
            path.closeSubpath()
            fill = QColor(color)
            fill.setAlpha(25 + 55 * count)
            painter.fillPath(path, fill)
    painter.restore()


class FaceViewLegend(QLabel):
    """Show the same rings as the table alongside their labels."""

    def __init__(self):
        super().__init__("inner: sticker edge · outer: face around · filled: points seen")
        self.setObjectName("markerName")
        self.setContentsMargins(24, 0, 0, 0)
        self.setMinimumHeight(20)

    def paintEvent(self, event):  # noqa: N802 (Qt)
        super().paintEvent(event)
        with QPainter(self) as painter:
            _paint_view(painter, QRectF(0, (self.height() - 20) / 2, 20, 20), _LEGEND_BANDS)
