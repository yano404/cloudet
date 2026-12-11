"""Show the catalogue colour beside a scan in Browser."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

# A compact swatch leaves space for the scan name and the tree indentation.
DOT_SIZE = 11


def set_scan_dot(item, scan_id, colour):
    """Mark a scan row using the same colour lookup as its point cloud."""
    if scan_id is None:
        return
    dot = QPixmap(DOT_SIZE, DOT_SIZE)
    dot.fill(Qt.transparent)
    painter = QPainter(dot)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(colour(scan_id)))
    painter.drawEllipse(0, 0, DOT_SIZE, DOT_SIZE)
    painter.end()
    item.setIcon(0, QIcon(dot))
