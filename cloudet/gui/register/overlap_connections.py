"""Draw the overlaps used by Pre-check as selectable connections."""

from math import cos, isfinite, sin, tau

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from cloudet.gui.common.docks import PRECHECK_STALE
from cloudet.gui.common.selection import CLICK_MOVEMENT_PIXELS
from cloudet.gui.register.observation_rows import short_scan
from cloudet.register.precheck import scan_order


# Keep points and labels away from the borders of the diagram.
GRAPH_MARGIN_PX = 23
GRAPH_HEIGHT_PX = 125
NODE_RADIUS_PX = 4
LINK_PICK_RADIUS_PX = 8
STALE_GRAPH_OPACITY = 0.45  # The graph still shows the previous check while it is disabled.
WEAKEST_COLOUR = QColor("#ae2a21")
SELECTED_COLOUR = QColor("#2162a3")
LINK_COLOUR = QColor("#747474")


class OverlapConnections(QFrame):
    """Show overlap connections and the evidence behind a chosen line."""

    overlap_chosen = Signal(object)

    def __init__(self):
        super().__init__(objectName="card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.addWidget(QLabel("<b>PRE-CHECK · CONNECTIONS</b>"))
        self.diagram = _ConnectionsDiagram()
        self.diagram.overlap_chosen.connect(self.overlap_chosen)
        layout.addWidget(self.diagram)
        self.note = QLabel("Click a connection to see the overlap.")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        layout.addWidget(self.note)
        self.setProperty("stale", False)
        self.hide()

    def show_result(self, result):
        """Draw the overlaps used by the current network check."""
        self.diagram.set_edges(result.overlaps)
        self.setVisible(bool(result.overlaps))

    def set_current(self, current):
        """Use the same stale indication and input gating as the Pre-check table."""
        self.setProperty("stale", not current)
        self.setToolTip("" if current else PRECHECK_STALE)
        self.diagram.setEnabled(current)
        if not current:
            self.note.setText(PRECHECK_STALE)
            self.note.setToolTip("")
        self.diagram.update()

    def choose(self, selection):
        """Describe and highlight the overlap selected anywhere in Register."""
        edge = self.diagram.choose(selection)
        if self.property("stale"):
            return
        if edge is None:
            self.note.setText("Click a connection to see the overlap.")
            self.note.setToolTip("")
            return
        sigma = edge.weakest[1]
        precision = f"largest 1σ {sigma:.0f} µm" if isfinite(sigma) else "a direction is not held"
        prefix = "weakest overlap · " if self.diagram.is_weakest(edge) else ""
        self.note.setText(f"{edge.source} ↔ {edge.target} · {prefix}{precision}")
        self.note.setToolTip(edge.text())


class _ConnectionsDiagram(QWidget):
    overlap_chosen = Signal(object)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(GRAPH_HEIGHT_PX)
        self.setAccessibleName("Pre-check overlap connections")
        self.setToolTip("Each line is an overlap. Red identifies the largest overlap uncertainty. "
                        "Click a line to show it in Positions and Observations.")
        self.edges = {}
        self._nodes = ()
        self._selection = None
        self._weakest = None
        self._pressed = None

    def minimumSizeHint(self):  # noqa: N802 (Qt)
        return QSize(0, GRAPH_HEIGHT_PX)

    def set_edges(self, edges):
        self.edges = {frozenset((edge.source, edge.target)): edge for edge in edges}
        self._nodes = tuple(sorted(set().union(*self.edges), key=scan_order))
        self._weakest = max(self.edges, key=lambda pair: self.edges[pair].weakest[1], default=None)
        self.update()

    def choose(self, selection):
        self._selection = None if selection is None else frozenset(selection.pair)
        self.update()
        return self.edges.get(self._selection)

    def is_weakest(self, edge):
        return frozenset((edge.source, edge.target)) == self._weakest

    def _points(self):
        radius_x = max(1, self.width() / 2 - GRAPH_MARGIN_PX)
        radius_y = max(1, self.height() / 2 - GRAPH_MARGIN_PX)
        angles = ((name, tau * index / len(self._nodes)) for index, name in enumerate(self._nodes))
        return {name: QPointF(self.width() / 2 + radius_x * cos(angle),
                              self.height() / 2 + radius_y * sin(angle)) for name, angle in angles}

    def line_midpoint(self, pair):
        """Locate the middle of a connection in the current drawing."""
        points = self._points()
        return (points[pair[0]] + points[pair[1]]) / 2

    def paintEvent(self, _event):  # noqa: N802 (Qt)
        points = self._points()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            if not self.isEnabled():
                painter.setOpacity(STALE_GRAPH_OPACITY)
            for identity, edge in sorted(self.edges.items(), key=lambda item: item[0] == self._selection):
                picked, weak = identity == self._selection, identity == self._weakest
                colour = WEAKEST_COLOUR if weak else SELECTED_COLOUR if picked else LINK_COLOUR
                width = 3.4 if picked else 2.1 if weak else 1.1
                painter.setPen(QPen(colour, width))
                painter.drawLine(points[edge.source], points[edge.target])
            for name, point in points.items():
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(self.palette().text().color()))
                painter.drawEllipse(point, NODE_RADIUS_PX, NODE_RADIUS_PX)
                painter.setPen(self.palette().text().color())
                below = point.y() >= self.height() / 2
                offset = NODE_RADIUS_PX if below else -NODE_RADIUS_PX - self.fontMetrics().height()
                rect = QRectF(point.x() - GRAPH_MARGIN_PX, point.y() + offset,
                              GRAPH_MARGIN_PX * 2, self.fontMetrics().height())
                painter.drawText(rect, Qt.AlignCenter, short_scan(name))
        finally:
            painter.end()

    def mousePressEvent(self, event):  # noqa: N802 (Qt)
        self._pressed = event.position() if event.button() == Qt.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt)
        pressed, self._pressed = self._pressed, None
        position = event.position()
        if (not self.isEnabled() or pressed is None or event.button() != Qt.LeftButton or not self.edges
                or (position - pressed).manhattanLength() > CLICK_MOVEMENT_PIXELS):
            return super().mouseReleaseEvent(event)
        points = self._points()
        choices = [(_distance_squared(position, points[edge.source], points[edge.target]), edge.source, edge.target)
                   for edge in self.edges.values()]
        distance, source, target = min(choices)
        if distance <= LINK_PICK_RADIUS_PX ** 2:
            self.overlap_chosen.emit((source, target))


def _distance_squared(point, start, end):
    line = end - start
    offset = point - start
    length = QPointF.dotProduct(line, line)
    fraction = max(0.0, min(1.0, QPointF.dotProduct(offset, line) / length)) if length else 0.0
    delta = offset - fraction * line
    return QPointF.dotProduct(delta, delta)
