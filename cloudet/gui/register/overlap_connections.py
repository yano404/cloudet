"""Draw the overlaps used by Pre-check as selectable connections."""

from collections import defaultdict
from operator import itemgetter
from math import cos, gcd, hypot, isfinite, sin, sqrt, tau

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QLabel, QWidget

from cloudet.core.se3 import transform_point
from cloudet.gui.common.cards import InformationCard
from cloudet.gui.common.selection import CLICK_MOVEMENT_PIXELS
from cloudet.gui.register.observation_rows import short_scan
from cloudet.register.precheck import scan_order


# Keep points and labels away from the borders of the diagram.
GRAPH_MARGIN_PX = 23
GRAPH_HEIGHT_PX = 125
NODE_RADIUS_PX = 4
LABEL_CLEARANCE_PX = 2  # Separate a label from nearby dots and other labels.
LINK_PICK_RADIUS_PX = 8
NODE_SPACING_PX = NODE_RADIUS_PX * 2 + LABEL_CLEARANCE_PX
COINCIDENT_LINK_SPACING_PX = 6  # Preserve separate click targets when projected lines coincide.
COINCIDENT_NODE_LOOP_PX = 14  # Make links viewable when both of their endpoints project to the same point.
STALE_GRAPH_OPACITY = 0.45  # The graph still shows the previous check while it is disabled.
WEAKEST_COLOUR = QColor("#ae2a21")
SELECTED_COLOUR = QColor("#2162a3")
LINK_COLOUR = QColor("#747474")
GRAPH_HELP = ("Each line is an overlap. Red identifies the largest overlap uncertainty. "
              "Click a line to show it in Positions and Observations.")


PRECHECK_STALE = "From the previous inputs. Run Pre-check to update it."


class OverlapConnections(InformationCard):
    """Show overlap connections and the evidence behind a chosen line."""

    overlap_chosen = Signal(object)

    def __init__(self):
        super().__init__(margins=(6, 5, 6, 5))
        layout = self.layout()
        layout.addWidget(QLabel("<b>PRE-CHECK · CONNECTIONS</b>"))
        self.diagram = _ConnectionsDiagram()
        self.diagram.overlap_chosen.connect(self.overlap_chosen)
        layout.addWidget(self.diagram)
        self.note = QLabel("Click a connection to see the overlap.")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        layout.addWidget(self.note)
        self.setProperty("stale", False)
        self.result = None
        self.registration = None
        self.hide()

    def show_result(self, result):
        """Draw the overlaps used by the current network check."""
        self.result = result
        self.diagram.set_edges(result.overlaps)
        self.set_solution(self.registration)
        self.setVisible(bool(result.overlaps))

    def set_solution(self, registration):
        """Locate the overlap's scans at their actual centres in the displayed solution."""
        self.registration = registration
        if self.result is None:
            return
        centres = projected_centres(self.result, registration)
        frame = "the solution shown" if registration is not None else "the Pre-check placement"
        detail = (f"Centres viewed along y in {frame}: x to the right, z upwards. "
                  "Axes are scaled separately and nearby centres may be spread apart."
                  if centres else "Centres or placements are unavailable. The layout is schematic.")
        self.diagram.set_centres(centres, f"{detail} {GRAPH_HELP}")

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
        self.setToolTip(GRAPH_HELP)
        self.edges = {}
        self._nodes = ()
        self._selection = None
        self._weakest = None
        self._pressed = None
        self._projected = {}

    def minimumSizeHint(self):  # noqa: N802 (Qt)
        """Reserve the diagram's drawing height."""
        return QSize(0, GRAPH_HEIGHT_PX)

    def set_edges(self, edges):
        """Index the tested connections and identify the weakest one."""
        self.edges = {frozenset((edge.source, edge.target)): edge for edge in edges}
        self._nodes = tuple(sorted(set().union(*self.edges), key=scan_order))
        self._weakest = max(self.edges, key=lambda pair: self.edges[pair].weakest[1], default=None)
        self.update()

    def set_centres(self, centres, tooltip):
        """Place nodes using the supplied view of the scan centres."""
        self._projected = centres
        self.setToolTip(tooltip)
        self.update()

    def choose(self, selection):
        """Highlight the connection selected in the shared project state."""
        self._selection = None if selection is None else frozenset(selection.pair)
        self.update()
        return self.edges.get(self._selection)

    def is_weakest(self, edge):
        """Return whether this connection has the largest predicted error."""
        return frozenset((edge.source, edge.target)) == self._weakest

    def node_positions(self):
        """Locate each labeled scan in the connection diagram."""
        radius_x = max(1, self.width() / 2 - GRAPH_MARGIN_PX)
        radius_y = max(1, self.height() / 2 - GRAPH_MARGIN_PX)
        if self._projected:
            return _projected_positions(self._projected, self._nodes, self.width() / 2, self.height() / 2,
                                        radius_x, radius_y)
        angles = ((name, tau * index / len(self._nodes)) for index, name in enumerate(self._nodes))
        return {name: QPointF(self.width() / 2 + radius_x * cos(angle),
                              self.height() / 2 + radius_y * sin(angle)) for name, angle in angles}

    def paintEvent(self, _event):  # noqa: N802 (Qt)
        """Paint connection paths and the labelled scan centres."""
        points = self.node_positions()
        paths = self._paths(points)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            if not self.isEnabled():
                painter.setOpacity(STALE_GRAPH_OPACITY)
            for identity in sorted(paths, key=lambda key: key == self._selection):
                picked, weakest = identity == self._selection, identity == self._weakest
                colour = WEAKEST_COLOUR if weakest else SELECTED_COLOUR if picked else LINK_COLOUR
                width = 3.4 if picked else 2.1 if weakest else 1.1
                painter.setPen(QPen(colour, width))
                painter.drawPolyline(QPolygonF(paths[identity]))
            for point in points.values():
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(self.palette().text().color()))
                painter.drawEllipse(point, NODE_RADIUS_PX, NODE_RADIUS_PX)
            self._paint_labels(painter, points)
        finally:
            painter.end()

    def _paint_labels(self, painter, points):
        bounds = QRectF(self.rect()).adjusted(LABEL_CLEARANCE_PX, 0, -LABEL_CLEARANCE_PX, 0)
        painter.setPen(self.palette().text().color())
        occupied = [QRectF(point.x() - NODE_RADIUS_PX, point.y() - NODE_RADIUS_PX,
                           2 * NODE_RADIUS_PX, 2 * NODE_RADIUS_PX) for point in points.values()]
        height = self.fontMetrics().height()
        if self._projected:
            axes = (("z ↑", bounds.topLeft(), False), ("x →", bounds.bottomRight() - QPointF(0, height), True))
            for label, corner, right in axes:
                width = self.fontMetrics().horizontalAdvance(label)
                label_box = QRectF(corner.x() - (width if right else 0), corner.y(), width, height)
                painter.drawText(label_box, Qt.AlignCenter, label)
                occupied.append(label_box)
        for name, point in points.items():
            label = short_scan(name)
            width = self.fontMetrics().horizontalAdvance(label) + 2 * LABEL_CLEARANCE_PX
            label_box = _label_position(point, bounds, width, height, occupied)
            painter.drawText(label_box, Qt.AlignCenter, label)
            occupied.append(label_box)

    def _paths(self, points):
        loops, lines = defaultdict(list), defaultdict(list)
        for identity, edge in self.edges.items():
            start, end = sorted((points[edge.source], points[edge.target]), key=lambda point: (point.x(), point.y()))
            first, last = sorted((start.toPoint().toTuple(), end.toPoint().toTuple()))
            dx, dy = last[0] - first[0], last[1] - first[1]
            length = gcd(dx, dy)
            if not length:
                loops[first].append((identity, start, end))
            else:
                ux, uy = dx // length, dy // length
                axis = 0 if ux else 1
                line = ux, uy, first[0] * uy - first[1] * ux
                lines[line].append((first[axis], last[axis], identity, start, end))

        paths = {}
        for group in loops.values():
            for index, (identity, start, end) in enumerate(group):
                paths[identity] = _loop_path(start, end, index, len(group))
        for segments in lines.values():
            for group in _overlapping_segments(segments):
                for index, (_, _, identity, start, end) in enumerate(group):
                    offset = (index - (len(group) - 1) / 2) * COINCIDENT_LINK_SPACING_PX
                    paths[identity] = _bent_path(start, end, offset)
        return paths

    def link_point(self, pair):
        """Locate a point on the drawn connection for the given scan pair."""
        path = self._paths(self.node_positions())[frozenset(pair)]
        return path[len(path) // 2]

    def mousePressEvent(self, event):  # noqa: N802 (Qt)
        """Remember the start of a possible click on a connection."""
        self._pressed = event.position() if event.button() == Qt.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt)
        """Select the nearest drawn connection after a stationary release."""
        pressed, self._pressed = self._pressed, None
        position = event.position()
        if (not self.isEnabled() or pressed is None or event.button() != Qt.LeftButton or not self.edges
                or (position - pressed).manhattanLength() > CLICK_MOVEMENT_PIXELS):
            return super().mouseReleaseEvent(event)
        paths = self._paths(self.node_positions())
        choices = [(min(_distance_squared(position, start, end) for start, end in zip(path, path[1:])),
                    self.edges[pair].source, self.edges[pair].target) for pair, path in paths.items()]
        distance, source, target = min(choices)
        if distance <= LINK_PICK_RADIUS_PX ** 2:
            self.overlap_chosen.emit((source, target))


def _projected_positions(centres, scans, middle_x, middle_y, radius_x, radius_y):
    """Fit the distinct projected centres to the diagram's available space."""
    unique = sorted({centres[scan] for scan in scans})
    coordinates = np.array(unique)
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    half_span = (high - low) / 2
    scale = np.divide((radius_x, radius_y), half_span, out=np.zeros(2), where=half_span > 0)
    horizontal, vertical = ((coordinates - (high + low) / 2) * scale).T
    # Coincident centres share a dot and already have separate paths. Spread only
    # distinct dots that would otherwise overlap, keeping their horizontal order.
    _spread_nearby(horizontal, vertical, radius_x)
    points = dict(zip(unique, (QPointF(middle_x + x, middle_y - z) for x, z in zip(horizontal, vertical))))
    return {scan: points[centres[scan]] for scan in scans}


def _spread_nearby(horizontal, vertical, radius):
    if len(horizontal) < 2:
        return
    spacing = min(NODE_SPACING_PX, 2 * radius / (len(horizontal) - 1))

    def horizontal_clearance(first, second):
        height = abs(vertical[first] - vertical[second])
        return sqrt(max(0.0, spacing ** 2 - height ** 2))

    for index in range(1, len(horizontal)):
        left = max(horizontal[other] + horizontal_clearance(other, index) for other in range(index))
        horizontal[index] = max(horizontal[index], left)
    horizontal[-1] = min(horizontal[-1], radius)
    for index in range(len(horizontal) - 2, -1, -1):
        right = min(horizontal[other] - horizontal_clearance(index, other) for other in range(index + 1, len(horizontal)))
        horizontal[index] = min(horizontal[index], right)


def _overlapping_segments(segments):
    """Partition one screen line into sets whose projected intervals overlap."""
    active, farthest = [], None
    for segment in sorted(segments, key=itemgetter(0, 1)):
        start, stop, *_ = segment
        if active and start >= farthest:
            yield active
            active, farthest = [], None
        active.append(segment)
        farthest = stop if farthest is None else max(farthest, stop)
    if active:
        yield active


def _bent_path(start, end, offset):
    delta = end - start
    normal = QPointF(-delta.y(), delta.x()) / hypot(delta.x(), delta.y())
    return [start, (start + end) / 2 + normal * offset, end]


def _distance_squared(point, start, end):
    line = end - start
    offset = point - start
    length = QPointF.dotProduct(line, line)
    fraction = max(0.0, min(1.0, QPointF.dotProduct(offset, line) / length)) if length else 0.0
    delta = offset - fraction * line
    return QPointF.dotProduct(delta, delta)


def _loop_path(start, end, index, count):
    centre = (start + end) / 2
    phase = tau * (index - 0.25) / count
    direction = QPointF(cos(phase), sin(phase))
    side = QPointF(-direction.y(), direction.x())
    tip = centre + direction * COINCIDENT_NODE_LOOP_PX
    shoulder = (tip + centre) / 2
    width = min(COINCIDENT_LINK_SPACING_PX / 2, COINCIDENT_NODE_LOOP_PX / count)
    return [start, shoulder - side * width, tip, shoulder + side * width, end]


def projected_centres(result, registration):
    """Return all linked scan centres in the x–z plane of a single placement."""
    transforms = result.transforms if registration is None else registration.get("transforms", {})
    details = {} if registration is None else registration.get("scans", {})
    nodes = {scan for edge in result.overlaps for scan in (edge.source, edge.target)}
    positions = {}
    for scan in nodes:
        centre = details.get(scan, {}).get("center")
        if centre is None:
            centre = result.scan_centres.get(scan)
        if centre is None or scan not in transforms:
            return {}
        point = np.asarray(centre, float)
        if point.shape != (3,) or not np.isfinite(point).all():
            return {}
        placed = transform_point(np.asarray(transforms[scan]), point)
        positions[scan] = (float(placed[0]), float(placed[2]))
    return positions


def _label_position(point, bounds, width, height, occupied):
    spacing = NODE_RADIUS_PX + LABEL_CLEARANCE_PX
    above = point.y() < bounds.center().y()
    near = (point.y() - spacing - height, point.y() + spacing)
    if not above:
        near = near[::-1]
    horizontal = (point.x() - width / 2, point.x() + spacing, point.x() - spacing - width)
    first = None
    for step in range(max(1, int(bounds.height() / height))):
        for top in (min(near) - step * height, max(near) + step * height) if step else near:
            for left in horizontal:
                left = min(max(left, bounds.left()), bounds.right() - width)
                rect = QRectF(left, top, width, height)
                if bounds.contains(rect):
                    if first is None:
                        first = rect
                    if not any(rect.intersects(other) for other in occupied):
                        return rect
    return first if first is not None else QRectF(point.x(), point.y(), width, height)
