"""Place and scale the glyphs that show a scan's change of pose."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.gui.common.scene_content import Arrow, LabelledPoint, PickTarget, SceneContent, Stroke

MARK_COLOUR = "#193b78"
SELECTED_COLOUR = "#c45a12"

# Widths of the rotation strokes, in pixels.
STROKE_WIDTHS = {"axis": 2.5, "needle": 1.25, "arc": 2.5}
SELECTED_STROKE_WIDTHS = {"axis": 3.5, "needle": 2.0, "arc": 3.5}

# Scale against the longest axis of the scans' extents in the displayed frame.
ARROW_FRACTION = 0.42
ARC_RADIUS_FRACTION = 0.075
MINIMUM_MARK_EXTENT_MM = 100.0
SINGLE_SCAN_FALLBACK_MM = 1000.0


def _scale(raw: float) -> float:
    """The largest of 1, 2, 5 × 10ⁿ not above ``raw``."""
    k = 10 ** np.floor(np.log10(raw))
    return float(max(m * k for m in (1, 2, 5) if m * k <= raw))

def _scale_up(raw: float) -> float:
    """The smallest of 1, 2, 5 × 10ⁿ not below ``raw``."""
    k = 10 ** np.floor(np.log10(raw))
    return float(min(m * k for m in (1, 2, 5, 10) if m * k >= raw * (1 - 1e-12)))

def comparison_marks(result, *, cloud_extent_mm: float | None = None):
    """Each scan's marks: [(scan, centre, translation end, axis points, arc points, sizes)], the arrows' scale and
    the arcs' µrad per 90°."""
    moves, alignment = result["moves"], result["align"]
    rows = sorted((scan, displacement, rotation) for scan, displacement, rotation in moves.moves
                  if displacement is not None)
    if not rows:
        return [], 1.0, 1.0, 1.0
    starts = {}
    for scan, _, _ in rows:
        centre = alignment["centres"].get(scan)
        starts[scan] = transform_point(alignment["Ta"][scan], np.asarray(centre, float)
                                       if centre is not None else np.zeros(3))
    centre_extent = float(np.max(np.ptp(list(starts.values()), axis=0)))
    if len(starts) == 1 and cloud_extent_mm is None:
        centre_extent = SINGLE_SCAN_FALLBACK_MM
    extent = max(centre_extent, cloud_extent_mm or 0.0, MINIMUM_MARK_EXTENT_MM)
    largest_move_mm = max(float(np.linalg.norm(displacement)) * 1e-3 for _, displacement, _ in rows) or 1e-6
    translation_scale = _scale(ARROW_FRACTION * extent / largest_move_mm)
    largest_rotation = max(float(np.linalg.norm(rotation)) for _, _, rotation in rows) or 1e-6
    per90 = _scale_up(largest_rotation * 0.3)  # µrad drawn as 90°: the largest arc ≤ 300°
    radius = ARC_RADIUS_FRACTION * extent
    marks = []
    for scan, displacement, rotation in rows:
        centre = starts[scan]
        end = centre + translation_scale * displacement * 1e-3
        rotation_size = float(np.linalg.norm(rotation))
        axis_dashes, arc = [], np.zeros((0, 3))
        if rotation_size > 0:
            axis = rotation / rotation_size
            axis_dashes = [(centre + (-0.8 + 0.4 * i) * radius * axis, centre + (-0.6 + 0.4 * i) * radius * axis)
                           for i in range(4)]
            u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            angle = np.radians(min(rotation_size / per90 * 90.0, 359.0))
            angles = np.linspace(0.0, angle, max(8, int(angle / np.radians(5))))
            arc = centre + radius * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
        marks.append((scan, centre, end, axis_dashes, arc, float(np.linalg.norm(displacement)), rotation_size))
    return marks, translation_scale, per90, radius


@dataclass(frozen=True)
class ComparisonGeometry:
    """Keep comparison geometry and its alternate selection styles together."""

    scene: SceneContent
    selected_tips: dict[str, Stroke]

    def highlight(self, scan, fit):
        """Change a scan's styles using the existing movement geometry."""
        scene = self.scene
        return replace(
            scene, selected_scan=scan, fit=fit,
            arrows=tuple(replace(arrow, colour=SELECTED_COLOUR, width=2.2)
                         if arrow.key == scan else arrow for arrow in scene.arrows),
            points=tuple(replace(point, colour=SELECTED_COLOUR, size=10)
                         if point.key == scan else point for point in scene.points),
            strokes=tuple(replace(stroke, colour=SELECTED_COLOUR, width=SELECTED_STROKE_WIDTHS[stroke.key[1]])
                          if stroke.key[0] == scan else stroke for stroke in scene.strokes),
            tips=tuple(self.selected_tips[tip.key] if tip.key == scan else tip for tip in scene.tips),
        )


def comparison_geometry(result, labels, pick):
    """Build and reuse annotations for the displayed scan extent."""
    @lru_cache(maxsize=1)
    def at_extent(extent):
        return _comparison_geometry(result, labels, pick, extent)

    def annotations(content, extent):
        return at_extent(extent).highlight(content.selected_scan, content.fit)

    initial = at_extent(None)
    return None if initial is None else replace(initial, scene=replace(initial.scene, scan_annotations=annotations))


def _comparison_geometry(result, labels, pick, extent):
    marks, scale, per90, radius = comparison_marks(result, cloud_extent_mm=extent)
    if not marks:
        return None
    arrows, strokes, tips, points, targets = [], [], [], [], []
    selected_tips = {}
    for scan, centre, end, axis, arc, _, _ in marks:
        arrows.append(Arrow(scan, centre, end, MARK_COLOUR))
        targets.append(PickTarget(scan, np.array([centre, end]), True))
        for index, (start, stop) in enumerate(axis):
            dash = np.array([start, stop])
            strokes.append(Stroke((scan, "axis", index), dash, MARK_COLOUR, STROKE_WIDTHS["axis"], front=True))
            targets.append(PickTarget(scan, dash, True))
        if len(arc) >= 2:
            needle = np.array([centre, arc[0]])
            strokes.append(Stroke((scan, "needle"), needle, MARK_COLOUR, STROKE_WIDTHS["needle"], front=True))
            strokes.append(Stroke((scan, "arc"), arc, MARK_COLOUR, STROKE_WIDTHS["arc"], front=True))
            targets.extend((PickTarget(scan, needle, True), PickTarget(scan, arc, True)))
            tangent = arc[-1] - arc[-2]
            if (segment := np.linalg.norm(tangent)) > 0:
                radial = (arc[-1] - centre) / radius
                length = 2 * np.linalg.norm(arc[-1] - arc[0])
                tips.append(_arc_tip(scan, arc[-1], tangent, segment, radial,
                                     min(radius * 0.17, length), MARK_COLOUR, 1.5))
                selected_tips[scan] = _arc_tip(
                    scan, arc[-1], tangent, segment, radial,
                    min(radius * 0.23, length), SELECTED_COLOUR, 2.5,
                )
        points.append(LabelledPoint(scan, centre, MARK_COLOUR, scan.removeprefix("scan_"), 7,
                                    front=True, bare_label=True))
    transforms = result["align"]["Ta"]
    scene = SceneContent(
        scans=tuple(transforms), transforms=transforms, uniform_scan_colour="#f0f0f0",
        selected_scan_colour="#f8e4d2", on_pick=pick, scan_opacity=1.0, scan_stride=4, caption_prefix="",
        display_result=f"Compared {labels[0]} and {labels[1]}", targets=tuple(targets),
        points=tuple(points), arrows=tuple(arrows), strokes=tuple(strokes), tips=tuple(tips),
        label=f"arrow: translation ×{scale:g} · arc: rotation, {per90:g} µrad = 90° · "
              f"orange: the scan chosen · axes of {labels[0]}",
    )
    return ComparisonGeometry(scene, selected_tips)


def _arc_tip(scan, end, tangent, segment, radial, length, colour, width):
    base = end - tangent * (length / segment)
    wing = radial * length * 0.32
    triangle = np.array([end, base + wing, base - wing])
    return Stroke(scan, triangle, colour, width, front=True, closed=True)
