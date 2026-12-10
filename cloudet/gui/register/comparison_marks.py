"""Place and scale the glyphs that show a scan's change of pose."""

from dataclasses import dataclass, replace

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.gui.common.scene_content import Arrow, LabelledPoint, PickTarget, SceneContent, Stroke

MARK_COLOUR = "#193b78"
SELECTED_COLOUR = "#c45a12"

# Widths of the selected scan's rotation strokes, in pixels.
SELECTED_STROKE_WIDTHS = {"axis": 3.0, "needle": 1.75, "arc": 3.25}


def _scale(raw: float) -> float:
    """The largest of 1, 2, 5 × 10ⁿ not above ``raw``."""
    k = 10 ** np.floor(np.log10(raw))
    return float(max(m * k for m in (1, 2, 5) if m * k <= raw))

def _scale_up(raw: float) -> float:
    """The smallest of 1, 2, 5 × 10ⁿ not below ``raw``."""
    k = 10 ** np.floor(np.log10(raw))
    return float(min(m * k for m in (1, 2, 5, 10) if m * k >= raw * (1 - 1e-12)))

def comparison_marks(result):
    """Each scan's marks: [(scan, centre, translation end, axis points, arc points, sizes)], the arrows' scale and
    the arcs' µrad per 90°."""
    mv, al = result["moves"], result["align"]
    rows = sorted((s_, d, r) for s_, d, r in mv.moves if d is not None)
    if not rows:
        return [], 1.0, 1.0, 1.0
    starts = {}
    for s_, _d, _r in rows:
        T = al["Ta"][s_]
        c = np.asarray(al["centres"].get(s_) if al["centres"].get(s_) is not None else np.zeros(3), float)
        starts[s_] = transform_point(T, c)
    P = np.array(list(starts.values()))
    extent = max(float(np.max(np.ptp(P, axis=0))) if len(P) > 1 else 1000.0, 100.0)
    t_big = max(float(np.linalg.norm(d)) * 1e-3 for _s, d, _r in rows) or 1e-6
    k = _scale(0.15 * extent / t_big)
    r_big = max(float(np.linalg.norm(r)) for _s, _d, r in rows) or 1e-6
    per90 = _scale_up(r_big * 0.3)  # µrad drawn as 90°: the largest arc ≤ 300°
    radius = 0.025 * extent
    out = []
    for s_, d, r in rows:
        c = starts[s_]
        end = c + k * d * 1e-3
        rn = float(np.linalg.norm(r))
        axis_pts, arc = [], np.zeros((0, 3))
        if rn > 0:
            a = r / rn
            axis_pts = [(c + (-0.8 + 0.4 * i) * radius * a, c + (-0.6 + 0.4 * i) * radius * a)
                        for i in range(4)]
            u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(a, u)
            ang = np.radians(min(rn / per90 * 90.0, 359.0))
            th = np.linspace(0.0, ang, max(8, int(ang / np.radians(5))))
            arc = c + radius * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))  # right-handed about a
        out.append((s_, c, end, axis_pts, arc, float(np.linalg.norm(d)), rn))
    return out, k, per90, radius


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
            points=tuple(replace(point, colour=SELECTED_COLOUR, size=9)
                         if point.key == scan else point for point in scene.points),
            strokes=tuple(replace(stroke, colour=SELECTED_COLOUR, width=SELECTED_STROKE_WIDTHS[stroke.key[1]])
                          if stroke.key[0] == scan else stroke for stroke in scene.strokes),
            tips=tuple(self.selected_tips[tip.key] if tip.key == scan else tip for tip in scene.tips),
        )


def comparison_geometry(result, labels, pick):
    """Build the movement and pick geometry once for each alignment."""
    marks, scale, per90, radius = comparison_marks(result)
    if not marks:
        return None
    arrows, strokes, tips, points, targets = [], [], [], [], []
    selected_tips = {}
    for scan, centre, end, axis, arc, _, _ in marks:
        arrows.append(Arrow(scan, centre, end, MARK_COLOUR))
        targets.append(PickTarget(scan, np.array([centre, end]), True))
        for index, (start, stop) in enumerate(axis):
            dash = np.array([start, stop])
            strokes.append(Stroke((scan, "axis", index), dash, MARK_COLOUR, 2.0, front=True))
            targets.append(PickTarget(scan, dash, True))
        if len(arc) >= 2:
            needle = np.array([centre, arc[0]])
            strokes.append(Stroke((scan, "needle"), needle, MARK_COLOUR, 1.0, front=True))
            strokes.append(Stroke((scan, "arc"), arc, MARK_COLOUR, 2.0, front=True))
            targets.extend((PickTarget(scan, needle, True), PickTarget(scan, arc, True)))
            tangent = arc[-1] - arc[-2]
            if (segment := np.linalg.norm(tangent)) > 0:
                radial = (arc[-1] - centre) / radius
                length = 2 * np.linalg.norm(arc[-1] - arc[0])
                tips.append(_arc_tip(scan, arc[-1], tangent, segment, radial,
                                     min(radius * 0.17, length), MARK_COLOUR, 1.25))
                selected_tips[scan] = _arc_tip(
                    scan, arc[-1], tangent, segment, radial,
                    min(radius * 0.23, length), SELECTED_COLOUR, 2.25,
                )
        points.append(LabelledPoint(scan, centre, MARK_COLOUR, scan.removeprefix("scan_"), 6,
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
