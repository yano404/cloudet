"""Place and scale the glyphs that show a scan's change of pose."""

import numpy as np

from cloudet.core.se3 import transform_point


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
