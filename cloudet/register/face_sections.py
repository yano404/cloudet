"""Extract sections and height ranges from measured surfaces."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from cloudet.register.constants import (
    PLANE_STEPS_UM,
    SECTION_BAND_MM,
    SECTION_SMOOTH_MM as SMOOTH_MM,
)
from cloudet.register.face_comparison import (Gap)
from cloudet.register.face_sampling import (Face)


@dataclass(frozen=True)
class PointSection:
    """Every scan's points near a line on the face: along u (a line at v = ``at_mm``) or along v (at u)."""

    along: str  # "u" or "v"
    at_mm: float
    band_mm: float
    smooth_mm: float
    points: dict  # scan → (s along the line mm, h µm), the points within ±band of the line
    smooth: dict  # scan → (s mm, moving median of h µm over smooth_mm)
    extent: tuple  # the range along the line (mm)


def moving_median(s: np.ndarray, h: np.ndarray, width_mm: float, *, step_mm: float | None = None,
                  min_points: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """The median of h over a window ``width_mm`` wide sliding along s (every ``step_mm``, default a
    fifth of the width); nan where the window holds fewer than ``min_points``."""
    s, h = np.asarray(s, dtype=np.float64), np.asarray(h, dtype=np.float64)
    if not len(s):
        return np.zeros(0), np.zeros(0)
    o = np.argsort(s, kind="stable")
    s, h = s[o], h[o]
    step = float(step_mm) if step_mm else width_mm / 5.0
    grid = np.arange(np.floor(s[0] / step) * step, s[-1] + step / 2, step)
    lo = np.searchsorted(s, grid - width_mm / 2.0, side="left")
    hi = np.searchsorted(s, grid + width_mm / 2.0, side="right")
    med = np.full(len(grid), np.nan)
    for k in np.flatnonzero(hi - lo >= min_points):
        med[k] = np.median(h[lo[k]:hi[k]])
    return grid, med


def line_extent(face: Face, along: str, at_mm: float) -> tuple[float, float]:
    """The range along a line: the bins of its row (column), else the whole range."""
    b = face.bin_mm
    k = int(np.floor(at_mm / b))
    sel = (face.bins_j == k) if along == "u" else (face.bins_i == k)
    other = face.bins_i if along == "u" else face.bins_j
    o = other[sel] if sel.any() else other
    return float(o.min() * b), float((o.max() + 1) * b)


def point_section(face: Face, gaps, *, along: str, at_mm: float, band_mm: float = SECTION_BAND_MM,
                  smooth_mm: float = SMOOTH_MM) -> PointSection:
    """Every given scan's points (S's among them when given) within ±band_mm of the line, with their
    heights (µm) and a moving median of them along the line."""
    if along not in ("u", "v"):
        raise ValueError("along must be 'u' or 'v'")
    a, c = (1, 0) if along == "u" else (0, 1)  # across, along
    pts, smooth = {}, {}
    for g in gaps:
        m = np.abs(g.uvh[:, a] - at_mm) <= band_mm
        ss, hh = g.uvh[m, c], g.uvh[m, 2] * 1e3
        pts[g.scan] = (ss, hh)
        smooth[g.scan] = moving_median(ss, hh, smooth_mm)
    return PointSection(along, float(at_mm), float(band_mm), float(smooth_mm), pts, smooth,
                        line_extent(face, along, at_mm))


def height_range(sec: PointSection, *, keep: float = 0.995, margin: float = 0.1) -> tuple[float, float] | None:
    """The heights (µm) to show for a section: from the lowest to the highest of each scan's
    (1 − keep, keep) quantiles, with a margin, so that a few stray points do not squash the rest."""
    lo, hi = [], []
    for _ss, hh in sec.points.values():
        if len(hh):
            q = np.quantile(hh, [1.0 - keep, keep])
            lo.append(q[0])
            hi.append(q[1])
    if not lo:
        return None
    a, b = float(min(lo)), float(max(hi))
    pad = max(margin * (b - a), 20.0)
    return a - pad, b + pad


def step_line(face: Face, along: str, at_mm: float, delta: int) -> float:
    """The line moved by ``delta`` bins, kept within the range."""
    b = face.bin_mm
    other = face.bins_j if along == "u" else face.bins_i
    return float(np.clip(at_mm + delta * b, other.min() * b, (other.max() + 1) * b))


def plane_step_um(lo_um: float, hi_um: float, k: float, span_mm: float, *, planes: int = 8,
                  min_gap: float = 0.01) -> float:
    """The zoomed view's plane spacing (µm): the smallest round value of PLANE_STEPS_UM that puts at
    most about ``planes`` intervals over the heights [lo, hi] (and 0), and keeps neighbouring planes at
    least ``min_gap`` of the face's size apart once magnified k times."""
    rng = max(hi_um, 0.0) - min(lo_um, 0.0)
    for st in PLANE_STEPS_UM:
        if rng / st <= planes and st * 1e-3 * k >= min_gap * span_mm:
            return st
    return PLANE_STEPS_UM[-1]


def shown_points(face: Face, gap: Gap) -> tuple[np.ndarray, str]:
    """What the zoomed view and the sections draw of a scan (u, v, h above P) and which points they are:
    a scan with its own pick of the face draws that pick's points, the points its plane was fitted to
    ("pick"); another its points within ±3 mm of P passing the local plane test ("band")."""
    return gap.uvh, ("pick" if gap.summary.get("points") == "pick" else "band")


def thin(n: int, cap: int, key: str = "") -> np.ndarray:
    """At most ``cap`` of ``n`` indices (sorted), the same each time for the same key."""
    if n <= cap:
        return np.arange(n)
    import zlib

    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return np.sort(rng.choice(n, size=cap, replace=False))
