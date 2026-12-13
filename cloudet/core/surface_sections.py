"""Sample heights and sections in the local coordinates of a surface."""

from dataclasses import dataclass
import warnings

import numpy as np

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE


# Distance from a section line for selecting points (mm).
SECTION_BAND_MM = 1.0

# Moving median window along a section (mm).
SECTION_SMOOTH_MM = 5.0

# Maximum plotted points per scan in the zoomed face view.
REVIEW_SHOWN_POINTS = 300_000

# Height magnifications available in the Review zoomed view.
ZOOMS = (10, 30, 100, 300, 1000)

# Available spacings of Review's height grid (µm).
PLANE_STEPS_UM = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0)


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


def line_extent(face, along: str, at_mm: float) -> tuple[float, float]:
    """The range along a line: the bins of its row (column), else the whole range."""
    b = face.bin_mm
    k = int(np.floor(at_mm / b))
    sel = (face.bins_j == k) if along == "u" else (face.bins_i == k)
    other = face.bins_i if along == "u" else face.bins_j
    o = other[sel] if sel.any() else other
    return float(o.min() * b), float((o.max() + 1) * b)


def sampled_surface_section(face, samples, *, along: str, at_mm: float, band_mm: float = SECTION_BAND_MM,
                  smooth_mm: float = SECTION_SMOOTH_MM) -> PointSection:
    """Every given scan's points (S's among them when given) within ±band_mm of the line, with their
    heights (µm) and a moving median of them along the line."""
    if along not in ("u", "v"):
        raise ValueError("along must be 'u' or 'v'")
    a, c = (1, 0) if along == "u" else (0, 1)  # across, along
    pts, smooth = {}, {}
    for key, points in samples.items():
        within_band = np.abs(points[:, a] - at_mm) <= band_mm
        distance = points[within_band, c]
        height = points[within_band, 2] * MICROMETRES_PER_MILLIMETRE
        pts[key] = (distance, height)
        smooth[key] = moving_median(distance, height, smooth_mm)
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


def step_line(face, along: str, at_mm: float, delta: int) -> float:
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


def thin(n: int, cap: int, key: str = "") -> np.ndarray:
    """At most ``cap`` of ``n`` indices (sorted), the same each time for the same key."""
    if n <= cap:
        return np.arange(n)
    import zlib

    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return np.sort(rng.choice(n, size=cap, replace=False))


def bin_medians_dense(pos: np.ndarray, h: np.ndarray, n_bins: int, min_points: int) -> np.ndarray:
    """Per bin (``pos``: each point's bin, 0 … n_bins − 1): the median of h over its points (nan with fewer
    than ``min_points``), sorted by a radix sort when the bins fit 16 bits."""
    out = np.full(n_bins, np.nan)
    if not len(h):
        return out
    order = np.argsort(pos.astype(np.uint16) if n_bins < 65536 else pos, kind="stable")
    counts = np.bincount(pos, minlength=n_bins)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    hs = h[order]
    for q in np.flatnonzero(counts >= min_points):
        out[q] = float(np.median(hs[starts[q]:starts[q] + counts[q]]))
    return out


def bin_spread(heights) -> np.ndarray:
    """Per range bin, how far the scans' heights there lie apart: max − min of h over the scans with a
    value (nan where fewer than two have one)."""
    heights = list(heights)
    if not heights:
        return np.zeros(0)
    matrix = np.vstack(heights)
    ok = np.isfinite(matrix)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
        hi = np.nanmax(np.where(ok, matrix, np.nan), axis=0)
        lo = np.nanmin(np.where(ok, matrix, np.nan), axis=0)
    out = hi - lo
    out[ok.sum(axis=0) < 2] = np.nan
    return out
