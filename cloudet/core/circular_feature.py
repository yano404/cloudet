"""Circular step features on a planar face (protrusions or recesses).

A circular feature is a disc of diameter ``Φ`` whose surface sits at a
different height from the surrounding face: a sticker, a boss, a counterbore,
a shallow pocket. The signed height threshold selects the kind (positive =
protrusion, negative = recess).

The centre is estimated by *step classification*, not by fitting a rim:

1. A datum plane is refit on an annulus around the feature
   (``ring_inner_ratio``–``ring_outer_ratio`` × R), so the disc itself does not
   bias the height reference.
2. Points in a band around the nominal rim are classified as "feature"
   (signed height beyond the threshold) or "datum".
3. The centre maximises the agreement between that classification and a
   disc of radius ``R`` (grid search on a lattice fixed in the face's u–v
   frame; the reported centre is the centroid of the best-score plateau).

Everything is expressed in a :class:`FeatureFrame` (origin, in-plane axes,
normal) supplied by the caller, typically the supporting plane's u–v basis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cloudet.core.circle import Circle

__all__ = [
    "SIGMA_FLOOR_MM",
    "CircularFeatureFit",
    "CircularFeatureParams",
    "FaceCloud",
    "FeatureFrame",
    "detect_circular_features",
    "fit_circular_feature",
]


#: Finest centre lattice step; ``center_sigma_mm`` below it is not resolved.
SIGMA_FLOOR_MM = 0.01


@dataclass(frozen=True)
class CircularFeatureParams:
    """Shape and classification settings (radii are ratios of R = Φ/2)."""

    height_mm: float = 0.15
    inside_ratio: float = 0.7
    ring_inner_ratio: float = 1.3
    ring_outer_ratio: float = 2.1
    band_inner_ratio: float = 0.6
    band_outer_ratio: float = 1.4
    slab_mm: float = 2.0
    n_splits: int = 10
    max_band_points: int = 60000
    seed: int = 0


@dataclass(frozen=True)
class FeatureFrame:
    """Face frame: ``origin`` on the face, orthonormal ``u``, ``v``, ``normal``."""

    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray

    @classmethod
    def from_axes(cls, origin, u, v, normal) -> "FeatureFrame":
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        n = n / np.linalg.norm(n)
        u = np.asarray(u, dtype=np.float64).reshape(3)
        u = u - (u @ n) * n
        u = u / np.linalg.norm(u)
        w = np.cross(n, u)
        if np.dot(w, np.asarray(v, dtype=np.float64).reshape(3)) < 0:
            w = -w
        o = np.asarray(origin, dtype=np.float64).reshape(3)
        return cls(origin=o, u=u, v=w, normal=n)

    def to_local(self, points: np.ndarray) -> np.ndarray:
        w = np.asarray(points, dtype=np.float64).reshape(-1, 3) - self.origin
        return np.column_stack([w @ self.u, w @ self.v, w @ self.normal])

    def to_world(self, u: float, v: float, h: float) -> np.ndarray:
        return self.origin + u * self.u + v * self.v + h * self.normal


@dataclass
class CircularFeatureFit:
    """Result of :func:`fit_circular_feature`.

    ``circle.center`` lies on the local datum plane (the surrounding face);
    ``feature_height_mm`` is the signed height of the disc along
    ``up_normal`` (the datum normal on the frame's normal side;
    ``circle.normal`` is sign-canonical and may point the other way).
    ``center_sigma_mm`` is the in-plane max-axis scatter from ``n_splits``
    random half splits of the rim band (an outlier indicator, not a weight;
    values below :data:`SIGMA_FLOOR_MM` are not resolved).
    """

    circle: Circle
    center_uv: np.ndarray
    up_normal: np.ndarray
    feature_height_mm: float | None
    center_sigma_mm: float | None
    mismatch: float
    feature_coverage: float
    ring_coverage: float
    ring_mad_mm: float
    ring_outlier_frac: float
    n_band: int
    n_feature: int
    n_ring: int
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    def metrics(self) -> dict:
        return {
            "feature_height_mm": self.feature_height_mm,
            "center_sigma_mm": self.center_sigma_mm,
            "mismatch": self.mismatch,
            "feature_coverage": self.feature_coverage,
            "ring_coverage": self.ring_coverage,
            "ring_mad_mm": self.ring_mad_mm,
            "ring_outlier_frac": self.ring_outlier_frac,
            "n_band": self.n_band,
            "n_feature": self.n_feature,
            "n_ring": self.n_ring,
            "warnings": list(self.warnings),
        }


class FaceCloud:
    """Face points in a :class:`FeatureFrame` (within ``slab_mm``), lazy u–v KD-tree.

    Build once per face and pass to the fit / detect functions to reuse the tree.
    """

    def __init__(self, points: np.ndarray, frame: FeatureFrame, slab_mm: float):
        loc = frame.to_local(points)
        keep = np.abs(loc[:, 2]) <= slab_mm
        self.uvh = loc[keep]
        self.frame = frame
        self._tree = None

    @classmethod
    def from_uvh(cls, uvh: np.ndarray, frame: FeatureFrame) -> "FaceCloud":
        out = cls.__new__(cls)
        out.uvh, out.frame, out._tree = np.asarray(uvh, dtype=np.float64), frame, None
        return out

    def around(self, center_uv, radius: float) -> "FaceCloud":
        """The face points within ``radius`` (u–v mm) of ``center_uv``, same frame."""
        return FaceCloud.from_uvh(self.near(center_uv, radius), self.frame)

    def near(self, center_uv, radius: float) -> np.ndarray:
        if self._tree is None:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(self.uvh[:, :2])
        idx = self._tree.query_ball_point(np.asarray(center_uv, float), radius)
        return self.uvh[np.asarray(idx, dtype=np.int64)]


def _occupancy(d: np.ndarray, ang: np.ndarray, r0: float, r1: float, n_ang: int = 24, n_rad: int = 4) -> float:
    """Fraction of (angle × radius) cells of the annulus ``r0..r1`` with points."""
    m = (d >= r0) & (d < r1)
    if not m.any():
        return 0.0
    a = np.floor((ang[m] + np.pi) / (2 * np.pi / n_ang)).astype(np.int64) % n_ang
    r = np.clip(((d[m] - r0) / (r1 - r0) * n_rad).astype(np.int64), 0, n_rad - 1)
    return float(np.unique(a * n_rad + r).size) / (n_ang * n_rad)


def _ring_plane(uvh: np.ndarray, center, r_in: float, r_out: float):
    """Robust LSQ plane ``h = a u + b v + c`` on the datum ring."""
    d = np.hypot(uvh[:, 0] - center[0], uvh[:, 1] - center[1])
    ring = uvh[(d >= r_in) & (d <= r_out)]
    if len(ring) < 20:
        return None
    keep = np.ones(len(ring), dtype=bool)
    co = np.zeros(3)
    for _ in range(4):
        A = np.c_[ring[keep, 0], ring[keep, 1], np.ones(int(keep.sum()))]
        co, *_ = np.linalg.lstsq(A, ring[keep, 2], rcond=None)
        res = ring[:, 2] - (co[0] * ring[:, 0] + co[1] * ring[:, 1] + co[2])
        mad = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        new = np.abs(res) <= max(4.0 * mad, 0.02)
        if new.sum() < 20 or np.array_equal(new, keep):
            break
        keep = new
    res = ring[:, 2] - (co[0] * ring[:, 0] + co[1] * ring[:, 1] + co[2])
    mad = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
    return co, ring, res, keep, mad


def _score_grid(u, v, feat, cu, cv, R: float) -> np.ndarray:
    """Agreement counts for every (cu[i], cv[j]) candidate centre."""
    out = np.empty((len(cu), len(cv)), dtype=np.int64)
    R2 = R * R
    fb = feat[None, :]
    for i, x in enumerate(cu):
        du2 = (u - x) ** 2
        d2 = du2[None, :] + (v[None, :] - cv[:, None]) ** 2
        out[i] = np.count_nonzero((d2 < R2) == fb, axis=1)
    return out


def _lattice(center: float, half: float, step: float) -> np.ndarray:
    lo = np.floor((center - half) / step)
    hi = np.ceil((center + half) / step)
    return np.arange(lo, hi + 1) * step


def _plateau_search(u, v, feat, c0, R, half, step):
    cu = _lattice(c0[0], half, step)
    cv = _lattice(c0[1], half, step)
    # Points farther than the search box from the rim classify the same way
    # for every candidate; count them once.
    d0 = np.hypot(u - c0[0], v - c0[1])
    near = np.abs(d0 - R) <= 1.5 * half + 2.0 * step
    const = int(np.count_nonzero((d0[~near] < R) == feat[~near]))
    S = const + _score_grid(u[near], v[near], feat[near], cu, cv, R)
    best = int(S.max())
    ii, jj = np.nonzero(S == best)
    c = np.array([cu[ii].mean(), cv[jj].mean()])
    on_edge = bool(
        ii.min() == 0 or jj.min() == 0 or ii.max() == len(cu) - 1 or jj.max() == len(cv) - 1
    )
    return c, best, on_edge


def _classify(uvh, center, R, p: CircularFeatureParams):
    rp = _ring_plane(uvh, center, p.ring_inner_ratio * R, p.ring_outer_ratio * R)
    if rp is None:
        return None
    co = rp[0]
    h = uvh[:, 2] - (co[0] * uvh[:, 0] + co[1] * uvh[:, 1] + co[2])
    sgn = 1.0 if p.height_mm >= 0 else -1.0
    feat = sgn * h > abs(p.height_mm)
    return rp, h, feat


def _point_key(uvh: np.ndarray) -> np.ndarray:
    """Pseudo-random value in [0, 1) fixed by each point's coordinates."""
    x = np.sin(uvh[:, 0] * 12.9898 + uvh[:, 1] * 78.233 + uvh[:, 2] * 37.719) * 43758.5453
    return x - np.floor(x)


def _thin(uvh: np.ndarray, pool_r: float, R: float, p: CircularFeatureParams) -> np.ndarray:
    """Thin the pool so the rim band holds at most ~``max_band_points``.

    The kept fraction is a power of two and the choice is fixed by point
    coordinates, so nearby seeds keep the same subset.
    """
    area = np.pi * ((p.band_outer_ratio * R) ** 2 - (p.band_inner_ratio * R) ** 2)
    expected = len(uvh) / (np.pi * pool_r**2) * area
    if expected <= p.max_band_points:
        return uvh
    k = int(np.ceil(np.log2(expected / p.max_band_points)))
    return uvh[_point_key(uvh) < 2.0**-k]


def _band(uvh, feat, center, R, p):
    d = np.hypot(uvh[:, 0] - center[0], uvh[:, 1] - center[1])
    b = (d > p.band_inner_ratio * R) & (d < p.band_outer_ratio * R)
    return uvh[b, 0], uvh[b, 1], feat[b]


def _seed_from_click(uvh, click, R, p: CircularFeatureParams):
    """Coarse centre: centroid of feature points near the click."""
    d = np.hypot(uvh[:, 0] - click[0], uvh[:, 1] - click[1])
    near = uvh[d <= p.ring_outer_ratio * R]
    if len(near) < 50:
        return None
    A = np.c_[near[:, 0], near[:, 1], np.ones(len(near))]
    co, *_ = np.linalg.lstsq(A, near[:, 2], rcond=None)
    for _ in range(3):
        res = near[:, 2] - A @ co
        datum = np.abs(res) < 0.5 * abs(p.height_mm)
        if datum.sum() < 20:
            break
        co, *_ = np.linalg.lstsq(A[datum], near[datum, 2], rcond=None)
    res = near[:, 2] - A @ co
    sgn = 1.0 if p.height_mm >= 0 else -1.0
    f = (sgn * res > abs(p.height_mm)) & (np.hypot(near[:, 0] - click[0], near[:, 1] - click[1]) <= 1.5 * R)
    if f.sum() < 20:
        return None
    return np.array([near[f, 0].mean(), near[f, 1].mean()])


def fit_circular_feature(
    points: np.ndarray | FaceCloud,
    frame: FeatureFrame | None,
    seed_uv,
    diameter_mm: float,
    params: CircularFeatureParams | None = None,
    *,
    from_click: bool = True,
) -> CircularFeatureFit | None:
    """Fit one circular feature near ``seed_uv`` (u–v mm in ``frame``).

    ``from_click`` allows the seed to be several mm off (it is first moved to
    the centroid of nearby feature points). Returns ``None`` when there is no
    feature of the requested sign near the seed or not enough datum points.
    """
    p = params or CircularFeatureParams()
    R = 0.5 * float(diameter_mm)
    if R <= 0:
        raise ValueError("diameter_mm must be > 0")
    cloud = points if isinstance(points, FaceCloud) else FaceCloud(points, frame, p.slab_mm)
    seed = np.asarray(seed_uv, dtype=np.float64).reshape(2)
    pool_r = p.ring_outer_ratio * R + 3.0 * R
    uvh = cloud.near(seed, pool_r)
    if len(uvh) < 100:
        return None
    uvh = _thin(uvh, pool_r, R, p)
    if from_click:
        s = _seed_from_click(uvh, seed, R, p)
        if s is None:
            return None
        seed = s
    rng = np.random.default_rng(p.seed)

    center = seed
    coarse_half = max(0.1 * R, 0.5)
    for _ in range(6):
        cls = _classify(uvh, center, R, p)
        if cls is None:
            return None
        _, _, feat = cls
        u, v, f = _band(uvh, feat, center, R, p)
        if f.sum() < 20 or (~f).sum() < 20:
            return None
        new, _, on_edge = _plateau_search(u, v, f, center, R, coarse_half, 0.04)
        moved = float(np.hypot(*(new - center)))
        center = new
        if not on_edge and moved < 0.05:
            break
    for _ in range(3):
        cls = _classify(uvh, center, R, p)
        if cls is None:
            return None
        rp, h, feat = cls
        u, v, f = _band(uvh, feat, center, R, p)
        new, best, _ = _plateau_search(u, v, f, center, R, 0.08, SIGMA_FLOOR_MM)
        moved = float(np.hypot(*(new - center)))
        center = new
        if moved < 0.005:
            break

    # Split-half scatter: the bootstrap of this argmax estimator collapses onto
    # one lattice point when the step is sharp, so compare disjoint halves.
    diffs = []
    for _ in range(int(p.n_splits)):
        half = rng.random(len(u)) < 0.5
        cs = []
        for m in (half, ~half):
            c, _, _ = _plateau_search(u[m], v[m], f[m], center, R, 0.3, 0.03)
            c, _, _ = _plateau_search(u[m], v[m], f[m], c, R, 0.03, SIGMA_FLOOR_MM)
            cs.append(c)
        diffs.append(cs[0] - cs[1])
    sigma = None
    if len(diffs) >= 3:
        d = np.asarray(diffs)
        # Var(half_a - half_b) = 4 Var(full) per axis for an n^-1/2 estimator.
        sigma = float(0.5 * np.sqrt(max(float(np.linalg.eigvalsh(d.T @ d / len(d))[-1]), 0.0)))

    co, ring, ring_res, ring_keep, ring_mad = rp
    d = np.hypot(uvh[:, 0] - center[0], uvh[:, 1] - center[1])
    ang = np.arctan2(uvh[:, 1] - center[1], uvh[:, 0] - center[0])
    inside = d < p.inside_ratio * R
    dr = np.hypot(ring[:, 0] - center[0], ring[:, 1] - center[1])
    ring_sel = (dr >= p.ring_inner_ratio * R) & (dr <= p.ring_outer_ratio * R)
    height = None
    if inside.sum() >= 5 and ring_sel.sum() >= 5:
        height = float(np.median(h[inside]) - np.median(ring_res[ring_sel]))
    feat_cov = _occupancy(d[feat], ang[feat], p.band_inner_ratio * R, R)
    ring_ang = np.arctan2(ring[:, 1] - center[1], ring[:, 0] - center[0])
    ring_cov = _occupancy(dr, ring_ang, p.ring_inner_ratio * R, p.ring_outer_ratio * R)
    out_frac = float(1.0 - ring_keep.mean()) if len(ring_keep) else 1.0
    mismatch = float(1.0 - best / max(len(u), 1))

    warnings: list[str] = []
    if ring_cov < 0.85:
        warnings.append("datum ring incomplete (near face edge or hole)")
    if out_frac > 0.1:
        warnings.append("other structure in datum ring")
    if feat_cov < 0.85:
        warnings.append("feature only partly covered")
    if mismatch > 0.15:
        warnings.append("high classification mismatch")
    if height is None or np.sign(height) != np.sign(p.height_mm) or abs(height) < 0.5 * abs(p.height_mm):
        warnings.append("feature height below threshold")

    fr = cloud.frame
    h0 = float(co[0] * center[0] + co[1] * center[1] + co[2])
    c3 = fr.to_world(float(center[0]), float(center[1]), h0)
    nrm = fr.normal - co[0] * fr.u - co[1] * fr.v
    nrm = nrm / np.linalg.norm(nrm)
    circle = Circle(center=c3, normal=nrm, diameter_mm=2.0 * R, diameter_fixed=True)
    return CircularFeatureFit(
        circle=circle,
        center_uv=center,
        up_normal=nrm,
        feature_height_mm=height,
        center_sigma_mm=sigma,
        mismatch=mismatch,
        feature_coverage=float(feat_cov),
        ring_coverage=float(ring_cov),
        ring_mad_mm=float(ring_mad),
        ring_outlier_frac=out_frac,
        n_band=int(len(u)),
        n_feature=int(f.sum()),
        n_ring=int(ring_sel.sum()),
        warnings=warnings,
    )


def _disc_kernel(radius_cells: float, inner_cells: float = 0.0) -> np.ndarray:
    n = int(np.ceil(radius_cells))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    r = np.hypot(x, y)
    return ((r <= radius_cells) & (r >= inner_cells)).astype(np.float64)


def detect_circular_features(
    points: np.ndarray | FaceCloud,
    frame: FeatureFrame | None,
    diameter_mm: float,
    params: CircularFeatureParams | None = None,
    *,
    cell_mm: float = 0.5,
    max_cells: int = 4000,
    exclude_uv: np.ndarray | None = None,
    max_candidates: int = 200,
    max_mismatch: float = 0.2,
    min_coverage: float = 0.6,
) -> list[CircularFeatureFit]:
    """Find circular features of diameter ``Φ`` on a face.

    The face is rasterised in u–v; a disc-minus-ring template of the mean
    height marks regions whose height differs from their surroundings by the
    signed threshold. Each peak is refined with :func:`fit_circular_feature`
    and kept when its step classification matches a disc (``max_mismatch``,
    ``min_coverage``). Other quality issues stay in ``warnings`` for review.
    Candidates within R of ``exclude_uv`` (already stored circles) are skipped.
    """
    from scipy.ndimage import maximum_filter
    from scipy.signal import fftconvolve

    p = params or CircularFeatureParams()
    R = 0.5 * float(diameter_mm)
    if R <= 0:
        raise ValueError("diameter_mm must be > 0")
    cloud = points if isinstance(points, FaceCloud) else FaceCloud(points, frame, p.slab_mm)
    uvh = cloud.uvh
    if len(uvh) < 100:
        return []
    lo = uvh[:, :2].min(axis=0) - p.ring_outer_ratio * R
    hi = uvh[:, :2].max(axis=0) + p.ring_outer_ratio * R
    cell = max(float(cell_mm), float((hi - lo).max()) / max_cells)
    nb = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    ij = np.clip(((uvh[:, :2] - lo) / cell).astype(int), 0, nb - 1)
    cnt = np.zeros(nb)
    sm = np.zeros(nb)
    np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1.0)
    np.add.at(sm, (ij[:, 0], ij[:, 1]), uvh[:, 2])
    valid = (cnt > 0).astype(np.float64)
    H = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0.0)

    k_in = _disc_kernel(p.inside_ratio * R / cell)
    k_ring = _disc_kernel(p.ring_outer_ratio * R / cell, p.ring_inner_ratio * R / cell)

    def conv(a, k):
        return fftconvolve(a, k, mode="same")

    n_in = conv(valid, k_in)
    n_ring = conv(valid, k_ring)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_in = conv(H, k_in) / n_in
        m_ring = conv(H, k_ring) / n_ring
        D = (1.0 if p.height_mm >= 0 else -1.0) * (m_in - m_ring)
    fill_in = n_in / k_in.sum()
    fill_ring = n_ring / k_ring.sum()
    sgn = 1.0 if p.height_mm >= 0 else -1.0
    ok = (fill_in > 0.4) & (fill_ring > 0.4) & np.isfinite(D) & (D > 0.6 * abs(p.height_mm))
    D = np.where(ok, D, -np.inf)
    size = max(3, int(round(R / cell)) | 1)
    peaks = ok & (D == maximum_filter(D, size=size, mode="constant", cval=-np.inf))
    pi, pj = np.nonzero(peaks)
    order = np.argsort(-D[pi, pj])[: max_candidates * 2]
    seeds = lo + (np.c_[pi[order], pj[order]] + 0.5) * cell

    ex = None if exclude_uv is None or len(exclude_uv) == 0 else np.asarray(exclude_uv, float).reshape(-1, 2)
    found: list[CircularFeatureFit] = []
    for s in seeds:
        if ex is not None and np.min(np.hypot(*(ex - s).T)) < R:
            continue
        if any(np.hypot(*(c.center_uv - s)) < R for c in found):
            continue
        fit = fit_circular_feature(cloud, None, s, diameter_mm, p, from_click=True)
        if fit is None or fit.mismatch > max_mismatch or fit.feature_coverage < min_coverage:
            continue
        if fit.feature_height_mm is None or sgn * fit.feature_height_mm < 0.5 * abs(p.height_mm):
            continue
        if ex is not None and np.min(np.hypot(*(ex - fit.center_uv).T)) < R:
            continue
        if any(np.hypot(*(c.center_uv - fit.center_uv)) < R for c in found):
            continue
        found.append(fit)
        if len(found) >= max_candidates:
            break
    return found
