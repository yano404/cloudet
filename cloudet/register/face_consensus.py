"""Fit the common plane of the scan regions collected for one face."""

from dataclasses import replace

import numpy as np

from cloudet.register.face_sampling import OverlapFaceSamples, Region, scan_plane, view_axes


class CommonFace:
    """Reuse unchanged scan fits while the common face gains supporting scans."""

    def __init__(self, base, view_direction, view_up):
        self.base = base
        self.view_direction = view_direction
        self.view_up = view_up
        self.scan_fits = _ScanFits(base.bin_mm)
        self.regions = ()
        self.result = None

    def build(self, regions, refused):
        """Fit the accepted regions in their original order, keeping current refusals."""
        entries = tuple(regions.items())
        same = len(entries) == len(self.regions) and all(
            scan == old_scan and region is old_region
            for (scan, region), (old_scan, old_region) in zip(entries, self.regions)
        )
        if self.result is not None and same:
            return replace(self.result, refused=dict(refused))
        self.result = _combine(self.base, regions, refused, self.scan_fits, self.view_direction, self.view_up)
        self.regions = entries
        return self.result


class _ScanFits:
    """Reuse an individual robust fit while its point array is unchanged."""

    def __init__(self, bin_mm):
        self.bin_mm = bin_mm
        self.fits = {}

    def for_scan(self, scan, points):
        cached = self.fits.get(scan)
        if cached is not None and cached[0] is points:
            return cached[1]
        fit = scan_plane(points)
        result = None if fit is None else (fit, int(len(np.unique(_bin_keys(points, self.bin_mm)))))
        self.fits[scan] = points, result
        return result


def _bin_keys(uvh: np.ndarray, bin_mm: float) -> np.ndarray:
    off = 1 << 20  # one int64 key per (i, j) (np.unique(axis=0) sorts rows: seconds)
    i, j = np.floor(uvh[:, 0] / bin_mm).astype(np.int64), np.floor(uvh[:, 1] / bin_mm).astype(np.int64)
    return (i + off) << 32 | (j + off)


def _combine(base, regions, refused, summaries, view_dir, view_up):
    bin_mm = base.bin_mm
    picks = {base.scan: base.uvh, **{scan: region.uvh for scan, region in regions.items()}}
    planes, bins = {}, {}
    for scan, points in picks.items():
        result = summaries.for_scan(scan, points)
        if result is not None:
            planes[scan], bins[scan] = result
    if not planes:
        planes[base.scan], bins[base.scan] = (np.array([0.0, 0.0, 1.0]), 0.0), 1
    total = float(sum(bins.values()))
    w = {sid: bins[sid] / total for sid in planes}
    allp = np.concatenate(list(picks.values()))
    c_u, c_v = float(allp[:, 0].mean()), float(allp[:, 1].mean())
    n_l = np.sum([w[sid] * nrm for sid, (nrm, _) in planes.items()], axis=0)
    n_l /= np.linalg.norm(n_l)
    h_c = float(sum(w[sid] * (h0 - (nrm[0] * c_u + nrm[1] * c_v) / nrm[2]) for sid, (nrm, h0) in planes.items()))
    axes = np.vstack([base.u, base.v, base.n])  # base's u, v, h → world
    n_w = n_l @ axes
    centroid = base.to_world(c_u, c_v, float(allp[:, 2].mean()))
    on_p = base.to_world(c_u, c_v, h_c)  # a point on P
    vd, up = (base.camera if base.camera else (None, None)) if view_dir is None else (view_dir, view_up)
    if vd is None:
        vd, up = -base.n, base.v
    n, u, v = view_axes(n_w, vd, up)
    origin = centroid - float((centroid - on_p) @ n) * n
    tilts = {}
    for sid, (nrm, _h0) in planes.items():  # each scan's plane against P: a slope dh/dv is a turn about u
        nw = nrm @ axes
        nw = nw if nw @ n > 0 else -nw
        tilts[sid] = (float(-(nw @ v) / (nw @ n)) * 1e3, float(-(nw @ u) / (nw @ n)) * 1e3)

    def moved(uvh):
        r = base.to_world(uvh[:, 0], uvh[:, 1], uvh[:, 2]) - origin
        return np.c_[r @ u, r @ v, r @ n]

    picks = {sid: moved(uvh) for sid, uvh in picks.items()}
    new_regions = {sid: Region(r.scan, picks[sid], r.index, r.mad_um, r.angle_deg, r.seed_h_mm)
                   for sid, r in regions.items()}
    off = 1 << 20
    own = {sid: _bin_keys(uvh, bin_mm) for sid, uvh in picks.items()}
    keys = np.unique(np.concatenate(list(own.values())))
    owners = {}
    for sid, k in own.items():
        owners[sid] = np.zeros(len(keys), dtype=bool)
        owners[sid][np.searchsorted(keys, k)] = True
    root = base.base if base.base is not None else base
    return OverlapFaceSamples(root.scan, root.seed, origin, n, u, v, bin_mm, root.n_points, root.mad_um, root.beyond,
                (keys >> 32) - off, (keys & 0xFFFFFFFF) - off, np.full(len(keys), np.nan), picks[base.scan], root.index,
                (np.asarray(vd, float), np.asarray(up, float)), tuple(planes), tuple(w[sid] for sid in planes),
                regions=new_regions, owners=owners, refused=dict(refused or {}), base=root, plane_tilts=tilts,
                cube_mm=root.cube_mm)
