"""Fit the common plane of the scan regions collected for one face."""

from dataclasses import replace

import numpy as np

from cloudet.surfaces.face_sampling import OverlapFaceSamples, Region, scan_plane, view_axes


# Store the shifted U and V bin indices in two halves of one integer.
_BIN_COORDINATE_OFFSET = 1 << 20
_BIN_INDEX_BITS = 32
_LOW_BIN_INDEX_MASK = (1 << _BIN_INDEX_BITS) - 1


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
    bins_u = np.floor(uvh[:, 0] / bin_mm).astype(np.int64)
    bins_v = np.floor(uvh[:, 1] / bin_mm).astype(np.int64)
    return (bins_u + _BIN_COORDINATE_OFFSET) << _BIN_INDEX_BITS | (bins_v + _BIN_COORDINATE_OFFSET)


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
    total_bins = float(sum(bins.values()))
    weights = {scan: bins[scan] / total_bins for scan in planes}
    all_points = np.concatenate(list(picks.values()))
    center_u, center_v = float(all_points[:, 0].mean()), float(all_points[:, 1].mean())
    local_normal = np.sum([weights[scan] * normal for scan, (normal, _) in planes.items()], axis=0)
    local_normal /= np.linalg.norm(local_normal)
    center_height = float(sum(
        weights[scan] * (height - (normal[0] * center_u + normal[1] * center_v) / normal[2])
        for scan, (normal, height) in planes.items()
    ))
    axes = np.vstack([base.u, base.v, base.n])  # base's u, v, h → world
    world_normal = local_normal @ axes
    centroid = base.to_world(center_u, center_v, float(all_points[:, 2].mean()))
    point_on_plane = base.to_world(center_u, center_v, center_height)
    direction, up = (base.camera if base.camera else (None, None)) if view_dir is None else (view_dir, view_up)
    if direction is None:
        direction, up = -base.n, base.v
    normal, u, v = view_axes(world_normal, direction, up)
    origin = centroid - float((centroid - point_on_plane) @ normal) * normal
    tilts = {}
    for scan, (fit_normal, _height) in planes.items():
        # A slope along v is a rotation about u.
        scan_normal = fit_normal @ axes
        scan_normal = scan_normal if scan_normal @ normal > 0 else -scan_normal
        tilts[scan] = (float(-(scan_normal @ v) / (scan_normal @ normal)) * 1e3,
                       float(-(scan_normal @ u) / (scan_normal @ normal)) * 1e3)

    def moved(uvh):
        displacement = base.to_world(uvh[:, 0], uvh[:, 1], uvh[:, 2]) - origin
        return np.c_[displacement @ u, displacement @ v, displacement @ normal]

    picks = {scan: moved(uvh) for scan, uvh in picks.items()}
    projected_regions = {scan: Region(region.scan, picks[scan], region.index, region.mad_um,
                                      region.angle_deg, region.seed_h_mm) for scan, region in regions.items()}
    scan_keys = {scan: _bin_keys(uvh, bin_mm) for scan, uvh in picks.items()}
    keys = np.unique(np.concatenate(list(scan_keys.values())))
    owners = {}
    for scan, scan_bins in scan_keys.items():
        owners[scan] = np.zeros(len(keys), dtype=bool)
        owners[scan][np.searchsorted(keys, scan_bins)] = True
    root = base.base if base.base is not None else base
    bins_u = (keys >> _BIN_INDEX_BITS) - _BIN_COORDINATE_OFFSET
    bins_v = (keys & _LOW_BIN_INDEX_MASK) - _BIN_COORDINATE_OFFSET
    return OverlapFaceSamples(root.scan, root.seed, origin, normal, u, v, bin_mm, root.n_points, root.mad_um, root.beyond,
                bins_u, bins_v, np.full(len(keys), np.nan), picks[base.scan], root.index,
                (np.asarray(direction, float), np.asarray(up, float)), tuple(planes), tuple(weights[scan] for scan in planes),
                regions=projected_regions, owners=owners, refused=dict(refused or {}), base=root, plane_tilts=tilts,
                cube_mm=root.cube_mm)
