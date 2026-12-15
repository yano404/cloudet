"""Put the measured face and its sources into the shared Review coordinates."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE
from cloudet.core.surface_review import (
    ReviewFrame, ReviewGrid, ReviewLabels, ReviewLegend, ReviewLegendEntry, ReviewSeries, SurfaceReview,
)
from cloudet.core.surface_sections import bin_medians_dense
from cloudet.measure.face_residuals import RESIDUAL_CELL_MM, FaceResiduals, read_face_residuals
from cloudet.measure.review_sources import ReviewSource, review_sources
from cloudet.data.object_faces import SourceIdentity


@dataclass(frozen=True)
class ReviewSourceSelection:
    """An item in the legend and the scan or photo point selected by it."""

    key: str
    identities: tuple[SourceIdentity, ...]
    source: ReviewSource | None = None

    @property
    def point(self):
        """Return the photo point when this row represents one observation."""
        return self.identities[0].photo


@dataclass(frozen=True)
class ReviewProjection:
    """Both sections use one plane and one local range across all sources."""

    surface: SurfaceReview
    choices: dict[str, ReviewSourceSelection]

    def key_for(self, *identities):
        """Find the present legend row for a previously selected input."""
        return next((choice.key for choice in self.choices.values()
                     if any(identity in choice.identities for identity in identities)), None)


@dataclass(frozen=True)
class MeasuredFacePlots:
    """The residual map and Review comparison prepared for the same saved face."""

    residuals: FaceResiduals
    review: ReviewProjection | None


def read_face_plots(root, record, identity):
    """Read a measured face and prepare both its plots before displaying them."""
    residuals = read_face_residuals(root, record, identity)
    if residuals is None:
        return None
    return MeasuredFacePlots(residuals, make_review_projection(record, identity, residuals))


def _words(difference, sigma, probability):
    if difference is None:
        return "no comparison"
    um = MICROMETRES_PER_MILLIMETRE
    parts = [f"{difference * um:+.0f} µm"]
    if sigma is not None:
        parts.append(f"uncertainty {sigma * um:.0f} µm")
    if probability is not None:
        parts.append(f"p {probability:.3g}")
    return " · ".join(parts)


def _scan_entry(row, surface, fitted, identities):
    key = f"source {row.index}"
    title = row.scan
    choice = ReviewSourceSelection(key, identities, row)
    values = row.comparison
    heights = fitted.plane.signed_distances(surface.xyz)
    words = _words(values.difference_mm, values.sigma_mm, values.position_p)
    detail = values.label
    if values.sigma_mm is not None:
        detail += "\nUncertainty: 1σ standard uncertainty of the difference along the face normal."
    if values.tilt_mrad is not None:
        detail += "\n" + f"Tilt in u and v: {values.tilt_mrad[0]:+.3g}, {values.tilt_mrad[1]:+.3g} mrad."
    entry = ReviewLegendEntry(key, words, detail, values.disagrees, label=title)
    return choice, entry, np.column_stack((surface.uv, heights))


def _photo_entries(row, residuals):
    for point in row.comparison.points:
        observed = residuals.photo_points.get(point.name)
        if observed is None:
            continue
        key = f"photogrammetry {point.name}"
        description = _words(point.difference_mm, point.sigma_mm, point.p)
        choice = ReviewSourceSelection(key, (SourceIdentity.photo_point(point.name),), row)
        entry = ReviewLegendEntry(key, description, "Photo point with the sticker thickness accounted for. "
                                 "Uncertainty: 1σ standard uncertainty of the difference along the face normal.",
                            point.disagrees, label=point.name)
        yield choice, entry, np.column_stack((observed.uv, [point.difference_mm]))


def _items(record, identity, fitted, residuals):
    rows = review_sources(record, identity)
    for row in rows:
        if row.scan is None:
            yield from _photo_entries(row, residuals)
        elif row.index in residuals.scan_points:
            yield _scan_entry(row, residuals.scan_points[row.index], fitted, residuals.source_keys[row.index])
    # Also draw assigned points whose photogrammetry plane could not be tested.
    tested = {point.name for row in rows for point in row.comparison.points}
    for name, points in residuals.photo_points.items():
        if name in tested:
            continue
        key = f"photogrammetry {name}"
        yield (ReviewSourceSelection(key, (SourceIdentity.photo_point(name),)),
               ReviewLegendEntry(key, "no test", "Assigned photo point", label=name),
               np.column_stack((points.uv, fitted.plane.signed_distances(points.xyz))))


def _heights(items, grid):
    cells = np.column_stack((grid.bins_i, grid.bins_j))
    lower, upper = cells.min(axis=0), cells.max(axis=0)
    stride = int(upper[1] - lower[1] + 1)

    def order(indices):
        shifted = indices - lower
        return shifted[:, 0] * stride + shifted[:, 1]

    bins = order(cells)
    values = []
    for _, _, measurements in items:
        sample = np.floor(measurements[:, :2] / grid.bin_mm).astype(np.int64)
        indices = np.searchsorted(bins, order(sample))
        values.append(bin_medians_dense(indices, measurements[:, 2], len(cells), 1))
    return values


def make_review_projection(record, identity, residuals):
    """Use saved estimates for the legend and residual samples for the linked plots."""
    fitted = record.face(identity)
    items = list(_items(record, identity, fitted, residuals))
    if not items:
        return None
    uv = np.vstack([measurements[:, :2] for _, _, measurements in items])
    grid = ReviewGrid.containing(uv, RESIDUAL_CELL_MM)
    frame = fitted.selection_frame
    heights = _heights(items, grid)
    series = tuple(ReviewSeries(choice.key, uvh, np.isfinite(height), height, height)
                   for (choice, _, uvh), height in zip(items, heights))
    legend = ReviewLegend("Sources of this face", "The values compare each source with the fitted face.",
                          tuple(entry for _, entry, _ in items))
    labels = ReviewLabels("their heights from the face's plane", coverage="sources",
                          map_hint="Show where the sources are, or their heights relative to the fitted face.")
    coordinates = ReviewFrame(frame.plane_origin, frame.u, frame.v, frame.plane_origin,
                              lambda u, v: frame.to_world(np.array([u, v])))
    surface = SurfaceReview(coordinates, grid, series, legend, labels)
    return ReviewProjection(surface, {choice.key: choice for choice, _, _ in items})
