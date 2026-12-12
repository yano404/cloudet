"""Prepare residual map requests and retain results with their fitted plane."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
from weakref import ref

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.constants import FIT_MAX_THRESHOLD_MM
from cloudet.data.schema import plane_from_json
from cloudet.gui.common.errors import UserError
from cloudet.mark.face_maps import face_samples, plane_uv_data, region_samples

NO_CLOUD = "Open the scan's cloud to see residuals."
PLANE_NO_MAP = "Not enough inliers for residual plots."
_DEFAULT_BIN_MM = 0.5
_MAP_KEYS = ("uv", "uv_local_idx", "residual_hist", "uv_samples", "uv_none", "uv_key")


class ResidualMapUnavailable(CalculationRefused):
    """The selected face has no points in the residual band."""


class _ArrayVersion:
    """Compare an array by identity without retaining its point buffer."""

    def __init__(self, points):
        self._points = ref(points)

    def __eq__(self, other):
        if not isinstance(other, _ArrayVersion):
            return NotImplemented
        points = self._points()
        return points is not None and other._points() is points


@dataclass(frozen=True)
class PlaneMapSettings:
    """Sampling and display options of a residual map."""

    bin_mm: float = _DEFAULT_BIN_MM
    range_mm: float = FIT_MAX_THRESHOLD_MM


@dataclass(frozen=True)
class PlaneMapRequest:
    """Calculation that is valid for one fitted plane and these inputs."""

    key: tuple
    compute: Callable[[], dict] | None = field(compare=False, repr=False)


class PlaneMapCache:
    """Read and update the map and lazy samples in the model's entity cache."""

    def __init__(self, page, display):
        self.page = page
        self._display = display

    def key(self, plane, entry):
        """Identify the point selection and options used by an existing map."""
        display = self._display()
        settings = self.page.state.settings
        configured_height = abs(float(settings.features.height_mm))
        try:
            threshold = float(entry.get("threshold_mm") or 0)
        except (TypeError, ValueError):
            threshold = 0.0
        band = max(display.range_mm, FIT_MAX_THRESHOLD_MM, 2.0 * configured_height + 0.1, threshold)
        return (display, band, self.page.compute_for_work(len(plane["indices"])),
                _ArrayVersion(self.page.state.full_points), _ArrayVersion(plane["indices"]))

    def lookup(self, plane, entry):
        """Return the map slot for current inputs or None when it needs a calculation."""
        slot = self.page.edits.aux_peek(entry)
        if slot.get("uv_key") != self.key(plane, entry):
            return None
        if slot.get("uv_none") or all(slot.get(name) is not None for name in ("uv", "residual_hist", "uv_local_idx")):
            return slot
        return None

    def request(self, plane, entry):
        """Capture everything the worker needs without letting it touch widgets."""
        key = self.key(plane, entry)
        points, indices = self.page.state.full_points, plane["indices"]
        if not len(points) or not len(indices):
            return PlaneMapRequest(key, None)
        display, band, backend, *_ = key
        options = dict(entry)
        basis = self.page.edits.aux_peek(entry).get("uv_basis")
        basis = None if basis is None else dict(basis)

        def calculate():
            selected = points[indices]
            mask = np.abs(plane_from_json(options).signed_distances(selected)) <= band
            if not np.any(mask):
                raise ResidualMapUnavailable("no point within the residual map's band")
            return plane_uv_data(selected, options, mask, bin_mm=display.bin_mm, vlim_mm=display.range_mm,
                                 band_mm=band, basis=basis, compute_backend=backend)

        return PlaneMapRequest(key, calculate)

    def publish(self, entry, request, data=None, reason=""):
        """Replace derived values for this plane, retaining its chosen axes on failure."""
        slot = self.page.edits.aux(entry)
        for name in _MAP_KEYS:
            slot.pop(name, None)
        slot["uv_key"] = request.key
        if data is None:
            slot["uv_none"] = reason
        else:
            slot.update(data)

    def prepare(self, plane, entry):
        """Yield a computation when the map is needed by another Mark operation."""
        slot = self.lookup(plane, entry)
        if slot is not None:
            return slot.get("uv")
        request = self.request(plane, entry)
        if request.compute is None:
            self.publish(entry, request, reason=NO_CLOUD)
            return None
        try:
            data = yield request.compute
        except ResidualMapUnavailable:
            self.publish(entry, request, reason=PLANE_NO_MAP)
            return None
        except Exception as error:
            self.publish(entry, request, reason=f"Residual map failed: {error}")
            raise
        self.publish(entry, request, data)
        return data["uv"]

    def region_request(self, plane, entry, bounds, threshold):
        """Capture the input for sampling and counting a rectangle on a worker."""
        slot = self.lookup(plane, entry)
        if slot is None or not len(self.page.state.full_points):
            raise UserError("u–v samples missing; Fit the plane again first")
        local = slot.get("uv_local_idx")
        if local is None or not len(local):
            raise UserError("u–v samples missing; Fit the plane again first")
        cached = slot.get("uv_samples")
        points, indices = self.page.state.full_points, plane["indices"]
        basis, options = slot.get("uv_basis"), dict(entry)
        display = self._display()
        backend = self.page.compute_for_work(len(indices))

        def calculate():
            samples = cached if cached is not None else face_samples(
                points[indices], options, local, basis, display.bin_mm, backend,
            )
            selected, histogram = region_samples(samples, bounds, threshold)
            return samples, selected, histogram

        return calculate
