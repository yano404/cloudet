"""Measured marker coordinates, uncertainties and reading identities."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np

from cloudet.data.files import json_digest
from cloudet.data.record_validation import require_marker_reading_types, require_observation_sigma
from cloudet.data.scans import PositionMembership


DEFAULT_CLASS = "cone"
STICKER_CLASS = "sticker"


_CLASS_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


def marker_point(circle: Mapping) -> tuple[float, float, float] | None:
    """Read the top of the measured silver dot from a saved circle, when present."""
    dot = circle.get("dot")
    if not dot or dot.get("face_xyz") is None or dot.get("height_mm") is None:
        return None
    top = np.asarray(dot["face_xyz"], dtype=np.float64) + float(dot["height_mm"]) * np.asarray(dot["normal"])
    return (float(top[0]), float(top[1]), float(top[2]))


def circle_key(scan, plane_id, circle_index):
    """Identify a fitted circle without relying on its displayed name."""
    return (scan, plane_id, circle_index) if plane_id is not None and circle_index is not None else None


def reading_test_key(scan, marker, reading_id=""):
    """Address a Check result, qualifying the name when it has several readings."""
    name = f"{scan}/{marker}"
    return f"{name}@{reading_id}" if reading_id else name


class CircleReference:
    """Read the persistent identity of the circle attached to a record."""

    scan: str
    plane_id: int | None
    circle_index: int | None

    @property
    def circle_key(self):
        """Identify the fitted circle, if a source was recorded."""
        return circle_key(self.scan, self.plane_id, self.circle_index)


@dataclass(frozen=True)
class DotPointStatus:
    """Whether the measured dot can be used and why its complete geometry disagrees."""

    usable: bool
    error: str | None = None


@dataclass(frozen=True)
class Observation(PositionMembership, CircleReference):
    """Scan ``scan`` measured marker ``marker`` at ``xyz`` (mm, scan's frame)."""

    scan: str
    marker: str
    xyz: tuple[float, float, float]
    use: bool = True
    sigma_mm: float | None = None
    note: str = ""
    kind: str = DEFAULT_CLASS
    normal: tuple[float, float, float] | None = None
    offset_mm: float | None = None
    fit_sigma_mm: float | None = None
    face_xyz: tuple[float, float, float] | None = None
    offset_n: int | None = None
    offset_sigma_mm: float | None = None
    sigma_n_mm: float | None = None
    sigma_t_mm: float | None = None
    xyz_detect: tuple[float, float, float] | None = None
    source: str = ""
    position_id: str = ""
    plane_id: int | None = None
    circle_index: int | None = None
    reading_id: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.scan, str) or not self.scan.strip():
            raise ValueError("observation needs a non-empty scan id")
        if not isinstance(self.marker, str) or not self.marker.strip():
            raise ValueError(f"scan {self.scan!r}: observation needs a marker name")
        where = f"{self.scan}/{self.marker}"
        self.require_value_types(where)
        if len(self.xyz) != 3:
            raise ValueError(f"{where}: xyz must have 3 values")
        coordinates = tuple(float(component) for component in self.xyz)
        if not all(math.isfinite(component) for component in coordinates):
            raise ValueError(f"{self.scan}/{self.marker}: non-finite coordinate {coordinates}")
        object.__setattr__(self, "xyz", coordinates)
        if self.sigma_mm is not None:
            if not (math.isfinite(self.sigma_mm) and self.sigma_mm > 0):
                raise ValueError(
                    f"{self.scan}/{self.marker}: sigma_mm must be a positive number"
                )
        if not isinstance(self.kind, str) or not _CLASS_RE.match(self.kind):
            raise ValueError(f"{where}: class must be a short lowercase name (got {self.kind!r})")
        if self.position_key and self.kind != DEFAULT_CLASS:
            raise ValueError(f"{where}: only cones can belong to a position")
        if self.normal is not None:
            normal = tuple(float(component) for component in self.normal)
            norm = math.sqrt(sum(component * component for component in normal)) if len(normal) == 3 else 0.0
            if not (math.isfinite(norm) and norm > 0):
                raise ValueError(f"{where}: normal must be a non-zero 3-vector")
            object.__setattr__(self, "normal", tuple(component / norm for component in normal))
        if self.offset_mm is not None and not math.isfinite(self.offset_mm):
            raise ValueError(f"{where}: offset_mm must be finite")
        if self.fit_sigma_mm is not None and not (
            math.isfinite(self.fit_sigma_mm) and self.fit_sigma_mm >= 0
        ):
            raise ValueError(f"{where}: fit_sigma_mm must be >= 0")
        if self.face_xyz is not None:
            face_point = tuple(float(component) for component in self.face_xyz)
            if len(face_point) != 3 or not all(math.isfinite(component) for component in face_point):
                raise ValueError(f"{where}: face_xyz must be 3 finite values")
            object.__setattr__(self, "face_xyz", face_point)
        if self.offset_n is not None:
            if int(self.offset_n) != self.offset_n or self.offset_n < 0:
                raise ValueError(f"{where}: offset_n must be a count >= 0")
            object.__setattr__(self, "offset_n", int(self.offset_n))
        if self.offset_sigma_mm is not None and not (
            math.isfinite(self.offset_sigma_mm) and self.offset_sigma_mm >= 0
        ):
            raise ValueError(f"{where}: offset_sigma_mm must be >= 0")
        if self.xyz_detect is not None:
            detection = tuple(float(component) for component in self.xyz_detect)
            if len(detection) != 3 or not all(math.isfinite(component) for component in detection):
                raise ValueError(f"{where}: xyz_detect must be 3 finite values")
            object.__setattr__(self, "xyz_detect", detection)
        if not isinstance(self.reading_id, str) or (self.reading_id and self.kind == STICKER_CLASS):
            raise ValueError(f"{where}: only a cone observation can have a reading ID")
        self._check_directional_sigma(where)

    def require_value_types(self, where):
        """Check these values before construction or serialization can coerce them."""
        require_marker_reading_types({**vars(self), "class": self.kind}, where)

    def _check_directional_sigma(self, where):
        """Validate the pair of uncertainty values in the fitted surface's directions."""
        if (self.sigma_n_mm is None) != (self.sigma_t_mm is None):
            raise ValueError(f"{where}: give both sigma_n_mm and sigma_t_mm, or neither")
        if self.sigma_n_mm is not None:
            if self.normal is None:
                raise ValueError(f"{where}: sigma_n_mm / sigma_t_mm need a normal")
            for name in ("sigma_n_mm", "sigma_t_mm"):
                sigma = getattr(self, name)
                if not (math.isfinite(sigma) and sigma > 0):
                    raise ValueError(f"{where}: {name} must be a positive number")

    def dot_point_status(self) -> DotPointStatus:
        """Distinguish missing, inconsistent and usable silver-dot coordinates."""
        if self.face_xyz is None or self.normal is None or self.offset_mm is None:
            return DotPointStatus(usable=False)
        top = tuple(face + self.offset_mm * direction for face, direction in zip(self.face_xyz, self.normal))
        if max(abs(expected - measured) for expected, measured in zip(top, self.xyz)) <= 1e-6:
            return DotPointStatus(usable=True)
        error = f"xyz is not face_xyz + offset_mm * normal ({tuple(round(v, 6) for v in top)})"
        return DotPointStatus(usable=False, error=error)


def _identify_readings(observations):
    """Keep established IDs and identify old rows without writing their records."""
    identities = Counter(row.reading_id for row in observations if row.reading_id)
    if any(count > 1 for count in identities.values()):
        raise ValueError("Two cone observations have the same reading ID")
    occurrences = Counter()
    for row in observations:
        if row.kind == STICKER_CLASS or row.reading_id:
            yield row
            continue
        origin = json_digest([row.scan, row.marker, row.kind, row.source, row.xyz])
        occurrence = occurrences[origin] + 1
        identity = f"{origin}-{occurrence}"
        while identity in identities:
            occurrence += 1
            identity = f"{origin}-{occurrence}"
        occurrences[origin] = occurrence
        yield replace(row, reading_id=identity)


@dataclass
class MarkerSet:
    """Current observations and the identities of previously issued sticker names."""

    observations: list[Observation] = field(default_factory=list)
    sigma_mm: float | None = None
    retired_stickers: tuple[Observation, ...] = ()

    def __post_init__(self) -> None:
        require_observation_sigma(self.sigma_mm, "markers.sigma_mm")
        if self.sigma_mm is not None and not (
            math.isfinite(self.sigma_mm) and self.sigma_mm > 0
        ):
            raise ValueError("sigma_mm must be a positive number")
        if any(row.kind != STICKER_CLASS for row in self.retired_stickers):
            raise ValueError("Only sticker observations can be kept as retired stickers")
        self.observations = list(_identify_readings(self.observations))

    def __len__(self) -> int:
        return len(self.observations)

    def __iter__(self):
        return iter(self.observations)

    def used(self) -> list[Observation]:
        """Return the readings enabled for registration."""
        return [observation for observation in self.observations if observation.use]

    def scans(self) -> list[str]:
        """Scan ids that appear, in first-seen order."""
        return list(dict.fromkeys(o.scan for o in self.observations))

    def markers(self) -> list[str]:
        """Marker names that appear, in first-seen order."""
        return list(dict.fromkeys(o.marker for o in self.observations))

    def classes(self) -> list[str]:
        """Marker classes that appear (``cone``, ``sticker``, …), first-seen order."""
        return list(dict.fromkeys(o.kind for o in self.observations))

    def sigma_of(self, obs: Observation) -> float | None:
        """Noise per coordinate for ``obs`` (its own, else the default, else None)."""
        return obs.sigma_mm if obs.sigma_mm is not None else self.sigma_mm
