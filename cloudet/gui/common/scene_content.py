"""Typed scene inputs shared by panes that display registered scans."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Hashable, Mapping

import numpy as np

Point = tuple[float, float, float] | np.ndarray


class CameraFit(Enum):
    """Which bounds to use when opening a scene."""

    SCANS = "all"
    MARKS = "points"
    KEEP = "keep"


@dataclass(frozen=True, eq=False)
class CloudMark:
    """A cloud of points that may sit above the registered scans."""

    key: Hashable
    points: np.ndarray
    colour: str
    size: int
    front: bool = False


@dataclass(frozen=True, eq=False)
class LabelledPoint:
    """A labelled position, with an optional screen-space symbol."""

    key: Hashable
    position: Point
    colour: str
    label: str
    size: int | None = None
    symbol: str | None = None
    front: bool = False
    bare_label: bool = False

    @property
    def point_size(self):
        """Return the selected size or the default for this type of point."""
        return self.size if self.size is not None else (4 if self.symbol is not None else 22)


@dataclass(frozen=True, eq=False)
class Arrow:
    """A translated point's start, end and visible width."""

    key: Hashable
    start: Point
    end: Point
    colour: str
    width: float = 1.0


@dataclass(frozen=True, eq=False)
class Stroke:
    """A line through local points."""

    key: Hashable
    points: np.ndarray
    colour: str
    width: float
    front: bool = False
    closed: bool = False


@dataclass(frozen=True, eq=False)
class PickTarget:
    """An ID and the geometry that a completed click can select."""

    key: Hashable
    points: np.ndarray
    connected: bool = False


@dataclass(frozen=True, eq=False)
class SceneContent:
    """Requested geometry and display options for one pane."""

    scans: tuple[str, ...] = ()
    label: str = ""
    clouds: tuple[CloudMark, ...] = ()
    points: tuple[LabelledPoint, ...] = ()
    arrows: tuple[Arrow, ...] = ()
    strokes: tuple[Stroke, ...] = ()
    tips: tuple[Stroke, ...] = ()
    lines: tuple[Stroke, ...] = ()
    targets: tuple[PickTarget, ...] = ()
    on_pick: Callable[[Hashable], None] | None = None
    transforms: Mapping[str, np.ndarray] | None = None
    own_axes: bool = False
    uniform_scan_colour: str | None = None
    selected_scan_colour: str | None = None
    selected_scan: str | None = None
    scan_opacity: float = 0.5
    scan_stride: int = 1
    fit: CameraFit = CameraFit.SCANS
    focus_point: Point | None = None
    comparison: object = None
    comparison_revision: int = 0
    display_result: str | None = None

    def inspect(self):
        """Describe the scene and active styles for diagnostics."""
        points = [(p.position, p.colour, p.label) for p in self.points]
        cloud_entries = [(cloud.points, cloud.colour, cloud.size) for cloud in self.clouds]
        options = {"scans": list(self.scans), "label": self.label, "clouds": cloud_entries,
                   "points": points, "click_marks": [(target.key, target.points, target.connected) for target in self.targets],
                   "point_sizes": {i: p.size for i, p in enumerate(self.points) if p.size is not None},
                   "point_symbols": [p.symbol for p in self.points] if any(p.symbol for p in self.points) else None,
                   "arrows": [(arrow.start, arrow.end, arrow.colour, arrow.width) for arrow in self.arrows],
                   "polylines": [(stroke.points, stroke.colour, stroke.width) for stroke in self.strokes],
                   "arrowheads": [(stroke.points, stroke.colour, stroke.width > 1.25) for stroke in self.tips],
                   "lines": [(line.points[0], line.points[-1]) for line in self.lines],
                   "front_marks": any(p.front for p in self.points) or bool(self.arrows),
                   "front_clouds": tuple(i for i, cloud in enumerate(self.clouds) if cloud.front),
                   "scan_opacity": self.scan_opacity, "scan_stride": self.scan_stride, "scan_colour": self.uniform_scan_colour,
                   "selected_scan_colour": self.selected_scan_colour, "highlight": self.selected_scan,
                   "comparison": self.comparison, "transforms": self.transforms, "on_pick": self.on_pick,
                   "display_result": self.display_result, "keep_camera": self.fit is CameraFit.KEEP,
                   "fit": self.fit.value}
        return options
