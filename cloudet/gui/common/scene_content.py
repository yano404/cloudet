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
    caption_prefix: str = "registered · "
    display_result: str | None = None
