"""Typed scene inputs shared by panes that display registered scans."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Callable, Hashable, Mapping

import numpy as np

if TYPE_CHECKING:
    from pyvista import DataSet

Point = tuple[float, float, float] | np.ndarray
Colour = str | tuple[float, float, float]

REGISTERED_CAPTION_PREFIX = "registered · "  # Scenes placed in an adjusted frame.
PHOTO_MARK_COLOUR = "#193b78"  # Photogrammetry points and stickers paired to them.
SELECTED_PHOTO_MARK_COLOUR = "#b45309"  # Selected photogrammetry points in the scene.
UNPAIRED_STICKER_COLOUR = "#8c8c8c"  # Outline of a sticker without a photogrammetry pair.
SELECTED_STICKER_SIZE = 7  # Screen size in pixels of the selected sticker.


class CameraFit(Enum):
    """Which bounds to use when opening a scene."""

    SCANS = "all"
    SCENE = "scene"
    MARKS = "points"
    KEEP = "keep"


@dataclass(frozen=True, eq=False)
class CloudMark:
    """A cloud of points that may sit above the registered scans."""

    key: Hashable
    points: np.ndarray
    colour: Colour
    size: float
    front: bool = False
    opacity: float = 1.0
    spheres: bool = False
    pickable: bool = False
    name: str | None = None


@dataclass(frozen=True, eq=False)
class MeshMark:
    """A surface or wire outline with its scene identity and style."""

    key: Hashable
    mesh: DataSet
    colour: Colour
    width: float = 1.0
    opacity: float = 1.0
    style: str = "surface"
    name: str | None = None
    front: bool = False


@dataclass(frozen=True, eq=False)
class ScreenLabels:
    """Text anchors sharing the same billboard style."""

    key: Hashable
    positions: tuple[Point, ...]
    labels: tuple[str, ...]
    front: bool = False
    background: str | None = None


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
    label_offset: tuple[int, int] | None = None
    avoid_symbols: bool = False

    @property
    def point_size(self):
        """Return the selected size or the default for this type of point."""
        return self.size if self.size is not None else (4 if self.symbol is not None else 22)


def sticker_symbol(key, position, name="", *, filled=True, selected=False):
    """Draw the same screen-space sticker at its position in any workspace."""
    colour = PHOTO_MARK_COLOUR if filled else UNPAIRED_STICKER_COLOUR
    return LabelledPoint(key, position, colour, name, size=SELECTED_STICKER_SIZE if selected else None,
                         symbol="filled_circle" if filled else "circle", front=True)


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
    dashed: bool = False


@dataclass(frozen=True, eq=False)
class PickTarget:
    """An ID and the geometry a click can select, with an optional exact surface test."""

    key: Hashable
    points: np.ndarray
    connected: bool = False
    filled: bool = False
    priority: int = 0
    tooltip: str = ""
    open_actions: bool = False
    region_selectable: bool = False
    contains_world: Callable[[np.ndarray], bool] | None = None
    highlight_on_hover: bool = False


@dataclass(frozen=True, eq=False)
class SceneContent:
    """Requested geometry and display options for one pane."""

    scans: tuple[str, ...] = ()
    label: str = ""
    clouds: tuple[CloudMark, ...] = ()
    meshes: tuple[MeshMark, ...] = ()
    labels: tuple[ScreenLabels, ...] = ()
    points: tuple[LabelledPoint, ...] = ()
    arrows: tuple[Arrow, ...] = ()
    strokes: tuple[Stroke, ...] = ()
    tips: tuple[Stroke, ...] = ()
    lines: tuple[Stroke, ...] = ()
    targets: tuple[PickTarget, ...] = ()
    on_pick: Callable[[Hashable, object], None] | None = None
    on_context: Callable[[Hashable, object], None] | None = None
    on_region: Callable[[tuple[Hashable, ...], object], None] | None = None
    on_escape: Callable[[], None] | None = None
    transforms: Mapping[str, np.ndarray] | None = None
    own_axes: bool = False
    uniform_scan_colour: str | None = None
    selected_scan_colour: str | None = None
    selected_scan: str | None = None
    scan_opacity: float = 0.5
    scan_stride: int = 1
    fit: CameraFit = CameraFit.SCANS
    focus_point: Point | None = None
    caption_prefix: str = REGISTERED_CAPTION_PREFIX
    display_result: str | None = None
    retain_scans: frozenset[str] = frozenset()
    # Resolve scale-dependent annotations using the longest axis of the displayed scans in mm.
    scan_annotations: Callable[[SceneContent, float | None], SceneContent] | None = None
