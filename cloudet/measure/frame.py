"""Rigid view frame: align a chosen axis to global +Z without mutating survey data.

The transform is ``x' = R (x − origin)``. ``R`` is the smallest rotation that
maps the axis onto ``(0, 0, 1)``, optionally followed by a rotation about Z
so another line's direction maps onto ±X or ±Y in the view. Display and optional
geometry export use the view frame. Saved planes and recipes use the survey frame.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from cloudet.data.survey.frame_ids import ALIGNED_ORIGIN_ID
from cloudet.core.calculation_errors import DegenerateGeometry
from cloudet.core.se3 import make_transform
from cloudet.data.schema import plane_from_json, plane_to_json
from cloudet.measure.differential import Differential, vector_dot, vector_length
from cloudet.measure.geometry import Line
from cloudet.core.plane import Plane

__all__ = [
    "RigidFrame",
    "YAW_TO",
    "aligned_axis_line",
    "aligned_origin_point",
    "aligned_plane",
    "axes_from_z",
    "is_aligned_axis_id",
    "is_aligned_origin_id",
    "is_aligned_plane_id",
    "rotation_mapping_to_z",
    "rotation_yaw_about_z",
    "transform_record",
]

_ALIGN_EPS = 1e-12
YAW_TO = ("x", "-x", "y", "-y")
_ALIGNED_AXIS_INDEX = {"aligned.x": 0, "aligned.y": 1, "aligned.z": 2}
_ALIGNED_PLANE_NORMAL_INDEX = {"aligned.yz": 0, "aligned.zx": 1, "aligned.xy": 2}


def is_aligned_axis_id(entity_id: str) -> bool:
    """Recognize each of the three axes supplied by the aligned frame."""
    return str(entity_id) in _ALIGNED_AXIS_INDEX


def is_aligned_plane_id(entity_id: str) -> bool:
    """Recognize the coordinate planes supplied by the aligned frame."""
    return str(entity_id) in _ALIGNED_PLANE_NORMAL_INDEX


def is_aligned_origin_id(entity_id: str) -> bool:
    """Recognize the point at the aligned frame's origin."""
    return str(entity_id) == ALIGNED_ORIGIN_ID


def aligned_origin_point(frame: "RigidFrame") -> np.ndarray:
    """Return a copy of the aligned origin in survey coordinates."""
    return np.asarray(frame.origin, dtype=np.float64).reshape(3).copy()


def aligned_axis_line(frame: "RigidFrame", axis_id: str) -> Line:
    """Survey-frame line along an aligned axis, through the frame origin.

    Direction matches the view triad (+X/+Y/+Z), not ``Line``'s usual
    largest-component sign convention.
    """
    key = str(axis_id)
    if key not in _ALIGNED_AXIS_INDEX:
        raise KeyError(f"unknown aligned axis {axis_id!r}")
    direction = np.asarray(frame.rotation[_ALIGNED_AXIS_INDEX[key]], dtype=np.float64)
    return Line.from_point_direction(frame.origin, direction, fix_sign=False)


def aligned_plane(frame: "RigidFrame", plane_id: str) -> Plane:
    """Survey-frame coordinate plane through the FRAME origin.

    ``aligned.xy`` has normal +Z, ``aligned.yz`` normal +X, ``aligned.zx``
    normal +Y (view-triad signs).
    """
    key = str(plane_id)
    if key not in _ALIGNED_PLANE_NORMAL_INDEX:
        raise KeyError(f"unknown aligned plane {plane_id!r}")
    normal = np.asarray(
        frame.rotation[_ALIGNED_PLANE_NORMAL_INDEX[key]], dtype=np.float64
    )
    origin = np.asarray(frame.origin, dtype=np.float64).reshape(3)
    return Plane(normal, -float(normal @ origin))


_YAW_XY = {
    "x": np.array([1.0, 0.0], dtype=np.float64),
    "-x": np.array([-1.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0], dtype=np.float64),
    "-y": np.array([0.0, -1.0], dtype=np.float64),
}


def axes_from_z(direction: Differential):
    """Return the shortest-rotation frame's survey axes and their derivatives."""
    width = direction.jacobian.shape[-1]
    x_axis, y_axis, z_axis = tuple(Differential.constant(axis, width) for axis in np.eye(3))
    cosine = vector_dot(z_axis, direction)
    direction_x = vector_dot(x_axis, direction)
    direction_y = vector_dot(y_axis, direction)
    denominator = 1.0 + cosine
    if cosine.value < 0.0:
        # A unit direction also gives 1 + z = (x² + y²) / (1 − z) without cancellation.
        denominator = (direction_x * direction_x + direction_y * direction_y) / (-cosine + 1.0)
    if denominator.value < _ALIGN_EPS:
        # At the antipode, retain the convention of a half turn about a perpendicular.
        perpendicular = x_axis - direction * vector_dot(x_axis, direction)
        perpendicular = perpendicular / vector_length(perpendicular)
        return tuple(2 * perpendicular * vector_dot(perpendicular, axis) - axis
                     for axis in (x_axis, y_axis, z_axis))
    lateral = x_axis * direction_x + y_axis * direction_y
    correction = lateral / denominator + z_axis
    return (x_axis - correction * direction_x, y_axis - correction * direction_y, direction)


def rotation_mapping_to_z(direction: np.ndarray) -> np.ndarray:
    """Return the 3×3 rotation that maps the selected axis onto +Z."""
    vector = np.asarray(direction, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length == 0.0:
        raise DegenerateGeometry("axis direction must be finite and non-zero")
    return np.stack([axis.value for axis in axes_from_z(Differential.constant(vector / length, 0))])


def rotation_yaw_about_z(direction_view: np.ndarray, yaw_to: str) -> np.ndarray:
    """Rotate about +Z so the XY part of ``direction_view`` maps onto ``yaw_to``.

    ``yaw_to`` is one of ``x``, ``-x``, ``y``, ``-y``. The Z component is
    ignored (the line need not be horizontal). Parallel to Z has no XY
    projection and is an error.
    """
    key = str(yaw_to)
    if key not in _YAW_XY:
        raise ValueError(f"yaw_to must be one of {list(YAW_TO)}, got {yaw_to!r}")
    direction = np.asarray(direction_view, dtype=np.float64).reshape(3)
    xy = direction[:2]
    planar_length = float(np.linalg.norm(xy))
    if not np.isfinite(planar_length) or planar_length < _ALIGN_EPS:
        raise DegenerateGeometry("yaw reference is parallel to Z; cannot set XY")
    xy = xy / planar_length
    target = _YAW_XY[key]
    delta = float(np.arctan2(target[1], target[0]) - np.arctan2(xy[1], xy[0]))
    cosine = float(np.cos(delta))
    sine = float(np.sin(delta))
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _as_nx3(xyz) -> tuple[np.ndarray, bool]:
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim == 1:
        if points.shape != (3,):
            raise ValueError(f"expected (3,) or (N, 3), got {points.shape}")
        return points.reshape(1, 3), True
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected (3,) or (N, 3), got {points.shape}")
    return points, False


@dataclass(frozen=True)
class RigidFrame:
    """Survey → view: ``x' = R (x − origin)``. ``R`` maps the axis to +Z."""

    origin: np.ndarray
    rotation: np.ndarray
    axis_id: str = ""
    origin_id: str = ""
    flip_z: bool = False
    yaw_id: str = ""
    yaw_kind: str = ""  # "line" | "plane"
    yaw_to: str = ""

    def __post_init__(self):
        origin = np.asarray(self.origin, dtype=np.float64).reshape(3).copy()
        rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3).copy()
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "rotation", rotation)

    @classmethod
    def align_z(
        cls,
        direction,
        origin,
        *,
        flip_z: bool = False,
        axis_id: str = "",
        origin_id: str = "",
        yaw_direction=None,
        yaw_to: str | None = None,
        yaw_id: str = "",
        yaw_kind: str = "line",
    ) -> "RigidFrame":
        """Align a survey axis with view +Z and optionally set the horizontal bearing."""
        axis_direction = np.asarray(direction, dtype=np.float64).reshape(3)
        if flip_z:
            axis_direction = -axis_direction
        rotation = rotation_mapping_to_z(axis_direction)
        yaw_key = str(yaw_to or "")
        kind = str(yaw_kind or "line")
        if yaw_direction is not None:
            if not yaw_key:
                yaw_key = "x"
            if kind not in ("line", "plane"):
                raise ValueError(f"yaw_kind must be 'line' or 'plane', got {kind!r}")
            yaw_view = rotation @ np.asarray(yaw_direction, dtype=np.float64).reshape(3)
            rotation = rotation_yaw_about_z(yaw_view, yaw_key) @ rotation
        elif yaw_key:
            raise ValueError("yaw_to needs a yaw reference direction")
        return cls(
            origin=np.asarray(origin, dtype=np.float64).reshape(3),
            rotation=rotation,
            axis_id=str(axis_id),
            origin_id=str(origin_id),
            flip_z=bool(flip_z),
            yaw_id=str(yaw_id) if yaw_direction is not None else "",
            yaw_kind=kind if yaw_direction is not None else "",
            yaw_to=yaw_key if yaw_direction is not None else "",
        )

    def apply_points(self, xyz) -> np.ndarray:
        """Translate and rotate one point or an array of points into the view."""
        points, single_point = _as_nx3(xyz)
        aligned = (points - self.origin) @ self.rotation.T
        return aligned.reshape(3) if single_point else aligned

    def inverse_points(self, xyz) -> np.ndarray:
        """Return displayed points to the survey coordinate system."""
        points, single_point = _as_nx3(xyz)
        survey = points @ self.rotation + self.origin
        return survey.reshape(3) if single_point else survey

    def apply_direction(self, direction) -> np.ndarray:
        """Rotate a survey direction into the view without translating it."""
        survey_direction = np.asarray(direction, dtype=np.float64).reshape(3)
        return self.rotation @ survey_direction

    def inverse_direction(self, direction) -> np.ndarray:
        """Map a displayed direction back to survey coordinates."""
        return self.rotation.T @ direction

    def place_transforms(self, transforms) -> dict:
        """Express each scan's placement in the display coordinate system."""
        view = make_transform(self.rotation, -self.rotation @ self.origin)
        return {scan: view @ pose for scan, pose in transforms.items()}

    def apply_plane(self, plane: Plane) -> Plane:
        """Express the plane's normal and offset in the displayed coordinates."""
        survey_normal = np.asarray(plane.normal, dtype=np.float64).reshape(3)
        view_normal = self.rotation @ survey_normal
        view_offset = float(plane.d) + float(survey_normal @ self.origin)
        return Plane(view_normal, view_offset)

    def apply_line(self, line: Line) -> Line:
        """Transform a survey line's anchor and direction into the view."""
        return Line(self.apply_points(line.point), self.apply_direction(line.direction))

    def to_dict(self) -> dict:
        """Encode the aligned frame and its selected geometry references."""
        document = {
            "kind": "aligned",
            "axis": self.axis_id,
            "origin": self.origin_id,
            "flip_z": self.flip_z,
            "origin_xyz": self.origin.tolist(),
            "rotation": self.rotation.tolist(),
        }
        if self.yaw_id and self.yaw_to:
            yaw_key = "yaw_plane" if self.yaw_kind == "plane" else "yaw_line"
            document[yaw_key] = self.yaw_id
            document["yaw_to"] = self.yaw_to
        return document


def transform_record(kind: str, record: dict, frame: RigidFrame) -> dict:
    """Copy an entity record and rewrite geometric fields into ``frame``."""
    transformed = copy.deepcopy(record)
    if kind == "plane" and ("abcd" in transformed or ("normal" in transformed and "d" in transformed)):
        plane = frame.apply_plane(plane_from_json(transformed))
        transformed.pop("abcd", None)
        transformed.update(plane_to_json(plane))
        return transformed
    if kind == "line":
        line = Line(transformed["point"], transformed["direction"])
        view_line = frame.apply_line(line)
        transformed["point"] = view_line.point.tolist()
        transformed["direction"] = view_line.direction.tolist()
        return transformed
    if kind == "point":
        if "xyz" in transformed:
            transformed["xyz"] = frame.apply_points(transformed["xyz"]).tolist()
        if transformed.get("ends"):
            transformed["ends"] = [frame.apply_points(point).tolist() for point in transformed["ends"]]
        if transformed.get("through") is not None:
            transformed["through"] = frame.apply_points(transformed["through"]).tolist()
        return transformed
    return transformed
