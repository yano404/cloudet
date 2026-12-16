"""Serialize geometric primitives and read recipe operands.

Canonical plane record (v2)::

    {"normal": [nx, ny, nz], "d": d, ...}

Plane records use a normal and an offset in the same frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cloudet.core.circle import Circle
from cloudet.core.plane import Plane
from cloudet.data.records import UnsupportedRecord

__all__ = [
    "MULTISCAN_RECIPE_VERSION",
    "RECIPE_VERSION",
    "plane_to_json",
    "plane_from_json",
    "circle_to_json",
    "circle_from_json",
    "require_current_recipe_fields",
    "require_recipe_version",
]

RECIPE_VERSION = 2
# Multi-scan recipes retain the version used by their recorded operations.
MULTISCAN_RECIPE_VERSION = 3

_RETIRED_CONSTRUCT_OPERANDS = {
    "offset": ("of",),
    "intersect_planes": ("a", "b"),
    "intersect_three_planes": ("a", "b", "c"),
    "line_from_two_points": ("a", "b"),
    "midpoint_line_planes": ("a", "b"),
    "plane_from_two_lines": ("a", "b"),
    "intersect_normal_plane": ("src", "dst"),
}

_RETIRED_MEASUREMENT_OPERANDS = {
    "distance_points": ("a", "b"),
    "angle_planes": ("a", "b"),
    "angle_lines": ("a", "b"),
}


def plane_to_json(plane: Plane) -> dict[str, Any]:
    """Serialize a plane to the canonical ``normal`` + ``d`` dict."""
    return {
        "normal": np.asarray(plane.normal, dtype=np.float64).tolist(),
        "d": float(plane.d),
    }


def plane_from_json(rec: dict | list | np.ndarray) -> Plane:
    """Load a plane from a normal and offset or a coefficient vector."""
    if isinstance(rec, (list, tuple, np.ndarray)):
        return Plane.from_array(rec)
    if not isinstance(rec, dict):
        raise TypeError(f"plane record must be dict or abcd array, got {type(rec).__name__}")
    if "normal" in rec and "d" in rec:
        return Plane(np.asarray(rec["normal"], dtype=np.float64), float(rec["d"]))
    raise ValueError("plane record needs normal+d or abcd")


def circle_to_json(cir: Circle) -> dict[str, Any]:
    """Serialize a circle (center + normal + diameter_mm)."""
    return {
        "center": np.asarray(cir.center, dtype=np.float64).tolist(),
        "normal": np.asarray(cir.normal, dtype=np.float64).tolist(),
        "diameter_mm": float(cir.diameter_mm),
        "diameter_fixed": bool(cir.diameter_fixed),
    }


def circle_from_json(rec: dict) -> Circle:
    """Load a circle from center/normal/diameter_mm."""
    if not isinstance(rec, dict):
        raise TypeError(f"circle record must be dict, got {type(rec).__name__}")
    if "center" not in rec or "normal" not in rec or "diameter_mm" not in rec:
        raise ValueError("circle record needs center, normal, diameter_mm")
    return Circle(
        center=np.asarray(rec["center"], dtype=np.float64),
        normal=np.asarray(rec["normal"], dtype=np.float64),
        diameter_mm=float(rec["diameter_mm"]),
        diameter_fixed=bool(rec.get("diameter_fixed", False)),
    )


def require_recipe_version(value):
    """Require a recognized integer recipe version without coercing the stored value."""
    if type(value) is not int:
        raise ValueError("recipe version must be an integer")
    if value not in (RECIPE_VERSION, MULTISCAN_RECIPE_VERSION):
        raise ValueError(f"unsupported recipe version {value}")
    return value


def require_current_recipe_fields(document):
    """Reject retired recipe fields without replacing their names or meanings."""
    faces = document.get("faces")
    if isinstance(faces, dict) and any(isinstance(spec, dict) and "delta_mm" in spec for spec in faces.values()):
        raise UnsupportedRecord("This recipe uses an unsupported face field.")
    for section, retired in (("construct", _RETIRED_CONSTRUCT_OPERANDS), ("measures", _RETIRED_MEASUREMENT_OPERANDS)):
        entries = document.get(section)
        if isinstance(entries, list) and any(
            isinstance(entry, dict) and not entry.keys().isdisjoint(retired.get(str(entry.get("op", "")), ()))
            for entry in entries
        ):
            raise UnsupportedRecord(f"This recipe uses unsupported {section} operands.")
