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

__all__ = [
    "MULTISCAN_RECIPE_VERSION",
    "RECIPE_VERSION",
    "plane_to_json",
    "plane_from_json",
    "circle_to_json",
    "circle_from_json",
    "recipe_needs_conversion",
    "previous_operand_fields",
    "require_recipe_version",
]

RECIPE_VERSION = 2
# Version accepted for recipes recorded before object face IDs were used.
MULTISCAN_RECIPE_VERSION = 3

# recipe_op → {old_key: new_key}
_CONSTRUCT_V1_KEYS: dict[str, dict[str, str]] = {
    "offset": {"of": "plane"},
    "intersect_planes": {"a": "plane_a", "b": "plane_b"},
    "intersect_three_planes": {"a": "plane_a", "b": "plane_b", "c": "plane_c"},
    "line_from_two_points": {"a": "point_a", "b": "point_b"},
    "midpoint_line_planes": {"a": "plane_a", "b": "plane_b"},
    "plane_from_two_lines": {"a": "line_a", "b": "line_b"},
    "intersect_normal_plane": {
        "src": "source_plane",
        "dst": "destination_plane",
    },
}

_MEASURE_V1_KEYS: dict[str, dict[str, str]] = {
    "distance_points": {"a": "point_a", "b": "point_b"},
    "angle_planes": {"a": "plane_a", "b": "plane_b"},
    "angle_lines": {"a": "line_a", "b": "line_b"},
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


def previous_operand_fields(section, operation):
    """Describe rejected older operand spellings for recipe detection and conversion."""
    fields = _CONSTRUCT_V1_KEYS if section == "construct" else _MEASURE_V1_KEYS
    return fields.get(operation, {})


def require_recipe_version(value):
    """Require a recognized integer recipe version without coercing the stored value."""
    if type(value) is not int:
        raise ValueError("recipe version must be an integer")
    if not 1 <= value <= MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"unsupported recipe version {value}")
    return value


def recipe_needs_conversion(document, *, default_version=1):
    """Tell whether a recipe uses a previous version or spelling."""
    if int(document.get("version", default_version)) < RECIPE_VERSION:
        return True
    faces = document.get("faces")
    if isinstance(faces, dict) and any(isinstance(spec, dict) and "delta_mm" in spec for spec in faces.values()):
        return True
    for section in ("construct", "measures"):
        entries = document.get(section)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and previous_operand_fields(section, str(entry.get("op", ""))).keys() & entry.keys():
                    return True
    return False
