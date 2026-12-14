"""Serialize geometric primitives and read recipe operands.

Canonical plane record (v2)::

    {"normal": [nx, ny, nz], "d": d, ...}

Readers accept previous plane and recipe representations without writing files.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from cloudet.core.circle import Circle
from cloudet.core.plane import Plane

__all__ = [
    "MULTISCAN_RECIPE_VERSION",
    "RECIPE_VERSION",
    "migrate_recipe",
    "migrate_construct_step",
    "migrate_measure_spec",
    "plane_to_json",
    "plane_from_json",
    "circle_to_json",
    "circle_from_json",
    "recipe_needs_migrate",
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
    """Load a plane from ``normal``/``d``, legacy ``abcd``, or a length-4 array."""
    if isinstance(rec, (list, tuple, np.ndarray)):
        return Plane.from_array(rec)
    if not isinstance(rec, dict):
        raise TypeError(f"plane record must be dict or abcd array, got {type(rec).__name__}")
    if "normal" in rec and "d" in rec:
        return Plane(np.asarray(rec["normal"], dtype=np.float64), float(rec["d"]))
    if "abcd" in rec:
        return Plane.from_array(rec["abcd"])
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


def _rename_keys(obj: dict, mapping: dict[str, str]) -> dict:
    out = dict(obj)
    for old, new in mapping.items():
        if old in out and new not in out:
            out[new] = out.pop(old)
        elif old in out and new in out:
            out.pop(old)
    return out


def _migrate_construct_step(step: dict) -> dict:
    if not isinstance(step, dict):
        return step
    out = dict(step)
    op = str(out.get("op", ""))
    mapping = _CONSTRUCT_V1_KEYS.get(op)
    if mapping:
        out = _rename_keys(out, mapping)
    return out


def migrate_construct_step(step: dict) -> dict:
    """Normalize one construct step to v2 operand keys."""
    return _migrate_construct_step(step)


def _migrate_measure_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        return spec
    out = dict(spec)
    op = str(out.get("op", ""))
    mapping = _MEASURE_V1_KEYS.get(op)
    if mapping:
        out = _rename_keys(out, mapping)
    return out


def migrate_measure_spec(spec: dict) -> dict:
    """Normalize one measure spec to v2 operand keys."""
    return _migrate_measure_spec(spec)


def migrate_recipe(doc: dict) -> dict:
    """Return a deep-copied recipe normalized to ``RECIPE_VERSION``."""
    out = copy.deepcopy(doc)
    version = int(out.get("version", 1))
    if version > MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"unsupported recipe version {version}")
    faces = out.get("faces")
    if isinstance(faces, dict):
        for spec in faces.values():
            if isinstance(spec, dict) and "delta_mm" in spec:
                spec.setdefault("face_sigma_mm", spec.pop("delta_mm"))
    construct = out.get("construct")
    if isinstance(construct, list):
        out["construct"] = [
            _migrate_construct_step(s) if isinstance(s, dict) else s for s in construct
        ]
    measures = out.get("measures")
    if isinstance(measures, list):
        out["measures"] = [
            _migrate_measure_spec(m) if isinstance(m, dict) else m for m in measures
        ]
    out["version"] = max(version, RECIPE_VERSION)
    return out


def recipe_needs_migrate(doc: dict) -> bool:
    if int(doc.get("version", 1)) < RECIPE_VERSION:
        return True
    faces = doc.get("faces")
    if isinstance(faces, dict) and any(isinstance(spec, dict) and "delta_mm" in spec for spec in faces.values()):
        return True
    for step in doc.get("construct") or []:
        if not isinstance(step, dict):
            continue
        mapping = _CONSTRUCT_V1_KEYS.get(str(step.get("op", "")))
        if mapping and any(k in step for k in mapping):
            return True
    for spec in doc.get("measures") or []:
        if not isinstance(spec, dict):
            continue
        mapping = _MEASURE_V1_KEYS.get(str(spec.get("op", "")))
        if mapping and any(k in spec for k in mapping):
            return True
    return False
