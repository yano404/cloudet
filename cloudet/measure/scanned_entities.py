"""Bind saved scan geometry into a reduction recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from cloudet.measure.geometry import Line
from cloudet.core.plane import Plane
from cloudet.data.schema import plane_to_json
from cloudet.data.store import (
    FittedPlane,
    load_fitted_circle,
    load_fitted_cylinder,
    load_fitted_plane,
    load_group_doc,
)


_SCANNED_QUALITY_KEYS = (
    "status",
    "mad_sigma_mm",
    "threshold_mm",
    "n_points",
    "bimodal",
    "reasons",
)


def scanned_plane_record(
    plane: Plane,
    *,
    group_id: int,
    group_name: str,
    plane_index: int = 0,
    quality: dict | None = None,
) -> dict:
    """Record dict for a scanned (Groups) plane binding."""
    quality = dict(quality or {})
    return {
        **plane_to_json(plane),
        "provenance": "scanned",
        "group_id": int(group_id),
        "group_name": str(group_name),
        "plane_index": int(plane_index),
        "quality": {
            k: quality[k]
            for k in _SCANNED_QUALITY_KEYS
            if quality.get(k) is not None
        },
    }


def scanned_cylinder_line_record(
    cyl,
    *,
    group_id: int,
    group_name: str,
    cylinder_index: int = 0,
    quality: dict | None = None,
) -> dict:
    """Record for a scanned cylinder bound as an axis line."""
    quality = dict(quality or {})
    return {
        "point": np.asarray(cyl.point, dtype=np.float64).tolist(),
        "direction": np.asarray(cyl.direction, dtype=np.float64).tolist(),
        "provenance": "scanned",
        "source_kind": "cylinder",
        "group_id": int(group_id),
        "group_name": str(group_name),
        "cylinder_index": int(cylinder_index),
        "diameter_mm": float(cyl.diameter_mm),
        "diameter_fixed": bool(cyl.diameter_fixed),
        "quality": {
            k: quality[k]
            for k in _SCANNED_QUALITY_KEYS
            if quality.get(k) is not None
        },
    }


def scanned_circle_point_record(
    cir,
    *,
    group_id: int,
    group_name: str,
    circle_index: int = 0,
    quality: dict | None = None,
) -> dict:
    """Record for a scanned circle bound as its center point."""
    quality = dict(quality or {})
    return {
        "xyz": np.asarray(cir.center, dtype=np.float64).tolist(),
        "provenance": "scanned",
        "source_kind": "circle",
        "group_id": int(group_id),
        "group_name": str(group_name),
        "circle_index": int(circle_index),
        "diameter_mm": float(cir.diameter_mm),
        "diameter_fixed": bool(cir.diameter_fixed),
        "normal": np.asarray(cir.normal, dtype=np.float64).tolist(),
        "quality": {
            k: quality[k]
            for k in _SCANNED_QUALITY_KEYS
            if quality.get(k) is not None
        },
    }


def _bind_face(project_dir: Path, alias: str, spec: dict) -> tuple[str, Any, dict]:
    """Resolve a recipe face to ``(kind, value, record)``.

    ``kind`` is ``plane``, ``line`` (cylinder axis), or ``point`` (circle center).
    """
    if not isinstance(spec, dict):
        raise ValueError(f"faces.{alias}: expected object, got {type(spec).__name__}")
    if "scan" in spec or "scans" in spec:  # a group of that name in this folder would be another scan's
        raise ValueError(f"faces.{alias}: names a scan: run a multi-scan recipe on the project's root folder "
                         "(cloudet reduce <project>), not on one scan's folder")
    src = spec.get("from", "group")
    if src != "group":
        raise ValueError(f"faces.{alias}: unsupported from={src!r}")

    name = spec.get("name")
    group_id = spec.get("group_id")
    if name is not None and group_id is not None:
        raise ValueError(f"faces.{alias}: provide name or group_id, not both")
    if name is None and group_id is None:
        raise ValueError(f"faces.{alias}: need name or group_id")

    kind = str(spec.get("kind", "plane")).lower()
    if kind in ("", "plane", "face"):
        plane_index = int(spec.get("plane_index", 0))
        fitted: FittedPlane = load_fitted_plane(
            project_dir,
            name=None if name is None else str(name),
            group_id=None if group_id is None else int(group_id),
            plane_index=plane_index,
        )
        record = scanned_plane_record(
            fitted.plane,
            group_id=fitted.group_id,
            group_name=fitted.group_name,
            plane_index=fitted.plane_index,
            quality=fitted.quality,
        )
        return "plane", fitted.plane, record

    if kind == "cylinder":
        cylinder_index = int(spec.get("cylinder_index", 0))
        fitted_c = load_fitted_cylinder(
            project_dir,
            name=None if name is None else str(name),
            group_id=None if group_id is None else int(group_id),
            cylinder_index=cylinder_index,
        )
        cyl = fitted_c.cylinder
        # Recipe may override / document fixed diameter.
        if "diameter_mm" in spec:
            from cloudet.core.cylinder import Cylinder

            diam = float(spec["diameter_mm"])
            fixed = bool(spec.get("diameter_fixed", True))
            cyl = Cylinder(
                point=cyl.point,
                direction=cyl.direction,
                diameter_mm=diam,
                diameter_fixed=fixed,
            )
        line = Line(point=cyl.point, direction=cyl.direction)
        record = scanned_cylinder_line_record(
            cyl,
            group_id=fitted_c.group_id,
            group_name=fitted_c.group_name,
            cylinder_index=fitted_c.cylinder_index,
            quality=fitted_c.quality,
        )
        return "line", line, record

    if kind == "circle":
        circle_index = int(spec.get("circle_index", 0))
        fitted_r = load_fitted_circle(
            project_dir,
            name=None if name is None else str(name),
            group_id=None if group_id is None else int(group_id),
            circle_index=circle_index,
        )
        cir = fitted_r.circle
        if "diameter_mm" in spec:
            from cloudet.core.circle import Circle

            diam = float(spec["diameter_mm"])
            fixed = bool(spec.get("diameter_fixed", True))
            cir = Circle(
                center=cir.center,
                normal=cir.normal,
                diameter_mm=diam,
                diameter_fixed=fixed,
            )
        record = scanned_circle_point_record(
            cir,
            group_id=fitted_r.group_id,
            group_name=fitted_r.group_name,
            circle_index=fitted_r.circle_index,
            quality=fitted_r.quality,
        )
        return "point", np.asarray(cir.center, dtype=np.float64), record

    raise ValueError(
        f"faces.{alias}: unsupported kind={kind!r} (use plane, cylinder, or circle)"
    )


def _anchor_from_project(project_dir: Path, group_id: int | None) -> np.ndarray | None:
    if group_id is None:
        return None
    doc = load_group_doc(project_dir, int(group_id))
    if not doc:
        return None
    clicked = doc.get("clicked")
    if clicked is None:
        return None
    arr = np.asarray(clicked, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        return None
    return arr
