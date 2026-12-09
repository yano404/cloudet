"""Construct geometry and manage overlay dimensions."""

from __future__ import annotations

from typing import Any
import numpy as np


class SessionConstruction:
    """Construct geometry and manage overlay dimensions."""

    def overlay_mm(self, entity_id: str) -> float:
        """Display size for one entity (override or kind default)."""
        eid = str(entity_id)
        if eid in self.display_mm:
            return float(self.display_mm[eid])
        kind = self.kind_of(eid)
        return float(self.display_default_mm.get(kind, 200.0))

    def set_overlay_mm(self, entity_id: str, size_mm: float) -> None:
        self.display_mm[str(entity_id)] = float(size_mm)

    def clear_overlay_mm(self, entity_id: str) -> None:
        self.display_mm.pop(str(entity_id), None)

    def overlay_width_mm(self, entity_id: str) -> float:
        """Line tube diameter (mm): per-entity override or default."""
        eid = str(entity_id)
        if eid in self.display_width_mm:
            return float(self.display_width_mm[eid])
        return float(self.display_default_mm.get("line_diameter", 1.0))

    def set_overlay_width_mm(self, entity_id: str, diameter_mm: float) -> None:
        self.display_width_mm[str(entity_id)] = float(diameter_mm)

    def clear_overlay_width_mm(self, entity_id: str) -> None:
        self.display_width_mm.pop(str(entity_id), None)

    def offset(self, entity_id: str, plane: str, distance_mm: float) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "offset",
            "plane": plane,
            "distance_mm": float(distance_mm),
        })

    def intersect_planes(self, entity_id: str, plane_a: str, plane_b: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "intersect_planes",
            "plane_a": plane_a,
            "plane_b": plane_b,
        })

    def intersect_line_plane(self, entity_id: str, line: str, plane: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "intersect_line_plane",
            "line": line,
            "plane": plane,
        })

    def intersect_three_planes(
        self, entity_id: str, plane_a: str, plane_b: str, plane_c: str
    ) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "intersect_three_planes",
            "plane_a": plane_a,
            "plane_b": plane_b,
            "plane_c": plane_c,
        })

    def intersect_normal_plane(
        self,
        entity_id: str,
        source_plane: str,
        destination_plane: str,
        through: np.ndarray | None = None,
    ) -> str:
        step: dict[str, Any] = {
            "id": str(entity_id),
            "op": "intersect_normal_plane",
            "source_plane": source_plane,
            "destination_plane": destination_plane,
        }
        if through is not None:
            step["through"] = np.asarray(through, dtype=np.float64).reshape(3).tolist()
        return self.apply_step(step)

    def line_from_point_normal(self, entity_id: str, point: str, plane: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "line_from_point_normal",
            "point": point,
            "plane": plane,
        })

    def line_from_two_points(self, entity_id: str, point_a: str, point_b: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "line_from_two_points",
            "point_a": point_a,
            "point_b": point_b,
        })

    def midpoint_line_planes(
        self, entity_id: str, line: str, plane_a: str, plane_b: str
    ) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "midpoint_line_planes",
            "line": line,
            "plane_a": plane_a,
            "plane_b": plane_b,
        })

    def plane_from_plane_point(self, entity_id: str, plane: str, point: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "plane_from_plane_point",
            "plane": plane,
            "point": point,
        })

    def plane_from_line_point(self, entity_id: str, line: str, point: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "plane_from_line_point",
            "line": line,
            "point": point,
        })

    def plane_from_two_lines(self, entity_id: str, line_a: str, line_b: str) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "plane_from_two_lines",
            "line_a": line_a,
            "line_b": line_b,
        })

    def rotate_plane_about_line(
        self, entity_id: str, plane: str, line: str, angle_deg: float
    ) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "rotate_plane_about_line",
            "plane": plane,
            "line": line,
            "angle_deg": float(angle_deg),
        })

    def rotate_point_about_line(
        self, entity_id: str, point: str, line: str, angle_deg: float
    ) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "rotate_point_about_line",
            "point": point,
            "line": line,
            "angle_deg": float(angle_deg),
        })

    def rotate_line_about_line(
        self, entity_id: str, line: str, axis: str, angle_deg: float
    ) -> str:
        return self.apply_step({
            "id": str(entity_id),
            "op": "rotate_line_about_line",
            "line": line,
            "axis": axis,
            "angle_deg": float(angle_deg),
        })
