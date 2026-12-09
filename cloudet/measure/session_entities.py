"""Bind and retrieve scan geometry in a session."""

from __future__ import annotations

import numpy as np
from cloudet.measure.geometry import Line
from cloudet.measure.frame import (
    ALIGNED_KIND,
    is_aligned_axis_id,
    is_aligned_id,
    is_aligned_origin_id,
    is_aligned_plane_id,
)
from cloudet.core.plane import Plane
from cloudet.measure.construct_steps import _Entity
from cloudet.measure.scanned_entities import (
    scanned_circle_point_record,
    scanned_cylinder_line_record,
    scanned_plane_record,
)


class SessionEntities:
    """Bind and retrieve scan geometry in a session."""

    @property
    def bound_faces(self) -> tuple[str, ...]:
        """Aliases of the scanned faces bound so far (a recipe needs one)."""
        return tuple(self._face_specs)

    def clear(self) -> None:
        self._store.clear()
        self._face_specs.clear()
        self._construct.clear()
        self.visible.clear()
        self.anchors.clear()
        self.display_mm.clear()
        self.display_width_mm.clear()
        self.display_default_mm = {
            "plane": 200.0,
            "line": 300.0,
            "point": 4.0,
            "line_diameter": 1.0,
        }
        self.frame_spec = None
        self.measures = []
        self.replay_warnings = []

    def ids(self, *, kind: str | None = None) -> list[str]:
        if kind is None:
            return list(self._store.keys())
        return [k for k, e in self._store.items() if e.kind == kind]

    def kind_of(self, entity_id: str) -> str:
        if is_aligned_id(entity_id):
            if entity_id not in self.available_aligned_ids():
                raise KeyError(f"unknown id {entity_id!r}")
            return ALIGNED_KIND[str(entity_id)]
        return self._store[entity_id].kind

    def record_of(self, entity_id: str) -> dict:
        return self._store[entity_id].record

    def plane(self, entity_id: str) -> Plane:
        if is_aligned_plane_id(entity_id):
            extra = self.aligned_planes()
            if entity_id not in extra:
                raise KeyError(f"{entity_id!r} needs FRAME axis and origin")
            return extra[entity_id]
        ent = self._store[entity_id]
        if ent.kind != "plane":
            raise TypeError(f"{entity_id!r} is a {ent.kind}, expected plane")
        return ent.value

    def line(self, entity_id: str) -> Line:
        if is_aligned_axis_id(entity_id):
            extra = self.aligned_axis_lines()
            if entity_id not in extra:
                raise KeyError(f"{entity_id!r} needs FRAME axis and origin")
            return extra[entity_id]
        ent = self._store[entity_id]
        if ent.kind != "line":
            raise TypeError(f"{entity_id!r} is a {ent.kind}, expected line")
        return ent.value

    def point(self, entity_id: str) -> np.ndarray:
        if is_aligned_origin_id(entity_id):
            extra = self.aligned_origin_points()
            if entity_id not in extra:
                raise KeyError(f"{entity_id!r} needs FRAME axis and origin")
            return extra[entity_id]
        ent = self._store[entity_id]
        if ent.kind != "point":
            raise TypeError(f"{entity_id!r} is a {ent.kind}, expected point")
        return np.asarray(ent.value, dtype=np.float64)

    def bind_scanned(
        self,
        alias: str,
        plane: Plane,
        *,
        group_name: str,
        group_id: int,
        plane_index: int = 0,
        quality: dict | None = None,
        anchor: np.ndarray | None = None,
        face_spec: dict | None = None,
    ) -> None:
        """Register a fitted face under ``alias`` (overwrites if same alias). ``face_spec``: how the recipe
        names it, when not by its group (a named face of several scans, version 3)."""
        alias = str(alias)
        if alias in self._store and self._store[alias].kind != "plane":
            raise ValueError(f"{alias!r} exists as non-plane")
        # Drop previous face with this alias from face specs / construct refs
        # is caller's responsibility; simple overwrite of scanned binding.
        if alias in self._store:
            del self._store[alias]
        quality = dict(quality or {})
        record = scanned_plane_record(
            plane,
            group_name=str(group_name),
            group_id=int(group_id),
            plane_index=int(plane_index),
            quality=quality,
        )
        self._store[alias] = _Entity(kind="plane", value=plane, record=record)
        self._face_specs[alias] = dict(face_spec) if face_spec else {
            "from": "group",
            "name": str(group_name),
            "kind": "plane",
            "plane_index": int(plane_index),
        }
        self.visible[alias] = True
        if anchor is not None:
            self.anchors[alias] = np.asarray(anchor, dtype=np.float64).reshape(3)
        if self._construct:
            self._replay_construct()

    def bind_scanned_line(
        self,
        alias: str,
        line: Line,
        *,
        group_name: str,
        group_id: int,
        cylinder_index: int = 0,
        diameter_mm: float,
        diameter_fixed: bool = False,
        quality: dict | None = None,
        anchor: np.ndarray | None = None,
        face_spec: dict | None = None,
    ) -> None:
        """Register a scanned cylinder axis as a line entity."""
        from cloudet.core.cylinder import Cylinder

        alias = str(alias)
        if alias in self._store and self._store[alias].kind != "line":
            raise ValueError(f"{alias!r} exists as non-line")
        if alias in self._store:
            del self._store[alias]
        cyl = Cylinder(
            point=line.point,
            direction=line.direction,
            diameter_mm=float(diameter_mm),
            diameter_fixed=bool(diameter_fixed),
        )
        record = scanned_cylinder_line_record(
            cyl,
            group_name=str(group_name),
            group_id=int(group_id),
            cylinder_index=int(cylinder_index),
            quality=dict(quality or {}),
        )
        self._store[alias] = _Entity(kind="line", value=line, record=record)
        spec = {
            "from": "group",
            "name": str(group_name),
            "kind": "cylinder",
            "cylinder_index": int(cylinder_index),
            "diameter_mm": float(diameter_mm),
            "diameter_fixed": bool(diameter_fixed),
        }
        if face_spec:
            spec.update(face_spec)
        self._face_specs[alias] = spec
        self.visible[alias] = True
        if anchor is not None:
            self.anchors[alias] = np.asarray(anchor, dtype=np.float64).reshape(3)
        else:
            self.anchors[alias] = np.asarray(line.point, dtype=np.float64).reshape(3)
        if self._construct:
            self._replay_construct()

    def bind_scanned_point(
        self,
        alias: str,
        point: np.ndarray,
        *,
        group_name: str,
        group_id: int,
        circle_index: int = 0,
        diameter_mm: float,
        diameter_fixed: bool = False,
        normal: np.ndarray | None = None,
        quality: dict | None = None,
        face_spec: dict | None = None,
    ) -> None:
        """Register a scanned circle center as a point entity."""
        from cloudet.core.circle import Circle

        alias = str(alias)
        if alias in self._store and self._store[alias].kind != "point":
            raise ValueError(f"{alias!r} exists as non-point")
        if alias in self._store:
            del self._store[alias]
        xyz = np.asarray(point, dtype=np.float64).reshape(3)
        nrm = (
            np.array([0.0, 0.0, 1.0])
            if normal is None
            else np.asarray(normal, dtype=np.float64).reshape(3)
        )
        cir = Circle(
            center=xyz,
            normal=nrm,
            diameter_mm=float(diameter_mm),
            diameter_fixed=bool(diameter_fixed),
        )
        record = scanned_circle_point_record(
            cir,
            group_name=str(group_name),
            group_id=int(group_id),
            circle_index=int(circle_index),
            quality=dict(quality or {}),
        )
        self._store[alias] = _Entity(kind="point", value=xyz, record=record)
        spec = {
            "from": "group",
            "name": str(group_name),
            "kind": "circle",
            "circle_index": int(circle_index),
            "diameter_mm": float(diameter_mm),
            "diameter_fixed": bool(diameter_fixed),
        }
        if face_spec:
            spec.update(face_spec)
        self._face_specs[alias] = spec
        self.visible[alias] = True
        self.anchors[alias] = xyz.copy()
        if self._construct:
            self._replay_construct()
