"""Evaluate measurements and resolve aligned geometry."""

from __future__ import annotations

import numpy as np
from cloudet.measure.geometry import (
    Line,
    angle_lines_deg,
    angle_line_plane_deg,
    angle_planes_deg,
    distance_point_line,
    distance_point_plane,
    distance_points,
)
from cloudet.measure.frame import (
    ALIGNED_AXIS_IDS,
    ALIGNED_ENTITY_IDS,
    ALIGNED_KIND,
    ALIGNED_ORIGIN_ID,
    ALIGNED_PLANE_IDS,
    aligned_axis_line,
    aligned_origin_point,
    aligned_plane,
    is_aligned_id,
)
from cloudet.core.plane import Plane
from cloudet.measure.recipe_checks import (
    frame_ref_ids,
    _frame_yaw_direction,
    _parse_measure_spec,
    _validate_measure_spec,
)


class SessionMeasurements:
    """Evaluate measurements and resolve aligned geometry."""

    def unique_measure_id(self, prefix: str) -> str:
        taken = {m["id"] for m in self.measures}
        n = 1
        while f"{prefix}_{n}" in taken:
            n += 1
        return f"{prefix}_{n}"

    def add_measure(self, spec: dict) -> str:
        spec = dict(spec)
        if not str(spec.get("id") or "").strip():
            prefix = {
                "distance_points": "dist",
                "distance_point_plane": "dplane",
                "distance_point_line": "dline",
                "angle_planes": "angp",
                "angle_lines": "angl",
                "angle_line_plane": "anglp",
            }.get(spec.get("op"), "meas")
            spec["id"] = self.unique_measure_id(prefix)
        parsed = _parse_measure_spec(spec)
        if any(m["id"] == parsed["id"] for m in self.measures):
            raise ValueError(f"measure id {parsed['id']!r} already exists")
        self.evaluate_checked_measure(parsed)
        self.measures.append(parsed)
        return parsed["id"]

    def remove_measure(self, measure_id: str) -> None:
        mid = str(measure_id)
        before = len(self.measures)
        self.measures = [m for m in self.measures if m["id"] != mid]
        if len(self.measures) == before:
            raise KeyError(f"unknown measure {mid!r}")

    def evaluate_measure(self, spec: dict) -> dict:
        """Return ``spec`` plus ``value`` and ``unit`` from current geometry."""
        return self.evaluate_checked_measure(_parse_measure_spec(spec))

    def evaluate_checked_measure(self, parsed: dict) -> dict:
        """Evaluate parsed operands against the available geometry."""
        _validate_measure_spec(self, parsed)
        op = parsed["op"]
        if op == "distance_points":
            value = distance_points(
                self.point(parsed["point_a"]), self.point(parsed["point_b"])
            )
            unit = "mm"
        elif op == "distance_point_plane":
            value = distance_point_plane(
                self.point(parsed["point"]), self.plane(parsed["plane"])
            )
            unit = "mm"
        elif op == "distance_point_line":
            value = distance_point_line(
                self.point(parsed["point"]), self.line(parsed["line"])
            )
            unit = "mm"
        elif op == "angle_planes":
            value = angle_planes_deg(
                self.plane(parsed["plane_a"]), self.plane(parsed["plane_b"])
            )
            unit = "deg"
        elif op == "angle_lines":
            value = angle_lines_deg(
                self.line(parsed["line_a"]), self.line(parsed["line_b"])
            )
            unit = "deg"
        elif op == "angle_line_plane":
            value = angle_line_plane_deg(
                self.line(parsed["line"]), self.plane(parsed["plane"])
            )
            unit = "deg"
        else:
            raise ValueError(f"unknown measure op {op!r}")
        out = dict(parsed)
        out["value"] = float(value)
        out["unit"] = unit
        return out

    def _resolved_aligned_frame(self):
        """RigidFrame for virtual aligned entities, or ``None`` if cyclic/unset."""
        spec = self.frame_spec
        if not spec:
            return None
        if any(
            is_aligned_id(str(spec.get(key) or ""))
            for key in ("axis", "origin", "yaw_line", "yaw_plane")
        ):
            return None
        try:
            frame = self.rigid_frame()
        except (KeyError, TypeError, ValueError):
            return None
        return frame

    def aligned_axis_lines(self) -> dict[str, Line]:
        """Survey-frame lines for ``aligned.x/y/z`` when FRAME can be resolved."""
        frame = self._resolved_aligned_frame()
        if frame is None:
            return {}
        return {eid: aligned_axis_line(frame, eid) for eid in ALIGNED_AXIS_IDS}

    def aligned_origin_points(self) -> dict[str, np.ndarray]:
        """Survey-frame origin for ``aligned.origin`` when FRAME can be resolved."""
        frame = self._resolved_aligned_frame()
        if frame is None:
            return {}
        return {ALIGNED_ORIGIN_ID: aligned_origin_point(frame)}

    def aligned_planes(self) -> dict[str, Plane]:
        """Survey-frame coordinate planes when FRAME can be resolved."""
        frame = self._resolved_aligned_frame()
        if frame is None:
            return {}
        return {eid: aligned_plane(frame, eid) for eid in ALIGNED_PLANE_IDS}

    def available_aligned_ids(
        self, *, kind: str | None = None, before: set[str] | None = None
    ) -> set[str]:
        """Virtual aligned entity ids that may be used as operands."""
        spec = self.frame_spec
        if not spec or self._resolved_aligned_frame() is None:
            return set()
        needed = frame_ref_ids(spec)
        pool = set(self._store) if before is None else before
        if not needed <= pool:
            return set()
        ids = set(ALIGNED_ENTITY_IDS)
        if kind is not None:
            ids = {eid for eid in ids if ALIGNED_KIND[eid] == kind}
        return ids

    def available_aligned_axis_ids(self, *, before: set[str] | None = None) -> set[str]:
        """Aligned axis ids that may be used as line operands."""
        return self.available_aligned_ids(kind="line", before=before)

    def rigid_frame(self):
        """Align Z pose from ``frame_spec``, or ``None`` if unset."""
        spec = self.frame_spec
        if not spec:
            return None
        from cloudet.measure.frame import RigidFrame

        line = self.line(spec["axis"])
        origin = self.point(spec["origin"])
        yaw_dir, yaw_kind, yaw_id = _frame_yaw_direction(self, spec)
        return RigidFrame.align_z(
            line.direction,
            origin,
            flip_z=bool(spec.get("flip_z", False)),
            axis_id=spec["axis"],
            origin_id=spec["origin"],
            yaw_direction=yaw_dir,
            yaw_to=spec.get("yaw_to"),
            yaw_id=yaw_id,
            yaw_kind=yaw_kind or "line",
        )
