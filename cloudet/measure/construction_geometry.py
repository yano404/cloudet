"""Evaluate the geometry of one survey recipe and its optional display frame."""

import numpy as np

from cloudet.data.schema import plane_to_json
from cloudet.measure.construct_steps import GeometryEntity, construction_anchor_parent, run_construction
from cloudet.measure.frame import (
    ALIGNED_AXIS_IDS, ALIGNED_KIND, ALIGNED_ORIGIN_ID, ALIGNED_PLANE_IDS, RigidFrame,
    aligned_axis_line, aligned_origin_point, aligned_plane, is_aligned_id,
)
from cloudet.measure.measurement_errors import InvalidMeasurement, UnknownGeometry, WrongGeometryKind
from cloudet.measure.recipe_checks import frame_ref_ids


class ConstructionGeometry:
    """Hold only the values and reference points needed to evaluate a recipe."""

    def __init__(self, frame_spec=None):
        self.entities = {}
        self.anchors = {}
        self.frame_spec = frame_spec

    def bind_face(self, identity, face_id, plane, anchor):
        """Bind a fitted object face at its measured reference point."""
        record = {**plane_to_json(plane), "provenance": "scanned", "group_id": 0,
                  "group_name": face_id, "plane_index": 0, "quality": {}}
        self.entities[identity] = GeometryEntity("plane", plane, record)
        self.anchors[identity] = np.asarray(anchor, dtype=np.float64).reshape(3)

    def kind_of(self, identity):
        """Identify geometry including the frame's virtual axes when available."""
        if is_aligned_id(identity):
            if self.resolved_frame() is None:
                raise UnknownGeometry(f"unknown id {identity!r}")
            return ALIGNED_KIND[identity]
        return self.entities[identity].kind

    def _value(self, identity, kind, virtual):
        if is_aligned_id(identity):
            if identity not in virtual:
                raise UnknownGeometry(f"{identity!r} needs FRAME axis and origin")
            return virtual[identity]
        entity = self.entities[identity]
        if entity.kind != kind:
            raise WrongGeometryKind(f"{identity!r} is a {entity.kind}, expected {kind}")
        return entity.value

    def plane(self, identity):
        """Read a plane or a virtual display plane in survey coordinates."""
        return self._value(identity, "plane", self.aligned_planes() if is_aligned_id(identity) else {})

    def line(self, identity):
        """Read a line or display axis in survey coordinates."""
        return self._value(identity, "line", self.aligned_axis_lines() if is_aligned_id(identity) else {})

    def point(self, identity):
        """Read a point or the display origin in survey coordinates."""
        return self._value(identity, "point", self.aligned_origin_points() if is_aligned_id(identity) else {})

    def value(self, identity):
        """Return a constructed value in its native geometry type."""
        return self.entities[identity].value

    def resolved_frame(self):
        """Resolve the display axes once their defining geometry exists."""
        spec = self.frame_spec
        if not spec or not frame_ref_ids(spec) <= self.entities.keys():
            return None
        try:
            return self.rigid_frame()
        except (KeyError, TypeError, ValueError):
            return None

    def aligned_axis_lines(self):
        """Return the display axes as lines in survey coordinates."""
        frame = self.resolved_frame()
        return {} if frame is None else {identity: aligned_axis_line(frame, identity) for identity in ALIGNED_AXIS_IDS}

    def aligned_planes(self):
        """Return the display coordinate planes in survey coordinates."""
        frame = self.resolved_frame()
        return {} if frame is None else {identity: aligned_plane(frame, identity) for identity in ALIGNED_PLANE_IDS}

    def aligned_origin_points(self):
        """Return the display origin in survey coordinates."""
        frame = self.resolved_frame()
        return {} if frame is None else {ALIGNED_ORIGIN_ID: aligned_origin_point(frame)}

    def rigid_frame(self):
        """Construct the requested frame from its axis, origin and optional yaw reference."""
        spec = self.frame_spec
        if not spec:
            return None
        if any(is_aligned_id(identity) for identity in frame_ref_ids(spec)):
            raise InvalidMeasurement("Display axes must be defined by survey geometry.")
        line = self.line(spec["axis"])
        origin = self.point(spec["origin"])
        yaw_direction = None
        yaw_id, yaw_kind = "", "line"
        if plane := spec.get("yaw_plane"):
            yaw_direction, yaw_id, yaw_kind = self.plane(plane).normal, plane, "plane"
        elif axis := spec.get("yaw_line"):
            yaw_direction, yaw_id = self.line(axis).direction, axis
        return RigidFrame.align_z(line.direction, origin, flip_z=bool(spec.get("flip_z", False)),
                                  axis_id=spec["axis"], origin_id=spec["origin"], yaw_direction=yaw_direction,
                                  yaw_to=spec.get("yaw_to"), yaw_id=yaw_id, yaw_kind=yaw_kind)

    def construct(self, operation):
        """Construct one value and keep its anchor for later operations."""
        step = operation.values
        identity = step["id"]
        if identity in self.entities:
            raise InvalidMeasurement(f"duplicate id {identity!r}")
        run_construction(self.entities, step, extra_lines=self.aligned_axis_lines(), extra_planes=self.aligned_planes(),
                         extra_points=self.aligned_origin_points(), anchors=self.anchors)
        anchor = self._anchor(identity, step)
        if anchor is not None:
            self.anchors[identity] = anchor

    def _anchor(self, identity, step):
        if step["op"] == "line_from_two_points":
            return 0.5 * (self.point(step["point_a"]) + self.point(step["point_b"]))
        kind = self.kind_of(identity)
        if kind == "point":
            return self.point(identity)
        point = step.get("point")
        if point and (point in self.entities or point == ALIGNED_ORIGIN_ID) and self.kind_of(point) == "point":
            return self.point(point)
        parent = construction_anchor_parent(step)
        if parent in self.anchors:
            return self.anchors[parent].copy()
        if is_aligned_id(parent):
            return self.aligned_origin_points().get(ALIGNED_ORIGIN_ID)
        return self.line(identity).point.copy() if kind == "line" else None

    def records(self):
        """Collect the nominal geometry in the record's plane, line and point sections."""
        return {plural: {identity: entity.record for identity, entity in self.entities.items() if entity.kind == kind}
                for kind, plural in (("plane", "planes"), ("line", "lines"), ("point", "points"))}
