"""Declarative geometry reduction from a saved project + recipe.

Scanned faces (fit abcd) are bound by group name, then construct steps
build offset planes, intersection lines, and points for analysis export.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.measure.geometry import (
    Line,
    intersect_line_plane,
    intersect_normal_plane,
    intersect_planes,
    intersect_three_planes,
    line_from_point_normal,
    line_from_two_points,
    plane_from_line_point,
    plane_from_plane_point,
    plane_from_two_lines,
    rotate_line_about_line,
    rotate_plane_about_line,
    rotate_point_about_line,
)
from cloudet.measure.frame import ALIGNED_ORIGIN_ID, is_aligned_id, is_aligned_origin_id
from cloudet.core.plane import Plane
from cloudet.data.schema import MULTISCAN_RECIPE_VERSION, RECIPE_VERSION
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs

__all__ = [
    "ConstructPreview",
    "ReductionResult",
    "ReductionSession",
    "export_reduction_result",
    "geometry_summary_dict",
    "geometry_summary_path",
    "load_recipe",
    "preview_construct_step",
    "run_reduction",
    "scanned_plane_record",
    "scanned_cylinder_line_record",
    "scanned_circle_point_record",
    "write_geometry_json",
    "write_geometry_summary_json",
    "write_recipe_json",
]


from cloudet.measure.construct_steps import _Entity, _put, _run_construct_step
from cloudet.measure.geometry_records import (
    ReductionResult,
    _recipe_fingerprint,
    export_reduction_result,
    geometry_summary_dict,
    geometry_summary_path,
    load_recipe,
    write_geometry_json,
    write_geometry_summary_json,
    write_recipe_json,
)
from cloudet.measure.recipe_checks import (
    _parse_construct_step,
    _parse_measure_spec,
    _parse_recipe_frame,
    _validate_construct_step_refs,
    _validate_frame_spec,
    _validate_measure_spec,
    build_frame_spec,
    check_recipe,
    normalize_frame_spec,
)
from cloudet.measure.scanned_entities import (
    _anchor_from_project,
    _bind_face,
    scanned_circle_point_record,
    scanned_cylinder_line_record,
    scanned_plane_record,
)


from cloudet.measure.construct_preview import (
    ConstructPreview,
    preview_construct_step,
)


def run_reduction(project_dir: str | Path, recipe: dict) -> ReductionResult:
    """Execute a reduction recipe against a saved project.

    Survey coordinates stay at the top level. If the recipe has ``frame``,
    an ``aligned`` copy is attached (same rule as GUI export with the
    aligned-frame checkbox on).
    """
    project_dir = Path(project_dir)
    if not project_dir.is_dir():
        raise NotADirectoryError(f"not a directory: {project_dir}")
    sess = ReductionSession()
    with capture_reads() as records:
        sess.apply_recipe(recipe, project_dir=project_dir)
    export_ids = recipe.get("export")
    result = export_reduction_result(
        sess,
        source_project=str(project_dir.resolve()),
        export=None if export_ids is None else [str(x) for x in export_ids],
        aligned_frame=sess.rigid_frame(),
    )

    result.inputs = record_inputs(project_dir, records)
    return result


from cloudet.measure.session_entities import SessionEntities
from cloudet.measure.session_history import SessionHistory
from cloudet.measure.session_construction import SessionConstruction
from cloudet.measure.session_measurements import SessionMeasurements


@dataclass
class ReductionSession(SessionEntities, SessionHistory, SessionConstruction, SessionMeasurements):
    """Interactive reduction state: scanned faces + construct history.

    GUI and tests drive this without touching the filesystem. Export via
    ``to_recipe()`` / ``to_result()`` matches the CLI ``cloudet reduce``
    contract.
    """

    _store: dict[str, _Entity] = field(default_factory=dict)
    _face_specs: dict[str, dict] = field(default_factory=dict)
    _construct: list[dict] = field(default_factory=list)
    visible: dict[str, bool] = field(default_factory=dict)
    # Optional draw hints: entity id → world point used to centre overlays.
    anchors: dict[str, np.ndarray] = field(default_factory=dict)
    # Overlay size (mm): plane patch side, line half-length, point radius.
    display_mm: dict[str, float] = field(default_factory=dict)
    # Line tube diameter overrides (mm). Length stays in display_mm.
    display_width_mm: dict[str, float] = field(default_factory=dict)
    display_default_mm: dict[str, float] = field(
        default_factory=lambda: {
            "plane": 200.0,
            "line": 300.0,
            "point": 4.0,
            "line_diameter": 1.0,
        }
    )
    # Optional Align Z pick: {axis, origin, flip_z, yaw_line|yaw_plane, yaw_to?}.
    frame_spec: dict | None = None
    # Pinned measurements: [{id, op, ...operands}]. Not construct entities.
    measures: list[dict] = field(default_factory=list)
    # Warnings from the latest construct replay (invalid frame/measures dropped).
    replay_warnings: list[str] = field(default_factory=list)


    def apply_step(self, step: dict) -> str:
        """Append and execute one construct step. Returns the new entity id."""
        step = dict(step)
        entity_id = step.get("id")
        if not entity_id:
            raise ValueError("construct step needs id")
        entity_id = str(entity_id)
        if is_aligned_id(entity_id):
            raise ValueError(f"id {entity_id!r} is reserved")
        if entity_id in self._store:
            raise ValueError(f"duplicate id {entity_id!r}")
        _parse_construct_step(step, where=f"construct.{entity_id}")
        _run_construct_step(
            self._store,
            step,
            extra_lines=self.aligned_axis_lines(),
            extra_planes=self.aligned_planes(),
            extra_points=self.aligned_origin_points(),
            anchors=self.anchors,
        )
        self._construct.append(step)
        self.visible[entity_id] = True
        if step.get("op") == "line_from_two_points":
            pa = self.point(step["point_a"])
            pb = self.point(step["point_b"])
            self.anchors[entity_id] = 0.5 * (pa + pb)
            half = 0.5 * float(np.linalg.norm(pb - pa))
            default = float(self.display_default_mm.get("line", 300.0))
            if half > default:
                self.set_overlay_mm(entity_id, half)
            return entity_id
        kind = self.kind_of(entity_id)
        if kind == "point":
            self.anchors[entity_id] = self.point(entity_id)
            return entity_id
        # Inherit overlay centre from an operand when possible.
        pt_id = step.get("point")
        if pt_id and (pt_id in self._store or is_aligned_origin_id(pt_id)):
            try:
                if self.kind_of(pt_id) == "point":
                    self.anchors[entity_id] = self.point(pt_id)
                    return entity_id
            except (KeyError, TypeError):
                pass
        of = (
            step.get("plane")
            or step.get("plane_a")
            or step.get("source_plane")
            or step.get("line")
            or step.get("point")
            or step.get("point_a")
            or step.get("line_a")
        )
        if of in self.anchors:
            self.anchors[entity_id] = self.anchors[of].copy()
        elif step.get("plane") in self.anchors:
            self.anchors[entity_id] = self.anchors[step["plane"]].copy()
        elif is_aligned_id(str(of or "")) or is_aligned_id(str(step.get("plane") or "")):
            extra = self.aligned_origin_points()
            if ALIGNED_ORIGIN_ID in extra:
                self.anchors[entity_id] = extra[ALIGNED_ORIGIN_ID].copy()
        elif kind == "line":
            self.anchors[entity_id] = self.line(entity_id).point.copy()
        return entity_id


    def apply_recipe(
        self,
        recipe: dict,
        *,
        project_dir: str | Path | None = None,
        bind_face=None,
    ) -> None:
        """Replace this session by executing ``recipe``.

        ``bind_face(alias, spec)`` may return ``(plane, record, anchor)`` or
        ``None`` to fall back to ``project_dir`` (saved ``groups/``).
        """
        check_recipe(recipe)
        if bind_face is None and project_dir is None:
            raise ValueError("apply_recipe needs project_dir or bind_face")
        project_path = None if project_dir is None else Path(project_dir)
        if project_path is not None and not project_path.is_dir():
            raise NotADirectoryError(f"not a directory: {project_path}")

        target = ReductionSession()
        target.frame_spec = _parse_recipe_frame(recipe.get("frame"))
        for alias, spec in (recipe.get("faces") or {}).items():
            alias = str(alias)
            resolved = None if bind_face is None else bind_face(alias, spec)
            if resolved is None:
                if project_path is None:
                    raise ValueError(f"faces.{alias}: cannot resolve (no project_dir)")
                kind, value, record = _bind_face(project_path, alias, spec)
                anchor = _anchor_from_project(project_path, record.get("group_id"))
            else:
                # Custom binders may return plane-style (plane, record, anchor)
                # or tagged (kind, value, record, anchor).
                if len(resolved) == 3:
                    kind, value, record = "plane", resolved[0], resolved[1]
                    anchor = resolved[2]
                else:
                    kind, value, record, anchor = resolved
            if kind == "plane":
                target.bind_scanned(
                    alias,
                    value,
                    group_name=str(record.get("group_name", alias)),
                    group_id=int(record.get("group_id", 0)),
                    plane_index=int(record.get("plane_index", 0)),
                    quality=record.get("quality") or {},
                    anchor=anchor,
                )
            elif kind == "line":
                target.bind_scanned_line(
                    alias,
                    value,
                    group_name=str(record.get("group_name", alias)),
                    group_id=int(record.get("group_id", 0)),
                    cylinder_index=int(record.get("cylinder_index", 0)),
                    diameter_mm=float(record["diameter_mm"]),
                    diameter_fixed=bool(record.get("diameter_fixed", False)),
                    quality=record.get("quality") or {},
                    anchor=anchor,
                    face_spec=dict(spec),
                )
            elif kind == "point":
                target.bind_scanned_point(
                    alias,
                    value,
                    group_name=str(record.get("group_name", alias)),
                    group_id=int(record.get("group_id", 0)),
                    circle_index=int(record.get("circle_index", 0)),
                    diameter_mm=float(record["diameter_mm"]),
                    diameter_fixed=bool(record.get("diameter_fixed", False)),
                    normal=record.get("normal"),
                    quality=record.get("quality") or {},
                    face_spec=dict(spec),
                )
            else:
                raise ValueError(f"faces.{alias}: unexpected bind kind {kind!r}")
            target._face_specs[alias] = dict(spec)
        allowed = set(target._face_specs)
        for i, step in enumerate(recipe.get("construct") or []):
            step = dict(step)
            where = f"recipe.construct[{i}]"
            _validate_construct_step_refs(target, step, allowed, where=where)
            target.apply_step(step)
            allowed.add(str(step["id"]))
        if target.frame_spec is not None:
            _validate_frame_spec(target, target.frame_spec)
        measures = []
        for spec in recipe.get("measures") or []:
            parsed = _parse_measure_spec(spec)
            _validate_measure_spec(target, parsed)
            measures.append(parsed)
        self.clear()
        self._store.update(target._store)
        self._face_specs.update(target._face_specs)
        self._construct.extend(target._construct)
        self.visible.update(target.visible)
        self.anchors.update({k: np.asarray(v, dtype=np.float64).copy() for k, v in target.anchors.items()})
        self.frame_spec = target.frame_spec
        self.measures = measures

    @classmethod
    def from_recipe(
        cls,
        recipe: dict,
        *,
        project_dir: str | Path | None = None,
        bind_face=None,
    ) -> "ReductionSession":
        sess = cls()
        sess.apply_recipe(recipe, project_dir=project_dir, bind_face=bind_face)
        return sess


    def unique_id(self, prefix: str) -> str:
        n = 1
        while True:
            candidate = f"{prefix}_{n}"
            if candidate not in self._store and not is_aligned_id(candidate):
                return candidate
            n += 1

    def to_recipe(self, export: list[str] | None = None) -> dict:
        if not self._face_specs:
            raise ValueError("no scanned faces bound")
        ids = list(self._store.keys()) if export is None else list(export)
        names_scan = any(isinstance(s, dict) and ("scan" in s or "scans" in s) for s in self._face_specs.values())
        out = {
            "version": MULTISCAN_RECIPE_VERSION if names_scan else RECIPE_VERSION,
            "units": "mm",
            "faces": dict(self._face_specs),
            "construct": [dict(s) for s in self._construct],
            "export": ids,
        }
        if self.frame_spec:
            out["frame"] = normalize_frame_spec(self.frame_spec)
        if self.measures:
            out["measures"] = [dict(m) for m in self.measures]
        return out


    def to_result(
        self,
        *,
        source_project: str = "",
        export: list[str] | None = None,
    ) -> ReductionResult:
        recipe = self.to_recipe(export=export)
        result = ReductionResult(
            recipe=_recipe_fingerprint(recipe),
            source_project=source_project,
            exported=[str(x) for x in recipe["export"]],
        )
        unknown = set(result.exported) - set(self._store)
        if unknown:
            raise KeyError(f"recipe.export references unknown ids: {sorted(unknown)}")
        for eid, ent in self._store.items():
            if ent.kind == "plane":
                result.planes[eid] = ent.record
            elif ent.kind == "line":
                result.lines[eid] = ent.record
            elif ent.kind == "point":
                result.points[eid] = ent.record
        if self.measures:
            result.measures = [self.evaluate_measure(m) for m in self.measures]
        return result
