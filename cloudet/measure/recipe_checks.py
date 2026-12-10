"""Parse and validate the geometry reduction recipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.measure.reduction_session import ReductionSession

from cloudet.measure.frame import ALIGNED_KIND, is_aligned_id
from cloudet.data.schema import (
    MULTISCAN_RECIPE_VERSION,
    migrate_construct_step,
    migrate_measure_spec,
    migrate_recipe,
)
from cloudet.measure.measurement_errors import InvalidMeasurement, UnknownGeometry
from cloudet.measure.ops import MEASURE_OPERAND_FIELDS, REDUCTION_OP_BY_RECIPE


@dataclass(frozen=True)
class ConstructionStep:
    """The recorded operation and the operands converted for evaluation."""

    recorded: dict
    values: dict


@dataclass(frozen=True)
class CheckedRecipe:
    """The checked operations, display frame and measurement specifications."""

    constructions: tuple[ConstructionStep, ...]
    frame: dict | None
    measurements: tuple[dict, ...]


def check_recipe(recipe: dict) -> CheckedRecipe:
    """Validate and normalize a recipe, returning its checked execution inputs."""
    if not isinstance(recipe, dict):
        raise InvalidMeasurement("recipe must be an object")
    if "faces" not in recipe and "planes" in recipe:
        raise InvalidMeasurement("this looks like geometry.json; load a recipe.json instead")
    if int(recipe.get("version", 1)) > MULTISCAN_RECIPE_VERSION:
        raise InvalidMeasurement(f"unsupported recipe version {recipe.get('version')}")
    migrated = migrate_recipe(recipe)
    recipe.clear()
    recipe.update(migrated)
    if recipe.get("units", "mm") != "mm":
        raise InvalidMeasurement(f"recipe units must be mm, got {recipe.get('units')!r}")
    faces = recipe.get("faces") or {}
    if not isinstance(faces, dict) or not faces:
        raise InvalidMeasurement("recipe.faces must be a non-empty object")
    construct = recipe.get("construct") or []
    if not isinstance(construct, list):
        raise InvalidMeasurement("recipe.construct must be a list")
    constructions = []
    seen_ids: set[str] = set()
    for i, step in enumerate(construct):
        parsed = parse_construct_step(step, where=f"recipe.construct[{i}]")
        entity_id = parsed.values["id"]
        if entity_id in seen_ids:
            raise InvalidMeasurement(f"recipe.construct duplicate id {entity_id!r}")
        seen_ids.add(entity_id)
        constructions.append(parsed)
    export_ids = recipe.get("export")
    if export_ids is not None and not isinstance(export_ids, list):
        raise InvalidMeasurement("recipe.export must be a list of ids")
    frame = _parse_recipe_frame(recipe.get("frame"))
    measurements = []
    if "measures" in recipe and recipe["measures"] is not None:
        if not isinstance(recipe["measures"], list):
            raise InvalidMeasurement("recipe.measures must be a list")
        seen: set[str] = set()
        for spec in recipe["measures"]:
            parsed = _parse_measure_spec(spec)
            mid = parsed["id"]
            if mid in seen:
                raise InvalidMeasurement(f"recipe.measures duplicate id {mid!r}")
            seen.add(mid)
            measurements.append(parsed)
    return CheckedRecipe(tuple(constructions), frame, tuple(measurements))


def build_frame_spec(
    *,
    axis: str,
    origin: str,
    flip_z: bool = False,
    yaw_to: str | None = None,
    yaw_kind: str | None = None,
    yaw_ref: str | None = None,
) -> dict:
    """Build a recipe-safe frame object with exclusive ``yaw_line`` / ``yaw_plane``."""
    out = {
        "axis": str(axis),
        "origin": str(origin),
        "flip_z": bool(flip_z),
    }
    if yaw_to and yaw_ref:
        key = str(yaw_to)
        if key not in ("x", "-x", "y", "-y"):
            raise InvalidMeasurement(
                f"frame.yaw_to must be one of ['x', '-x', 'y', '-y'], got {key!r}"
            )
        kind = str(yaw_kind or "line")
        if kind == "plane":
            out["yaw_plane"] = str(yaw_ref)
        elif kind == "line":
            out["yaw_line"] = str(yaw_ref)
        else:
            raise InvalidMeasurement(f"frame yaw_kind must be 'line' or 'plane', got {kind!r}")
        out["yaw_to"] = key
    elif yaw_to:
        raise InvalidMeasurement("frame.yaw_to needs yaw_line or yaw_plane")
    elif yaw_ref:
        raise InvalidMeasurement("frame yaw_line/yaw_plane needs yaw_to")
    return out


def normalize_frame_spec(spec: dict) -> dict:
    """Return a cleaned frame object suitable for recipe export."""
    yaw_plane = spec.get("yaw_plane")
    yaw_line = spec.get("yaw_line")
    if yaw_plane and yaw_line:
        raise InvalidMeasurement("frame: use yaw_line or yaw_plane, not both")
    yaw_kind = "plane" if yaw_plane else "line" if yaw_line else None
    yaw_ref = yaw_plane or yaw_line
    return build_frame_spec(
        axis=str(spec["axis"]),
        origin=str(spec["origin"]),
        flip_z=bool(spec.get("flip_z", False)),
        yaw_to=spec.get("yaw_to"),
        yaw_kind=yaw_kind,
        yaw_ref=str(yaw_ref) if yaw_ref else None,
    )


def _parse_recipe_frame(spec) -> dict | None:
    """Optional Align Z metadata: ``{axis, origin, flip_z, yaw_*, yaw_to}``.

    Not a construct step. Set ``yaw_line`` or ``yaw_plane`` (not both) with
    ``yaw_to`` to fix rotation about Z after the axis is mapped to +Z.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise InvalidMeasurement("recipe.frame must be an object")
    axis = spec.get("axis")
    origin = spec.get("origin")
    if not axis or not origin:
        raise InvalidMeasurement("recipe.frame needs axis and origin ids")
    yaw_line = spec.get("yaw_line")
    yaw_plane = spec.get("yaw_plane")
    if yaw_line and yaw_plane:
        raise InvalidMeasurement("recipe.frame: use yaw_line or yaw_plane, not both")
    yaw_kind = "plane" if yaw_plane else "line" if yaw_line else None
    yaw_ref = yaw_plane or yaw_line
    return build_frame_spec(
        axis=str(axis),
        origin=str(origin),
        flip_z=bool(spec.get("flip_z", False)),
        yaw_to=spec.get("yaw_to"),
        yaw_kind=yaw_kind,
        yaw_ref=str(yaw_ref) if yaw_ref else None,
    )


def _construct_step_schema(op: str) -> tuple[str, tuple[tuple[str, str], ...], tuple[str, ...], bool]:
    if op in REDUCTION_OP_BY_RECIPE:
        defn = REDUCTION_OP_BY_RECIPE[op]
        operands = tuple((field.step_key, field.kind) for field in defn.operands)
        scalars = tuple(field.step_key for field in defn.scalars)
        return defn.result_kind, operands, scalars, defn.operands_must_differ
    raise InvalidMeasurement(f"unknown op {op!r}")


def parse_construct_step(step, *, where: str) -> ConstructionStep:
    """Validate construct-step shape without checking entity availability.

    Mutates ``step`` in place to v2 operand keys when legacy keys are present.
    """
    if not isinstance(step, dict):
        raise InvalidMeasurement(f"{where}: expected object")
    migrated = migrate_construct_step(step)
    if migrated is not step:
        step.clear()
        step.update(migrated)
    entity_id = step.get("id")
    op = step.get("op")
    if not entity_id:
        raise InvalidMeasurement(f"{where}: needs id")
    entity_id = str(entity_id)
    if is_aligned_id(entity_id):
        raise InvalidMeasurement(f"{where}: id {entity_id!r} is reserved")
    if not op:
        raise InvalidMeasurement(f"{where}: needs op")
    op = str(op)
    try:
        _result_kind, operands, scalars, must_differ = _construct_step_schema(op)
    except ValueError as exc:
        raise InvalidMeasurement(f"{where}: {exc}") from exc
    resolved: list[str] = []
    for key, kind in operands:
        val = step.get(key)
        if not val:
            raise InvalidMeasurement(f"{where}: needs {key}")
        if not isinstance(val, str):
            raise InvalidMeasurement(f"{where}.{key}: expected string id")
        resolved.append(str(val))
    if must_differ and len(set(resolved)) < len(resolved):
        raise InvalidMeasurement(f"{where}: operands must differ")
    values = {**step, "id": entity_id, "op": op}
    for key in scalars:
        if key not in step:
            raise InvalidMeasurement(f"{where}: needs {key}")
        try:
            values[key] = float(step[key])
        except (TypeError, ValueError) as exc:
            raise InvalidMeasurement(f"{where}.{key}: expected number") from exc
    if op == "intersect_normal_plane" and "through" in step:
        through = step["through"]
        if not isinstance(through, (list, tuple)) or len(through) != 3:
            raise InvalidMeasurement(f"{where}.through: expected [x, y, z]")
        try:
            values["through"] = tuple(float(coordinate) for coordinate in through)
        except (TypeError, ValueError) as exc:
            raise InvalidMeasurement(f"{where}.through: expected numeric [x, y, z]") from exc
    return ConstructionStep(dict(step), values)


def validate_construct_step_refs(
    session: "ReductionSession",
    step: ConstructionStep,
    allowed: set[str],
    *,
    where: str,
) -> None:
    """Ensure construct operands exist with the expected kinds."""
    parsed = step.values
    op = parsed["op"]
    _result_kind, operands, _scalars, _must_differ = _construct_step_schema(op)
    for key, kind in operands:
        eid = str(parsed[key])
        if is_aligned_id(eid):
            if ALIGNED_KIND[eid] != kind:
                raise InvalidMeasurement(f"{where}.{key} {eid!r} must be a {kind}")
            if eid not in session.available_aligned_ids(kind=kind, before=allowed):
                raise UnknownGeometry(
                    f"{where}.{key}: aligned {eid!r} not available yet"
                )
            continue
        if eid not in allowed:
            raise UnknownGeometry(f"{where}.{key}: id {eid!r} not available yet")
        try:
            got = session.kind_of(eid)
        except KeyError as exc:
            raise UnknownGeometry(f"{where}.{key}: unknown id {eid!r}") from exc
        if got != kind:
            raise InvalidMeasurement(f"{where}.{key} {eid!r} must be a {kind}")


def _frame_yaw_direction(session: "ReductionSession", spec: dict):
    """Line direction or plane normal used to fix yaw, or ``None``."""
    yaw_plane = spec.get("yaw_plane")
    if yaw_plane:
        return session.plane(yaw_plane).normal, "plane", str(yaw_plane)
    yaw_line = spec.get("yaw_line")
    if yaw_line:
        return session.line(yaw_line).direction, "line", str(yaw_line)
    return None, "", ""


def frame_ref_ids(spec: dict | None) -> set[str]:
    """Return the geometry IDs that define an aligned frame."""
    if not spec:
        return set()
    return {
        str(x)
        for x in (
            spec.get("axis"),
            spec.get("origin"),
            spec.get("yaw_line"),
            spec.get("yaw_plane"),
        )
        if x
    }


def _validate_frame_spec(session: "ReductionSession", spec: dict) -> None:
    axis = spec["axis"]
    origin = spec["origin"]
    if is_aligned_id(axis):
        raise InvalidMeasurement("recipe.frame.axis cannot be an aligned entity")
    if is_aligned_id(origin):
        raise InvalidMeasurement("recipe.frame.origin cannot be an aligned entity")
    if axis not in session._store:
        raise UnknownGeometry(f"recipe.frame.axis: unknown id {axis!r}")
    if origin not in session._store:
        raise UnknownGeometry(f"recipe.frame.origin: unknown id {origin!r}")
    if session.kind_of(axis) != "line":
        raise InvalidMeasurement(f"recipe.frame.axis {axis!r} must be a line")
    if session.kind_of(origin) != "point":
        raise InvalidMeasurement(f"recipe.frame.origin {origin!r} must be a point")
    yaw_plane = spec.get("yaw_plane")
    if yaw_plane:
        if is_aligned_id(yaw_plane):
            raise InvalidMeasurement("recipe.frame.yaw_plane cannot be an aligned entity")
        if yaw_plane not in session._store:
            raise UnknownGeometry(f"recipe.frame.yaw_plane: unknown id {yaw_plane!r}")
        if session.kind_of(yaw_plane) != "plane":
            raise InvalidMeasurement(f"recipe.frame.yaw_plane {yaw_plane!r} must be a plane")
        return
    yaw_line = spec.get("yaw_line")
    if yaw_line:
        if is_aligned_id(yaw_line):
            raise InvalidMeasurement("recipe.frame.yaw_line cannot be an aligned entity")
        if yaw_line not in session._store:
            raise UnknownGeometry(f"recipe.frame.yaw_line: unknown id {yaw_line!r}")
        if session.kind_of(yaw_line) != "line":
            raise InvalidMeasurement(f"recipe.frame.yaw_line {yaw_line!r} must be a line")


_MEASURE_OPS = MEASURE_OPERAND_FIELDS


def _parse_measure_spec(spec) -> dict:
    """Optional measurement: distances / angles. Not a construct step."""
    if not isinstance(spec, dict):
        raise InvalidMeasurement("recipe.measures[] must be an object")
    migrated = migrate_measure_spec(spec)
    if migrated is not spec:
        spec.clear()
        spec.update(migrated)
    op = spec.get("op")
    if op not in _MEASURE_OPS:
        raise InvalidMeasurement(f"recipe.measures unknown op {op!r}")
    mid = str(spec.get("id") or "").strip()
    if not mid:
        raise InvalidMeasurement("recipe.measures[] needs id")
    if any(ch.isspace() for ch in mid):
        raise InvalidMeasurement("measure id must not contain whitespace")
    out = {"id": mid, "op": str(op)}
    fields = []
    for key, _kind in _MEASURE_OPS[op]:
        val = spec.get(key)
        if not val:
            raise InvalidMeasurement(f"recipe.measures.{mid} needs {key}")
        out[key] = str(val)
        fields.append(str(val))
    if len(set(fields)) < len(fields):
        raise InvalidMeasurement(f"recipe.measures.{mid}: operands must differ")
    return out


def _validate_measure_spec(session: "ReductionSession", spec: dict) -> None:
    mid = spec["id"]
    op = spec["op"]
    for key, kind in _MEASURE_OPS[op]:
        eid = spec[key]
        try:
            got = session.kind_of(eid)
        except KeyError as exc:
            raise UnknownGeometry(f"recipe.measures.{mid}.{key}: unknown id {eid!r}") from exc
        if got != kind:
            raise InvalidMeasurement(
                f"recipe.measures.{mid}.{key} {eid!r} must be a {kind}"
            )


def _measure_operand_ids(spec: dict) -> set[str]:
    op = spec.get("op")
    if op not in _MEASURE_OPS:
        return set()
    return {spec[key] for key, _kind in _MEASURE_OPS[op] if spec.get(key)}
