"""Parse and validate the geometry reduction recipe."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from cloudet.data.survey.frame_ids import is_aligned_id
from cloudet.data.schema import (
    RECIPE_VERSION,
    require_current_recipe_fields,
    require_recipe_version,
)
from cloudet.data.survey.measurement_errors import InvalidMeasurement, UnknownGeometry
from cloudet.data.survey.ops import CONSTRUCTION_BY_OP, MEASURE_OPERAND_FIELDS, RECIPE_OPERAND_KEYS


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
    try:
        version = require_recipe_version(recipe.get("version", RECIPE_VERSION))
        require_current_recipe_fields(recipe)
    except ValueError as error:
        raise InvalidMeasurement(str(error)) from error
    recipe["version"] = version
    if recipe.get("units", "mm") != "mm":
        raise InvalidMeasurement(f"recipe units must be mm, got {recipe.get('units')!r}")
    faces = recipe.get("faces") or {}
    if not isinstance(faces, dict) or not faces:
        raise InvalidMeasurement("recipe.faces must be a non-empty object")
    for name, spec in faces.items():
        face_id = spec.get("face_id") if isinstance(spec, dict) else None
        if not isinstance(face_id, str) or not face_id.strip():
            raise InvalidMeasurement(f"recipe.faces.{name}: choose a saved object face ID")
    construct = recipe.get("construct") or []
    if not isinstance(construct, list):
        raise InvalidMeasurement("recipe.construct must be a list")
    constructions = []
    seen_ids = set(faces)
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
        for spec in recipe["measures"]:
            parsed = _parse_measure_spec(spec)
            mid = parsed["id"]
            if mid in seen_ids:
                raise InvalidMeasurement(f"recipe.measures duplicate id {mid!r}")
            seen_ids.add(mid)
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
    return normalize_frame_spec(spec)


def _construct_step_schema(op: str) -> tuple[str, tuple[tuple[str, str], ...], tuple[str, ...], bool]:
    if op in CONSTRUCTION_BY_OP:
        defn = CONSTRUCTION_BY_OP[op]
        operands = tuple((field.step_key, field.kind) for field in defn.operands)
        scalars = tuple(field.step_key for field in defn.scalars)
        return defn.result_kind, operands, scalars, defn.operands_must_differ
    raise InvalidMeasurement(f"unknown op {op!r}")


def parse_construct_step(step, *, where: str) -> ConstructionStep:
    """Validate construct-step shape without checking entity availability."""
    if not isinstance(step, dict):
        raise InvalidMeasurement(f"{where}: expected object")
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
    allowed_operands = {key for key, _ in operands}
    unexpected_operands = (step.keys() & RECIPE_OPERAND_KEYS.keys()) - allowed_operands
    if unexpected_operands:
        fields = ", ".join(repr(key) for key in sorted(unexpected_operands))
        raise InvalidMeasurement(f"{where}: {op} does not accept operand fields {fields}")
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
        values[key] = _finite_operand(step[key], f"{where}.{key}")
    if op == "intersect_normal_plane" and "through" in step:
        through = step["through"]
        if not isinstance(through, (list, tuple)) or len(through) != 3:
            raise InvalidMeasurement(f"{where}.through: expected [x, y, z]")
        values["through"] = tuple(_finite_operand(coordinate, f"{where}.through") for coordinate in through)
    return ConstructionStep(dict(step), values)


def _finite_operand(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidMeasurement(f"{label}: expected number") from exc
    if not isfinite(number):
        raise InvalidMeasurement(f"{label}: expected finite number")
    return number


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


_MEASURE_OPS = MEASURE_OPERAND_FIELDS


def _parse_measure_spec(spec) -> dict:
    """Optional measurement: distances / angles. Not a construct step."""
    if not isinstance(spec, dict):
        raise InvalidMeasurement("recipe.measures[] must be an object")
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


def validate_measure_operands(geometry, spec: dict) -> None:
    """Require the operand types specified by the selected measurement."""
    mid = spec["id"]
    op = spec["op"]
    for key, kind in _MEASURE_OPS[op]:
        eid = spec[key]
        try:
            got = geometry.kind_of(eid)
        except KeyError as exc:
            raise UnknownGeometry(f"recipe.measures.{mid}.{key}: unknown id {eid!r}") from exc
        if got != kind:
            raise InvalidMeasurement(
                f"recipe.measures.{mid}.{key} {eid!r} must be a {kind}"
            )
