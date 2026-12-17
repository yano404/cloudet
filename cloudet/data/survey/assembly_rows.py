"""Read the values, units and uncertainty components of a recorded assembly."""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from cloudet.core.constants import (
    MICROMETRES_PER_MILLIMETRE, MICRORADIANS_PER_DEGREE, MICRORADIANS_PER_RADIAN,
)
from cloudet.core.covariance_numerics import largest_covariance_eigenvalue
from cloudet.data.object_faces import qualified_face_name
from cloudet.data.survey.editable_recipe import GeometryChoice, bind_choice, operation_identity, recipe_from_result
from cloudet.data.survey.frame_ids import ALIGNED_LABELS
from cloudet.data.survey.ops import CONSTRUCTION_BY_OP, RECIPE_OPERAND_KEYS
from cloudet.data.survey.result_format import ASSEMBLY_COMPONENTS


@dataclass(frozen=True)
class AssemblyRow:
    """One construction or dimension displayed from a complete result."""

    identity: str
    name: str
    kind: str
    sources: tuple[str, ...]
    values: tuple[float, ...]
    unit: str
    uncertainty: dict[str, tuple[float, ...]]
    sigma_units: tuple[str, ...]
    relative_to: str
    geometry: dict | None = None
    warning: str = ""
    nominal: bool = False
    face_id: str | None = None

    @property
    def measurement(self):
        """Whether this row represents a relative length or angle."""
        return self.kind in ("distance", "angle")


def covariance_standard_errors(covariance, components=None):
    """Read the axis standard uncertainties in the covariance's native units."""
    indices = range(len(covariance)) if components is None else components
    return tuple(sqrt(covariance[index][index]) for index in indices)


def _scalar_errors(result, scale, component=0):
    return {
        name: (covariance_standard_errors(part["covariance"], (component,))[0] * scale,)
        for name in ASSEMBLY_COMPONENTS
        if (part := result.get("uncertainty", {}).get(name)) is not None
    }


def _largest_direction_error(covariance):
    symmetric = (covariance + covariance.T) / 2
    return sqrt(largest_covariance_eigenvalue(symmetric)) * MICRORADIANS_PER_RADIAN


def _geometry_errors(kind, result, components):
    errors = {}
    for name in ASSEMBLY_COMPONENTS:
        part = result.get("uncertainty", {}).get(name)
        if part is None:
            continue
        native_errors = covariance_standard_errors(part["covariance"], components)
        sigma = tuple(value * MICROMETRES_PER_MILLIMETRE for value in native_errors)
        if kind != "point":
            directions = (slice(0, 3) if kind == "plane" else slice(3, 6))
            covariance = np.asarray(part["covariance"], dtype=float)
            sigma += (_largest_direction_error(covariance[directions, directions]),)
        errors[name] = sigma
    return errors


def _geometry_row(identity, result, kind, relative_to):
    if kind == "plane":
        normal, offset = np.asarray(result["normal"]), result["d"]
        geometry = {"point_xyz_mm": (-offset * normal).tolist(), "normal": normal.tolist()}
        unit, components, sigma_units = "mm", (3,), ("µm", "µrad")
        values = (offset,)
    elif kind == "line":
        geometry = {"point_xyz_mm": result["point"], "direction": result["direction"]}
        unit, components, sigma_units = "mm", (0, 1, 2), ("µm", "µm", "µm", "µrad")
        values = tuple(result["point"])
    else:
        geometry = {"xyz_mm": result["xyz"]}
        unit, components, sigma_units = "mm", (0, 1, 2), ("µm", "µm", "µm")
        values = tuple(result["xyz"])
    parents = result.get("parents", ())
    sources = (parents,) if isinstance(parents, str) else tuple(parents)
    return AssemblyRow(identity, identity, kind, sources, values, unit,
                       _geometry_errors(kind, result, components), sigma_units, relative_to, geometry=geometry)


def _measurement_row(result, *, name=None, sources=None, nominal=False):
    kind = "distance" if result["unit"] == "mm" else "angle"
    length = kind == "distance"
    scale = MICROMETRES_PER_MILLIMETRE if length else MICRORADIANS_PER_DEGREE
    if sources is None:
        sources = tuple(result[key] for key in RECIPE_OPERAND_KEYS if key in result)
    return AssemblyRow(result["id"], name or result.get("label", result["id"]), kind, sources,
                       (result["value"],), "mm" if length else "°", _scalar_errors(result, scale),
                       ("µm" if length else "µrad",), "difference (shared errors cancel)", nominal=nominal)


def _axis_dimension_names(object_name, letter):
    return f"{object_name} centre {letter}", f"{object_name} width {letter}"


def _centre_geometry_labels(shortcut):
    names = {}
    suffixes = {"near": "near point", "far": "far point", "axis": "axis",
                "nominal": "nominal face", "midplane": "mid-plane", "centre": "centre", "size": "width"}
    for axis in shortcut["axes"]:
        letter = axis["axis"]
        centre_name, width_name = _axis_dimension_names(shortcut["object"], letter)
        label = f"{shortcut['object']} {letter}"
        for identity in axis.get("operations", ()):
            suffix = identity.rsplit(":", 1)[-1]
            if suffix in suffixes:
                names[identity] = f"{label} {suffixes[suffix]}"
        if axis.get("center"):
            names[axis["center"]] = centre_name
        if axis.get("size"):
            names[axis["size"]] = width_name
    for identity in shortcut.get("operations", ()):
        if identity.endswith(":midplane"):
            axis = identity.rsplit(":", 2)[-2]
            names[identity] = f"{shortcut['object']} {axis} mid-plane"
    if "center" in shortcut:
        names[shortcut["center"]] = f"{shortcut['object']} centre"
    return names


def _centre_rows(shortcut, points, measures, frame, names):
    hidden = set(shortcut.get("operations", ())) - {shortcut.get("center")}
    rows = []
    has_centre = shortcut.get("center") in points
    for axis in shortcut["axes"]:
        letter = axis["axis"]
        centre_name, width_name = _axis_dimension_names(shortcut["object"], letter)
        origin = tuple(names.get(identity, label) for identity, label in zip(axis["faces"], axis["from"]))
        point = points.get(axis.get("center"))
        nominal = "nominal_offset_mm" in axis
        if not has_centre and point is None:
            rows.append(AssemblyRow(axis.get("center", centre_name), centre_name, "centre", origin, (), "mm", {}, ("µm",),
                                    frame, warning=axis.get("reason", "opposite face geometry unavailable")))
        elif not has_centre:
            component = "xyz".index(letter)
            rows.append(AssemblyRow(axis["center"], centre_name, "centre", origin, (point["xyz"][component],), "mm",
                                    _scalar_errors(point, MICROMETRES_PER_MILLIMETRE, component), ("µm",), frame,
                                    geometry={"xyz_mm": point["xyz"]}, nominal=nominal))
        size_id = axis.get("size")
        size = None if size_id is None else measures.get(operation_identity(size_id, measurement=True))
        if size is not None:
            hidden.add(size["id"])
            rows.append(_measurement_row(size, name=width_name, sources=origin, nominal=nominal))
        hidden.update(identity for identity in axis.get("operations", ()) if not identity.endswith(":axis"))
    return rows, hidden


def recipe_geometry_labels(recipe):
    """Name a recipe's results and the geometry generated by its shortcuts."""
    names = {step["id"]: step["label"] for step in (*recipe.get("construct", ()), *recipe.get("measures", ()))
             if step.get("label")}
    for shortcut in recipe.get("centre_sizes", {}).values():
        names.update(_centre_geometry_labels(shortcut))
    return names


def assembly_geometry_labels(body, recipe):
    """Name measured faces, user-created results and their helper geometry."""
    names = dict(ALIGNED_LABELS)
    for identity, face in body["faces"].items():
        owner = face.get("object")
        names[identity] = qualified_face_name(owner[1] if owner else None, face["name"])
    names.update((alias, names[spec["face_id"]]) for alias, spec in recipe.get("faces", {}).items()
                 if spec.get("face_id") in names)
    names.update(recipe_geometry_labels(recipe))
    return names


def assembly_rows(record, *, include_helpers=False, solution_label=None):
    """Present the saved assembly without re-evaluating a construction or a covariance."""
    if record is None or not record.is_current:
        return ()
    assembly = record.body["assembly"]
    recipe = assembly["recipe"]
    frame = _survey_frame(record)
    estimates = {row["id"]: row for row in assembly["measurements"]}
    rows = []
    hidden = set()
    names = assembly_geometry_labels(record.body, recipe)
    for shortcut in recipe.get("centre_sizes", {}).values():
        centres, used = _centre_rows(shortcut, assembly["points"], estimates, frame, names)
        rows.extend(centres)
        hidden.update(used)
        names.update((row.identity, row.name) for row in centres if row.kind == "centre" and row.values)
    if include_helpers:
        rows = [row for row in rows if row.measurement]
        hidden = {row.identity for row in rows}
    for kind in ("plane", "line", "point"):
        for identity, value in assembly[kind + "s"].items():
            if identity not in hidden and identity not in recipe.get("faces", {}):
                row = _geometry_row(identity, value, kind, frame)
                rows.append(replace(row, name=names[identity]) if identity in names else row)
    rows.extend(_measurement_row(value) for name, value in estimates.items() if name not in hidden)
    if not include_helpers:
        rows.extend(_missing_steps(record, names, frame, hidden, solution_label or record.body["solution_id"]))
    return tuple(replace(row, sources=tuple(names.get(source, source) for source in row.sources)) for row in rows)


def measured_face_rows(record):
    """Return fitted faces, even when no construction refers to them."""
    if record is None or not record.is_current:
        return ()
    recipe = recipe_from_result(record)
    relative_to = _survey_frame(record)
    rows = []
    for face_id, face in record.body["faces"].items():
        plane = face.get("plane")
        if plane is None:
            continue
        owner = face.get("object")
        name = qualified_face_name(owner[1] if owner else None, face["name"])
        identity = bind_choice(recipe, GeometryChoice(face_id, name, "plane", face_id))
        sources = tuple(source["label"] for source in face.get("sources", ()))
        geometry = {"point_xyz_mm": face["anchor_xyz_mm"], "normal": plane[:3]}
        rows.append(AssemblyRow(identity, name, "plane", sources, (plane[3],), "mm",
                                _measured_errors(face), ("µm", "µrad"), relative_to,
                                geometry=geometry, face_id=face_id))
    return tuple(rows)


def _measured_errors(face):
    """Express uncertainty at the fitted face anchor in the recorded survey frame."""
    errors = {}
    covariance = face.get("covariance") or {}
    for name in ASSEMBLY_COMPONENTS:
        saved = covariance.get(name)
        if saved is not None:
            values = np.asarray(saved, dtype=float)
            position = float(np.sqrt(max(0, values[0, 0]))) * MICROMETRES_PER_MILLIMETRE
            errors[name] = (position, _largest_direction_error(values[1:, 1:]))
    return errors


def _survey_frame(record):
    return "photogrammetry frame" if record.body["frame"] == "photogrammetry" else "survey frame (laser only)"


def _missing_steps(record, names, frame, hidden, solution_label):
    assembly = record.body["assembly"]
    recipe = assembly["recipe"]
    available = {identity for kind in ("planes", "lines", "points") for identity in assembly[kind]}
    available.update(row["id"] for row in assembly["measurements"])
    missing = {alias: names.get(alias, alias) for alias in recipe.get("faces", {}) if alias not in available}
    steps = (*recipe.get("construct", ()), *recipe.get("measures", ()))
    for step in steps:
        identity = step["id"]
        if identity in available:
            continue
        operands = tuple(step[field] for field in RECIPE_OPERAND_KEYS if field in step)
        absent = next((missing[name] for name in operands if name in missing), None)
        missing[identity] = absent or names.get(identity, identity)
        if identity in hidden:
            continue
        definition = CONSTRUCTION_BY_OP.get(step["op"])
        kind = definition.result_kind if definition is not None else "angle" if step["op"].startswith("angle") else "distance"
        warning = (f"{absent} is not found in {solution_label}." if absent else
                   next((message for message in assembly["warnings"] if message.startswith(identity + ":")),
                        f"Cannot compute in {solution_label}."))
        yield AssemblyRow(identity, step.get("label", names.get(identity, identity)), kind, operands, (),
                          "°" if kind == "angle" else "mm", {}, (), frame, warning=warning)
