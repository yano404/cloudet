"""Construct and measure geometry while carrying the correlations of the measured faces."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from cloudet.data.schema import migrate_construct_step
from cloudet.measure.aligned_derivatives import aligned_derivatives
from cloudet.measure.construction_derivatives import PlaneDerivative, construction_derivative, measurement_derivative
from cloudet.measure.differential import Differential, vector_dot, vector_length
from cloudet.measure.dimension_recipe import dimension_recipe
from cloudet.measure.frame import is_aligned_id, with_aligned_copy
from cloudet.measure.recipe_checks import check_recipe, normalize_frame_spec
from cloudet.measure.reduction_session import ReductionSession


@dataclass(frozen=True)
class SurveyAssembly:
    """Nominal survey geometry, optional display geometry, and uncertainty by output."""

    planes: dict
    lines: dict
    points: dict
    measurements: tuple
    aligned: dict | None
    frame: dict | None
    warnings: tuple[str, ...]
    recipe: dict


def _covariance_parts(faces, shared):
    derivative = np.vstack([face.derivative for face in faces])
    photo_independent = [face.gain @ block_diag(*[source.photo_noise for source in face.sources]) @ face.gain.T
                         for face in faces]
    parts = {
        "connection": derivative @ shared.connection @ derivative.T,
        "fit": block_diag(*[face.covariance["fit"] for face in faces]),
        "photogrammetry": derivative @ shared.photogrammetry @ derivative.T + block_diag(*photo_independent),
    }
    if any(face.assumed_error_mm is not None for face in faces):
        parts["assumed_error"] = block_diag(*[face.covariance["assumed_error"] for face in faces])
    return parts


def _input_plane(face, column, width):
    chart = face.chart
    derivative = np.zeros((3, width))
    derivative[:, column:column + 3] = np.eye(3)
    height = Differential(np.asarray(face.value[0]), derivative[0])
    normal = Differential(chart.normal - chart.axes @ face.value[1:], -chart.axes @ derivative[1:])
    normal = normal / vector_length(normal)
    center = Differential.constant(chart.origin, width) + height * chart.normal
    plane = PlaneDerivative(normal, -vector_dot(normal, center))
    return plane.aligned(chart.plane(face.value)), center


def _propagate(gradient, parts):
    gradient = np.atleast_2d(gradient)
    covariance = {name: gradient @ source @ gradient.T for name, source in parts.items()}
    covariance["combined"] = sum(covariance.values())
    return {name: {"covariance": matrix.tolist(), "sigma": np.sqrt(np.maximum(np.diag(matrix), 0)).tolist()}
            for name, matrix in covariance.items()}


def _remember_anchor(step, entity_id, session, values, anchors, get):
    if entity_id not in session.anchors:
        return
    if step["op"] == "line_from_two_points":
        anchors[entity_id] = (get(step["point_a"]) + get(step["point_b"])) / 2
        return
    if session.kind_of(entity_id) == "point":
        anchors[entity_id] = values[entity_id]
        return
    parent = next((step[key] for key in ("plane", "plane_a", "source_plane", "line", "point", "point_a", "line_a")
                   if step.get(key)), None)
    point = step.get("point")
    if point and session.kind_of(point) == "point":
        anchors[entity_id] = get(point)
    elif parent in anchors:
        anchors[entity_id] = anchors[parent]
    elif is_aligned_id(parent):
        anchors[entity_id] = get("aligned.origin")
    elif session.kind_of(entity_id) == "line":
        anchors[entity_id] = values[entity_id].point


def _compute_entities(session, steps, values, anchors, get, warnings):
    for step in steps:
        step = migrate_construct_step(step)
        entity_id = step["id"]
        try:
            session.apply_step(step)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            warnings.append(f"{entity_id}: cannot compute ({error})")
            continue
        kind = session.kind_of(entity_id)
        nominal = getattr(session, kind)(entity_id)
        try:
            values[entity_id] = construction_derivative(kind, step, get, anchors, nominal)
            _remember_anchor(step, entity_id, session, values, anchors, get)
        except (ArithmeticError, KeyError, ValueError, np.linalg.LinAlgError) as error:
            warnings.append(f"{entity_id}: uncertainty unavailable ({error})")


def _measurements(session, specs, get, parts, warnings):
    for spec in specs:
        try:
            measurement = session.evaluate_measure(spec)
        except (KeyError, TypeError, ValueError) as error:
            warnings.append(f"{spec['id']}: cannot compute ({error})")
            continue
        measurement["label"] = spec.get("label", spec["id"])
        try:
            derivative = measurement_derivative(measurement, get, measurement["value"])
            measurement["uncertainty"] = _propagate(derivative.jacobian, parts)
        except (ArithmeticError, KeyError, ValueError) as error:
            warnings.append(f"{spec['id']}: uncertainty unavailable ({error})")
        yield measurement


def _assemble_records(session, values, parts, warnings):
    nominal = session.to_result()
    geometry = (nominal.planes, nominal.lines, nominal.points)
    for group in geometry:
        for entity_id, row in group.items():
            if entity_id in values:
                derivative = values[entity_id]
                gradient = derivative.jacobian if isinstance(derivative, Differential) else derivative.matrix()
                row["uncertainty"] = _propagate(gradient, parts)
    if not session.frame_spec:
        return (*geometry, None, None)
    try:
        aligned = with_aligned_copy(nominal, session.rigid_frame())
    except (KeyError, TypeError, ValueError) as error:
        warnings.append(f"display frame: cannot compute ({error})")
        return (*geometry, None, None)
    # The aligned view carries the nominal display geometry. Uncertainty is
    # kept with the measured survey geometry, in the coordinate frame it uses.
    for group in aligned.aligned.values():
        for row in group.values():
            row.pop("uncertainty", None)
    return (*geometry, aligned.aligned, aligned.frame)


def _bind_faces(session, specs, measured, warnings):
    usable = {}
    selected = {}
    for alias, spec in specs.items():
        face_id = spec.get("face_id")
        face = measured.get(face_id)
        if face is None or face.value is None:
            warnings.append(f"{alias}: cannot compute from face {face_id!r} (absent or unavailable)")
            continue
        usable[alias] = face
        selected[face_id] = face
    width = 3 * len(selected)
    columns = {face_id: 3 * index for index, face_id in enumerate(selected)}
    values, anchors = {}, {}
    for alias, face in usable.items():
        plane, center = _input_plane(face, columns[face.face_id], width)
        session.bind_scanned(alias, face.chart.plane(face.value), group_name=face.face_id, group_id=0,
                             anchor=center.value, face_spec={"face_id": face.face_id})
        values[alias], anchors[alias] = plane, center
    return values, anchors, list(selected.values())


def build_survey(result, recipe=None):
    """Build a recipe by face ID, or the center and sizes of its fully assigned objects."""
    recipe, warnings = dimension_recipe(result.owners) if recipe is None else (deepcopy(recipe), [])
    if recipe.get("faces"):
        check_recipe(recipe)
    elif not warnings:
        raise ValueError("the recipe must bind at least one face ID")
    if result.frame != "photogrammetry":
        warnings.append("laser only — for diagnosis")
    session = ReductionSession()
    if recipe.get("frame"):
        session.frame_spec = normalize_frame_spec(recipe["frame"])
    measured = {face.face_id: face for face in result.faces}
    values, anchors, faces = _bind_faces(session, recipe["faces"], measured, warnings)
    if not values:
        return SurveyAssembly({}, {}, {}, (), None, None, tuple(warnings), recipe)
    parts = _covariance_parts(faces, result.shared)

    def get(entity_id):
        if is_aligned_id(entity_id):
            return aligned_derivatives(session, values)[entity_id]
        return values[entity_id]

    _compute_entities(session, recipe.get("construct", ()), values, anchors, get, warnings)
    measurements = tuple(_measurements(session, recipe.get("measures", ()), get, parts, warnings))
    planes, lines, points, aligned, frame = _assemble_records(session, values, parts, warnings)
    return SurveyAssembly(planes, lines, points, measurements, aligned, frame, tuple(warnings), recipe)
