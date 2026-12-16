"""Construct and measure geometry while carrying the correlations of the measured faces."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.covariance_numerics import compose_derivatives, propagate_covariance, require_positive_covariance
from cloudet.data.survey.measurement_errors import InvalidMeasurement, UndefinedDerivative
from cloudet.measure.aligned_derivatives import aligned_derivatives
from cloudet.measure.assembly_covariance import assembly_covariance_parts
from cloudet.measure.construct_steps import construction_anchor_parent, construction_derivative
from cloudet.measure.construction_geometry import ConstructionGeometry
from cloudet.measure.construction_derivatives import PlaneDerivative, measurement_derivative
from cloudet.measure.differential import Differential, vector_dot, vector_length
from cloudet.data.survey.dimension_recipe import dimension_recipe
from cloudet.measure.face_covariance import project_selected_covariance
from cloudet.measure.frame import transform_record
from cloudet.data.survey.frame_ids import is_aligned_id
from cloudet.measure.measurement_values import evaluate_measurement
from cloudet.data.survey.recipe_checks import check_recipe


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
    connection = _propagate_shared(gradient, parts.connection, "assembly connection")
    photo = _propagate_shared(gradient, parts.photogrammetry, "assembly photogrammetry")
    fit = np.zeros_like(connection)
    for index, source in enumerate(parts.independent):
        face_derivative = gradient[:, 3 * index:3 * index + 3]
        if np.any(face_derivative):
            source_response = compose_derivatives(face_derivative, source.gain, "assembly independent errors")
            fit += propagate_covariance(source_response, source.fit, "assembly fit")
            photo += propagate_covariance(source_response, source.photo, "assembly independent photo")
    covariance = {"connection": connection, "fit": fit, "photogrammetry": photo}
    if parts.assumed is not None:
        covariance["assumed_error"] = propagate_covariance(gradient[:, ::3], parts.assumed, "assembly assumed error")
    covariance["combined"] = sum(covariance.values())
    for name, matrix in covariance.items():
        require_positive_covariance(matrix, name)
    return {name: {"covariance": matrix.tolist()} for name, matrix in covariance.items()}


def _propagate_shared(gradient, source, location):
    if source.composition is None:
        response = compose_derivatives(gradient, source.derivative, location)
    else:
        response = source.composition.compose(gradient, location)
    return project_selected_covariance(response, source.covariance, location)


def _remember_anchor(step, entity_id, geometry, values, anchors, get):
    if entity_id not in geometry.anchors:
        return
    if step["op"] == "line_from_two_points":
        anchors[entity_id] = (get(step["point_a"]) + get(step["point_b"])) / 2
        return
    if geometry.kind_of(entity_id) == "point":
        anchors[entity_id] = values[entity_id]
        return
    parent = construction_anchor_parent(step)
    point = step.get("point")
    if point and geometry.kind_of(point) == "point":
        anchors[entity_id] = get(point)
    elif parent in anchors:
        anchors[entity_id] = anchors[parent]
    elif is_aligned_id(parent):
        anchors[entity_id] = get("aligned.origin")
    elif geometry.kind_of(entity_id) == "line":
        anchors[entity_id] = values[entity_id].point


def _compute_entities(geometry, steps, values, anchors, get, warnings):
    for operation in steps:
        step = operation.values
        entity_id = step["id"]
        try:
            geometry.construct(operation)
        except CalculationRefused as error:
            warnings.append(f"{entity_id}: cannot compute ({error})")
            continue
        kind = geometry.kind_of(entity_id)
        nominal = geometry.value(entity_id)
        try:
            values[entity_id] = construction_derivative(kind, step, get, anchors, nominal)
            _remember_anchor(step, entity_id, geometry, values, anchors, get)
        except CalculationRefused as error:
            warnings.append(f"{entity_id}: uncertainty unavailable ({error})")


def _measurements(geometry, checked, original, get, parts, warnings):
    for spec, source in zip(checked, original):
        try:
            measurement = evaluate_measurement(geometry, spec)
        except CalculationRefused as error:
            warnings.append(f"{spec['id']}: cannot compute ({error})")
            continue
        measurement["label"] = source.get("label", source["id"])
        try:
            derivative = measurement_derivative(measurement, get, measurement["value"])
        except CalculationRefused as error:
            warnings.append(f"{spec['id']}: uncertainty unavailable ({error})")
        else:
            measurement["uncertainty"] = _propagate(derivative.jacobian, parts)
        yield measurement


def _assemble_records(geometry, values, parts, warnings):
    records = geometry.records()
    for group in records.values():
        for entity_id, row in group.items():
            if entity_id in values:
                derivative = values[entity_id]
                gradient = derivative.jacobian if isinstance(derivative, Differential) else derivative.matrix()
                row["uncertainty"] = _propagate(gradient, parts)
    if not geometry.frame_spec:
        return (*records.values(), None, None)
    try:
        frame = geometry.rigid_frame()
    except CalculationRefused as error:
        warnings.append(f"display frame: cannot compute ({error})")
        return (*records.values(), None, None)
    # The aligned view carries the nominal display geometry. Uncertainty is
    # kept with the measured survey geometry, in the coordinate frame it uses.
    aligned = {group: {identity: transform_record(group.removesuffix("s"), _nominal(row), frame)
                       for identity, row in rows.items()} for group, rows in records.items()}
    return (*records.values(), aligned, frame.to_dict())


def _nominal(row):
    return {name: value for name, value in row.items() if name != "uncertainty"}


def _bind_faces(geometry, specs, measured, warnings):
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
        geometry.bind_face(alias, face.face_id, face.chart.plane(face.value), center.value)
        values[alias], anchors[alias] = plane, center
    return values, anchors, list(selected.values())


def build_survey(result, recipe=None):
    """Build a recipe by face ID, or the center and sizes of its fully assigned objects."""
    recipe, warnings = dimension_recipe(result.owners) if recipe is None else (deepcopy(recipe), [])
    checked = check_recipe(recipe) if recipe.get("faces") else None
    if checked is None and not warnings:
        raise InvalidMeasurement("the recipe must bind at least one face ID")
    if result.frame != "photogrammetry":
        warnings.append("laser only — for diagnosis")
    warnings.extend(getattr(result, "acquisition_notices", ()))
    geometry = ConstructionGeometry(checked.frame if checked is not None else None)
    measured = {face.face_id: face for face in result.faces}
    values, anchors, faces = _bind_faces(geometry, recipe["faces"], measured, warnings)
    if not values:
        return SurveyAssembly({}, {}, {}, (), None, None, tuple(warnings), recipe)
    parts = assembly_covariance_parts(faces, result.shared)
    parts.validate()

    def get(entity_id):
        try:
            if is_aligned_id(entity_id):
                return aligned_derivatives(geometry, values)[entity_id]
            return values[entity_id]
        except KeyError as error:
            raise UndefinedDerivative(str(error)) from error

    _compute_entities(geometry, checked.constructions, values, anchors, get, warnings)
    measurements = tuple(_measurements(geometry, checked.measurements, recipe.get("measures") or (), get, parts, warnings))
    planes, lines, points, aligned, frame = _assemble_records(geometry, values, parts, warnings)
    return SurveyAssembly(planes, lines, points, measurements, aligned, frame, tuple(warnings), recipe)
