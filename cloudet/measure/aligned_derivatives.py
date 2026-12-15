"""Propagate face errors to the optional display frame's virtual entities."""

from cloudet.measure.construction_derivatives import LineDerivative, PlaneDerivative
from cloudet.measure.differential import vector_cross, vector_dot, vector_length
from cloudet.measure.frame import axes_from_z
from cloudet.data.survey.frame_ids import ALIGNED_AXIS_IDS, ALIGNED_ORIGIN_ID, ALIGNED_PLANE_IDS


def _yaw_axes(z_axis, reference, target):
    horizontal = reference - z_axis * vector_dot(z_axis, reference)
    horizontal = horizontal / vector_length(horizontal)
    if target.startswith("-"):
        horizontal = -horizontal
    if target.endswith("x"):
        return horizontal, vector_cross(z_axis, horizontal), z_axis
    return vector_cross(horizontal, z_axis), horizontal, z_axis


def aligned_derivatives(geometry, values):
    """Use the same axes and origin as the nominal recipe, keeping their Jacobians."""
    spec = geometry.frame_spec
    if not spec:
        return {}
    origin = values[spec["origin"]]
    direction = values[spec["axis"]].direction
    if spec.get("flip_z"):
        direction = -direction
    axes = axes_from_z(direction)
    yaw_plane, yaw_line = spec.get("yaw_plane"), spec.get("yaw_line")
    if yaw_plane or yaw_line:
        reference = values[yaw_plane].normal if yaw_plane else values[yaw_line].direction
        axes = _yaw_axes(axes[2], reference, spec.get("yaw_to") or "x")
    nominal_axes, nominal_planes = geometry.aligned_axis_lines(), geometry.aligned_planes()
    result = {ALIGNED_ORIGIN_ID: origin}
    for name, axis in zip(ALIGNED_AXIS_IDS, axes):
        result[name] = LineDerivative(origin, axis).aligned(nominal_axes[name])
    for name, normal in zip(ALIGNED_PLANE_IDS, axes):
        result[name] = PlaneDerivative(normal, -vector_dot(normal, origin)).aligned(nominal_planes[name])
    return result
