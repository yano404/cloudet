"""View-frame alignment: map a chosen axis to global +Z."""

import numpy as np
import pytest

from cloudet.measure.frame import (
    RigidFrame,
    aligned_axis_line,
    aligned_origin_point,
    aligned_plane,
    axes_from_z,
    rotation_mapping_to_z,
    transform_record,
)
from cloudet.measure.differential import Differential, vector_dot
from cloudet.measure.geometry import Line
from cloudet.core.plane import Plane


def test_rotation_x_axis_to_z():
    r = rotation_mapping_to_z([1.0, 0.0, 0.0])
    assert np.allclose(r @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0])
    # Smallest rotation keeps +Y.
    assert np.allclose(r @ np.array([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0])
    assert np.allclose(r @ r.T, np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_rotation_already_z_is_identity():
    r = rotation_mapping_to_z([0.0, 0.0, 4.0])
    assert np.allclose(r, np.eye(3))


def test_nearly_vertical_axis_rotates_to_z():
    direction = np.array([1e-6, 0.0, 1.0])
    direction /= np.linalg.norm(direction)
    assert rotation_mapping_to_z(direction) @ direction == pytest.approx([0, 0, 1], abs=1e-12)


def test_vertical_axis_transmits_tilt():
    direction = Differential(np.array([0., 0., 1.]), np.array([[1.], [0.], [0.]]))
    _, _, z_axis = axes_from_z(direction)
    point = Differential.constant(np.array([1000., 0., 30.]), 1)
    assert vector_dot(z_axis, point).jacobian * 1e-4 == pytest.approx([0.1])


def test_rotation_near_negative_z_is_rigid():
    rotation = rotation_mapping_to_z([1.42e-6, 0., -1.])
    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-12)


def test_negative_z_derivative_matches_step():
    lateral, step = 1.42e-6, 1e-10
    downward = np.sqrt(1.0 - lateral**2)
    direction = Differential(np.array([lateral, 0., -downward]), np.array([[0.], [1.], [0.]]))
    derivative = np.stack([axis.jacobian[:, 0] for axis in axes_from_z(direction)])
    plus = rotation_mapping_to_z([lateral, step, -downward])
    minus = rotation_mapping_to_z([lateral, -step, -downward])
    assert derivative == pytest.approx((plus - minus) / (2 * step), rel=1e-6, abs=1e-10)


def test_rotation_antiparallel_z():
    r = rotation_mapping_to_z([0.0, 0.0, -1.0])
    assert np.allclose(r @ np.array([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0])
    assert np.allclose(r @ r.T, np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1.0)


@pytest.fixture
def frame_aligned_to_y():
    origin = np.array([10.0, 20.0, 30.0])
    direction = np.array([0.0, 1.0, 0.0])
    return origin, direction, RigidFrame.align_z(direction, origin, axis_id="ax", origin_id="o")


def test_origin_maps_to_zero(frame_aligned_to_y):
    """Alignment maps the chosen origin to zero."""
    origin, _, frame = frame_aligned_to_y
    assert np.allclose(frame.apply_points(origin), [0.0, 0.0, 0.0])


def test_alignment_maps_the_chosen_axis_to_z(frame_aligned_to_y):
    origin, direction, frame = frame_aligned_to_y
    along = origin + 5.0 * direction / np.linalg.norm(direction)
    point = frame.apply_points(along)
    assert abs(point[0]) < 1e-12
    assert abs(point[1]) < 1e-12
    assert point[2] == pytest.approx(5.0)


def test_inverse_restores_axis_point(frame_aligned_to_y):
    """Inverse alignment restores the point on the axis."""
    origin, direction, frame = frame_aligned_to_y
    along = origin + 5.0 * direction / np.linalg.norm(direction)
    assert np.allclose(frame.inverse_points(frame.apply_points(along)), along)


def test_flip_z_reverses_axis():
    origin = np.zeros(3)
    frame = RigidFrame.align_z([0.0, 0.0, 1.0], origin, flip_z=True)
    p = frame.apply_points([0.0, 0.0, 4.0])
    assert np.allclose(p, [0.0, 0.0, -4.0])


def test_yaw_line_to_plus_x():
    origin = np.zeros(3)
    frame = RigidFrame.align_z(
        [0.0, 0.0, 1.0],
        origin,
        yaw_direction=[0.0, 1.0, 0.0],
        yaw_to="x",
        yaw_id="horiz",
    )
    assert np.allclose(frame.apply_direction([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0])
    assert np.allclose(frame.apply_direction([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0])
    assert frame.yaw_id == "horiz"
    assert frame.yaw_to == "x"
    assert frame.to_dict()["yaw_line"] == "horiz"


def test_yaw_line_to_plus_y():
    origin = np.zeros(3)
    frame = RigidFrame.align_z(
        [0.0, 0.0, 1.0],
        origin,
        yaw_direction=[1.0, 0.0, 0.0],
        yaw_to="y",
    )
    assert np.allclose(frame.apply_direction([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    assert np.allclose(frame.apply_direction([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0])


def test_yaw_plane_normal_to_plus_x():
    origin = np.zeros(3)
    frame = RigidFrame.align_z(
        [0.0, 0.0, 1.0],
        origin,
        yaw_direction=[1.0, 0.0, 0.0],
        yaw_to="x",
        yaw_id="wall",
        yaw_kind="plane",
    )
    assert frame.yaw_kind == "plane"
    assert np.allclose(frame.apply_direction([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0])
    assert np.allclose(frame.apply_direction([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0])
    assert frame.to_dict()["yaw_plane"] == "wall"


def test_yaw_plane_parallel_to_z_errors():
    with pytest.raises(ValueError, match="parallel to Z"):
        RigidFrame.align_z(
            [0.0, 0.0, 1.0],
            np.zeros(3),
            yaw_direction=[0.0, 0.0, 1.0],
            yaw_to="x",
            yaw_kind="plane",
        )


def test_yaw_keeps_axis_on_z_when_axis_was_x():
    origin = np.array([1.0, 2.0, 3.0])
    frame = RigidFrame.align_z(
        [1.0, 0.0, 0.0],
        origin,
        yaw_direction=[0.0, 1.0, 0.0],
        yaw_to="y",
    )
    assert np.allclose(frame.apply_direction([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0])
    d = frame.apply_direction([0.0, 1.0, 0.0])
    assert abs(d[0]) < 1e-12
    assert d[1] == pytest.approx(1.0)
    assert abs(d[2]) < 1e-12


def test_plane_incidence_preserved():
    plane = Plane(np.array([1.0, 0.0, 0.0]), -5.0)  # x = 5
    origin = np.array([5.0, 1.0, 2.0])
    frame = RigidFrame.align_z([1.0, 0.0, 0.0], origin)
    pts = np.array([[5.0, 0.0, 0.0], [5.0, 3.0, -1.0], [5.0, -2.0, 8.0]])
    assert np.allclose(plane.signed_distances(pts), 0.0)
    plane2 = frame.apply_plane(plane)
    pts2 = frame.apply_points(pts)
    assert np.allclose(plane2.signed_distances(pts2), 0.0, atol=1e-12)


def test_line_through_origin_becomes_z_axis():
    origin = np.array([1.0, 2.0, 3.0])
    line = Line(origin, np.array([2.0, 0.0, 0.0]))
    frame = RigidFrame.align_z(line.direction, origin)
    line2 = frame.apply_line(line)
    assert np.allclose(np.abs(line2.direction), [0.0, 0.0, 1.0])
    # A point on the original line maps onto the z-axis.
    p = frame.apply_points(origin + 7.0 * line.direction)
    assert abs(p[0]) < 1e-12
    assert abs(p[1]) < 1e-12


def test_aligned_axis_lines_match_view_triad():
    origin = np.array([10.0, 20.0, 30.0])
    frame = RigidFrame.align_z([0.0, 0.0, 1.0], origin)
    x = aligned_axis_line(frame, "aligned.x")
    y = aligned_axis_line(frame, "aligned.y")
    z = aligned_axis_line(frame, "aligned.z")
    assert np.allclose(x.point, origin)
    assert np.allclose(x.direction, [1.0, 0.0, 0.0])
    assert np.allclose(y.direction, [0.0, 1.0, 0.0])
    assert np.allclose(z.direction, [0.0, 0.0, 1.0])
    assert np.allclose(frame.apply_direction(x.direction), [1.0, 0.0, 0.0])
    assert np.allclose(frame.apply_direction(y.direction), [0.0, 1.0, 0.0])
    assert np.allclose(frame.apply_direction(z.direction), [0.0, 0.0, 1.0])


def test_rotated_axes_stay_positive():
    """Aligned axis lines keep view positive after rotation."""
    frame = RigidFrame.align_z([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    x = aligned_axis_line(frame, "aligned.x")
    y = aligned_axis_line(frame, "aligned.y")
    z = aligned_axis_line(frame, "aligned.z")
    assert np.allclose(frame.apply_direction(x.direction), [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(frame.apply_direction(y.direction), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(frame.apply_direction(z.direction), [0.0, 0.0, 1.0], atol=1e-12)


@pytest.fixture
def translated_frame():
    origin = np.array([10.0, 20.0, 30.0])
    return origin, RigidFrame.align_z([0.0, 0.0, 1.0], origin)


def test_triad_starts_at_aligned_origin(translated_frame):
    """Aligned origin is the view triads origin."""
    origin, frame = translated_frame
    assert np.allclose(aligned_origin_point(frame), origin)


@pytest.mark.parametrize(("face", "normal"), [
    ("aligned.xy", [0.0, 0.0, 1.0]),
    ("aligned.yz", [1.0, 0.0, 0.0]),
    ("aligned.zx", [0.0, 1.0, 0.0]),
])
def test_aligned_plane_crosses_triad(translated_frame, face, normal):
    """Aligned plane passes through the triad."""
    origin, frame = translated_frame
    plane = aligned_plane(frame, face)
    assert np.allclose(plane.normal, normal)
    assert abs(plane.signed_distances(origin.reshape(1, 3))[0]) < 1e-12
    assert np.allclose(frame.apply_direction(plane.normal), normal)


def test_transforms_plane_dictionary():
    frame = RigidFrame.align_z([0, 0, 1], [0, 0, 3])
    record = {"normal": [0, 0, 1], "d": -5.0, "provenance": "measured"}
    assert transform_record("plane", record, frame) == {
        "normal": [0, 0, 1], "d": -2.0, "provenance": "measured",
    }


def test_rejects_plane_dictionary_without_normal_and_offset():
    frame = RigidFrame.align_z([0, 0, 1], [0, 0, 3])
    with pytest.raises(ValueError, match="plane dictionary needs normal and d"):
        transform_record("plane", {"abcd": [0, 0, 1, -5.0]}, frame)


def test_transforms_segment_endpoints():
    """Transform record rewrites segment ends."""
    origin = np.array([1.0, 2.0, 3.0])
    frame = RigidFrame.align_z([0.0, 0.0, 1.0], origin)
    rec = transform_record(
        "point",
        {
            "xyz": origin.tolist(),
            "ends": [(origin + [0, 0, -4]).tolist(), (origin + [0, 0, 4]).tolist()],
            "through": origin.tolist(),
            "provenance": "constructed",
        },
        frame,
    )
    assert np.allclose(rec["xyz"], [0.0, 0.0, 0.0])
    assert np.allclose(rec["through"], [0.0, 0.0, 0.0])
    assert np.allclose(rec["ends"], [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]])
    assert rec["provenance"] == "constructed"
