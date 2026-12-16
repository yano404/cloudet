"""Point-distance selection preserves near points, source IDs and ties across chunks."""

import numpy as np

from cloudet.core import point_distances


def test_distances_use_relative_coordinates_and_preserve_candidate_order(monkeypatch):
    monkeypatch.setattr(point_distances, "_DISTANCE_CHUNK", 2)
    centre = np.array([83886080., -83886080., 83886080.])
    points = centre + [[1., 0., 0.], [-1., 0., 0.], [2., 0., 0.], [0., 2., 0.]]
    candidates = np.array([2, 1, 3, 0], dtype=np.int32)

    assert point_distances.nearest_point_index(points, centre) == 0
    assert point_distances.nearest_point_index(points, centre, candidates) == 1
    assert point_distances.points_within_radius(points, centre, 1., candidates).tolist() == [1, 0]
    assert point_distances.points_within_radius(points, points[0], 0.).tolist() == [0]


def test_nearest_point_survives_underflow_and_overflow(monkeypatch):
    monkeypatch.setattr(point_distances, "_DISTANCE_CHUNK", 2)
    tiny = np.array([[2e-200, 0., 0.], [1e-200, 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    assert point_distances.nearest_point_index(tiny[:2], np.zeros(3)) == 1
    assert point_distances.nearest_point_index(tiny, np.zeros(3)) == 2
    assert point_distances.points_within_radius(tiny, np.zeros(3), 1e-200).tolist() == [1, 2, 3]
    huge = np.array([[1e308, 1e308, 0.], [1e308, 0., 0.], [-1e308, 0., 0.]])
    assert point_distances.nearest_point_index(huge[:2], np.zeros(3)) == 1
    assert point_distances.nearest_point_index(huge, np.array([-1e308, 0., 0.])) == 2
