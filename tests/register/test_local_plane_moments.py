"""Plane fits depend on the nearby points and their relative coordinates."""

import numpy as np
import pytest

from cloudet.core.local_planes import local_planes
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.register.overlap_analysis import OverlapCheckOptions, check_overlap_points
from cloudet.register.overlap_faces import cell_planes
from cloudet.surfaces.face_sampling import local_normals_ok_dense


def _cell_points(noise, tilt=.025):
    xy = np.array(np.meshgrid(np.linspace(.25, 4.25, 5), np.linspace(.25, 4.25, 5))).reshape(2, -1).T
    return np.c_[np.repeat(xy, 2, axis=0), 4.125 + tilt * np.repeat(xy[:, 1], 2) + np.tile([-noise, noise], len(xy))]


def _fit_points_directly(points):
    origin = points[0]
    local = points - origin
    mean = local.mean(axis=0)
    _, singular_values, vectors = np.linalg.svd(local - mean, full_matrices=False)
    return origin + mean, vectors[-1], singular_values[-1] / np.sqrt(len(points))


@pytest.mark.parametrize("offset", [0., 10_000_000., -10_000_000.])
def test_single_and_neighbouring_cell_moments_match_direct_fits(offset):
    points = np.concatenate([_cell_points(noise) + [x, 0, 0]
                             for x, noise in ((0, .060), (10, .086), (20, .120), (250_000, 0))]) + offset
    coordinates = np.floor(points / 10.).astype(int)
    cell_rows = np.unique(coordinates, axis=0)
    target_normal = np.array([0., 0., 1.])
    threshold, min_points = .075, 8
    centers_tolerance = 2 * np.spacing(max(10., abs(offset) + 250_000.))

    cells, centers, normals, rms, counts = cell_planes(points, 10.)
    neighbourhoods, nearby_centers, nearby_normals, planar = local_planes(points, 10., min_points, threshold)
    assert len(cells.index) == len(neighbourhoods.index) == len(cell_rows)
    selected_by_cell = []
    for index, cell in enumerate(cell_rows):
        inside = np.all(coordinates == cell, axis=1)
        cell_points = points[inside]
        center, normal, roughness = _fit_points_directly(cell_points)
        np.testing.assert_allclose(centers[index], center, rtol=0, atol=centers_tolerance)
        assert abs(normals[index] @ normal) == pytest.approx(1., abs=1e-12)
        # The eigenproblem resolves variances to roundoff on the scale of the cell scatter.
        variance_roundoff = np.finfo(float).eps * np.sum(np.ptp(cell_points, axis=0) ** 2)
        assert rms[index] ** 2 == pytest.approx(roughness ** 2, rel=0, abs=variance_roundoff)
        assert counts[index] == inside.sum()

        nearby = np.all(np.abs(coordinates - cell) <= 1, axis=1)
        center, normal, roughness = _fit_points_directly(points[nearby])
        np.testing.assert_allclose(nearby_centers[index], center, rtol=0, atol=centers_tolerance)
        assert abs(nearby_normals[index] @ normal) == pytest.approx(1., abs=1e-12)
        selected_by_cell.append(nearby.sum() >= min_points and roughness <= threshold)

    assert list(planar) == selected_by_cell == [True, False, False, True]
    dense = local_normals_ok_dense(points, target_normal, 10., local_mm=10., min_points=min_points, max_rms_mm=threshold)
    np.testing.assert_array_equal(dense, np.repeat(planar, 50))


@pytest.mark.parametrize("offset", [0., 10_000_000., -10_000_000.])
@pytest.mark.parametrize("noise,expected", [(.05, 1), (.11, 0)])
def test_register_overlap_classifies_the_same_cells_after_translation(offset, noise, expected):
    reference = _cell_points(noise, tilt=0.) + offset
    moving = reference + [0., 0., .025]
    pose = PoseCovariance(np.zeros((0, 0)), np.full(3, offset), {}, {"a": np.eye(4), "b": np.eye(4)}, {"a", "b"})
    options = OverlapCheckOptions(min_points=8, min_local_points=8, max_rms_mm=.075, min_local_planes=1)

    result = check_overlap_points("a", "b", reference, moving, pose, options=options)

    assert result.summary["n_cells"] == expected
    if expected:
        cell, = result.cells
        assert cell.median_um == pytest.approx(25., abs=1e-5)
        np.testing.assert_allclose(cell.normal, [0., 0., 1.], rtol=0, atol=1e-12)
