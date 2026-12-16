"""Overlap comparisons keep distinct cells separate throughout plane selection."""

import numpy as np
import pytest

from cloudet.core.local_planes import local_planes
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.register.constants import OVERLAP_CELL_MM
from cloudet.register.cylinder_surface import _radial_surface
from cloudet.register.overlap_analysis import OverlapCheckOptions, check_overlap_points
from cloudet.register.overlap_faces import FacesFound, OverlapFace, _make_grid, cell_planes, overlap_faces
from cloudet.register.overlap_residuals import OverlapResidual
from cloudet.surfaces.face_sampling import local_normals_exact, local_normals_ok_dense


def _patch(cell, *, width=1., noise=0.):
    yz = np.array(np.meshgrid(np.linspace(.1, .9, 5), np.linspace(.1, .9, 5))).reshape(2, -1).T
    return np.c_[.5 + np.tile([-noise, noise], len(yz)), np.repeat(yz, 2, axis=0)] + np.asarray(cell) * width


@pytest.fixture
def once_colliding_cells():
    return _patch((0, 1, 0)), _patch((0, 0, 1_000_003))


def test_overlap_normal_support_and_blocks_use_exact_voxel_matches(once_colliding_cells):
    first, second = once_colliding_cells
    points = np.concatenate([first, second])
    groups, centres, _, planar = local_planes(points, 1., 8, .01)
    assert groups.index.coordinates.tolist() == [[0, 0, 1_000_003], [0, 1, 0]]
    assert planar.tolist() == [True, True]
    np.testing.assert_allclose(centres, [second.mean(axis=0), first.mean(axis=0)], rtol=0, atol=1e-9)
    pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {"a": np.eye(4), "b": np.eye(4)}, frozenset({"a", "b"}))
    options = OverlapCheckOptions(block_mm=1., local_mm=1., min_points=8, min_local_points=8,
                                  max_rms_mm=.01, min_local_planes=1)
    decoy = second + [.025, 0., 0.]
    assert not check_overlap_points("a", "b", first, decoy, pose, options=options).cells
    assert not check_overlap_points("a", "b", first[:0], decoy, pose, options=options).cells
    displaced = np.concatenate([first + [.040, 0., 0.], decoy])
    report = check_overlap_points("a", "b", points, displaced, pose, options=options)
    assert [cell.n_b for cell in report.cells] == [50, 50]
    assert [cell.median_um for cell in report.cells] == pytest.approx([25., 40.])


def test_icp_grid_and_face_growth_do_not_join_colliding_cells(once_colliding_cells):
    first, second = once_colliding_cells
    points = np.concatenate([first, second])
    grid = _make_grid(points, first, second, np.eye(4), 1., 10.)
    assert len(grid.index) == 2
    assert not grid.planar.any()

    found = overlap_faces(points, points, np.eye(4), cell_mm=1.)

    assert [face.n_points for face in found.faces] == [50, 50]
    assert all(face.kind == "plane" for face in found.faces)
    assert len(set(found.labels[:50])) == len(set(found.labels[50:])) == 1
    assert found.labels[0] != found.labels[50]


def test_cylinder_planes_keep_membership_of_each_cell(once_colliding_cells):
    first, _ = once_colliding_cells
    rough = _patch((0, 0, 1_000_003), noise=.08)
    points = np.concatenate([first, rough])

    groups, _, _, rms, counts = cell_planes(points, 1.)
    assert counts.tolist() == [50, 50]
    assert groups.membership.tolist() == [1] * 50 + [0] * 50
    assert rms.tolist() == pytest.approx([.08, 0.])
    radial = _radial_surface(points, np.array([-5., 0., 0.]), np.array([0., 0., 1.]),
                             cell_mm=1., max_deg=20., max_rms_mm=.03)
    assert radial.tolist() == [True] * 50 + [False] * 50


def test_overlap_residual_excludes_a_colliding_cell_inside_the_crop():
    first = _patch((0, 1, 0), width=OVERLAP_CELL_MM)
    last = _patch((0, -1, 1_000_004), width=OVERLAP_CELL_MM)
    decoy = _patch((0, 0, 1_000_003), width=OVERLAP_CELL_MM) + [.055, 0., 0.]
    support = np.concatenate([first, last])
    found = FacesFound([OverlapFace((1., 0., 0.), len(support), tuple(support.mean(axis=0)))], len(support),
                       support, np.zeros(len(support), dtype=int))
    accepted = first + [.025, 0, 0]

    residual = OverlapResidual(np.concatenate([decoy, accepted]), support, np.eye(4), found, 0)

    np.testing.assert_array_equal(residual.source_points, accepted)
    assert residual.median_um(np.eye(4)) == pytest.approx(25.)


def test_dense_face_grid_carries_custom_options_to_sparse_lookup_when_box_overflows():
    far = (1 << 22) - 3  # The padded box would have 2**66 cells.
    first = _patch((0, 0, 0), width=2.)
    second = _patch((far, far, far), width=2., noise=.08)
    points = np.concatenate([first, second])
    normal = np.array([1., 0., 0.])
    options = {"local_mm": 2., "min_points": 40, "max_rms_mm": .01}
    expected = [True] * 50 + [False] * 50

    assert local_normals_exact(points, normal, 10., **options).tolist() == expected
    assert local_normals_ok_dense(points, normal, 10., **options).tolist() == expected
    assert not local_normals_ok_dense(points, normal, 10., **{**options, "min_points": 51}).any()
