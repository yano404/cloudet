"""The leave-one-out test of ICP edges: quick at Adjust (Baarda's
group test of the edge's 6 numbers), exact at Check (the edge left out, adjusted again)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.register.adjust import AdjustOptions, adjust
from cloudet.register.adjust import PairEdge
from cloudet.register.adjustment_observations import EdgeObservation
from cloudet.register.adjustment_types import SolverState
from tests.support.project_records import edge_prediction_test
from cloudet.core.se3 import translate
from tests.support.photo_network_testbed import photo_observations
from tests.support.reference_testbed import observation_case


def test_shared_pose_columns_cancel_in_linearization_and_prediction():
    origin = np.array([40., -20., 15.])
    information = np.diag([5., 4., 0., 3., 2., 1.])
    edge = EdgeObservation(PairEdge("source", "target", translate([1., 2., 3.]), information,
                                    information_origin=(30., 50., -20.)))
    edge.start(origin, 0)
    poses = {"source": np.eye(4), "target": np.eye(4)}
    weights = {"edges": 2.5}
    fixed = SolverState(origin, poses, {}, {}, {}, weights)
    shared = SolverState(origin, poses, {}, {"source": 0, "target": 0}, {}, weights, Ninv=np.eye(6))
    fixed_linear, shared_linear = edge.linearize(fixed), edge.linearize(shared)
    assert fixed_linear.cols == shared_linear.cols == []
    np.testing.assert_array_equal(shared_linear.r, fixed_linear.r)
    np.testing.assert_array_equal(shared_linear.W, fixed_linear.W)
    fixed_test = edge.prediction_test(fixed, weights["edges"])
    shared_test = edge.prediction_test(shared, weights["edges"])
    assert fixed_test is not None and fixed_test.dof == 5
    assert shared_test == fixed_test


def _exact(scans, markers, edges, k, *, photogrammetry, options=AdjustOptions()):
    b = adjust(scans, markers, edges[:k] + edges[k + 1:], photogrammetry=photogrammetry, options=options)
    ws = b.classes["edges"].weight_scale if "edges" in b.classes else 1.0
    return edge_prediction_test(b, edges[k], ws)


def test_exact_matches_quick_without_vce():
    """Leaving the edge out and predicting it equals Baarda's test with every weight kept (linear
    case): the prediction's Jacobian and covariance are right, in the edge's own frame.

    Without variance components the exact test is the quick one.
    """
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    full = adjust(scans, markers, edges, photogrammetry=photo, options=AdjustOptions(variance_components=False))
    for k, e in enumerate(full.edges):
        assert e.test is not None and e.test.dof == 6
        t = _exact(scans, markers, edges, k, photogrammetry=photo)
        assert t.dof == 6 and t.chi2 == pytest.approx(e.test.chi2, rel=2e-3, abs=1e-3), (e.source, e.target)


@pytest.fixture
def observations_with_a_shifted_edge():
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    bad = list(edges)
    edge = bad[1]
    bad[1] = PairEdge(edge.source, edge.target, translate([0.0, 1.0, 0.0]) @ edge.transform,
                      edge.information, information_origin=edge.information_origin)
    return scans, markers, bad, photo


def test_shifted_edge_is_strongly_suspect(observations_with_a_shifted_edge):
    """The shifted edge is strongly suspect."""
    scans, markers, edges, photo = observations_with_a_shifted_edge
    fit = adjust(scans, markers, edges, photogrammetry=photo)
    assert fit.edges[1].test.level == "strong" and fit.edges[0].test.level != "strong"
    exact = [_exact(scans, markers, edges, index, photogrammetry=photo) for index in range(2)]
    assert exact[1].level == "strong" and exact[0].level != "strong"


def test_test_is_independent_of_datum(observations_with_a_shifted_edge):
    """Edge test statistics are independent of the datum."""
    scans, markers, edges, photo = observations_with_a_shifted_edge
    options = AdjustOptions(photogrammetry_datum=True)
    by_scan = adjust(scans, markers, edges, photogrammetry=photo)
    by_photo = adjust(scans, markers, edges, photogrammetry=photo, options=options)
    for before, after in zip(by_scan.edges, by_photo.edges):
        assert after.test.chi2 == pytest.approx(before.test.chi2, rel=1e-3)
    for index in range(2):
        before = _exact(scans, markers, edges, index, photogrammetry=photo)
        after = _exact(scans, markers, edges, index, photogrammetry=photo, options=options)
        assert after.chi2 == pytest.approx(before.chi2, rel=1e-3)


def test_ignores_unobserved_directions():
    """An edge that sees nothing along one direction: a gap there does not count (dof 5).

    A direction the edge does not observe is not tested.
    """
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    e = edges[0]
    H = np.array(e.information)
    p = np.asarray(e.information_origin)
    # no information along the translation x: zero its row and column (at the information origin)
    H[3, :] = H[:, 3] = 0.0
    blind = PairEdge(e.source, e.target, translate([5.0, 0.0, 0.0]) @ e.transform, H, information_origin=tuple(p))
    b = adjust(scans, markers, edges[1:], photogrammetry=photo)
    t = edge_prediction_test(b, blind, 1.0)
    assert t.dof == 5 and t.level == "ok"
