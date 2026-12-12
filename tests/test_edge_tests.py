"""The leave-one-out test of ICP edges: quick at Adjust (Baarda's
group test of the edge's 6 numbers), exact at Check (the edge left out, adjusted again)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.register.adjust import AdjustOptions, adjust
from cloudet.register.adjust import PairEdge
from support import edge_prediction_test
from cloudet.core.se3 import translate
from photo_network_testbed import photo_observations
from reference_testbed import observation_case


def _exact(scans, markers, edges, k, *, photogrammetry, options=AdjustOptions()):
    b = adjust(scans, markers, edges[:k] + edges[k + 1:], photogrammetry=photogrammetry, options=options)
    ws = b.classes["edges"].weight_scale if "edges" in b.classes else 1.0
    return edge_prediction_test(b, edges[k], ws)


def test_without_variance_components_the_exact_test_is_the_quick_one():
    """Leaving the edge out and predicting it equals Baarda's test with every weight kept (linear
    case): the prediction's Jacobian and covariance are right, in the edge's own frame."""
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    full = adjust(scans, markers, edges, photogrammetry=photo, options=AdjustOptions(variance_components=False))
    for k, e in enumerate(full.edges):
        assert e.test is not None and e.test.dof == 6
        t = _exact(scans, markers, edges, k, photogrammetry=photo)
        assert t.dof == 6 and t.chi2 == pytest.approx(e.test.chi2, rel=2e-3, abs=1e-3), (e.source, e.target)


def test_an_edge_off_by_a_millimetre_is_strongly_suspect_and_the_reference_changes_nothing():
    scans, markers, names, xyz, edges = observation_case()
    photo = photo_observations(names, xyz, fixed_scale=True)
    bad = list(edges)
    bad[1] = PairEdge(bad[1].source, bad[1].target, translate([0.0, 1.0, 0.0]) @ bad[1].transform,
                      bad[1].information, information_origin=bad[1].information_origin)
    by_scan = adjust(scans, markers, bad, photogrammetry=photo)
    assert by_scan.edges[1].test.level == "strong" and by_scan.edges[0].test.level != "strong"
    exact = [_exact(scans, markers, bad, k, photogrammetry=photo) for k in range(2)]
    assert exact[1].level == "strong" and exact[0].level != "strong"
    by_photo = adjust(scans, markers, bad, photogrammetry=photo, options=AdjustOptions(photogrammetry_datum=True))
    for e1, e2 in zip(by_scan.edges, by_photo.edges):
        assert e2.test.chi2 == pytest.approx(e1.test.chi2, rel=1e-3)
    for k in range(2):
        t = _exact(scans, markers, bad, k, photogrammetry=photo, options=AdjustOptions(photogrammetry_datum=True))
        assert t.chi2 == pytest.approx(exact[k].chi2, rel=1e-3)


def test_a_direction_the_edge_does_not_observe_is_not_tested():
    """An edge that sees nothing along one direction: a gap there does not count (dof 5)."""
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
