"""A pick holding points of something else is flagged (D85), with or without a photogrammetry plane."""

from __future__ import annotations

import numpy as np

from cloudet.registration.pick_check import pick_check


def _face(rng, edge_mm=0.0, edge_rows=1):
    """A face 340 × 120 mm (z = 0, noise 0.1 mm); its lowest 20 mm row ``edge_mm`` off (as B1_L's edge)."""
    X = np.c_[rng.uniform(-170, 170, 40_000), rng.uniform(-60, 60, 40_000), rng.normal(0, 0.1, 40_000)]
    X[X[:, 1] < -60 + 20 * edge_rows, 2] += edge_mm
    return X


def test_an_edge_row_off_the_face_is_flagged_and_a_clean_face_is_not():
    rng = np.random.default_rng(1)
    clean, edge = _face(rng), _face(rng, edge_mm=-1.2)
    plane = (np.array([0, 0, 1.0]), np.zeros(3))
    assert not pick_check(clean)["warn"] and not pick_check(clean, plane=plane)["warn"]
    own, ph = pick_check(edge), pick_check(edge, plane=plane)
    assert own["warn"] and own["method"] == "own plane" and "edge row" in own["why"]
    assert ph["warn"] and ph["method"] == "photogrammetry" and ph["share"] > 0.1
    assert not pick_check(_face(rng, edge_mm=-0.2))["warn"]  # 0.2 mm: within the face
