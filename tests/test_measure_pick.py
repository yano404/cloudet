"""M: a pick joined to a face's (measure_pick.merged_member)."""

from __future__ import annotations

import numpy as np

from cloudet.registration.measure_pick import PickMember, fit_member_plane, merged_member


def test_two_picks_of_one_scan_join_their_points_and_fit_again():
    rng = np.random.default_rng(1)
    idx = np.arange(1000, 3000)
    pts = np.c_[rng.uniform(0, 400, (2000, 2)), rng.normal(0, 0.02, 2000)] + [0, 0, 5.0]
    pts[:, 2] += 1e-3 * pts[:, 0]  # tilted 1 mrad: the joined plane sees both halves
    a = PickMember("s", idx[:1200], fit_member_plane(pts[:1200], [0, 0, -1.0]), pts[:1200])
    b = PickMember("s", idx[800:], fit_member_plane(pts[800:], [0, 0, 1.0]), pts[800:])  # overlaps a by 400
    m = merged_member(a, b)
    assert np.array_equal(m.indices, idx) and np.allclose(m.points, pts)  # each vertex once, its own point
    n = np.asarray(m.plane["normal"])
    assert n[2] < 0  # on the side of the first's normal
    assert abs(abs(n[0]) - 1e-3) < 2e-4 and m.plane["n_points"] > 1900
    assert merged_member(None, b) is b and merged_member(a, None) is a
