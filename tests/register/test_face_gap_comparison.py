from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from cloudet.core.constants import GAUSSIAN_MAD_SCALE, MICROMETRES_PER_MILLIMETRE
from cloudet.core.picking import PickParams
from cloudet.core.pose_uncertainty import PoseCovariance, scan_block
from cloudet.core.surface_sections import bin_medians_dense
from cloudet.register.face_comparison import GapGrid, GapUncertainty, gap_summary
from cloudet.register.face_descriptions import words
from cloudet.register.face_plot import legend_rows
from cloudet.register.review_presentation import legend_entries
from cloudet.register.face_sections import face_gap_section
from cloudet.surfaces.face_sampling import local_normals_exact, local_normals_ok_dense, pick_face
from tests.support.face_gap_testbed import DOWN, NORTH, compare_to_reference, compare_two_scans, sample_plane, scene


def test_reference_uses_expected_axes(scene):
    """Reference face uses the expected axes."""
    _, _, face = scene
    assert face.n == pytest.approx([0, 0, 1], abs=1e-4) and face.u == pytest.approx([1, 0, 0], abs=1e-4)
    assert face.n_points > 150_000 and len(face.bins_i) > 3000


def test_top_view_keeps_horizontal_bins():
    coordinates = np.linspace(-120., 120., 241)
    points = np.stack(np.meshgrid(coordinates, coordinates), axis=-1).reshape(-1, 2)
    surface = np.column_stack((points, np.zeros(len(points))))
    face = pick_face(surface, np.arange(len(surface)), [0, 0, 0], DOWN, [0, 0, 1], PickParams(), scan="S")
    assert np.all(np.isfinite(face.uvh)) and len(face.bins_i) > 1


def test_parallel_surfaces_have_uniform_gap(scene):
    """Parallel faces report the uniform gap."""
    S, s, face = scene
    par = compare_to_reference(face, S, s["par"], "par")
    assert par.summary["median_um"] == pytest.approx(400.0, abs=3.0) and par.summary["words"] == "in front (nearer)"
    assert par.summary["spread_um"] < 10.0


def test_tilt_uses_expected_axis(scene):
    """Face tilt is reported about the expected axis."""
    S, s, face = scene
    tilt = compare_to_reference(face, S, s["tilt"], "tilt")
    assert tilt.summary["tilt_v_urad"] == pytest.approx(200.0, abs=5.0) and abs(tilt.summary["tilt_u_urad"]) < 5.0


def test_section_shows_step(scene):
    """Section shows the step between plateaus."""
    S, s, face = scene
    step = compare_to_reference(face, S, s["step"], "step")
    sec = face_gap_section(face, [step], along="u", at_mm=0.0)
    gs, gm = sec.smooth["step"]
    assert np.nanmedian(gm[gs < 40]) == pytest.approx(0.0, abs=5.0)
    assert np.nanmedian(gm[gs > 60]) == pytest.approx(400.0, abs=5.0)


@pytest.fixture(scope="module")
def compared_bump():
    rng = np.random.default_rng(16)
    S = sample_plane(rng, 200_000)
    bump = (S[:, 0] > 40) & (S[:, 0] < 80)
    S[bump, 2] += 0.15
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    s_gap, ref = compare_two_scans(face, S, S + [0, 0, 0.3], "s")
    return face, s_gap, ref


def test_section_keeps_local_bump(compared_bump):
    """Section keeps the scans own surface bump."""
    face, _, ref = compared_bump
    sec = face_gap_section(face, [ref], along="u", at_mm=0.0, band_mm=2.0)
    gs, gm = sec.smooth["S"]
    on, off = gm[(gs > 50) & (gs < 70)], gm[((gs > 20) & (gs < 35)) | ((gs > 85) & (gs < 100))]  # both sides
    assert np.nanmedian(on) - np.nanmedian(off) == pytest.approx(150.0, abs=10.0)


def test_gaps_are_reciprocal_between_scans(compared_bump):
    _, s_gap, ref = compared_bump
    assert s_gap.summary["median_um"] == pytest.approx(300.0, abs=5.0)
    assert ref.summary["median_um"] == pytest.approx(-300.0, abs=5.0)  # the same gap, seen from S


def test_legend_explains_the_displayed_gap(compared_bump):
    face, s_gap, ref = compared_bump
    rows = legend_rows(face, [ref, s_gap])
    assert rows[0][0] == "S" and "median of its gaps to the other scans" in rows[1][1] and "vs S +300 µm" in rows[1][1]
    entries, unseen = legend_entries(face, [ref, s_gap])
    assert unseen == [] and [entry.key for entry in entries] == ["S", "s"]
    m = s_gap.summary["median_um"]
    assert entries[1].short.startswith(f"{m:+.0f} µm in front · {s_gap.summary['n_bins']:,} bins")
    assert "vs S: +300 µm" in entries[1].detail and "minus the median of the other scans' heights" in entries[1].detail


@pytest.fixture(scope="module")
def gaps_from_opposite_views(scene):
    S, s, face = scene
    below = pick_face(S, np.arange(len(S)), [0, 0, 0], -DOWN, NORTH, PickParams(), scan="S")
    assert below.n == pytest.approx([0, 0, -1], abs=1e-4)
    return compare_to_reference(face, S, s["par"], "par"), compare_to_reference(below, S, s["par"], "par")


def test_camera_reverses_gap_sign(gaps_from_opposite_views):
    """Camera direction reverses the gap sign."""
    above, below = gaps_from_opposite_views
    assert below.summary["median_um"] == pytest.approx(-above.summary["median_um"], abs=1.0)


def test_gap_description_follows_camera(gaps_from_opposite_views):
    """Gap description follows the camera direction."""
    above, below = gaps_from_opposite_views
    assert above.summary["words"] != below.summary["words"] and below.summary["words"] == words(-1.0)


def test_adding_scan_keeps_existing_results(scene):
    """Adding a scan leaves the others as they are."""
    S, s, face = scene
    one = face_gap_section(face, [compare_to_reference(face, S, s["par"], "par")], along="u", at_mm=10.0)
    two = face_gap_section(face, [compare_to_reference(face, S, s["par"], "par"), compare_to_reference(face, S, s["tilt"], "tilt")], along="u", at_mm=10.0)
    for k in (0, 1):
        np.testing.assert_array_equal(one.points["par"][k], two.points["par"][k])
        np.testing.assert_array_equal(one.smooth["par"][k], two.smooth["par"][k])


@pytest.fixture(scope="module")
def clouds_near_and_away_from_the_face(scene):
    rng = np.random.default_rng(12)
    _, clouds, _ = scene
    wall = np.c_[rng.normal(0, 0.01, 150_000), rng.uniform(-150, 150, 150_000), rng.uniform(0, 100, 150_000)]
    # Use enough wall points to contribute to these bins without masking the reference face.
    return np.vstack([clouds["par"], wall[::10]]), sample_plane(rng, 1000, z=50.0)


def test_ignores_crossing_wall(scene, clouds_near_and_away_from_the_face):
    """Crossing wall does not enter the face gap."""
    S, _, face = scene
    crossing, _ = clouds_near_and_away_from_the_face
    g = compare_to_reference(face, S, crossing, "w")
    near = g.has & (np.abs((face.bins_i + 0.5) * face.bin_mm) < 10)
    assert near.any()
    assert np.all(np.abs(g.d[near] * 1e3 - 400.0) < 30.0)


def test_reports_scan_without_face_points(scene, clouds_near_and_away_from_the_face):
    """Scan without points on the face is reported."""
    S, _, face = scene
    _, away = clouds_near_and_away_from_the_face
    off = compare_to_reference(face, S, away, "off")
    assert off.summary["n_bins"] == 0 and off.summary["note"] == "this scan does not see this face"


def test_too_small_a_pick_is_refused():
    rng = np.random.default_rng(13)
    with pytest.raises(ValueError, match="could not extract a face"):
        pick_face(sample_plane(rng, 300), np.arange(300), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")


def test_gap_summary_preserves_single_precision_mad_scaling():
    heights = np.array([-3., 0., .17, .72, 2.2, np.nan], dtype=np.float32)
    bins = np.arange(heights.size)
    u, v, normal = np.eye(3)
    grid = GapGrid(bins, bins, 1., np.zeros(3), normal, u, v)
    summary = gap_summary(heights, grid, GapUncertainty(None, 0., 1.),
                          a="a", b="b", n_points_b=heights.size, include_tilt=False)

    supported = heights[:-1]
    median = float(np.median(supported))
    spread = GAUSSIAN_MAD_SCALE * float(np.median(np.abs(supported - median)))
    assert summary["median_um"] == median * MICROMETRES_PER_MILLIMETRE
    assert summary["spread_um"].hex() == (spread * MICROMETRES_PER_MILLIMETRE).hex()
    assert summary["n_bins"] == len(supported)


def _pose_ab():
    rng = np.random.default_rng(23)
    A = rng.normal(size=(12, 12)) * 1e-4
    return PoseCovariance(A @ A.T, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})


def test_tilt_sigma_matches_full_formula():
    """The tilt sigma is the full formula with memory linear in the bins."""
    pose = _pose_ab()
    rng = np.random.default_rng(24)
    i, j = np.meshgrid(np.arange(-15, 15), np.arange(-15, 15))
    i, j = i.ravel(), j.ravel()
    d = 1e-4 * i + 2e-5 * j  # an exact plane: the robust fit keeps every bin
    uncertainty = GapUncertainty(pose, surface_sigma_mm=0.05, block_mm=50.0)
    o, n, u, v = np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    s = gap_summary(d, GapGrid(i, j, 5.0, o, n, u, v), uncertainty, a="a", b="b", n_points_b=1)
    # the N × N form it replaces
    cu, cv = (i + 0.5) * 5.0, (j + 0.5) * 5.0
    X = np.c_[np.ones(len(d)), cu - cu.mean(), cv - cv.mean()]
    L = np.linalg.pinv(X)
    P3 = o + cu[:, None] * u + cv[:, None] * v
    J = np.array([np.r_[np.cross(p, n), n] for p in P3])
    Q = scan_block(pose, "a", "a") + scan_block(pose, "b", "b") - scan_block(pose, "a", "b") - scan_block(pose, "b", "a")
    Cd = J @ Q @ J.T
    cell = np.floor(np.c_[cu, cv] / 50.0).astype(int)
    same = np.all(cell[:, None, :] == cell[None, :, :], axis=2)
    for name, M in (("tilt_sigma_urad", Cd), ("tilt_sigma_with_surface_urad", Cd + 2 * 0.05 ** 2 * same)):
        want = np.sqrt(np.linalg.eigvalsh((L @ M @ L.T)[1:, 1:]).max()) * 1e6
        assert s[name] == pytest.approx(want, rel=1e-9)
    # 40 000 bins (a 1 m face): well under the 12.8 GB an N × N float64 would take
    i, j = np.meshgrid(np.arange(-100, 100), np.arange(-100, 100))
    i, j = i.ravel(), j.ravel()
    d = rng.normal(0, 0.05, len(i))
    tracemalloc.start()
    gap_summary(d, GapGrid(i, j, 5.0, o, n, u, v), uncertainty, a="a", b="b", n_points_b=1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 200e6


def test_dense_matches_sorted_sums():
    """The face's local normals and bin medians on a dense grid give exactly what the exact (sorted)
    versions give (a step, a wall and an edge in the points).

    The dense grid sums are the sorted ones.
    """
    rng = np.random.default_rng(34)
    flat = sample_plane(rng, 200_000, size=400.0)
    flat[flat[:, 0] > 60, 2] += 1.5  # a step
    wall = np.c_[rng.normal(0, 0.01, 30_000), rng.uniform(-200, 200, 30_000), rng.uniform(0, 40, 30_000)]
    pts = np.vstack([flat, wall, rng.uniform(-200, 200, (3_000, 3))]) + [812.3, -455.1, 1290.7]
    n = np.array([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(local_normals_ok_dense(pts, n, 10.0), local_normals_exact(pts, n, 10.0))
    i, j = np.floor(pts[:, 0] / 5.0).astype(np.int64), np.floor(pts[:, 1] / 5.0).astype(np.int64)
    keys, pos = np.unique(i * 2_000_003 + j, return_inverse=True)
    first = np.unique(pos.ravel(), return_index=True)[1]  # one point of each bin: its (i, j)
    bi, bj = i[first], j[first]
    np.testing.assert_array_equal(bin_medians_dense(pos.ravel(), pts[:, 2], len(keys), 10),
                                  _bin_medians(i, j, pts[:, 2], bi, bj, 10))


def _bin_medians(i: np.ndarray, j: np.ndarray, h: np.ndarray, bi: np.ndarray, bj: np.ndarray,
                 min_points: int) -> np.ndarray:
    """The medians by sorting the bin keys (written apart from cloudet's dense grid): per bin (bi, bj),
    the median of h over its points (nan with fewer than min_points)."""
    out = np.full(len(bi), np.nan)
    if not len(h):
        return out
    key = i.astype(np.int64) * 2_000_003 + j
    order = np.argsort(key, kind="stable")
    ks, hs = key[order], h[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    ukeys = ks[starts]
    want = bi.astype(np.int64) * 2_000_003 + bj
    pos = np.searchsorted(ukeys, want)
    for q, (p, w) in enumerate(zip(pos, want)):
        if p < len(ukeys) and ukeys[p] == w and ends[p] - starts[p] >= min_points:
            out[q] = float(np.median(hs[starts[p]:ends[p]]))
    return out
