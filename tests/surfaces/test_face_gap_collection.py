from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import write_ply_xyz
from cloudet.core.picking import PickParams
from cloudet.core.se3 import so3_exp
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.register.cylinder_surface import cylinder_review
from cloudet.register.face_comparison import spread_per_bin
from cloudet.register.face_gap import face_gap_project
from cloudet.register.review_presentation import legend_entries
from cloudet.surfaces import face_collection, face_crops
from cloudet.surfaces.face_collection import WORKERS, FaceSeed, ordered_scan_results
from cloudet.surfaces.face_consensus import CommonFace
from cloudet.surfaces.face_sampling import Region, band_points, datum_words, pick_face, scan_heights
from tests.support.face_gap_testbed import DOWN, NORTH, sample_half_plane, sample_plane, write_placed_clouds, scene


def test_consensus_uses_one_bin_order_for_normal_and_wide_scan_support():
    x, y = np.meshgrid(np.linspace(-8., 8., 40), np.linspace(-8., 8., 40))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    base = pick_face(points, np.arange(len(points)), np.zeros(3), DOWN, NORTH, PickParams(), scan="first",
                     cube_mm=3000.)
    second_points = np.vstack([base.uvh[:20], base.uvh[20:80] + [2. ** 34, 0., 0.]])
    region = Region("second", second_points, np.arange(len(second_points)), 0., 0., 0.)

    face = CommonFace(base, DOWN, NORTH).build({"second": region}, {})

    assert face.cube_mm == 3000.
    scans = {"first": face.uvh, "second": face.regions["second"].uvh}
    oracle = {name: set(map(tuple, np.floor(rows[:, :2] / face.bin_mm).astype(np.int64)))
              for name, rows in scans.items()}
    ordered = sorted(oracle["first"] | oracle["second"])
    assert list(zip(face.bins_i, face.bins_j)) == ordered
    assert max(abs(x) for cell in oracle["first"] for x in cell) < 2. ** 31
    assert max(abs(x) for cell in oracle["second"] for x in cell) > 2. ** 31
    assert oracle["first"] & oracle["second"]
    for name, rows in scans.items():
        expected = np.array([cell in oracle[name] for cell in ordered])
        np.testing.assert_array_equal(face.owners[name], expected)
        heights = scan_heights(face, rows, min_points=1)
        np.testing.assert_array_equal(np.isfinite(heights), expected)
        np.testing.assert_allclose(heights[expected], 0., rtol=0, atol=1e-15)


def test_pick_plane_preserves_gaps(tmp_path, monkeypatch):
    """P is the mean of the scans' own planes (each its pick, weighted by its bins); the scans' heights
    move with P but their gaps to each other do not: a parallel +400 µm scan stays 400 µm off another,
    a scan tilted 200 µrad tilts P by its share.

    P as the common plane keeps the gaps between scans.
    """

    rng = np.random.default_rng(51)
    tilt = sample_plane(rng, 150_000)
    tilt[:, 2] += 2e-4 * tilt[:, 1]
    write_placed_clouds(tmp_path, monkeypatch, {"ref": sample_plane(rng, 150_000), "par": sample_plane(rng, 150_000, z=0.4),
                                          "tilt": tilt})
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["par", "tilt"])
    assert set(face.datum) == {"ref", "par", "tilt"} and sum(face.datum_weights) == pytest.approx(1.0)
    assert "common plane of 3 scans" in datum_words(face)
    tilt_of_p = float(np.degrees(np.arccos(abs(face.n @ [0, 0, 1.0])))) * np.pi / 180 * 1e6
    assert tilt_of_p == pytest.approx(200.0 / 3, abs=10.0)  # one scan of three tilted 200 µrad
    assert gaps["par"].summary["pairs"]["ref"]["median_um"] == pytest.approx(400.0, abs=5.0)
    assert gaps["ref"].summary["pairs"]["par"]["median_um"] == pytest.approx(-400.0, abs=5.0)


def test_narrow_strip_barely_tilts_fit(tmp_path, monkeypatch):
    """Each scan's plane weighs as much as the bins its pick covers: a scan seeing a 15 mm strip of the face,
    tilted 2 mrad, tilts P far less than its plane.

    A scan seeing a narrow strip barely tilts the common plane.
    """
    rng = np.random.default_rng(52)
    strip = sample_plane(rng, 120_000)
    strip = strip[np.abs(strip[:, 1]) < 7.5]
    strip[:, 2] += 2e-3 * strip[:, 0]
    write_placed_clouds(tmp_path, monkeypatch, {"ref": sample_plane(rng, 200_000), "strip": strip})
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["strip"])
    w = dict(zip(face.datum, face.datum_weights))
    assert set(w) == {"ref", "strip"} and w["strip"] < 0.08
    assert float(np.arccos(abs(face.n @ [0, 0, 1.0]))) * 1e6 < 0.1 * 2000


def test_kept_points_are_frame_invariant(scene):
    """Turning everything (the points and the face) keeps the same points: the local-plane test's
    voxels run along the face, not the frame's axes (v2.3 C: the reference frame changes nothing).

    The points kept do not depend on the frame.
    """

    _S, _s, face = scene
    pts = sample_plane(np.random.default_rng(3), 150_000)
    pts[pts[:, 0] > 23.0, 2] += 2.0  # a 2 mm step: which 10 mm voxels straddle it (and fail) depends on the grid
    Q, t = so3_exp([0.5, -0.9, 0.3]), np.array([300.0, -40.0, 1200.0])
    turned = replace(face, seed=Q @ face.seed + t, origin=Q @ face.origin + t, n=Q @ face.n, u=Q @ face.u, v=Q @ face.v)
    a_uvh, a_idx = band_points(face, pts, np.arange(len(pts)))
    b_uvh, b_idx = band_points(turned, pts @ Q.T + t, np.arange(len(pts)))
    np.testing.assert_array_equal(np.sort(a_idx), np.sort(b_idx))


def test_two_scans_keep_pairwise_gap(tmp_path, monkeypatch):
    """Two scans on a face: each one's d is its height minus the other's, so it is the gap of before (the
    other scan against the picked one) with the sign of the scan it belongs to; the one-to-one gaps are the
    same numbers. A scan off the face (refused) adds nothing.

    With two scans d is the gap between them as before.
    """
    rng = np.random.default_rng(41)
    S = sample_half_plane(rng, 200_000, 50.0)
    other = sample_plane(rng, 200_000, z=0.1)
    other[:, 2] += 1e-4 * other[:, 0]  # and tilted 100 µrad about v
    write_placed_clouds(tmp_path, monkeypatch, {"ref": S, "wide": other, "off": sample_plane(rng, 100_000, z=5.0)})
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["wide", "off"])
    a, b = gaps["ref"], gaps["wide"]
    both = np.isfinite(a.h) & np.isfinite(b.h)
    np.testing.assert_allclose(b.d[both], (b.h - a.h)[both], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.d[both], -b.d[both], rtol=0, atol=1e-12)
    assert b.summary["median_um"] == pytest.approx(-a.summary["median_um"], abs=1e-6)
    # the gap of before: wide's points above ref's in ref's bins: 100 µm + 100 µrad × u over ref's half (u < 50)
    u = (face.bins_i[both] + 0.5) * face.bin_mm
    assert b.summary["median_um"] == pytest.approx(100.0 + 0.1 * float(np.median(u)), abs=3.0)
    assert b.summary["pairs"]["ref"]["median_um"] == pytest.approx(b.summary["median_um"], abs=1e-6)
    assert b.summary["sigma_um"] == pytest.approx(b.summary["pairs"]["ref"]["sigma_um"], rel=1e-9)
    assert "off" in info["refused"] and "off" not in face.owners


def test_another_scans_pick_widens_the_range(tmp_path, monkeypatch):
    """The picked scan sees the face to u = 50 mm, another all of it (+100 µm): the range is the union of
    both picks; each scan's heights cover its own pick; d is taken in the bins both have."""
    rng = np.random.default_rng(42)
    S = sample_half_plane(rng, 200_000, 50.0)
    other = sample_plane(rng, 200_000, z=0.1)
    write_placed_clouds(tmp_path, monkeypatch, {"ref": S, "wide": other})
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["wide"])
    own_s, own_w = face.owners["ref"], face.owners["wide"]
    assert own_w.sum() > 1.4 * own_s.sum() and (own_s | own_w).all()
    g, r = gaps["wide"], gaps["ref"]
    assert np.isfinite(g.h[~own_s]).sum() > 0.9 * (~own_s).sum() and np.isnan(r.h[~own_s]).all()
    assert g.summary["median_um"] == pytest.approx(100.0, abs=5.0) and g.summary["n_bins"] <= own_s.sum()
    assert g.summary["region"]["bins"] == int(own_w.sum()) and info["regions"]["wide"]["points"] == len(g.uvh)
    assert r.summary["region"]["bins"] == int(own_s.sum())


def test_off_plane_scans_are_excluded(tmp_path, monkeypatch):
    """Another scan whose surface at the pick is 4 mm from P, or whose plane crosses it at 15°, is not
    taken as the face: the range stays S's and the reason is given.

    A scan off the face or turned from it is not in the range.
    """
    rng = np.random.default_rng(43)
    S = sample_half_plane(rng, 200_000, 50.0)
    far = sample_plane(rng, 150_000, z=4.0)
    turned = sample_plane(rng, 150_000)
    turned[:, 2] = np.tan(np.radians(15.0)) * turned[:, 0]  # through the pick, 15° about v
    write_placed_clouds(tmp_path, monkeypatch, {"ref": S, "far": far, "turned": turned})
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["far", "turned"])
    assert list(face.owners) == ["ref"] and face.owners["ref"].all()
    assert "within 3 mm of P" in info["refused"]["far"] and "15.0°" in info["refused"]["turned"]
    assert gaps["turned"].summary["region_note"] == info["refused"]["turned"]
    assert "region" not in gaps["turned"].summary


def test_adjacent_patch_provides_no_seed(tmp_path, monkeypatch):
    """The seed is a point of the scan on S's pick (its range, within 3 mm of P): a scan seeing the same
    plane only beside S's pick (u from 80 mm, S to 50 mm) gets none, and its pick is not used.

    A scan seeing the face only beside s pick has no seed.
    """
    rng = np.random.default_rng(44)
    S = sample_half_plane(rng, 200_000, 50.0)
    beside = sample_plane(rng, 150_000)
    beside = beside[beside[:, 0] >= 80.0]
    write_placed_clouds(tmp_path, monkeypatch, {"ref": S, "beside": beside})
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["beside"])
    assert list(face.owners) == ["ref"] and face.owners["ref"].all()
    assert "none of its points lies on the picks of ref" in info["refused"]["beside"]


def test_choice_of_scan_is_invariant(tmp_path, monkeypatch):
    """Picking the same face on another scan's point gives the same range, P and every scan's d (every
    scan alike: the picked scan only seeds the picks).

    Which scan is picked changes nothing.
    """
    rng = np.random.default_rng(47)
    clouds = {"a": sample_plane(rng, 200_000), "b": sample_plane(rng, 200_000, z=0.2), "c": sample_half_plane(rng, 150_000, 60.0, z=-0.1)}
    write_placed_clouds(tmp_path, monkeypatch, clouds)
    fa, ga, _ = face_gap_project(tmp_path, FaceSeed("a", [3.0, -2.0, 0.0], DOWN, NORTH), ["b", "c"])
    fb, gb, _ = face_gap_project(tmp_path, FaceSeed("b", [4.0, -1.0, 0.2], DOWN, NORTH), ["a", "c"])
    assert set(fa.owners) == set(fb.owners) == {"a", "b", "c"}
    assert set(zip(fa.bins_i, fa.bins_j)) == set(zip(fb.bins_i, fb.bins_j))
    np.testing.assert_allclose(fa.n, fb.n, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fa.origin, fb.origin, rtol=0, atol=1e-6)
    ka = {(i, j): q for q, (i, j) in enumerate(zip(fa.bins_i, fa.bins_j))}
    order = [ka[(i, j)] for i, j in zip(fb.bins_i, fb.bins_j)]
    for s in "abc":
        np.testing.assert_allclose(ga[s].d[order], gb[s].d, rtol=0, atol=1e-6, equal_nan=True)
        assert ga[s].summary["median_um"] == pytest.approx(gb[s].summary["median_um"], abs=1e-3)


def test_off_scan_has_the_only_large_gap(tmp_path, monkeypatch):
    """Four scans on a face, one of them 300 µm off: its d is +300 µm, the others' stay near 0 (each scan
    against the median of the others), and the spread per bin shows the 300 µm.

    With one scan off only its d is large.
    """

    rng = np.random.default_rng(48)
    clouds = {"a": sample_plane(rng, 150_000), "b": sample_plane(rng, 150_000), "c": sample_plane(rng, 150_000),
              "d": sample_plane(rng, 150_000, z=0.3)}
    write_placed_clouds(tmp_path, monkeypatch, clouds)
    face, gaps, _ = face_gap_project(tmp_path, FaceSeed("a", [0, 0, 0], DOWN, NORTH), ["b", "c", "d"])
    assert gaps["d"].summary["median_um"] == pytest.approx(300.0, abs=5.0)
    for s in "abc":
        assert abs(gaps[s].summary["median_um"]) < 5.0, (s, gaps[s].summary["median_um"])
        assert gaps[s].summary["pairs"]["d"]["median_um"] == pytest.approx(-300.0, abs=5.0)
    assert gaps["d"].summary["times_sigma"] > 3.0 > max(gaps[s].summary["times_sigma"] for s in "abc")
    spread = spread_per_bin(gaps.values())
    assert np.nanmedian(spread) * 1e3 == pytest.approx(300.0, abs=10.0)


def _tilted(rng, n, x0, x1, z=0.0, noise=0.01):
    """Points of the plane h = 1e-3 x + 2e-3 y (+ z) over x in [x0, x1], y in ±150 mm."""
    xy = np.c_[rng.uniform(x0, x1, n), rng.uniform(-150, 150, n)]
    return np.c_[xy, z + 1e-3 * xy[:, 0] + 2e-3 * xy[:, 1] + rng.normal(0, noise, n)]


def test_common_plane_ignores_coverage(tmp_path, monkeypatch):
    """Scans on one tilted plane, each over another part of it: P is that plane (its normal and its place),
    every scan's own plane lies on it (tilts 0) and the weighted mean of the tilts is 0.

    P is the plane the scans lie on whatever part each sees.
    """
    rng = np.random.default_rng(61)
    write_placed_clouds(tmp_path, monkeypatch, {"a": _tilted(rng, 150_000, -150, 40), "b": _tilted(rng, 150_000, -40, 150),
                                          "c": _tilted(rng, 80_000, -100, 100)})
    face, gaps, _ = face_gap_project(tmp_path, FaceSeed("a", [0, 0, 0], DOWN, NORTH), ["b", "c"])
    true_n = np.array([-1e-3, -2e-3, 1.0]) / np.linalg.norm([-1e-3, -2e-3, 1.0])
    assert float(np.degrees(np.arccos(abs(face.n @ true_n)))) * np.pi / 180 * 1e6 < 20.0  # within 20 µrad
    assert abs(float((face.origin - [0, 0, 0]) @ true_n)) < 0.005  # on the plane (5 µm)
    for s in "abc":
        assert max(abs(t) for t in face.plane_tilts[s]) < 0.05, (s, face.plane_tilts[s])  # mrad
        assert abs(gaps[s].summary["median_um"]) < 5.0
    w = dict(zip(face.datum, face.datum_weights))
    for k in (0, 1):
        assert abs(sum(w[s] * face.plane_tilts[s][k] for s in w)) < 1e-9


def test_parallel_shifts_keep_plane_tilt(tmp_path, monkeypatch):
    """The same tilted plane in every scan, each shifted along it by its own offset: P keeps the planes'
    direction (the offsets move P, not turn it), whatever part each scan sees.

    Scans shifted parallel leave p turned as their plane.
    """
    rng = np.random.default_rng(62)
    write_placed_clouds(tmp_path, monkeypatch, {"a": _tilted(rng, 150_000, -150, 40, z=0.0),
                                          "b": _tilted(rng, 150_000, -40, 150, z=0.3),
                                          "c": _tilted(rng, 80_000, -100, 100, z=-0.2)})
    face, gaps, _ = face_gap_project(tmp_path, FaceSeed("a", [0, 0, 0], DOWN, NORTH), ["b", "c"])
    true_n = np.array([-1e-3, -2e-3, 1.0]) / np.linalg.norm([-1e-3, -2e-3, 1.0])
    assert float(np.arccos(min(1.0, abs(face.n @ true_n)))) * 1e6 < 20.0
    assert gaps["b"].summary["pairs"]["a"]["median_um"] == pytest.approx(300.0, abs=5.0)
    assert gaps["c"].summary["pairs"]["a"]["median_um"] == pytest.approx(-200.0, abs=5.0)

    rows, _ = legend_entries(face, gaps.values())
    assert all("Its own plane against P:" in e.detail and " mrad about u" in e.detail for e in rows)


def _strip(rng, n, u_lo, u_hi, z=0.0, noise=0.01):
    p = sample_plane(rng, n, size=400.0, noise=noise, z=z)
    return p[(p[:, 0] >= u_lo) & (p[:, 0] <= u_hi) & (np.abs(p[:, 1]) <= 150.0)]


def test_range_growth_is_pick_invariant(tmp_path, monkeypatch):
    """v2.7: A and C do not overlap, B overlaps both. Pressed on A, B or C, the face gathers the same scans
    (C joins through B's pick, A through B's), the same range and P, and the same d per scan; a patch at the
    same height beyond the range (100 mm off C's edge) never joins, however many rounds.

    The range grows with each scan so any scan pressed gives the same face.
    """
    rng = np.random.default_rng(71)
    clouds = {"A": _strip(rng, 600_000, -150, -20, z=0.0), "B": _strip(rng, 600_000, -60, 60, z=0.05),
              "C": _strip(rng, 600_000, 20, 150, z=0.10),
              "far": sample_plane(rng, 300_000, size=150.0, z=0.05) + [325.0, 0.0, 0.0]}
    write_placed_clouds(tmp_path, monkeypatch, clouds)
    got = {}
    for pressed, x in (("A", [-100.0, 0, 0]), ("B", [0.0, 0, 0]), ("C", [100.0, 0, 0])):
        others = [k for k in clouds if k != pressed]
        face, gaps, info = face_gap_project(tmp_path, FaceSeed(pressed, x, DOWN, NORTH), others)
        got[pressed] = (face, gaps, info)
        assert set(face.owners) == {"A", "B", "C"}, (pressed, info["refused"])
        assert "far" in info["refused"] and "far" not in face.owners
        assert info["rounds"] >= 2 if pressed != "B" else info["rounds"] >= 1
    keys = {k: set(zip((f.origin @ f.u + (f.bins_i + 0.5) * f.bin_mm).round(0),
                       (f.origin @ f.v + (f.bins_j + 0.5) * f.bin_mm).round(0))) for k, (f, _g, _i) in got.items()}
    f0 = got["B"][0]
    for k, (f, gaps, _i) in got.items():
        assert abs(float(f.n @ f0.n)) > 1 - 1e-10 and np.linalg.norm(f.origin - f0.origin) < 0.01, k
        assert len(keys[k] ^ keys["B"]) <= 0.01 * len(keys["B"]), (k, len(keys[k] ^ keys["B"]))
        for sid in "ABC":
            assert gaps[sid].summary["median_um"] == pytest.approx(got["B"][1][sid].summary["median_um"], abs=1.0), (k, sid)
    # the heights as built: over A's bins only B is there (50 µm higher): A's d is −50 µm; C's +50 µm
    assert got["B"][1]["A"].summary["median_um"] == pytest.approx(-50.0, abs=3.0)
    assert got["B"][1]["C"].summary["median_um"] == pytest.approx(50.0, abs=3.0)


def test_late_visible_scan_joins_the_fit(tmp_path, monkeypatch):
    """Review 7: the face reused (face=) with another scan shown: the earlier picks are taken in the pressed
    scan's frame, C joins through B, and the face is the one a fresh pick with all three gives.

    A scan checked after the pick joins as if it had been shown from the start.
    """
    rng = np.random.default_rng(72)
    clouds = {"A": _strip(rng, 600_000, -150, -20, z=0.0), "B": _strip(rng, 600_000, -60, 60, z=0.05),
              "C": _strip(rng, 600_000, 20, 150, z=0.10)}
    write_placed_clouds(tmp_path, monkeypatch, clouds)
    first, _g, _i = face_gap_project(tmp_path, FaceSeed("A", [-100.0, 0, 0], DOWN, NORTH), ["B"])
    assert set(first.owners) == {"A", "B"}
    again, gaps, info = face_gap_project(tmp_path, FaceSeed("A", [-100.0, 0, 0], DOWN, NORTH), ["B", "C"], previous=first)
    fresh, fgaps, _ = face_gap_project(tmp_path, FaceSeed("A", [-100.0, 0, 0], DOWN, NORTH), ["B", "C"])
    assert set(again.owners) == {"A", "B", "C"}
    assert np.linalg.norm(again.origin - fresh.origin) < 1e-6 and abs(float(again.n @ fresh.n)) > 1 - 1e-12
    for sid in "ABC":
        assert gaps[sid].summary["median_um"] == pytest.approx(fgaps[sid].summary["median_um"], abs=1e-6)


@pytest.mark.parametrize("changed_source", [False, True], ids=["same-source", "source-changed"])
def test_retried_scan_reads_its_original_slab_without_holding_other_crops(tmp_path, monkeypatch, changed_source):
    def patch(u_min, u_max, height):
        u, v = np.meshgrid(np.arange(u_min, u_max + .5, .5), np.arange(-40., 40.5, .5))
        return np.c_[u.ravel(), v.ravel(), np.full(u.size, height)]

    clouds = {"left": patch(-150, -20, 0.), "right": patch(20, 150, .1), "far": patch(220, 340, .15),
              "near1": patch(-150, -30, .05), "bridge": patch(-60, 60, .05),
              "near2": patch(-160, -25, .05), "near3": patch(-130, -20, .05)}
    write_placed_clouds(tmp_path, monkeypatch, clouds)
    lock = Lock()
    references, live_counts, calls = [], [], {}
    read_slab = face_crops.read_slab
    adopt = face_collection._adopt_regions

    def track_slab(path, scan, transform, geometry, **options):
        crop = read_slab(path, scan, transform, geometry, **options)
        with lock:
            references.append(ref(crop))
            live_counts.append(sum(reference() is not None for reference in references))
            calls.setdefault(scan, []).append((geometry, crop.index.tobytes()))
        return crop

    def track_adoption(*args):
        joined = adopt(*args)
        assert all(reference() is None for reference in references)
        if changed_source and len(calls["right"]) == 1:
            write_ply_xyz(tmp_path / "right.ply", clouds["right"][:-1])
        return joined

    monkeypatch.setattr(face_crops, "read_slab", track_slab)
    monkeypatch.setattr(face_collection, "_adopt_regions", track_adoption)
    seed = FaceSeed("left", [-100., 0., 0.], DOWN, NORTH)
    others = [name for name in clouds if name != seed.scan]
    transforms = {name: np.eye(4) for name in clouds}
    cache = face_crops.CropCache(exact_blocks=True, use_blocks=False)

    def collect():
        return face_collection.collect_face_regions(tmp_path, seed, others, transforms=transforms,
                                                    detection=PickParams(), cache=cache)

    if changed_source:
        with pytest.raises(CalculationRefused, match="right.ply: scan points changed"):
            collect()
        assert len(calls["right"]) == 2
        assert all(reference() is None for reference in references)
        return

    result = collect()
    assert list(result.examined) == others
    assert list(result.face.regions) == [scan for scan in others if scan != "far"]
    assert "far" in result.face.refused and len(calls["far"]) > 1
    assert len(calls["right"]) == 2
    assert "read right (round 2)" in result.timings
    for scan in ("right", "far"):
        first_geometry, first_rows = calls[scan][0]
        assert all(geometry is first_geometry and rows == first_rows for geometry, rows in calls[scan][1:])
    assert max(live_counts) <= WORKERS


@pytest.mark.parametrize("error_type", [InterruptedError, ValueError])
def test_ordered_scan_tasks_release_inputs_after_a_failure(error_type):
    release = Event()
    error = error_type("scan failed")
    references = []

    class Input:
        def process(self, scan):
            if scan == 0:
                raise error
            assert release.wait(5.)

    def prepare(scan):
        item = Input()
        references.append(ref(item))
        return lambda: item.process(scan)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        try:
            with pytest.raises(error_type) as caught:
                list(ordered_scan_results(pool, list(range(WORKERS + 2)), prepare))
            assert caught.value is error
            assert references[0]() is None
        finally:
            release.set()
    assert len(references) == WORKERS
    assert all(reference() is None for reference in references)


def test_cylinder_explains_sparse_bins(tmp_path):
    """Cylinder review explains insufficient bin support."""
    project = tmp_path
    point = np.array([5., 0., 0.])
    cylinder = SimpleNamespace(normal=[0., 0., 1.], axis_point=np.zeros(3), radius_mm=5., anchor=point)
    found = SimpleNamespace(faces=[cylinder], labels=np.array([0]), points=point[None, :])
    look = SimpleNamespace(source="source", target="target", found=found)
    save_scans(project, ScanSet([Scan(scan, f"{scan}.ply") for scan in ("source", "target")]))
    for scan in ("source", "target"):
        write_ply_xyz(project / f"{scan}.ply", np.array([[5000., 5000., 5000.]]))
    transforms = {scan: np.eye(4) for scan in ("source", "target")}

    with pytest.raises(ValueError, match="No cylinder bins contain enough points"):
        cylinder_review(project, look, cylinder, transforms)
