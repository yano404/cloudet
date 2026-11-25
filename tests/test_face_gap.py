"""One picked face and the shown scans' surfaces against it (design notes §8, computation)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.fit.picking import PickParams
from cloudet.registration.face_gap import CropCache, pick_face, read_crop, scan_gap, section, step_bins, words

DOWN = np.array([0.0, 0.0, -1.0])  # a camera above, looking down
NORTH = np.array([0.0, 1.0, 0.0])


def _plane(rng, n, size=300.0, noise=0.01, z=0.0):
    xy = rng.uniform(-size / 2, size / 2, (n, 2))
    return np.c_[xy, z + rng.normal(0, noise, n)]


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(11)
    S = _plane(rng, 200_000)
    par = _plane(rng, 150_000, z=0.4)  # +400 µm, parallel
    tilt = _plane(rng, 150_000)
    tilt[:, 2] += 2e-4 * tilt[:, 1]  # 200 µrad about u
    step = _plane(rng, 150_000)
    step[step[:, 0] > 50.0, 2] += 0.4  # a 400 µm step at u = 50
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    return S, {"par": par, "tilt": tilt, "step": step}, face


def _gap(face, pts, name):
    return scan_gap(face, pts, np.arange(len(pts)), scan=name)


def test_parallel_tilt_and_step_come_back(scene):
    _S, s, face = scene
    assert face.n == pytest.approx([0, 0, 1], abs=1e-4) and face.u == pytest.approx([1, 0, 0], abs=1e-4)
    assert face.n_points > 150_000 and len(face.bins_i) > 3000
    par = _gap(face, s["par"], "par")
    assert par.summary["median_um"] == pytest.approx(400.0, abs=3.0) and par.summary["words"] == "in front (nearer)"
    assert par.summary["spread_um"] < 10.0
    tilt = _gap(face, s["tilt"], "tilt")
    assert tilt.summary["tilt_v_urad"] == pytest.approx(200.0, abs=5.0) and abs(tilt.summary["tilt_u_urad"]) < 5.0
    step = _gap(face, s["step"], "step")
    sec = section(face, [step], row=0)
    left, right = sec.d["step"][sec.bins_s < 40], sec.d["step"][sec.bins_s > 60]
    assert np.nanmedian(left) == pytest.approx(0.0, abs=5.0) and np.nanmedian(right) == pytest.approx(400.0, abs=5.0)


def test_every_picture_comes_from_the_same_h(scene):
    """The zoomed surfaces (h), the section lines (d) and the legend (median) are the same numbers; the
    raw section's median lines are h_S and h_s, and their gap is the section's d."""
    _S, s, face = scene
    g = _gap(face, s["step"], "step")
    np.testing.assert_array_equal(g.d, g.h - face.h)
    assert g.summary["median_um"] == pytest.approx(float(np.median(g.d[g.has])) * 1e3)
    for row in (-10, 0, 13):
        sec = section(face, [g], row=row)
        sel = face.bins_j == row
        order = np.argsort(face.bins_i[sel])
        np.testing.assert_array_equal(sec.d["step"], g.d[sel][order] * 1e3)
        np.testing.assert_allclose(sec.h["step"] - sec.h_face, sec.d["step"], atol=1e-9)
        # the raw points are those bins' points; their medians are the lines
        su, sh = sec.raw["step"]
        k = np.flatnonzero(np.isfinite(sec.h["step"]))[0]
        b = sec.bins_s[k]
        assert np.median(sh[(su >= b - 2.5) & (su < b + 2.5)]) == pytest.approx(sec.h["step"][k])
    col = section(face, [g], col=3)
    assert col.along == "v" and np.isfinite(col.d["step"]).sum() > 20


def test_the_camera_on_the_other_side_turns_the_sign_and_the_words(scene):
    S, s, face = scene
    below = pick_face(S, np.arange(len(S)), [0, 0, 0], -DOWN, NORTH, PickParams(), scan="S")
    assert below.n == pytest.approx([0, 0, -1], abs=1e-4)
    a, b = _gap(face, s["par"], "par"), _gap(below, s["par"], "par")
    assert b.summary["median_um"] == pytest.approx(-a.summary["median_um"], abs=1.0)
    assert a.summary["words"] != b.summary["words"] and b.summary["words"] == words(-1.0)


def test_adding_a_scan_leaves_the_others_as_they_are(scene):
    _S, s, face = scene
    one = section(face, [_gap(face, s["par"], "par")], row=2)
    two = section(face, [_gap(face, s["par"], "par"), _gap(face, s["tilt"], "tilt")], row=2)
    np.testing.assert_array_equal(one.d["par"], two.d["par"])


def test_a_crossing_wall_is_not_counted_and_a_scan_off_the_face_says_so(scene):
    rng = np.random.default_rng(12)
    _S, s, face = scene
    wall = np.c_[rng.normal(0, 0.01, 150_000), rng.uniform(-150, 150, 150_000), rng.uniform(0, 100, 150_000)]
    g = _gap(face, np.vstack([s["par"][::5], wall]), "w")
    near = g.has & (np.abs((face.bins_i + 0.5) * face.bin_mm) < 10)
    assert np.all(np.abs(g.d[near] * 1e3 - 400.0) < 30.0)
    off = _gap(face, _plane(rng, 1000, z=50.0), "off")
    assert off.summary["n_bins"] == 0 and off.summary["note"] == "this scan does not see this face"


def test_too_small_a_pick_is_refused():
    rng = np.random.default_rng(13)
    with pytest.raises(ValueError, match="could not extract a face"):
        pick_face(_plane(rng, 300), np.arange(300), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")


def test_the_crop_reads_only_the_cube_and_keeps_vertex_numbers(tmp_path):
    rng = np.random.default_rng(14)
    pts = rng.uniform(-3000, 3000, (400_000, 3))
    write_ply_xyz(tmp_path / "c.ply", pts)
    T = np.eye(4)
    T[:3, 3] = [100.0, 0.0, 0.0]  # registered = file + 100 mm in x
    c = read_crop(tmp_path / "c.ply", "s", T, [600.0, 0.0, 0.0], 1500.0)
    reg = pts + [100.0, 0.0, 0.0]
    want = np.flatnonzero(np.all(np.abs(reg - [600.0, 0.0, 0.0]) <= 750.0, axis=1))
    np.testing.assert_array_equal(c.index, want)
    np.testing.assert_array_equal(c.points, pts[want])
    assert c.holds([700.0, 100.0, 0.0]) and not c.holds([1000.0, 0.0, 0.0])


def test_the_cache_reuses_a_crop_and_drops_the_oldest(tmp_path, monkeypatch):
    rng = np.random.default_rng(15)
    write_ply_xyz(tmp_path / "c.ply", rng.uniform(-3000, 3000, (200_000, 3)))
    import cloudet.registration.pair_diff as pd

    monkeypatch.setattr(pd, "_source_path", lambda root, scan: tmp_path / "c.ply")
    cache = CropCache(max_points=5_000)
    a = cache.get(tmp_path, "s", np.eye(4), [0, 0, 0])
    assert cache.get(tmp_path, "s", np.eye(4), [100, 0, 0]) is a
    b = cache.get(tmp_path, "s", np.eye(4), [2000, 0, 0])
    assert b is not a and cache.points() == len(b.points)  # the first went: over the cap


def test_stepping_rows_goes_over_the_range(scene):
    _S, _s, face = scene
    top = int(face.bins_j.max())
    assert step_bins(face, "u", 0, 1) == 1 and step_bins(face, "u", top, 1) == top
    assert step_bins(face, "v", 0, -1) == -1
