from __future__ import annotations

import numpy as np
import pytest
from cloudet.register.face_collection import FaceSeed
from cloudet.register.face_gap import face_gap_project
from cloudet.register.face_sections import moving_median, point_section, step_line, thin
from face_gap_testbed import DOWN, NORTH, sample_half_plane, compare_two_scans, sample_plane, write_placed_clouds, scene


def test_every_picture_comes_from_the_same_points(scene):
    """The zoomed view draws each scan's points (u, v, h); the section's points are those of them
    near its line, its lines their moving median; the bins' medians and the legend's number (the
    median of d over the bins) come from the same points."""
    S, s, face = scene
    g, ref = compare_two_scans(face, S, s["step"], "step")
    both = np.isfinite(g.h) & np.isfinite(ref.h)
    np.testing.assert_array_equal(g.d[both], (g.h - ref.h)[both])  # two scans: d is the one minus the other
    np.testing.assert_array_equal(ref.d[both], -g.d[both])
    assert g.summary["median_um"] == pytest.approx(float(np.median(g.d[g.has])) * 1e3)
    for along, at in (("u", -12.3), ("u", 0.0), ("v", 31.0)):
        sec = point_section(face, [ref, g], along=along, at_mm=at, band_mm=1.0, smooth_mm=5.0)
        a, c = (1, 0) if along == "u" else (0, 1)
        for x in (ref, g):
            m = np.abs(x.uvh[:, a] - at) <= 1.0
            np.testing.assert_array_equal(sec.points[x.scan][0], x.uvh[m, c])
            np.testing.assert_array_equal(sec.points[x.scan][1], x.uvh[m, 2] * 1e3)
            gs, gm = sec.smooth[x.scan]
            ss, hh = sec.points[x.scan]
            k = int(np.flatnonzero(np.isfinite(gm))[len(gm) // 3])
            w = (ss >= gs[k] - 2.5) & (ss <= gs[k] + 2.5)
            assert gm[k] == pytest.approx(float(np.median(hh[w])))
    # one bin's median is the median of its points
    q = int(np.flatnonzero(g.has)[0])
    b = face.bin_mm
    inb = (np.floor(g.uvh[:, 0] / b) == face.bins_i[q]) & (np.floor(g.uvh[:, 1] / b) == face.bins_j[q])
    assert g.h[q] == pytest.approx(float(np.median(g.uvh[inb, 2])))


def test_face_gap_picture_data_uses_the_export_header(scene, tmp_path):
    import json

    from cloudet.register.face_plot import save_pictures

    S, scans, face = scene
    step, ref = compare_two_scans(face, S, scans["step"], "step")
    paths = save_pictures(face, [ref, step], tmp_path, colours={"S": "blue", "step": "orange"}, shown_points=400)
    exported = json.loads(paths[-1].read_bytes())
    assert exported["format"] == "cloudet.export.face_gap"
    assert exported["body"]["scan"] == "S"
    assert exported["body"]["scans"]["step"]["median_um"] == step.summary["median_um"]


def test_the_planes_spacing_is_round_and_readable():
    from cloudet.register.constants import PLANE_STEPS_UM
    from cloudet.register.face_sections import plane_step_um

    assert plane_step_um(-600, 200, 100, 600) == 100.0  # 8 intervals over the heights
    assert plane_step_um(-600, 200, 30, 600) == 200.0  # 100 µm × 30 = 3 mm: too close on a 600 mm face
    assert plane_step_um(-40, 30, 1000, 300) == 10.0
    assert plane_step_um(-1e6, 0, 100, 600) == PLANE_STEPS_UM[-1]
    for lo, hi, k in ((-600, 200, 100), (-50, 400, 1000), (-3000, 10, 10)):
        st = plane_step_um(lo, hi, k, 500)
        assert st in PLANE_STEPS_UM and (max(hi, 0) - min(lo, 0)) / st <= 8 or st == PLANE_STEPS_UM[-1]


def test_moving_median_and_thinning():
    s = np.arange(0.0, 100.0, 0.1)
    h = np.where(s < 50, 0.0, 400.0)
    gs, gm = moving_median(s, h, 5.0)
    assert np.all(gm[gs < 47] == 0.0) and np.all(gm[gs > 53] == 400.0)
    gs, gm = moving_median(np.array([0.0, 1.0, 50.0]), np.zeros(3), 5.0, min_points=2)
    assert np.isfinite(gm[gs == 0.0]).all() and np.isnan(gm[gs == 50.0]).all()
    a = thin(1_000_000, 300_000, "scan_8")
    assert len(a) == 300_000 and np.all(np.diff(a) > 0)
    np.testing.assert_array_equal(a, thin(1_000_000, 300_000, "scan_8"))
    np.testing.assert_array_equal(thin(10, 300_000, "x"), np.arange(10))


def test_stepping_the_line_stays_on_the_range(scene):
    _S, _s, face = scene
    top = (face.bins_j.max() + 1) * face.bin_mm
    assert step_line(face, "u", 0.3, 1) == pytest.approx(5.3) and step_line(face, "u", top - 1, 1) == top
    assert step_line(face, "v", 0.0, -1) == -5.0


def test_the_zoomed_view_draws_each_scans_pick_or_its_band_points(tmp_path, monkeypatch):
    """The zoomed view and the sections draw a scan's pick (the points its plane was fitted to), and a
    scan without a pick its band points; the legend says which."""
    from cloudet.register.face_plot import legend_entries
    from cloudet.register.face_sections import shown_points

    rng = np.random.default_rng(46)
    S = sample_half_plane(rng, 200_000, 50.0)
    write_placed_clouds(tmp_path, monkeypatch, {"ref": S, "wide": sample_plane(rng, 200_000, z=0.1),
                                          "far": sample_plane(rng, 40_000, z=0.2)})  # sparse: too few points for its own pick
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["wide", "far"])
    ref, wide, far = gaps["ref"], gaps["wide"], gaps["far"]
    assert shown_points(face, ref) == (ref.uvh, "pick") or shown_points(face, ref)[1] == "pick"
    assert len(ref.uvh) == face.n_points and shown_points(face, wide)[1] == "pick"
    assert "far" in info["refused"] and shown_points(face, far)[1] == "band" and len(far.uvh) > 0
    rows, _ = legend_entries(face, gaps.values())
    detail = {e.scan: e.detail for e in rows}
    assert "its own pick of the face" in detail["ref"] and "passing the local plane test" in detail["far"]
