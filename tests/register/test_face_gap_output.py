from __future__ import annotations

import json
from functools import partial

import numpy as np
import pytest

from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.core.surface_sections import PLANE_STEPS_UM, moving_median, plane_step_um, step_line, thin
from cloudet.data.pose_files import project_pose
from cloudet.register.face_gap import FaceGapOptions, ReviewPlacement, face_gap_project
from cloudet.register.review_presentation import legend_entries
from cloudet.register.face_sections import face_gap_section, shown_points
from cloudet.surfaces.face_collection import FaceSeed, RegionOptions
from tests.support.face_gap_testbed import DOWN, NORTH, sample_half_plane, compare_two_scans, sample_plane, write_placed_clouds, scene


@pytest.fixture(scope="module")
def step_comparison(scene):
    reference, scans, face = scene
    step, reference_gap = compare_two_scans(face, reference, scans["step"], "step")
    return face, step, reference_gap


def test_pictures_use_same_points(step_comparison):
    """The zoomed view draws each scan's points (u, v, h); the section's points are those of them
    near its line, its lines their moving median; the bins' medians and the legend's number (the
    median of d over the bins) come from the same points.

    Every picture comes from the same points.
    """
    face, g, ref = step_comparison
    both = np.isfinite(g.h) & np.isfinite(ref.h)
    np.testing.assert_array_equal(g.d[both], (g.h - ref.h)[both])  # two scans: d is the one minus the other
    np.testing.assert_array_equal(ref.d[both], -g.d[both])
    assert g.summary["median_um"] == pytest.approx(float(np.median(g.d[g.has])) * 1e3)
    for along, at in (("u", -12.3), ("u", 0.0), ("v", 31.0)):
        sec = face_gap_section(face, [ref, g], along=along, at_mm=at, band_mm=1.0, smooth_mm=5.0)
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


def test_picture_data_has_export_header(step_comparison, tmp_path):
    """Face gap picture data uses the export header."""
    # The plot writer selects the Matplotlib backend at import time.
    from cloudet.register.face_plot import save_pictures

    face, step, ref = step_comparison
    paths = save_pictures(face, [ref, step], tmp_path, project=tmp_path / "project", colours={"S": "blue", "step": "orange"}, shown_points=400)
    exported = json.loads(paths[-1].read_bytes())
    assert exported["format"] == "cloudet.export.face_gap"
    assert exported["body"]["scan"] == "S"
    assert exported["body"]["scans"]["step"]["median_um"] == step.summary["median_um"]


def test_contours_use_readable_spacing():
    """Contour spacing uses the readable steps."""
    assert plane_step_um(-600, 200, 100, 600) == 100.0
    assert plane_step_um(-600, 200, 30, 600) == 200.0
    assert plane_step_um(-40, 30, 1000, 300) == 10.0
    assert plane_step_um(-1e6, 0, 100, 600) == PLANE_STEPS_UM[-1]
    for low, high, scale in ((-600, 200, 100), (-50, 400, 1000), (-3000, 10, 10)):
        step = plane_step_um(low, high, scale, 500)
        assert step == PLANE_STEPS_UM[-1] or (
            step in PLANE_STEPS_UM and (max(high, 0) - min(low, 0)) / step <= 8
        )


def test_moving_median_tracks_a_step():
    distance = np.arange(0.0, 100.0, 0.1)
    height = np.where(distance < 50, 0.0, 400.0)
    grid, median = moving_median(distance, height, 5.0)
    assert np.all(median[grid < 47] == 0.0) and np.all(median[grid > 53] == 400.0)


def test_median_skips_sparse_bins():
    """Moving median leaves bins below the point minimum empty."""
    grid, median = moving_median(np.array([0.0, 1.0, 50.0]), np.zeros(3), 5.0, min_points=2)
    assert np.isfinite(median[grid == 0.0]).all() and np.isnan(median[grid == 50.0]).all()


def test_thinning_is_repeatable():
    """Thinning selects a repeatable ordered subset."""
    indices = thin(1_000_000, 300_000, "scan_8")
    assert len(indices) == 300_000 and np.all(np.diff(indices) > 0)
    np.testing.assert_array_equal(indices, thin(1_000_000, 300_000, "scan_8"))


def test_below_limit_keeps_every_point():
    """Thinning keeps every point below the limit."""
    np.testing.assert_array_equal(thin(10, 300_000, "x"), np.arange(10))


def test_line_step_stays_in_range(scene):
    """Stepping the line stays on the range."""
    _S, _s, face = scene
    top = (face.bins_j.max() + 1) * face.bin_mm
    assert step_line(face, "u", 0.3, 1) == pytest.approx(5.3) and step_line(face, "u", top - 1, 1) == top
    assert step_line(face, "v", 0.0, -1) == -5.0


@pytest.fixture
def project_clouds(tmp_path, monkeypatch):
    return tmp_path, partial(write_placed_clouds, tmp_path, monkeypatch)


def test_zoom_shows_each_scans_support(project_clouds):
    """The zoomed view and the sections draw a scan's pick (the points its plane was fitted to), and a
    scan without a pick its band points; the legend says which.

    The zoomed view draws each scans pick or its band points.
    """
    root, write_clouds = project_clouds
    rng = np.random.default_rng(46)
    S = sample_half_plane(rng, 200_000, 50.0)
    write_clouds({"ref": S, "wide": sample_plane(rng, 200_000, z=0.1),
                  "far": sample_plane(rng, 40_000, z=0.2)})  # sparse: too few points for its own pick
    face, gaps, info = face_gap_project(root, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["wide", "far"],
                                        options=FaceGapOptions(regions=RegionOptions(band_mm=1.25)))
    ref, wide, far = gaps["ref"], gaps["wide"], gaps["far"]
    assert shown_points(ref) == (ref.uvh, "pick") or shown_points(ref)[1] == "pick"
    assert len(ref.uvh) == face.n_points and shown_points(wide)[1] == "pick"
    assert "far" in info["refused"] and shown_points(far)[1] == "band" and len(far.uvh) > 0
    rows, _ = legend_entries(face, gaps.values())
    detail = {entry.key: entry.detail for entry in rows}
    assert "its own pick of the face" in detail["ref"] and "passing the local plane test" in detail["far"]

    assert "within ±1.25 mm of P" in detail["far"]


def test_relative_placement_omits_pose_sigma(project_clouds, scene):
    """A placement without covariance still compares the measured differences."""
    reference, clouds, _face = scene
    root, write_clouds = project_clouds
    write_clouds({"S": reference, "par": clouds["par"]})
    pose = project_pose(root)
    seed = FaceSeed("S", [0, 0, 0], DOWN, NORTH)
    _face, joint, _info = face_gap_project(root, seed, ["par"])
    placement = ReviewPlacement(pose.transforms, None)
    _face, relative, _info = face_gap_project(root, seed, ["par"], placement=placement)

    assert joint["par"].summary["sigma_um"] > 0
    assert "sigma_um" not in relative["par"].summary
    assert "times_sigma" not in relative["par"].summary
    assert relative["par"].summary["median_um"] == joint["par"].summary["median_um"]
    np.testing.assert_array_equal(relative["par"].d, joint["par"].d)


def test_project_tilt_ignores_scan_order(project_clouds):
    root, write_clouds = project_clouds
    axis = np.arange(-100., 101.)
    xx, yy = np.meshgrid(axis, axis)
    plane = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    write_clouds({scan: plane + (0., 0., height) for scan, height in [("a", 0.), ("b", 0.1), ("c", 0.2)]})
    step = 2.0 ** -26
    loadings = np.array([1., 1 - 3 * step, 1 + 4 * step])
    matrix = np.zeros((18, 18))
    matrix[np.ix_([0, 6, 12], [0, 6, 12])] = np.outer(loadings, loadings)
    transforms = dict.fromkeys(("a", "b", "c"), np.eye(4))
    pose = PoseCovariance(matrix, np.zeros(3), {"a": 0, "b": 6, "c": 12}, transforms)
    placement = ReviewPlacement(transforms, pose)
    seed = FaceSeed("a", [0, 0, 0], DOWN, NORTH)

    for references in (["b", "c"], ["c", "b"]):
        _, gaps, _ = face_gap_project(root, seed, references, placement=placement)
        assert gaps["a"].summary["tilt_sigma_urad"] == pytest.approx(step * 1e6 / 2, rel=1e-8)
