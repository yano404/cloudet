"""Tests for click-driven extraction and project I/O (GUI-independent)."""

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.core.picking import PickParams, pick_plane_region
from cloudet.data.formats import SETTINGS, store_payload
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.mark_planes.storage import load_plane_indices
from cloudet.data.manifest import SourceInfo, load_manifest, save_manifest
from cloudet.data.settings import CloudetSettings, load_settings, save_settings
from tests.support.project_records import load_inlier_indices, save_plane
from tests.support.project_records import read_project_json

SIGMA = 0.03


def make_scene(rng):
    """Two coplanar patches (z=0, separated in x) and a perpendicular wall."""
    def plane_patch(x0, x1, y0, y1, n):
        p = np.column_stack([
            rng.uniform(x0, x1, n),
            rng.uniform(y0, y1, n),
            rng.normal(0, SIGMA, n),
        ])
        return p

    main = plane_patch(-50, 50, -50, 50, 40_000)
    far = plane_patch(150, 250, -50, 50, 30_000)  # coplanar, disconnected
    wall = np.column_stack([
        rng.normal(0, SIGMA, 20_000) + 60.0,
        rng.uniform(-50, 50, 20_000),
        rng.uniform(0, 100, 20_000),
    ])
    return np.vstack([main, far, wall])


def brute_neighbors(points, center, radius):
    d = np.linalg.norm(points - np.asarray(center), axis=1)
    return np.flatnonzero(d <= radius)


def test_pick_connected_only():
    rng = np.random.default_rng(0)
    pts = make_scene(rng)
    clicked = np.array([0.0, 0.0, 0.0])
    nb = brute_neighbors(pts, clicked, 10.0)

    idx, plane = pick_plane_region(pts, clicked, nb, PickParams())
    # z=0 plane recovered
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3
    # main patch in, far coplanar patch out, wall out
    assert np.count_nonzero(idx < 40_000) > 38_000
    in_far = np.count_nonzero((idx >= 40_000) & (idx < 70_000))
    assert in_far == 0
    # wall contributes at most its bottom edge within 1 mm of z=0
    assert np.count_nonzero(idx >= 70_000) < 1_000


def test_disconnected_pick_reaches_far_patch():
    """Without connect and without progressive expand, the slab keeps far coplanar points.

    Pick without connectivity sweeps far patch.
    """
    rng = np.random.default_rng(1)
    pts = make_scene(rng)
    clicked = np.array([0.0, 0.0, 0.0])
    nb = brute_neighbors(pts, clicked, 10.0)

    idx, _ = pick_plane_region(
        pts, clicked, nb, PickParams(connect=False, expand_step_mm=0.0)
    )
    assert np.count_nonzero((idx >= 40_000) & (idx < 70_000)) > 25_000


def test_pick_too_few_neighbors_raises():
    rng = np.random.default_rng(2)
    pts = make_scene(rng)
    with pytest.raises(ValueError, match="too few neighbor"):
        pick_plane_region(pts, [0, 0, 0], np.arange(10), PickParams())


def test_max_inplane_radius_limits_extent():
    rng = np.random.default_rng(4)
    pts = make_scene(rng)
    clicked = np.array([0.0, 0.0, 0.0])
    nb = brute_neighbors(pts, clicked, 10.0)
    idx, _ = pick_plane_region(
        pts,
        clicked,
        nb,
        PickParams(
            expand_step_mm=0.0,
            max_inplane_radius_mm=20.0,
            accumulate_threshold_mm=1.0,
        ),
    )
    sel = pts[idx]
    assert np.all(np.hypot(sel[:, 0], sel[:, 1]) <= 20.0 + 1.0)
    assert len(idx) < 25_000


def test_progressive_refit_recovers_tilt():
    """A mildly tilted local neighbourhood should not diagonal-cut a large face.

    Progressive refine recovers from tilted seed.
    """
    from cloudet.core.picking import _progressive_refine_plane
    from cloudet.core.plane import Plane

    rng = np.random.default_rng(5)
    n = 60_000
    pts = np.column_stack([
        rng.uniform(-120, 120, n),
        rng.uniform(-120, 120, n),
        rng.normal(0, SIGMA, n),
    ])
    clicked = np.array([0.0, 0.0, 0.0])
    # ~3 deg tilt about y: normal ~ (sin θ, 0, cos θ)
    theta = np.deg2rad(3.0)
    bad = Plane(np.array([np.sin(theta), 0.0, np.cos(theta)]), 0.0)
    params = PickParams(
        accumulate_threshold_mm=0.5,
        expand_step_mm=30.0,
        max_expand_rounds=20,
        local_radius_mm=15.0,
        cell_size_mm=5.0,
    )
    refined, _R = _progressive_refine_plane(pts, clicked, bad, params)
    true_n = np.array([0.0, 0.0, 1.0])
    bad_ang = bad.angle_to(Plane(true_n, 0.0))
    good_ang = refined.angle_to(Plane(true_n, 0.0))
    assert good_ang < 0.4 * bad_ang

    idx, _ = pick_plane_region(
        pts,
        clicked,
        brute_neighbors(pts, clicked, 15.0),
        PickParams(
            local_radius_mm=15.0,
            min_neighbor_points=200,
            min_local_inliers=100,
            accumulate_threshold_mm=0.5,
            expand_step_mm=30.0,
            max_expand_rounds=20,
        ),
    )
    assert len(idx) > 50_000


def test_corner_pick_reaches_whole_face():
    """Clicking near a corner must still grab the whole face, not a band.

    The seed neighbourhood at a corner is the worst case for a tilted local
    normal; a thin slab then selects a diagonal strip across the face.

    Corner click covers whole face without diagonal cut.
    """
    rng = np.random.default_rng(11)
    n_face = 400_000
    face = np.column_stack([
        rng.uniform(-400, 400, n_face),
        rng.uniform(-400, 400, n_face),
        rng.normal(0, SIGMA, n_face),
    ])
    n_wall = 60_000
    wall = np.column_stack([
        rng.normal(150.0, SIGMA, n_wall),
        rng.uniform(-400, 400, n_wall),
        rng.uniform(0, 200, n_wall),
    ])
    n_far = 40_000
    far = np.column_stack([  # coplanar but spatially disconnected
        rng.uniform(900, 1200, n_far),
        rng.uniform(-150, 150, n_far),
        rng.normal(0, SIGMA, n_far),
    ])
    pts = np.vstack([face, wall, far])
    clicked = np.array([-380.0, -380.0, 0.0])

    idx, plane = pick_plane_region(
        pts,
        clicked,
        brute_neighbors(pts, clicked, 15.0),
        PickParams(
            local_radius_mm=15.0, accumulate_threshold_mm=1.0, expand_step_mm=25.0
        ),
    )

    assert abs(abs(plane.normal[2]) - 1.0) < 1e-4
    n_from_face = int(np.count_nonzero(idx < n_face))
    assert n_from_face > 0.95 * n_face  # whole face, not a diagonal band
    assert int(np.count_nonzero(idx >= n_face + n_wall)) == 0  # far patch excluded

    sel = pts[idx]
    assert sel[:, 0].min() < -390 and sel[:, 0].max() > 390
    assert sel[:, 1].min() < -390 and sel[:, 1].max() > 390


@pytest.mark.parametrize("tilt_deg", [2.0, 10.0, 20.0])
def test_accumulated_refit_recovers_tilt(tilt_deg):
    """One pass with a tilted seed yields a band; refitting recovers the face.

    Accumulate refit recovers whole face from tilted seed.
    """
    from cloudet.core.plane import Plane

    rng = np.random.default_rng(7)
    n_face = 300_000
    face = np.column_stack([
        rng.uniform(-300, 300, n_face),
        rng.uniform(-300, 300, n_face),
        rng.normal(0, SIGMA, n_face),
    ])
    n_far = 40_000
    far = np.column_stack([
        rng.uniform(900, 1100, n_far),
        rng.uniform(-100, 100, n_far),
        rng.normal(0, SIGMA, n_far),
    ])
    theta = np.deg2rad(tilt_deg)
    params = PickParams(local_radius_mm=15.0, accumulate_threshold_mm=1.0, expand_step_mm=0.0)
    seed_count = max(params.min_neighbor_points, params.min_local_inliers)
    seed_u, seed_v = rng.uniform(-3.0, 3.0, (2, seed_count))
    seeds = np.column_stack([seed_u * np.cos(theta), seed_v, -seed_u * np.sin(theta)])
    points = np.vstack([face, far, seeds])
    neighbors = np.arange(n_face + n_far, len(points))
    idx, plane = pick_plane_region(points, np.zeros(3), neighbors, params)
    assert np.count_nonzero(idx < n_face) > 0.95 * n_face
    assert not np.any((idx >= n_face) & (idx < n_face + n_far))
    assert np.degrees(plane.angle_to(Plane(np.array([0.0, 0.0, 1.0]), 0.0))) < 0.05


def test_legacy_oneshot_still_available():
    """expand_step_mm=0 keeps a single full-slab accumulate (old behaviour)."""
    rng = np.random.default_rng(0)
    pts = make_scene(rng)
    clicked = np.array([0.0, 0.0, 0.0])
    nb = brute_neighbors(pts, clicked, 10.0)
    idx, plane = pick_plane_region(
        pts, clicked, nb, PickParams(expand_step_mm=0.0)
    )
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3
    assert np.count_nonzero(idx < 40_000) > 38_000


def test_project_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    pts = rng.uniform(-10, 10, size=(5_000, 3))
    indices = rng.choice(100_000, size=5_000, replace=False).astype(np.int64)
    params = PickParams(accumulate_threshold_mm=2.5)

    save_plane(
        tmp_path, 0, "TopFace", pts, indices,
        coarse_plane=[0, 0, 1, -5], clicked=[1, 2, 3],
        color=[0.9, 0.25, 0.25], detection=params,
        fit_summary={"plane": {"normal": [0, 0, 1], "d": 0, "status": "ok", "mad_sigma_mm": 0.031}},
    )
    save_manifest(
        tmp_path, SourceInfo(path="/data/scan.ply", n_points=100_000), params, n_planes=1
    )

    (g,), bad = scan_plane_files(tmp_path)
    assert not bad and g.doc["name"] == "TopFace"
    assert np.array_equal(read_ply_xyz(g.ply), pts)

    idx = load_plane_indices(tmp_path, 0)
    assert np.array_equal(idx, indices)

    m = load_manifest(tmp_path)
    assert m["units"] == "mm"
    assert m["source"]["n_points"] == 100_000
    assert m["detection"]["accumulate_threshold_mm"] == 2.5

    doc = read_project_json(tmp_path / "planes" / "plane_000.json")
    assert doc["detection"]["accumulate_threshold_mm"] == 2.5
    assert doc["fit"]["plane"]["status"] == "ok"


def test_plane_inlier_indices_roundtrip(tmp_path):
    points = np.random.default_rng(4).uniform(-10, 10, size=(200, 3))
    source = np.arange(1000, 1200, dtype=np.int64)
    local = np.array([3, 7, 11, 19], dtype=np.int64)
    geometry = {"normal": [0, 0, 1], "d": 0, "inlier_local": local}
    first = save_plane(tmp_path, 2, "face", points, source, None, None, fit_summary={"plane": geometry})
    np.testing.assert_array_equal(load_inlier_indices(tmp_path, 2, "plane", 0), source[local])
    entry = read_project_json(first)["fit"]["plane"]
    assert entry["inlier_n"] == len(local)
    assert "inlier_local" not in entry


def test_replacement_cleans_previous_inliers(tmp_path):
    """Saving replaced plane cleans previous inliers."""
    points = np.random.default_rng(4).uniform(-10, 10, size=(200, 3))
    source = np.arange(len(points))
    geometry = {"normal": [0, 0, 1], "d": 0, "inlier_local": np.arange(5)}
    path = save_plane(tmp_path, 2, "face", points, source, None, None, fit_summary={"plane": geometry})
    attachment = path.parent / read_project_json(path)["fit"]["plane"]["inlier_indices_file"]
    save_plane(tmp_path, 2, "face", points, source, None, None, fit_summary={"plane": {**geometry, "d": 1}})
    assert not attachment.exists()
    assert read_project_json(path)["fit"]["plane"]["d"] == 1


def test_plane_name_roundtrip(tmp_path):
    points = np.random.default_rng(5).uniform(-1, 1, size=(20, 3))
    path = save_plane(tmp_path, 0, "front", points, np.arange(len(points)), None, None)
    assert read_project_json(path)["name"] == "front"


@pytest.fixture
def saved_detection_settings(tmp_path):
    settings = CloudetSettings()
    settings.detection = PickParams(local_radius_mm=15.0)
    save_settings(tmp_path, settings)
    return tmp_path


def test_loads_saved_pick_radius(saved_detection_settings):
    """Loading settings reads the saved radius."""
    loaded = load_settings(saved_detection_settings, warn=lambda *_: None)
    assert loaded.detection.local_radius_mm == 15.0


def test_loading_settings_warns_about_a_typo(saved_detection_settings):
    project = saved_detection_settings
    settings_file = project / "settings.json"
    document = read_project_json(settings_file)
    document["detection"]["local_raduis_mm"] = 99.0
    store_payload(settings_file, SETTINGS, document)
    warnings = []
    loaded = load_settings(project, warn=warnings.append)
    assert loaded.detection.local_radius_mm == 15.0
    assert any("local_raduis_mm" in warning for warning in warnings)


def test_settings_missing_file_defaults(tmp_path):
    s = load_settings(tmp_path)
    assert s.detection == PickParams()


def test_project_settings_ignore_preferences(tmp_path):
    """Reads project settings without importing display preferences."""
    path = tmp_path / "settings.json"
    document = {
        "version": 1,
        "detection": {"local_radius_mm": 12.0, "compute_backend": "cupy"},
        "view": {"display_max_points": 1_000_000, "axis_size_mm": 10.0},
    }
    store_payload(path, SETTINGS, document)
    raw = path.read_bytes()

    settings = load_settings(tmp_path)

    assert settings.detection.local_radius_mm == 12.0
    assert settings.detection.compute_backend == "auto"
    assert path.read_bytes() == raw
