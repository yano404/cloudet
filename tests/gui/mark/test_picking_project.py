"""Tests for click-driven extraction and project I/O (GUI-independent)."""

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.core.picking import PickParams, pick_plane_region
from cloudet.core.plane import Plane
from cloudet.data.formats import SETTINGS, store_payload
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.mark_planes.storage import load_plane_indices
from cloudet.data.manifest import SourceInfo, load_manifest, save_manifest
from cloudet.data.settings import CloudetSettings, load_settings, save_settings
from tests.support.project_records import load_inlier_indices, save_plane
from tests.support.project_records import read_project_json

SIGMA = 0.03


def make_scene(random):
    """Two coplanar patches (z=0, separated in x) and a perpendicular wall."""
    def plane_patch(x0, x1, y0, y1, n):
        p = np.column_stack([
            random.uniform(x0, x1, n),
            random.uniform(y0, y1, n),
            random.normal(0, SIGMA, n),
        ])
        return p

    main = plane_patch(-50, 50, -50, 50, 40_000)
    far = plane_patch(150, 250, -50, 50, 30_000)  # coplanar, disconnected
    wall = np.column_stack([
        random.normal(0, SIGMA, 20_000) + 60.0,
        random.uniform(-50, 50, 20_000),
        random.uniform(0, 100, 20_000),
    ])
    return np.vstack([main, far, wall])


def brute_neighbors(points, center, radius):
    d = np.linalg.norm(points - np.asarray(center), axis=1)
    return np.flatnonzero(d <= radius)


def test_pick_connected_only():
    random = np.random.default_rng(0)
    points = make_scene(random)
    clicked = np.array([0.0, 0.0, 0.0])
    neighbor_indices = brute_neighbors(points, clicked, 10.0)

    picked_indices, plane = pick_plane_region(points, clicked, neighbor_indices, PickParams())
    # z=0 plane recovered
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3
    # main patch in, far coplanar patch out, wall out
    assert np.count_nonzero(picked_indices < 40_000) > 38_000
    in_far = np.count_nonzero((picked_indices >= 40_000) & (picked_indices < 70_000))
    assert in_far == 0
    # wall contributes at most its bottom edge within 1 mm of z=0
    assert np.count_nonzero(picked_indices >= 70_000) < 1_000


def test_disconnected_pick_reaches_far_patch():
    """Without connect and without progressive expand, the slab keeps far coplanar points.

    Pick without connectivity sweeps far patch.
    """
    random = np.random.default_rng(1)
    points = make_scene(random)
    clicked = np.array([0.0, 0.0, 0.0])
    neighbor_indices = brute_neighbors(points, clicked, 10.0)

    picked_indices, _ = pick_plane_region(
        points, clicked, neighbor_indices, PickParams(connect=False, expand_step_mm=0.0)
    )
    assert np.count_nonzero((picked_indices >= 40_000) & (picked_indices < 70_000)) > 25_000


def test_pick_too_few_neighbors_raises():
    random = np.random.default_rng(2)
    points = make_scene(random)
    with pytest.raises(ValueError, match="too few neighbor"):
        pick_plane_region(points, [0, 0, 0], np.arange(10), PickParams())


def test_max_inplane_radius_limits_extent():
    random = np.random.default_rng(4)
    points = make_scene(random)
    clicked = np.array([0.0, 0.0, 0.0])
    neighbor_indices = brute_neighbors(points, clicked, 10.0)
    picked_indices, _ = pick_plane_region(
        points,
        clicked,
        neighbor_indices,
        PickParams(
            expand_step_mm=0.0,
            max_inplane_radius_mm=20.0,
            accumulate_threshold_mm=1.0,
        ),
    )
    selected_points = points[picked_indices]
    assert np.all(np.hypot(selected_points[:, 0], selected_points[:, 1]) <= 20.0 + 1.0)
    assert len(picked_indices) < 25_000


@pytest.fixture
def broad_flat_face():
    generator = np.random.default_rng(5)
    return np.column_stack([
        generator.uniform(-120, 120, 60_000),
        generator.uniform(-120, 120, 60_000),
        generator.normal(0, SIGMA, 60_000),
    ])


def test_progressive_refit_recovers_tilt(broad_flat_face):
    """A tilted neighborhood should grow into the surrounding flat patch."""
    points = broad_flat_face
    clicked = np.zeros(3)
    initial = brute_neighbors(points, clicked, 10.0)
    angle = np.deg2rad(3.0)
    points[initial, 2] -= np.tan(angle) * points[initial, 0]
    params = PickParams(accumulate_threshold_mm=0.5, expand_step_mm=30.0, max_expand_rounds=20,
                        local_radius_mm=15.0, cell_size_mm=5.0)

    _, fit = pick_plane_region(points, clicked, initial, params)

    horizontal = Plane(np.array([0., 0., 1.]), 0.)
    assert fit.angle_to(horizontal) < 0.4 * angle


def test_retains_most_of_a_flat_patch(broad_flat_face):
    clicked = np.zeros(3)
    neighbors = brute_neighbors(broad_flat_face, clicked, 15.0)
    params = PickParams(local_radius_mm=15.0, min_neighbor_points=200, min_local_inliers=100,
                        accumulate_threshold_mm=0.5, expand_step_mm=30.0, max_expand_rounds=20)

    selected, _fit = pick_plane_region(broad_flat_face, clicked, neighbors, params)

    assert len(selected) > 50_000


def test_corner_pick_reaches_whole_face():
    """Clicking near a corner must still grab the whole face, not a band.

    The seed neighbourhood at a corner is the worst case for a tilted local
    normal; a thin slab then selects a diagonal strip across the face.

    Corner click covers whole face without diagonal cut.
    """
    random = np.random.default_rng(11)
    n_face = 400_000
    face = np.column_stack([
        random.uniform(-400, 400, n_face),
        random.uniform(-400, 400, n_face),
        random.normal(0, SIGMA, n_face),
    ])
    n_wall = 60_000
    wall = np.column_stack([
        random.normal(150.0, SIGMA, n_wall),
        random.uniform(-400, 400, n_wall),
        random.uniform(0, 200, n_wall),
    ])
    n_far = 40_000
    far = np.column_stack([  # coplanar but spatially disconnected
        random.uniform(900, 1200, n_far),
        random.uniform(-150, 150, n_far),
        random.normal(0, SIGMA, n_far),
    ])
    points = np.vstack([face, wall, far])
    clicked = np.array([-380.0, -380.0, 0.0])

    picked_indices, plane = pick_plane_region(
        points,
        clicked,
        brute_neighbors(points, clicked, 15.0),
        PickParams(
            local_radius_mm=15.0, accumulate_threshold_mm=1.0, expand_step_mm=25.0
        ),
    )

    assert abs(abs(plane.normal[2]) - 1.0) < 1e-4
    points_on_face = int(np.count_nonzero(picked_indices < n_face))
    assert points_on_face > 0.95 * n_face  # whole face, not a diagonal band
    assert int(np.count_nonzero(picked_indices >= n_face + n_wall)) == 0  # far patch excluded

    selected_points = points[picked_indices]
    assert selected_points[:, 0].min() < -390 and selected_points[:, 0].max() > 390
    assert selected_points[:, 1].min() < -390 and selected_points[:, 1].max() > 390


@pytest.mark.parametrize("tilt_deg", [2.0, 10.0, 20.0])
def test_accumulated_refit_recovers_tilt(tilt_deg):
    """One pass with a tilted seed yields a band; refitting recovers the face.

    Accumulate refit recovers whole face from tilted seed.
    """
    random = np.random.default_rng(7)
    n_face = 300_000
    face = np.column_stack([
        random.uniform(-300, 300, n_face),
        random.uniform(-300, 300, n_face),
        random.normal(0, SIGMA, n_face),
    ])
    n_far = 40_000
    far = np.column_stack([
        random.uniform(900, 1100, n_far),
        random.uniform(-100, 100, n_far),
        random.normal(0, SIGMA, n_far),
    ])
    theta = np.deg2rad(tilt_deg)
    params = PickParams(local_radius_mm=15.0, accumulate_threshold_mm=1.0, expand_step_mm=0.0)
    seed_count = max(params.min_neighbor_points, params.min_local_inliers)
    seed_u, seed_v = random.uniform(-3.0, 3.0, (2, seed_count))
    seeds = np.column_stack([seed_u * np.cos(theta), seed_v, -seed_u * np.sin(theta)])
    points = np.vstack([face, far, seeds])
    neighbors = np.arange(n_face + n_far, len(points))
    picked_indices, plane = pick_plane_region(points, np.zeros(3), neighbors, params)
    assert np.count_nonzero(picked_indices < n_face) > 0.95 * n_face
    assert not np.any((picked_indices >= n_face) & (picked_indices < n_face + n_far))
    assert np.degrees(plane.angle_to(Plane(np.array([0.0, 0.0, 1.0]), 0.0))) < 0.05


def test_legacy_oneshot_still_available():
    """expand_step_mm=0 keeps a single full-slab accumulate (old behaviour)."""
    random = np.random.default_rng(0)
    points = make_scene(random)
    clicked = np.array([0.0, 0.0, 0.0])
    neighbor_indices = brute_neighbors(points, clicked, 10.0)
    picked_indices, plane = pick_plane_region(
        points, clicked, neighbor_indices, PickParams(expand_step_mm=0.0)
    )
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3
    assert np.count_nonzero(picked_indices < 40_000) > 38_000


def test_project_roundtrip(tmp_path):
    random = np.random.default_rng(3)
    points = random.uniform(-10, 10, size=(5_000, 3))
    indices = random.choice(100_000, size=5_000, replace=False).astype(np.int64)
    params = PickParams(accumulate_threshold_mm=2.5)

    save_plane(
        tmp_path, 0, "TopFace", points, indices,
        coarse_plane=[0, 0, 1, -5], clicked=[1, 2, 3],
        color=[0.9, 0.25, 0.25], detection=params,
        fit_summary={"plane": {"normal": [0, 0, 1], "d": 0, "status": "ok", "mad_sigma_mm": 0.031}},
    )
    save_manifest(
        tmp_path, SourceInfo(path="/data/scan.ply", n_points=100_000), params, n_planes=1
    )

    (saved_plane,), unreadable = scan_plane_files(tmp_path)
    assert not unreadable and saved_plane.doc["name"] == "TopFace"
    assert np.array_equal(read_ply_xyz(saved_plane.ply), points)

    saved_indices = load_plane_indices(tmp_path, 0)
    assert np.array_equal(saved_indices, indices)

    manifest = load_manifest(tmp_path)
    assert manifest["units"] == "mm"
    assert manifest["source"]["n_points"] == 100_000
    assert manifest["detection"]["accumulate_threshold_mm"] == 2.5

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
        "detection": {"local_radius_mm": 12.0},
        "view": {"display_max_points": 1_000_000, "axis_size_mm": 10.0},
    }
    store_payload(path, SETTINGS, document)
    raw = path.read_bytes()

    settings = load_settings(tmp_path)

    assert settings.detection.local_radius_mm == 12.0
    assert settings.detection.compute_backend == "auto"
    assert path.read_bytes() == raw
