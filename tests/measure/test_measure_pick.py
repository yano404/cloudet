"""Measure saves one Pick's original rows from its visible scans."""

from dataclasses import replace
import os
from time import time_ns
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.calculation_errors import SurfaceExtractionRefused
from cloudet.core.depth_pick import depth_search_radius, pick_depth_layers
from cloudet.core.plyio import write_ply_xyz
from cloudet.core.se3 import transform_rows
from cloudet.data import cloud_identity
from cloudet.data.block_cache import prepare_source_blocks
from cloudet.data.mark_planes.catalogue import register_planes
from cloudet.data.mark_planes.files import plane_files_for_id
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.objects import Objects
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import load_settings
from cloudet.measure import pick_assignment
from cloudet.measure.face_source_points import read_source_points
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.pick_assignment import save_pick
from cloudet.measure.pick_surface import RaySurface, collect_pick, find_ray_surfaces
from cloudet.measure.survey_workflow import run_survey
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.surfaces.face_sampling import RegionRefused, pick_face, scan_region

from tests.support.project_records import save_plane
from tests.support.survey_testbed import fixed_adjustment, placed_scan_project


@pytest.fixture
def two_scans(tmp_path, monkeypatch):
    # Build the test cache with file timestamps outside the memo's recency guard.
    with monkeypatch.context() as clock:
        clock.setattr(cloud_identity, "time", SimpleNamespace(time_ns=lambda: time_ns() + cloud_identity.RACY_NS))
        return tmp_path, placed_scan_project(tmp_path)


def _pick(project, display, *, scan="first"):
    return collect_pick(project, RaySurface(scan, np.zeros(3)), tuple(display), display,
                        np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)


def test_one_pick_keeps_both_scans(two_scans):
    """One pick saves rows from both visible scans."""
    project, display = two_scans
    assignment = save_pick(project, _pick(project, display))

    assert {source.scan for source in assignment.objects.face(assignment.face_id).sources} == {"first", "second"}


def _grid_at_pick_threshold():
    return np.array([(i, j, 0.) for i in range(-7, 8) for j in range(-7, 8)])[:200]


@pytest.mark.parametrize("offset", [0., 83886080.])
def test_pick_seed_and_saved_rows_survive_a_large_common_translation(tmp_path, offset):
    origin = np.array([offset, -offset, offset])
    patch = _grid_at_pick_threshold()
    display = {"first": patch[::-1].copy(), "second": patch}
    scans = ScanSet([Scan(name, f"{name}.ply", fixed=True, n_points=len(points)) for name, points in display.items()])
    for scan in scans:
        write_ply_xyz(tmp_path / scan.cloud, display[scan.id])
    save_scans(tmp_path, scans)
    fixed_adjustment(tmp_path, "placed", translations={name: origin for name in display})

    picked = collect_pick(tmp_path, RaySurface("first", origin), tuple(display), display,
                          np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)
    saved = save_pick(tmp_path, picked)

    np.testing.assert_array_equal(picked.face.seed, origin)
    np.testing.assert_allclose(picked.face.n, [0., 0., 1.], rtol=0., atol=1e-15)
    assert picked.face.regions["second"].angle_deg == pytest.approx(0.)
    assert saved.counts == {"first": 200, "second": 200}
    sources = load_objects(tmp_path).face(saved.face_id).picks()
    assert [source.scan for source in sources] == ["first", "second"]
    for source in sources:
        np.testing.assert_array_equal(np.sort(source.region), np.arange(200))


@pytest.mark.parametrize("use_blocks", [False, True], ids=["initial-block-build", "existing-blocks"])
@pytest.mark.parametrize("outside", [False, True], ids=["on-radius", "one-ulp-outside"])
def test_pick_counts_original_points_before_saving(tmp_path, use_blocks, outside):
    origin = np.array([83886080., -83886080., 83886080.])
    points = _grid_at_pick_threshold() + origin
    points[-1] = origin + [-6., -8., 0.]
    if outside:
        points[-1, 1] = np.nextafter(points[-1, 1], -np.inf)
    cloud = tmp_path / "scan.ply"
    write_ply_xyz(cloud, points)
    save_scans(tmp_path, ScanSet([Scan("scan", cloud.name, fixed=True, n_points=len(points))]))
    fixed_adjustment(tmp_path, "placed")
    if use_blocks:
        os.utime(cloud, ns=(1_000_000_000, 1_000_000_000))
        assert prepare_source_blocks(tmp_path, "scan", cloud) is not None

    def collect():
        return collect_pick(tmp_path, RaySurface("scan", origin), ("scan",), {"scan": points},
                            [0., 0., -1.], [0., 1., 0.], cancelled=lambda: False)

    if outside:
        with pytest.raises(SurfaceExtractionRefused, match="199 points near the pick, fewer than 200"):
            collect()
        assert load_objects(tmp_path) is None
    else:
        saved = save_pick(tmp_path, collect())
        source, = load_objects(tmp_path).face(saved.face_id).picks()
        np.testing.assert_array_equal(np.sort(source.region), np.arange(200))
        np.testing.assert_array_equal(read_source_points(tmp_path, source, {"scan": cloud}, {}), points[source.region])


def test_other_scan_does_not_count_distant_points_towards_pick_minimum(tmp_path):
    origin = np.array([85899345920., -85899345920., 85899345920.])
    points = _grid_at_pick_threshold() + origin
    detection = load_settings(tmp_path).detection
    reference = pick_face(points, np.arange(len(points)), origin, [0., 0., -1.], [0., 1., 0.], detection, scan="first")
    other_scan = np.vstack((points[1:], origin + [8., 8., 0.]))

    with pytest.raises(RegionRefused, match="too few points at the pick.*199, fewer than 200"):
        scan_region(reference, other_scan, np.arange(len(other_scan)), origin, detection, scan="second")


def test_stickers_use_the_same_signed_face_bins_as_the_pick(tmp_path):
    points = _grid_at_pick_threshold()
    face = pick_face(points, np.arange(len(points)), np.zeros(3), [0., 0., -1.], [0., 1., 0.],
                     load_settings(tmp_path).detection, scan="scan")
    face = replace(face, bins_i=np.array([1, -1]), bins_j=np.array([0, -1]))
    positions = {"edge": (5., 0., 0.), "before": (np.nextafter(5., 0.), 0., 0.),
                 "negative": (-.1, -.1, 0.), "hole": (0., 0., 0.), "off_plane": (5., 0., 1.)}
    save_markers(tmp_path, MarkerSet([Observation("scan", name, xyz, kind="sticker", face_xyz=xyz,
                                                 normal=(0., 0., 1.), offset_mm=0.)
                                      for name, xyz in positions.items()]))
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(name, xyz) for name, xyz in positions.items()]))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)),
                                       [MatchPair(name, name) for name in positions], 2.))

    assert pick_assignment._sticker_names(tmp_path, face, {"scan": np.eye(4)}, {"scan"}, .5) == ("edge", "negative")


def test_replacement_orders_primary_first(two_scans):
    project, display = two_scans
    face = Face("surface", "Surface")
    save_objects(project, Objects(unassigned=[face]))
    first = save_pick(project, _pick(project, display), destination=face.id)

    save_pick(project, _pick(project, display, scan="second"), destination=face.id, replace_pick=first.edit)

    assert [source.scan for source in load_objects(project).face(face.id).picks()] == ["second", "first"]


def test_reuses_blocks_without_hashing(two_scans, monkeypatch):
    """Existing blocks are opened without hashing the source."""
    project, display = two_scans

    def unexpected_hash(*args, **options):
        pytest.fail("Pick hashed the entire cloud")

    monkeypatch.setattr(cloud_identity, "file_digest", unexpected_hash)
    assert _pick(project, display).face.regions.keys() == {"second"}


def test_same_rows_add_nothing(two_scans, monkeypatch):
    """Picking the same rows again reuses them without reading their coordinates."""
    project, display = two_scans
    picked = _pick(project, display)
    first = save_pick(project, picked)
    monkeypatch.setattr(pick_assignment, "read_source_points", lambda *_: pytest.fail("read existing face geometry"))
    second = save_pick(project, picked)

    assert second.face_id == first.face_id
    assert second.counts == {"first": 0, "second": 0}


def test_same_rows_ignore_pick_normal(two_scans):
    """Same rows reuse the face with a different pick normal."""
    project, display = two_scans
    picked = _pick(project, display)
    first = save_pick(project, picked)
    angle = np.deg2rad(1)
    normal = np.array([np.sin(angle), 0., np.cos(angle)])
    again = replace(picked, face=replace(picked.face, n=normal))

    second = save_pick(project, again)

    assert second.face_id == first.face_id
    assert second.counts == {"first": 0, "second": 0}


def test_shared_rows_add_only_new_points(two_scans):
    """Shared rows include only the new points."""
    project, display = two_scans
    picked = _pick(project, display)
    kept = picked.face.index[1:-1]
    partial = replace(picked, face=replace(picked.face, index=kept, uvh=picked.face.uvh[1:-1]))
    first = save_pick(project, partial)

    extended = save_pick(project, picked)

    assert extended.face_id == first.face_id
    assert extended.counts == {"first": 2, "second": 0}


def test_switch_preserves_matching_source(two_scans):
    """Same source rows reuse the face after switching solution."""
    project, display = two_scans
    first = save_pick(project, _pick(project, display))
    fixed_adjustment(project, "different", translations={name: (0., 0., 30.) for name in display})
    picked = collect_pick(project, RaySurface("first", np.array([0., 0., 30.])), tuple(display), display,
                          np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)

    again = save_pick(project, picked)

    assert again.face_id == first.face_id
    assert again.counts == {"first": 0, "second": 0}


def test_pick_does_not_duplicate_mark_face(two_scans):
    """A pick over a marked face does not duplicate it."""
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    plane = {"normal": [0., 0., 1.], "d": 0., "n_points": len(rows),
             "inlier_local": np.arange(len(rows))}
    save_plane(project / "scans" / "first", 1, "Panel", display["first"][rows], rows,
               None, None, fit_summary={"plane": plane})

    assignment = save_pick(project, picked)

    assert assignment.face_id is None
    assert "Already marked on first" in assignment.reason


def test_pick_refuses_invalid_mark_inliers(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    scan = project / "scans" / "first"
    plane = {"normal": [0., 0., 1.], "d": 0., "n_points": len(rows),
             "inlier_local": np.arange(len(rows))}
    save_plane(scan, 1, "Panel", display["first"][rows], rows, None, None, fit_summary={"plane": plane})
    saved = plane_files_for_id(scan, 1)
    np.save(saved.inliers["plane", None], np.r_[rows[:-1], -1])

    with pytest.raises(InvalidMeasurement, match="first.*Panel.*vertex rows outside"):
        save_pick(project, picked)

    assert load_objects(project) is None
    face = Face("surface", "Surface")
    save_objects(project, Objects(unassigned=[face]))
    assigned = save_pick(project, picked, destination=face.id)
    assert assigned.face_id == face.id


@pytest.mark.parametrize("damage", ["missing", "truncated", "noninteger"])
def test_pick_reports_unreadable_mark(two_scans, damage):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    scan = project / "scans" / "first"
    plane = {"normal": [0., 0., 1.], "d": 0., "inlier_local": np.arange(len(rows))}
    save_plane(scan, 1, "Panel", display["first"][rows], rows, None, None, fit_summary={"plane": plane})
    path = plane_files_for_id(scan, 1).inliers["plane", None]
    if damage == "missing":
        path.unlink()
    elif damage == "truncated":
        path.write_bytes(path.read_bytes()[:32])
    else:
        np.save(path, rows.astype(float))
    save_plane(scan, 2, "Other panel", display["first"][rows], rows, None, None, fit_summary={"plane": plane})

    assert [(name, record.plane_id) for name, record in register_planes(project)] == [("first", 2)]

    with pytest.raises(InvalidMeasurement) as raised:
        save_pick(project, picked)

    assert "first" in str(raised.value) and "Panel" in str(raised.value)
    assert path.name in str(raised.value)
    assert load_objects(project) is None
    face = Face("surface", "Surface")
    save_objects(project, Objects(unassigned=[face]))
    assert save_pick(project, picked, destination=face.id).face_id == face.id


def test_pick_ignores_unseen_bad_mark(two_scans):
    project, display = two_scans
    picked = _pick(project, {"first": display["first"]})
    rows = np.arange(100)
    scan = project / "scans" / "second"
    plane = {"normal": [0., 0., 1.], "d": 0., "inlier_local": rows}
    save_plane(scan, 1, "Other scan", display["second"][rows], rows, None, None, fit_summary={"plane": plane})
    plane_files_for_id(scan, 1).inliers["plane", None].unlink()

    assert save_pick(project, picked).face_id is not None


def test_pick_ignores_region_without_inliers(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    scan = project / "scans" / "first"
    save_plane(scan, 1, "Unfitted region", display["first"][rows], rows, None, None)
    plane_files_for_id(scan, 1).indices.unlink()

    assert save_pick(project, picked).face_id is not None


def test_surfaces_are_ordered_on_the_ray():
    axis = np.arange(-2., 2.1, .25)
    uu, vv = np.meshgrid(axis, axis)
    front = np.c_[uu.ravel(), vv.ravel(), np.zeros(uu.size)]
    behind = front + (0., 0., -20.)
    clouds = {"front": front, "behind": behind}
    transforms = {name: np.eye(4) for name in clouds}

    surfaces = find_ray_surfaces(clouds, transforms, np.array([0., 0., 20.]), np.array([0., 0., -1.]), 10.)

    assert [surface.scan for surface in surfaces] == ["front", "behind"]


@pytest.mark.parametrize("depth", [100., 83886080.])
def test_measure_ray_keeps_the_same_boundary_points_at_great_depth(depth):
    radius = depth_search_radius(11.)
    origin = np.zeros(3)
    direction = np.array([0., 0., 1.])
    far_edge = np.c_[np.full(8, radius), np.zeros(8), depth + np.arange(8)]
    outside = np.c_[np.full(8, np.nextafter(radius, np.inf)), np.zeros(8), depth + 25. + np.arange(8)]
    beneath = np.c_[np.full(8, 26.395), np.zeros(8), depth + 50. + np.arange(8)]
    clouds = {"outside": outside, "beneath": beneath, "edge": far_edge, "backward": -far_edge}
    transforms = {name: np.eye(4) for name in clouds}

    surfaces = find_ray_surfaces(clouds, transforms, origin, direction, 11.)
    layers = pick_depth_layers(np.concatenate(list(clouds.values())), None, origin, direction, 11.)

    assert [surface.scan for surface in surfaces] == ["edge", "beneath"]
    assert [layer.n_points for layer in layers] == [8, 8]
    for surface, layer in zip(surfaces, layers):
        np.testing.assert_array_equal(surface.seed, layer.seed)


def test_ray_candidates_share_display_frame_for_rotated_and_translated_scans():
    origin = np.array([13., -17., 32.])
    forward = np.array([.6, 0., .8])
    angle = np.deg2rad(35.)
    c, s = np.cos(angle), np.sin(angle)
    rotated = np.eye(4)
    rotated[:3, :3] = np.round([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], 9)
    rotated[:3, 3] = [-31., 12., 6.]
    translated = np.eye(4)
    translated[:3, 3] = [51., 3., -12.]

    def local_cloud(pose, depth):
        world = origin + (depth + np.arange(8))[:, None] * forward + [0., 26.395, 0.]
        return (world - pose[:3, 3]) @ np.linalg.inv(pose[:3, :3]).T

    transforms = {"deeper": translated, "front": rotated}
    clouds = {name: local_cloud(transforms[name], 83886080. + (40. if name == "deeper" else 0.)) for name in transforms}
    world = np.concatenate([transform_rows(transforms[name], cloud) for name, cloud in clouds.items()])

    surfaces = find_ray_surfaces(clouds, transforms, origin, 2. * forward, 11.)
    layers = pick_depth_layers(world, None, origin, 2. * forward, 11.)

    assert [surface.scan for surface in surfaces] == ["front", "deeper"]
    assert [layer.n_points for layer in layers] == [8, 8]
    for surface, layer in zip(surfaces, layers):
        np.testing.assert_array_equal(surface.seed, layer.seed)


def test_refuses_rows_on_multiple_faces(two_scans):
    """Automatic pick refuses rows already on more than one face."""

    project, display = two_scans
    save_objects(project, Objects(unassigned=[Face("left", "Left"), Face("right", "Right")]))
    picked = _pick(project, display)
    face = picked.face
    partial = replace(picked, face=replace(face, index=face.index[1:-1], uvh=face.uvh[1:-1]))
    save_pick(project, partial, destination="left")
    save_pick(project, picked, destination="right")

    ambiguous = save_pick(project, picked)

    assert ambiguous.face_id is None
    assert "Left (first, second), Right (first, second)" in ambiguous.reason
    assert "Choose the destination" in ambiguous.reason
    assert len(ambiguous.objects.face("left").sources[0].region) == len(partial.face.index)


def test_history_checks_added_scan(two_scans):
    project, display = two_scans
    save_objects(project, Objects(unassigned=[Face("left", "Left"), Face("right", "Right")]))
    save_pick(project, _pick(project, {"first": display["first"]}), destination="left")
    run_survey(project)
    second = collect_pick(project, RaySurface("second", np.array([30., 0., 0.])), ("second",),
                          {"second": display["second"]}, np.array([0., 0., -1.]), np.array([0., 1., 0.]),
                          cancelled=lambda: False)
    save_pick(project, second, destination="right")
    history, rows = measure_timeline(project)
    assert preview_measure_action(project, history.history_version, rows[-1].operation.identity).record is not None
    write_ply_xyz(project / "second.ply", display["second"] + [0.0, 0.0, 0.5])
    run_survey(project)

    with pytest.raises(ValueError, match="scan point files changed"):
        preview_measure_action(project, history.history_version, rows[-1].operation.identity)


def test_point_change_cancels_save(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    write_ply_xyz(project / "second.ply", display["second"] + [0.0, 0.0, 0.5])

    with pytest.raises(InvalidMeasurement, match="scan points changed during Pick"):
        save_pick(project, picked)
