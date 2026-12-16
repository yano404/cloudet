from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from cloudet.core.se3 import make_transform, so3_exp
from cloudet.data.formats import MATCHES
from tests.support.project_records import write_project_record
from cloudet.data.files import content_digest
from cloudet.data.input_versions import InputSnapshot, input_versions
from cloudet.data.photogrammetry import PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.data.photo_matches import load_matches, matches_path, save_matches
from cloudet.data.records import format_backup_path
from cloudet.data.registration_files import load_registration
from cloudet.data.solutions import check_solution, load_solution_entry, record_solution, save_solution
from cloudet.register.photo_matching import PhotoMatchOptions, llp_sticker_points, match_auto, match_from_pairs
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.register.photo_matching import match_project
from cloudet.register.results import adjust_project
from cloudet.migrate.project_formats import migrate_project
from tests.support.project_records import read_project_json
from tests.support.photo_network_testbed import PHOTO_SETTINGS, write_photo_network


def _sticker_layout(random, n=150):
    """Sticker centres on five faces of a 2 m object, at least 40 mm apart."""
    faces = [(np.array([0.0, 0.0, 0.0]), np.eye(3)[[0, 1]]), (np.array([0.0, 0.0, 800.0]), np.eye(3)[[0, 1]]),
             (np.array([0.0, 0.0, 0.0]), np.eye(3)[[0, 2]]), (np.array([0.0, 1200.0, 0.0]), np.eye(3)[[0, 2]]),
             (np.array([0.0, 0.0, 0.0]), np.eye(3)[[1, 2]])]
    points = []
    while len(points) < n:
        o, (u, v) = faces[random.integers(len(faces))]
        p = o + random.uniform(0, 2000) * u * (1 if u[0] else 0.6) + random.uniform(0, 800) * v
        if all(np.linalg.norm(p - q) > 40 for q in points):
            points.append(p)
    return np.array(points)


def _simulated_photo_points(random, sticker_coordinates, *, scale=1.0, keep=0.8, extra=0.2, noise=0.15):
    """Photogrammetry of ``keep`` of the stickers, in a frame of its own, with
    ``extra`` points that are not stickers; names of its own, shuffled."""
    R = so3_exp(random.normal(size=3) * 2.0)
    t = random.uniform(-5e4, 5e4, 3)
    seen = random.permutation(len(sticker_coordinates))[: int(keep * len(sticker_coordinates))]
    expected_pairs = {}
    points = []
    for k in seen:
        p = (R @ (sticker_coordinates[k] + random.normal(scale=noise, size=3)) + t) * scale
        points.append(p)
        expected_pairs[len(points) - 1] = f"S{k:03d}"
    lo, hi = sticker_coordinates.min(axis=0), sticker_coordinates.max(axis=0)
    for _ in range(int(extra * len(sticker_coordinates))):
        points.append((R @ random.uniform(lo, hi) + t) * scale)
    order = random.permutation(len(points))
    photo = {f"P{i}": points[j] for i, j in enumerate(order)}
    expected_pairs = {f"P{i}": expected_pairs[j] for i, j in enumerate(order) if j in expected_pairs}
    return photo, expected_pairs


def _simulated_sticker_readings(sticker_coordinates, random, drop=0.0, noise=0.15):
    keep = [k for k in range(len(sticker_coordinates)) if random.random() >= drop]
    return {f"S{k:03d}": sticker_coordinates[k] + random.normal(scale=noise, size=3) for k in keep}


@pytest.mark.parametrize("scale, fixed_scale", [(1.0, True), (1.0, False), (1e-3, False), (1.0003, False)])
def test_matches_by_sticker_layout(scale, fixed_scale):
    """A frame of its own (large rotation and translation, metres instead of
    mm), names of its own, shuffled, 20% extra points on each side.

    Stickers are matched by their layout alone.
    """
    random = np.random.default_rng(3)
    sticker_coordinates = _sticker_layout(random)
    photo, expected_pairs = _simulated_photo_points(random, sticker_coordinates, scale=scale)
    stickers = _simulated_sticker_readings(sticker_coordinates, random)
    unmatched_stickers = {f"X{k}": p for k, p in enumerate(random.uniform(sticker_coordinates.min(0), sticker_coordinates.max(0), (30, 3)))}
    result = match_auto({**stickers, **unmatched_stickers}, photo, options=PhotoMatchOptions(fixed_scale=fixed_scale))
    found_pairs = {p.photo: p.marker for p in result.pairs}
    assert found_pairs == {k: v for k, v in expected_pairs.items() if v in stickers}
    assert result.similarity.scale == pytest.approx(1 / scale, rel=1e-4) if not fixed_scale else result.similarity.scale == 1.0
    assert result.rms_mm < 0.4 and result.max_mm < 1.5
    assert not any("symmetric" in w for w in result.warnings)
    # an overlay that fits part of the layout with the same pairs is not "another" one
    assert result.second_matches < 0.2 * result.best_matches
    assert set(result.unmatched_photo) == set(photo) - set(found_pairs)
    assert set(result.unmatched_markers) == (set(stickers) | set(unmatched_stickers)) - set(found_pairs.values())


def test_hand_pairs_cannot_repeat_a_sticker():
    random = np.random.default_rng(5)
    sticker_coordinates = _sticker_layout(random)
    photo, expected_pairs = _simulated_photo_points(random, sticker_coordinates)
    stickers = _simulated_sticker_readings(sticker_coordinates, random)
    (p0, m0), (p1, m1), (p2, m2) = list(expected_pairs.items())[:3]
    with pytest.raises(ValueError, match="twice"):
        match_from_pairs(stickers, photo, [(m0, p0), (m0, p1), (m2, p2)])



def test_collinear_pairs_do_not_align():
    """Collinear hand pairs do not determine alignment."""
    origin = np.array([0.0, 0.0, 0.0])
    line = {"L0": origin, "L1": origin + [100.0, 0.0, 0.0], "L2": origin + [200.0, 0.0, 0.0001]}
    with pytest.raises(ValueError, match="line"):
        match_from_pairs(line, line, [("L0", "L0"), ("L1", "L1"), ("L2", "L2")])


def test_three_manual_pairs_match_the_rest():
    """Three pairs given by hand match the rest."""
    random = np.random.default_rng(5)
    sticker_coordinates = _sticker_layout(random)
    photo, expected_pairs = _simulated_photo_points(random, sticker_coordinates, scale=1e-3)
    stickers = _simulated_sticker_readings(sticker_coordinates, random)
    hand = [(m, p) for p, m in list(expected_pairs.items())[:3]]
    result = match_from_pairs(stickers, photo, hand)
    assert {p.photo: p.marker for p in result.pairs} == {k: v for k, v in expected_pairs.items() if v in stickers}
    assert {(p.marker, p.photo) for p in result.pairs if p.fixed} == set(hand)
    with pytest.raises(ValueError, match="3 pairs"):
        match_from_pairs(stickers, photo, hand[:2])


def test_a_symmetric_layout_is_warned():
    """On a regular grid many shifted overlays fit almost as well."""
    g = np.array([[x, y, 0.0] for x in range(0, 1000, 100) for y in range(0, 600, 100)], dtype=float)
    random = np.random.default_rng(1)
    sticker_coordinates = {f"S{k:03d}": p + random.normal(scale=0.1, size=3) for k, p in enumerate(g)}
    R = so3_exp([0.3, -0.2, 1.0])
    photo = {f"P{k}": R @ p + [100.0, 200.0, 300.0] for k, p in enumerate(g)}
    result = match_auto(sticker_coordinates, photo)
    assert any("symmetric" in w for w in result.warnings)


@pytest.fixture
def rematched_points(tmp_path):
    random = np.random.default_rng(8)
    sticker_coordinates = _sticker_layout(random)
    photo, expected_pairs = _simulated_photo_points(random, sticker_coordinates)
    stickers = _simulated_sticker_readings(sticker_coordinates, random)
    result = match_auto(stickers, photo)
    first, second = result.pairs[0], result.pairs[1]
    path = save_matches(tmp_path, result)
    assert path.name == "photogrammetry_matches.json"
    doc = read_project_json(path)
    wrong = next(m for m in stickers if m not in {first.marker, second.marker} and m in {q.marker for q in result.pairs})
    for d in doc["pairs"]:  # by hand: one excluded, one fixed to a sticker it is not
        if d["photo"] == first.photo:
            d["excluded"] = True
        elif d["photo"] == second.photo:
            d["marker"], d["fixed"] = wrong, True
        elif d["marker"] == wrong:
            d["marker"] = second.marker  # (keep the file one-to-one)
    write_project_record(path, MATCHES, doc)
    edited = load_matches(tmp_path)
    again = match_auto(stickers, photo, previous=edited)
    return first.photo, second.photo, wrong, edited, again


def test_reload_keeps_manual_exclusion(rematched_points):
    """Reloaded pairs keep the manual exclusion."""
    excluded, _, _, edited, _ = rematched_points
    assert next(pair for pair in edited.pairs if pair.photo == excluded).excluded


def test_rematch_keeps_excluded_point(rematched_points):
    """Rematching keeps the manually excluded point unpaired."""
    excluded, _, _, _, again = rematched_points
    pair = next(pair for pair in again.pairs if pair.photo == excluded)
    assert pair.excluded and not pair.fixed
    assert [pair for pair in again.used_pairs() if pair.photo == excluded] == []


def test_rematching_preserves_a_manual_pair(rematched_points):
    _, fixed, sticker, _, again = rematched_points
    pair = next(pair for pair in again.pairs if pair.photo == fixed)
    assert (pair.marker, pair.fixed) == (sticker, True)
    assert sum(pair.marker == sticker for pair in again.used_pairs()) == 1


def test_warns_near_match_limit():
    """Pair near the distance limit is warned."""
    random = np.random.default_rng(9)
    sticker_coordinates = _sticker_layout(random, n=60)
    photo, expected_pairs = _simulated_photo_points(random, sticker_coordinates, keep=1.0, extra=0.0, noise=0.05)
    stickers = _simulated_sticker_readings(sticker_coordinates, random, noise=0.05)
    victim = next(iter(expected_pairs))
    S = match_auto(stickers, photo).similarity
    photo[victim] = S.inverse().apply(S.apply(photo[victim]) + [1.7, 0.0, 0.0])  # 1.7 mm off (limit 2)
    result = match_auto(stickers, photo)
    assert any(victim in w and "limit" in w for w in result.warnings)


def test_averages_readings_by_sticker():
    """Enabled readings of a sticker are averaged in the common frame."""
    T = {"a": np.eye(4), "b": make_transform(so3_exp([0.0, 0.0, 0.1]), [10.0, 0.0, 0.0])}
    point_in_second_scan = np.linalg.inv(T["b"]) @ np.array([1.0, 2.0, 3.0, 1.0])
    observations = MarkerSet([
        Observation("a", "S1", (1.0, 2.0, 3.2), kind="sticker"),
        Observation("b", "S1", tuple(point_in_second_scan[:3]), kind="sticker"),
        Observation("a", "S2", (5.0, 5.0, 5.0), kind="sticker", use=False),
        Observation("a", "T1", (9.0, 9.0, 9.0)),  # cones are not photogrammetry targets
        Observation("c", "S3", (0.0, 0.0, 0.0), kind="sticker"),  # no transform: left out
    ])
    points = llp_sticker_points(observations, T)
    assert set(points) == {"S1"}
    np.testing.assert_allclose(points["S1"], [1.0, 2.0, 3.1], atol=1e-9)


def test_three_pairs_by_hand_in_a_project(tmp_path):
    root, expected_pairs = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    hand = [(m, p) for p, m in list(expected_pairs.items())[:3]]
    result = match_project(root, PHOTO_SETTINGS, pairs=hand)
    assert {p.photo: p.marker for p in result.pairs} == expected_pairs


@pytest.fixture
def manual_photo_project(tmp_path):
    root, expected_pairs = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    known = [(marker, point) for point, marker in expected_pairs.items()]
    match_project(root, PHOTO_SETTINGS, pairs=known[:3])
    return root, known


def test_hand_matches_keep_earlier_pins(manual_photo_project):
    root, known = manual_photo_project
    match_project(root, PHOTO_SETTINGS, pairs=known[3:6])
    result = load_matches(root)
    assert {(pair.marker, pair.photo) for pair in result.pairs if pair.fixed} == set(known[:6])


def test_conflicting_pin_preserves_record(manual_photo_project):
    root, known = manual_photo_project
    path = root / "registration" / "photogrammetry_matches.json"
    original = path.read_bytes()
    conflicting = [(known[0][0], known[3][1]), *known[4:6]]
    with pytest.raises(ValueError, match="conflicts with the fixed pair"):
        match_project(root, PHOTO_SETTINGS, pairs=conflicting)
    assert path.read_bytes() == original


@pytest.fixture
def old_correspondences(tmp_path):
    root, _ = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    match_project(root, PHOTO_SETTINGS)
    path = matches_path(root)
    legacy = json.loads(path.read_bytes())["body"]
    path.write_text(json.dumps({**legacy, "version": 1, "units": "mm"}, indent=1))
    recorded = input_versions(root)
    migrate_project(root)
    return root, path, recorded


@pytest.mark.parametrize("has_observation_versions", [False, True])
def test_same_pairs_keep_older_solution(old_correspondences, has_observation_versions):
    """Matching the same values keeps an older solution current."""
    root, path, recorded = old_correspondences
    matched_digest = recorded["photogrammetry_matches"]["sha256"]
    extra = {"observation_versions": {str(path.relative_to(root)): matched_digest}} if (
        has_observation_versions) else {}
    solution = record_solution("original", recorded, adjustment_id=load_registration(root)["adjustment_id"], **extra)
    save_solution(root, solution)

    match_project(root, PHOTO_SETTINGS)
    migrate_project(root)

    converted = load_solution_entry(root, solution.id)
    assert not check_solution(root, converted)[0]
    assert not converted.inputs


def test_unsolved_frame_change_marks_stale(old_correspondences):
    """Matching frame change without a solved photogrammetry frame marks the solution outdated."""
    root, path, _ = old_correspondences
    observed = InputSnapshot(root, {path: path.read_bytes()}).observation_versions()
    solution = record_solution("original", {}, observation_versions=observed)
    matched = load_matches(root)
    moved_frame = replace(matched.similarity, rotation=so3_exp([np.pi, 0, 0]) @ matched.similarity.rotation)

    save_matches(root, replace(matched, similarity=moved_frame))

    assert check_solution(root, solution)[0]


def test_equivalent_pairs_use_solved_frame(old_correspondences):
    """Adjust uses the solved frame for equivalent migrated pairs."""
    root, _, recorded = old_correspondences
    before = adjust_project(root, PHOTO_SETTINGS)
    solution = record_solution("original", recorded, adjustment_id=load_registration(root)["adjustment_id"])
    save_solution(root, solution)
    matched = load_matches(root)
    moved_frame = replace(matched.similarity, rotation=so3_exp([np.pi, 0, 0]) @ matched.similarity.rotation)
    save_matches(root, replace(matched, similarity=moved_frame))

    after = adjust_project(root, PHOTO_SETTINGS, save=False)
    migrate_project(root)

    assert not check_solution(root, load_solution_entry(root, solution.id))[0]
    assert after.adjustment.converged
    for scan, pose in before.adjustment.transforms.items():
        np.testing.assert_allclose(pose, after.adjustment.transforms[scan], atol=1e-9)


def test_solved_frame_without_archive(old_correspondences):
    root, path, _ = old_correspondences
    before = adjust_project(root, PHOTO_SETTINGS)
    matching = load_matches(root)
    moved_frame = replace(matching.similarity, rotation=so3_exp([np.pi, 0, 0]) @ matching.similarity.rotation)
    save_matches(root, replace(matching, similarity=moved_frame))
    format_backup_path(path, 1).unlink()

    after = adjust_project(root, PHOTO_SETTINGS, save=False)

    for scan, pose in before.adjustment.transforms.items():
        np.testing.assert_allclose(after.adjustment.transforms[scan], pose, atol=1e-9)


def test_pair_evidence_keeps_time(old_correspondences):
    root, path, _ = old_correspondences
    current = json.loads(path.read_bytes())
    del current["body"]["original_pair_version"]
    path.write_text(json.dumps(current))
    timestamp = path.stat().st_mtime_ns

    migrate_project(root)

    assert path.stat().st_mtime_ns == timestamp


def test_changed_pair_marks_solution_stale(old_correspondences):
    """Changing a pair marks the older solution outdated."""
    root, path, _ = old_correspondences
    observed = InputSnapshot(root, {path: path.read_bytes()}).observation_versions()
    solution = record_solution("original", {}, observation_versions=observed)
    result = load_matches(root)
    result.pairs.pop()

    save_matches(root, result)

    assert check_solution(root, solution)[0]


def test_stale_matches_block_adjustment(tmp_path):
    """Pairs refer to points by name and position: re-imported points that
    were renumbered (or a point removed) make Adjust refuse, saying which,
    instead of adjusting with pairs that mean other points.

    Matches that no longer fit the points stop the adjustment.
    """
    root, expected_pairs = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    match_project(root, PHOTO_SETTINGS)
    adjust_project(root, PHOTO_SETTINGS)
    before = (root / "registration" / "transforms.json").read_text()
    points = load_photogrammetry(root).points
    names = [p.name for p in points]
    renumbered = [replace(p, name=names[(k + 1) % len(names)]) for k, p in enumerate(points)][1:]
    save_photogrammetry(root, PhotoSet(renumbered, sigma_mm=0.1))
    with pytest.raises(ValueError, match="Match again") as e:
        adjust_project(root, PHOTO_SETTINGS)
    assert names[0] in str(e.value)  # its point is gone
    assert (root / "registration" / "transforms.json").read_text() == before
    result = match_project(root, PHOTO_SETTINGS)    # matching again fits the new points
    assert len(result.used_pairs()) == 29
    adjust_project(root, PHOTO_SETTINGS)


@pytest.fixture
def match_with_a_missing_fixed_sticker(tmp_path):
    root, expected_pairs = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    photo, marker = next(iter(expected_pairs.items()))
    match_project(root, PHOTO_SETTINGS, pairs=[(name, point) for point, name in list(expected_pairs.items())[:3]])
    saved = saved_photo_markers(root)
    save_markers(root, MarkerSet([replace(row, marker="RENAMED") if row.marker == marker else row
                                  for row in saved.observations], sigma_mm=saved.sigma_mm))
    return root, photo, marker, match_project(root, PHOTO_SETTINGS)


def test_rematch_keeps_missing_fixed_pair(match_with_a_missing_fixed_sticker):
    """Rematching keeps the missing fixed pair."""
    _, photo, marker, result = match_with_a_missing_fixed_sticker
    kept = next(pair for pair in result.pairs if pair.photo == photo)
    assert (kept.marker, kept.fixed) == (marker, True)
    assert any(photo in warning and "not found" in warning for warning in result.warnings)


def test_missing_fixed_pair_blocks_adjust(match_with_a_missing_fixed_sticker):
    """Adjustment refuses a missing fixed pair."""
    root, photo, _, _ = match_with_a_missing_fixed_sticker
    with pytest.raises(ValueError, match=photo):
        adjust_project(root, PHOTO_SETTINGS)


def test_unobserved_stickers_are_reported(tmp_path):
    """Photogrammetry with no point on an observed sticker is said."""
    root, expected_pairs = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    match_project(root, PHOTO_SETTINGS)
    observations = saved_photo_markers(root)
    save_markers(root, MarkerSet([o for o in observations.observations if o.kind != "sticker"]
                                 + [replace(o, use=False) for o in observations.observations if o.kind == "sticker"],
                                 sigma_mm=observations.sigma_mm))
    with pytest.raises(ValueError, match="Match again"):
        adjust_project(root, PHOTO_SETTINGS)  # every pair's sticker is no longer used


def saved_photo_markers(root):
    return load_markers(root)
