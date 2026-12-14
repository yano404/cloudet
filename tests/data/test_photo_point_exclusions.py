"""Keep the photogrammetry coordinates and sticker exclusions consistent."""

from dataclasses import replace

import numpy as np
import pytest


@pytest.fixture
def two_photo_points(tmp_path):
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry

    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("A", (1., 2., 3.)), PhotoPoint("B", (4., 5., 6.))]))
    return tmp_path


def test_exclusions_undo_in_sequence(two_photo_points):
    """Sequential exclusions can both be undone."""
    from cloudet.data.photo_edits import set_point_use
    from cloudet.data.photogrammetry import load_photogrammetry

    project = two_photo_points
    _, first = set_point_use(project, {"A": False})
    _, second = set_point_use(project, {"B": False})

    set_point_use(project, {"B": True}, expected_points=second)
    set_point_use(project, {"A": True}, expected_points=first)

    assert {point.name for point in load_photogrammetry(project).used()} == {"A", "B"}


def test_undo_preserves_later_point_edit(two_photo_points):
    """Undo refuses to change a point edited after exclusion."""
    from cloudet.data.photo_edits import TableChangedMeanwhile, set_point_use
    from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry

    project = two_photo_points
    _, saved = set_point_use(project, {"A": False})
    photo = load_photogrammetry(project)
    photo.points[0] = replace(photo.points[0], xyz=(1., 2., 4.))
    save_photogrammetry(project, photo)

    with pytest.raises(TableChangedMeanwhile, match="selected points changed"):
        set_point_use(project, {"A": True}, expected_points=saved)
    assert load_photogrammetry(project).get("A") == photo.points[0]


def test_catalogue_rejects_moved_photo_point(two_photo_points):
    """Catalogue command refuses changed photo coordinates."""
    from cloudet.core.calculation_errors import CalculationRefused
    from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry
    from cloudet.register.object_tree import load_objects_browser, require_browser_inputs

    project = two_photo_points
    browser = load_objects_browser(project)
    photo = load_photogrammetry(project)
    photo.points[0] = replace(photo.points[0], xyz=(1., 2., 4.))
    save_photogrammetry(project, photo)

    with pytest.raises(CalculationRefused, match="object scene changed"):
        require_browser_inputs(browser)


@pytest.fixture
def paired_photo_points(two_photo_points):
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches

    root = two_photo_points
    save_markers(root, MarkerSet([
        Observation("scan", name, xyz, kind="sticker", normal=(0., 0., 1.), offset_mm=0., face_xyz=xyz)
        for name, xyz in (("first", (1., 2., 3.)), ("second", (4., 5., 6.)))
    ]))
    identity = Similarity(np.eye(3), np.zeros(3))
    save_matches(root, MatchResult(identity, [MatchPair("A", "first"), MatchPair("B", "second")], 2.))
    return root


def _exclude_point(root, name):
    from cloudet.data.files import FileVersion
    from cloudet.data.photogrammetry import photogrammetry_path
    from cloudet.register.photo_inclusion import exclude_points_and_pairs

    version = FileVersion.from_stat(photogrammetry_path(root).stat())
    return exclude_points_and_pairs(root, (name,), expected_version=version)


def test_exclude_keeps_other_observation(paired_photo_points):
    """Leaving out a paired point keeps the other adjustment observation."""
    from cloudet.data.markers import load_markers
    from cloudet.data.settings import RegistrationParams
    from cloudet.register.adjustment_inputs import photogrammetry_observations

    root = paired_photo_points
    _exclude_point(root, "A")

    observations = photogrammetry_observations(root, RegistrationParams(use_photogrammetry=True), load_markers(root))
    assert observations.names == ("B",)


def test_undo_restores_pairs_in_reverse(paired_photo_points):
    """Two exclusions restore their pairs in reverse order."""
    from cloudet.data.photo_matches import load_matches
    from cloudet.data.photogrammetry import load_photogrammetry

    root = paired_photo_points
    first, second = _exclude_point(root, "A"), _exclude_point(root, "B")
    second(root)
    first(root)

    assert {pair.photo for pair in load_matches(root).used_pairs()} == {"A", "B"}
    assert {point.name for point in load_photogrammetry(root).used()} == {"A", "B"}
