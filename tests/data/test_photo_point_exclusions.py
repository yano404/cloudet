"""Keep the photogrammetry coordinates and sticker exclusions consistent."""

from dataclasses import replace

import numpy as np
import pytest
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import FileVersion
from cloudet.data.operations.operation_history import (
    OperationHistory, operation_history_path, read_operation_history,
)
from tests.support.project_records import save_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, load_matches, matches_path, save_matches
from cloudet.data.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    load_photogrammetry,
    photogrammetry_path,
    save_photogrammetry,
)
from cloudet.data.records import InvalidRecord
from cloudet.data.settings import RegistrationParams
from cloudet.register.adjustment_inputs import photogrammetry_observations
from cloudet.register.object_tree import load_objects_browser, require_browser_inputs
from cloudet.register.photo_history import EXCLUDE_PHOTOGRAMMETRY, exclude_points_and_pairs
from tests.support.photo_replay import replay_photo_registration
from tests.support.edit_testbed import recorded_edit


@pytest.fixture
def two_photo_points(tmp_path):

    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("A", (1., 2., 3.)), PhotoPoint("B", (4., 5., 6.))]))
    return tmp_path


def test_exclusions_undo_in_sequence(two_photo_points):
    """Sequential exclusions can both be undone."""
    project = two_photo_points
    first = _exclude_point(project, "A")
    second = _exclude_point(project, "B")

    second.restore_records(undo=True)
    first.restore_records(undo=True)

    assert {point.name for point in load_photogrammetry(project).used()} == {"A", "B"}


def test_undo_preserves_later_point_edit(two_photo_points):
    """Undo refuses to change a point edited after exclusion."""
    project = two_photo_points
    undo = _exclude_point(project, "A")
    photo = load_photogrammetry(project)
    photo.points[0] = replace(photo.points[0], xyz=(1., 2., 4.))
    save_photogrammetry(project, photo)

    with pytest.raises(CalculationRefused, match="photogrammetry.json changed"):
        undo.restore_records(undo=True)
    assert load_photogrammetry(project).get("A") == photo.points[0]


def test_catalogue_rejects_moved_photo_point(two_photo_points):
    """Catalogue command refuses changed photo coordinates."""
    project = two_photo_points
    browser = load_objects_browser(project)
    photo = load_photogrammetry(project)
    photo.points[0] = replace(photo.points[0], xyz=(1., 2., 4.))
    save_photogrammetry(project, photo)

    with pytest.raises(CalculationRefused, match="object scene changed"):
        require_browser_inputs(browser)


@pytest.fixture
def paired_photo_points(two_photo_points):

    root = two_photo_points
    save_markers(root, MarkerSet([
        Observation("scan", name, xyz, kind="sticker", normal=(0., 0., 1.), offset_mm=0., face_xyz=xyz)
        for name, xyz in (("first", (1., 2., 3.)), ("second", (4., 5., 6.)))
    ]))
    identity = Similarity(np.eye(3), np.zeros(3))
    save_matches(root, MatchResult(identity, [MatchPair("A", "first"), MatchPair("B", "second")], 2.))
    return root


def _exclude_point(root, name):
    version = FileVersion.from_stat(photogrammetry_path(root).stat())
    _, edit = recorded_edit(root, exclude_points_and_pairs, (name,), expected_version=version)
    return edit


def test_exclude_keeps_other_observation(paired_photo_points):
    """Leaving out a paired point keeps the other adjustment observation."""
    root = paired_photo_points
    _exclude_point(root, "A")

    observations = photogrammetry_observations(root, RegistrationParams(use_photogrammetry=True), load_markers(root))
    assert observations.names == ("B",)


@pytest.mark.parametrize("value", ["false", 0, 1, False, True])
def test_replay_photo_exclusion_keeps_boolean_flags(paired_photo_points, value):
    root = paired_photo_points
    _exclude_point(root, "A")
    history = read_operation_history(root)
    prefix, exclusion = history.operations[:-1], history.operations[-1]
    assert exclusion.kind == EXCLUDE_PHOTOGRAMMETRY
    operation = replace(exclusion, values={**exclusion.values, "use": {"A": value}})
    candidate = OperationHistory((*prefix, operation))
    records = (photogrammetry_path(root), matches_path(root), operation_history_path(root))
    expected = replay_photo_registration(OperationHistory(prefix))
    if type(value) is not bool:
        old = tuple(record.read_bytes() for record in records)
        with pytest.raises(InvalidRecord, match="use.A: expected true or false"):
            save_operation_history(root, candidate, expected_version=history.history_version)
        replayed = replay_photo_registration(candidate)
        assert replayed.state.table == expected.state.table
        assert {pair.photo for pair in replayed.state.matches.used_pairs()} == {"A", "B"}
        assert replayed.outcomes[-1].status is OperationStatus.UNAVAILABLE
        assert replayed.outcomes[-1].reason == "use.A: expected true or false"
    else:
        save_operation_history(root, candidate, expected_version=history.history_version)
        old = tuple(record.read_bytes() for record in records)
        replayed = replay_photo_registration(read_operation_history(root))
        assert replayed.outcomes[-1].status is OperationStatus.APPLIED
        assert replayed.state.table["points"][0].get("use", True) is value
        assert {pair.photo for pair in replayed.state.matches.used_pairs()} == {"B"}
    assert tuple(record.read_bytes() for record in records) == old


def test_undo_restores_pairs_in_reverse(paired_photo_points):
    """Two exclusions restore their pairs in reverse order."""
    root = paired_photo_points
    first, second = _exclude_point(root, "A"), _exclude_point(root, "B")
    second.restore_records(undo=True)
    first.restore_records(undo=True)

    assert {pair.photo for pair in load_matches(root).used_pairs()} == {"A", "B"}
    assert {point.name for point in load_photogrammetry(root).used()} == {"A", "B"}


def test_conflicting_pair_edit_blocks_undo(paired_photo_points):
    root = paired_photo_points
    undo = _exclude_point(root, "A")
    matches = load_matches(root)
    matches.pairs[1] = replace(matches.pairs[1], note="Changed by another writer")
    save_matches(root, matches)
    history = read_operation_history(root)
    saved = photogrammetry_path(root).read_bytes()

    with pytest.raises(CalculationRefused, match="photogrammetry_matches.json changed"):
        undo.restore_records(undo=True)

    assert (photogrammetry_path(root).read_bytes(), read_operation_history(root)) == (saved, history)
