from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, load_matches, save_matches, matches_path
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.register.matching import rematch_project
from cloudet.register.pair_edits import change_match
from cloudet.register.photo_matching import match_auto, match_from_pairs
from cloudet.register.use_switch import set_use
from tests.support.reference_testbed import HELD, saved_reference_project

def matched_photo_points():
    S = Similarity(np.eye(3), np.zeros(3), 1.0)
    return MatchResult(S, [MatchPair("P1", "S1", (0, 0, 0), 0.1), MatchPair("P2", "S2", (1, 0, 0), 0.2),
                           MatchPair("P3", "S3", (2, 0, 0), 1.6)], 2.0, unmatched_photo=["P4"],
                       unmatched_markers=["S4"])


def test_manual_exclusion_requires_a_reason():
    with pytest.raises(ValueError, match="reason"):
        change_match(matched_photo_points(), "exclude", "P3", reason=" ")


@pytest.fixture
def excluded_pair():
    return change_match(matched_photo_points(), "exclude", "P3", reason="near the 2 mm limit")


def test_excluded_pair_keeps_its_reason(excluded_pair):
    point = next(point for point in excluded_pair.pairs if point.photo == "P3")
    assert point.excluded and point.note.endswith("exclude: near the 2 mm limit")


def test_pair_can_be_reincluded(excluded_pair):
    """Reincluding a pair makes it available again."""
    result = change_match(excluded_pair, "include", "P3", reason="checked")
    assert not next(point for point in result.pairs if point.photo == "P3").excluded


@pytest.fixture
def changed_pair(excluded_pair):
    return change_match(excluded_pair, "link", "P4", marker="S2", reason="seen in the photos",
                        photo_xyz=(3, 0, 0), distance_mm=0.4)


def test_manual_link_replaces_previous_pair(changed_pair):
    """Manual link replaces the stickers previous pair."""
    used = {(point.photo, point.marker, point.fixed) for point in changed_pair.used_pairs()}
    assert used == {("P1", "S1", False), ("P4", "S2", True)}
    assert "P2" in changed_pair.unmatched_photo
    assert "P4" not in changed_pair.unmatched_photo and "S4" in changed_pair.unmatched_markers


def test_excluded_pair_keeps_its_sticker(changed_pair):
    """Manual link cannot take a sticker from an excluded pair."""
    with pytest.raises(ValueError, match="excluded pair"):
        change_match(changed_pair, "link", "P2", marker="S3", reason="x")


def test_automatic_pairs_require_exclusion(changed_pair):
    """Automatic pairs must be excluded instead of unlinked."""
    with pytest.raises(ValueError, match="exclude it instead"):
        change_match(changed_pair, "unlink", "P1", reason="x")


def test_unlink_returns_point_to_unmatched(changed_pair):
    """Unlinking a manual pair returns the point to unmatched."""
    result = change_match(changed_pair, "unlink", "P4", reason="wrong")
    assert all(point.photo != "P4" for point in result.pairs) and "P4" in result.unmatched_photo


@pytest.fixture
def edited_pairs(tmp_path):
    rng = np.random.default_rng(3)
    stickers = {f"S{index}": rng.uniform(0, 1000, 3) for index in range(12)}
    photo = {f"P{index}": stickers[f"S{index}"] + rng.normal(scale=0.05, size=3) for index in range(12)}
    result = match_auto(stickers, photo)
    result = change_match(result, "exclude", "P3", reason="mirror face")
    result = change_match(result, "link", "P5", marker="S5", reason="by hand", photo_xyz=photo["P5"], distance_mm=0.1)
    save_matches(tmp_path, result)
    return stickers, photo, load_matches(tmp_path)


def test_reload_keeps_exclusion_note(edited_pairs):
    """Reloading matches keeps the exclusion note."""
    _, _, loaded = edited_pairs
    assert next(point for point in loaded.pairs if point.photo == "P3").note.endswith("exclude: mirror face")


@pytest.fixture
def rematched_pairs(edited_pairs):
    stickers, photo, loaded = edited_pairs
    return {point.photo: point for point in match_auto(stickers, photo, previous=loaded).pairs}


def test_matching_again_keeps_an_exclusion(rematched_pairs):
    point = rematched_pairs["P3"]
    assert point.excluded and point.note.endswith("mirror face")


def test_matching_again_keeps_a_manual_link(rematched_pairs):
    point = rematched_pairs["P5"]
    assert point.fixed and point.note.endswith("link: by hand")


def test_manual_changes_keep_their_reasons(tmp_path):

    """Every hand change of the matches is kept with its reason."""
    res = change_match(matched_photo_points(), "exclude", "P3", reason="mirror face")
    res = change_match(res, "include", "P3", reason="checked again")
    res = change_match(res, "link", "P4", marker="S4", reason="seen in the photos")
    res = change_match(res, "unlink", "P4", reason="wrong sticker")
    save_matches(tmp_path, res)
    back = load_matches(tmp_path)
    assert [(e["op"], e["photo"], e["reason"]) for e in back.edits] == [
        ("exclude", "P3", "mirror face"), ("include", "P3", "checked again"), ("link", "P4", "seen in the photos"),
        ("unlink", "P4", "wrong sticker")]
    assert back.edits[1]["before"]["note"].endswith("exclude: mirror face")
    rng = np.random.default_rng(1)
    llp = {f"S{k}": rng.uniform(0, 1000, 3) for k in range(1, 9)}
    photo = {f"P{k}": llp[f"S{k}"] for k in range(1, 9)}
    again = match_from_pairs(llp, photo, [("S1", "P1"), ("S2", "P2"), ("S5", "P5")], previous=back)
    assert again.edits[:-1] == back.edits
    assert again.edits[-1]["op"] == "fix pairs"
    p3 = next(p for p in again.pairs if p.photo == "P3")
    assert p3.note.endswith("include: checked again")  # and the note of the same pair


def test_undo_first_match_removes_pairs(tmp_path):
    """Undo of first matching removes the matches."""
    root = saved_reference_project(tmp_path, match_stickers=False)
    _, restore = rematch_project(root, HELD)
    restore(root)

    assert load_matches(root) is None


def test_undo_requires_the_recorded_prior(tmp_path):
    root = saved_reference_project(tmp_path)
    matches_path(root).unlink()
    _, restore = rematch_project(root, HELD)
    saved = matches_path(root).read_bytes()

    with pytest.raises(CalculationRefused, match="matching that preceded this edit is unavailable"):
        restore(root)

    assert matches_path(root).read_bytes() == saved


@pytest.fixture
def saved_pairs(tmp_path):

    position = (0., 0., 0.)
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("P1", position)]))
    save_markers(tmp_path, MarkerSet([Observation("left", "S1", position, kind="sticker",
                                                 normal=(0., 0., 1.), offset_mm=0., face_xyz=position)]))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "S1", position, 0.)], 2.))
    return tmp_path


def test_moved_point_blocks_resume(saved_pairs):
    """Cannot resume a pair after its photo point moved."""
    key = ("photo", "P1")
    set_use(saved_pairs, key, False)
    save_photogrammetry(saved_pairs, PhotoSet([PhotoPoint("P1", (1., 0., 0.))]))
    path = matches_path(saved_pairs)
    before = path.read_bytes()

    with pytest.raises(ValueError, match="not the point it was matched for"):
        set_use(saved_pairs, key, True)

    assert path.read_bytes() == before


def test_unchanged_pair_can_resume(saved_pairs):
    """A pair with unchanged inputs can be resumed."""
    key = ("photo", "P1")
    set_use(saved_pairs, key, False)
    set_use(saved_pairs, key, True)

    assert [pair.photo for pair in load_matches(saved_pairs).used_pairs()] == ["P1"]
