from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")



def matched_photo_points():
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity

    S = Similarity(np.eye(3), np.zeros(3), 1.0)
    return MatchResult(S, [MatchPair("P1", "S1", (0, 0, 0), 0.1), MatchPair("P2", "S2", (1, 0, 0), 0.2),
                           MatchPair("P3", "S3", (2, 0, 0), 1.6)], 2.0, unmatched_photo=["P4"],
                       unmatched_markers=["S4"])


def test_hand_changes_to_the_matches_need_a_reason_and_keep_one_point_one_sticker():
    from cloudet.register.matching import change_match

    res = matched_photo_points()
    with pytest.raises(ValueError, match="reason"):
        change_match(res, "exclude", "P3", reason=" ")
    r1 = change_match(res, "exclude", "P3", reason="near the 2 mm limit")
    p3 = next(p for p in r1.pairs if p.photo == "P3")
    assert p3.excluded and p3.note.endswith("exclude: near the 2 mm limit")
    r2 = change_match(r1, "link", "P4", marker="S2", reason="seen in the photos", photo_xyz=(3, 0, 0), distance_mm=0.4)
    assert {(p.photo, p.marker, p.fixed) for p in r2.used_pairs()} == {("P1", "S1", False), ("P4", "S2", True)}
    assert "P2" in r2.unmatched_photo and "P4" not in r2.unmatched_photo and "S4" in r2.unmatched_markers
    with pytest.raises(ValueError, match="excluded pair"):
        change_match(r2, "link", "P2", marker="S3", reason="x")  # S3 is held by P3's exclusion
    with pytest.raises(ValueError, match="exclude it instead"):
        change_match(r2, "unlink", "P1", reason="x")  # an automatic pair would come back
    r3 = change_match(r2, "unlink", "P4", reason="wrong")
    assert all(p.photo != "P4" for p in r3.pairs) and "P4" in r3.unmatched_photo
    r4 = change_match(r1, "include", "P3", reason="checked")
    assert not next(p for p in r4.pairs if p.photo == "P3").excluded


def test_matching_again_keeps_the_pairs_made_by_hand_and_their_notes(tmp_path):
    from cloudet.register.matching import change_match
    from cloudet.data.photo_matches import load_matches, save_matches
    from cloudet.register.photo_matching import match_auto

    rng = np.random.default_rng(3)
    llp = {f"S{k}": rng.uniform(0, 1000, 3) for k in range(12)}
    photo = {f"P{k}": llp[f"S{k}"] + rng.normal(scale=0.05, size=3) for k in range(12)}
    res = match_auto(llp, photo)
    res = change_match(res, "exclude", "P3", reason="mirror face")
    res = change_match(res, "link", "P5", marker="S5", reason="by hand", photo_xyz=photo["P5"], distance_mm=0.1)
    save_matches(tmp_path, res)
    back = load_matches(tmp_path)  # the note is written and read back
    assert next(p for p in back.pairs if p.photo == "P3").note.endswith("exclude: mirror face")
    again = match_auto(llp, photo, previous=back)
    p3 = next(p for p in again.pairs if p.photo == "P3")
    p5 = next(p for p in again.pairs if p.photo == "P5")
    assert p3.excluded and p3.note.endswith("mirror face")
    assert p5.fixed and p5.note.endswith("link: by hand")


def test_every_hand_change_of_the_matches_is_kept_with_its_reason(tmp_path):
    from cloudet.register.matching import change_match
    from cloudet.data.photo_matches import load_matches, save_matches
    from cloudet.register.photo_matching import match_from_pairs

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
    assert again.edits == back.edits  # matching again (pairs given by hand) keeps the history
    p3 = next(p for p in again.pairs if p.photo == "P3")
    assert p3.note.endswith("include: checked again")  # and the note of the same pair
