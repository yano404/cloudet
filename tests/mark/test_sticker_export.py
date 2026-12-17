from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import MARK_PLANE
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.mark.sticker_undo import StickerUndo
from cloudet.mark.stickers import StickerCircle, detect_marker_point, merge_stickers, rim_check, select_features
from tests.support.project_records import sticker_observations, write_project_record
from tests.support.sticker_testbed import STICKER_RADIUS_MM, sticker_circle, dot_record, scan_line_sticker_points


def write_sticker_project(path, circles):
    (path / "planes").mkdir(parents=True)
    doc = {"plane_id": 0, "files": 2, "name": "face", "fit": {"plane": None, "circles": circles}}
    write_project_record(path / "planes" / "plane_000.json", MARK_PLANE, doc)
    return path


@pytest.fixture
def merged_stickers(tmp_path):
    a = write_sticker_project(tmp_path / "a", [
        sticker_circle(0, (0, 0, 0), "M1", center_sigma_mm=0.01, dot=dot_record((0, 0, 0), 0.3)),
        sticker_circle(1, (500, 0, 0)),
        sticker_circle(2, (0, 800, 0)),
    ])
    b = write_sticker_project(tmp_path / "b", [
        sticker_circle(0, (1.0, 0.5, 0)),          # unnamed, next to M1
        sticker_circle(1, (500.8, 0.2, 0)),        # unnamed, next to scan_a's unnamed one
        sticker_circle(2, (300, 300, 0), "M9"),
    ])
    circles = sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b")
    cones = MarkerSet([Observation("scan_a", "T1", (9, 9, 9)), Observation("scan_b", "S001", (8, 8, 8))],
                      sigma_mm=0.02)
    return circles, merge_stickers(circles, cones)


def test_unnamed_matches_share_names(merged_stickers):
    """Unnamed centres share a name with matching scans."""
    _, out = merged_stickers
    names = {(o.scan, o.note): o.marker for o in out.markers if o.kind == "sticker"}
    assert names[("scan_b", "face/cir0")] == "M1"
    assert names[("scan_a", "face/cir1")] == names[("scan_b", "face/cir1")] == "S002"  # S001 is taken
    assert names[("scan_a", "face/cir2")] == "S003"
    assert not out.warnings


def test_merging_preserves_cones(merged_stickers):
    """Merging stickers preserves the cones."""
    _, out = merged_stickers
    assert [o.marker for o in out.markers if o.kind == "cone"] == ["T1", "S001"]


def test_export_uses_silver_dot(merged_stickers):
    """Exported sticker uses its silver dot."""
    _, out = merged_stickers
    m1 = next(o for o in out.markers if o.marker == "M1" and o.scan == "scan_a")
    assert (m1.fit_sigma_mm, m1.offset_mm, m1.sigma_mm) == (0.01, 0.3, 0.05)
    assert m1.xyz == pytest.approx((0.0, 0.0, 0.3))  # the silver dot, 0.3 mm above the face


def test_spread_uses_exported_dot_centres(merged_stickers):
    """Sticker spread uses the exported dot centres."""
    _, out = merged_stickers
    row = next(r for r in out.rows if r["name"] == "M1")
    # scan_b's M1 has height 0: its surface is the face
    assert row["scans"] == ["scan_a", "scan_b"] and row["spread_mm"] == pytest.approx(np.sqrt(1 + 0.25 + 0.09))


def test_reexport_replaces_existing_rows(merged_stickers):
    """Exporting again replaces the same observations."""
    circles, out = merged_stickers
    again = merge_stickers(circles, out.markers)  # re-export replaces, does not duplicate
    assert len(again.markers) == len(out.markers)


@pytest.fixture
def dot_project(tmp_path):
    source = write_sticker_project(tmp_path / "a", [
        sticker_circle(0, (0, 0, 0), dot=dot_record((0, 0, 0), 0.3)),
        sticker_circle(1, (500, 0, 0), dot=dot_record((500, 0, 0), 0.3)),
    ])
    return tmp_path, sticker_observations(source, "scan_a")


def test_unchanged_dot_stays_excluded(dot_project):
    """Setting a sticker observation not used (with why, in its note) is a
    decision about that measurement: a re-export keeps it while the circle
    gives the same point, and says when it drops it.

    A sticker set not used stays so while its measurement is unchanged.
    """
    root, circles = dot_project
    out = merge_stickers(circles)
    first = next(o for o in out.markers if o.note == "face/cir0")
    why = "face/cir0; not used: normalized residual 3.4 after the adjustment of 2026-11-23"
    save_markers(root, MarkerSet([replace(o, use=False, note=why) if o is first else o
                                 for o in out.markers.observations]))
    existing = load_markers(root)

    again = merge_stickers(circles, existing)
    o = next(o for o in again.markers if o.xyz == first.xyz)
    assert (o.use, o.note, o.marker) == (False, why, first.marker)
    assert again.by_circle[("scan_a", 0, 0)].marker == first.marker
    assert any("kept not used" in w and first.marker in w for w in again.warnings)
    assert all(o.use for o in again.markers if o.xyz != first.xyz)

    moved = [replace(c, center=(0.0, 0.2, 0.3), face_xyz=(0.0, 0.2, 0.0)) if c.source == "face/cir0" else c
             for c in circles]  # measured again: a new measurement
    third = merge_stickers(moved, existing)
    o = next(o for o in third.markers if o.xyz == (0.0, 0.2, 0.3))
    assert o.use and o.note == "face/cir0"
    assert any("no longer" in w and first.marker in w for w in third.warnings)


@pytest.fixture
def retired_sticker(dot_project):
    root, (circle, _) = dot_project
    saved, = merge_stickers([circle]).markers
    save_markers(root, MarkerSet([saved]))
    save_markers(root, MarkerSet())
    return root, circle, saved


def test_retiring_keeps_issued_identity(retired_sticker):
    root, _, saved = retired_sticker
    loaded = load_markers(root)

    assert not loaded.observations
    assert loaded.retired_stickers == (saved,)


def test_issued_name_is_not_reused(retired_sticker):
    root, circle, _ = retired_sticker
    another = replace(circle, center=(100., 0., 0.3), face_xyz=(100., 0., 0.), plane_id=2)
    proposed, = merge_stickers([another], load_markers(root)).markers

    assert proposed.marker == "S002"


@pytest.fixture
def excluded_observation():
    circle = StickerCircle(
        scan="a", name=None, center=(0., 0., 0.3), normal=(0., 0., 1.), offset_mm=0.3,
        fit_sigma_mm=0.01, source="p1/cir0", face_xyz=(0., 0., 0.), plane_id=1, circle_index=0,
    )
    prior = merge_stickers([circle]).markers
    return circle, MarkerSet([replace(prior.observations[0], use=False, note="Rejected by hand")])


def test_merge_keeps_dot_exclusion(excluded_observation):
    """Exclusion follows the same dot after merge."""
    circle, previous = excluded_observation
    merged = replace(circle, plane_id=2, circle_index=3, source="p2/cir3")

    result = merge_stickers([merged], previous)

    observation = result.by_circle[("a", 2, 3)]
    assert (observation.marker, observation.use, observation.note) == ("S001", False, "Rejected by hand")


@pytest.mark.parametrize(("apply_sigma", "expected"), [
    (False, (0.12, 0.10)),
    (True, (0.22, 0.22)),
], ids=["automatic", "explicit"])
def test_undo_sigma_respects_how_stickers_are_exported(excluded_observation, apply_sigma, expected):
    circle, reviewed = excluded_observation
    restored = replace(reviewed.observations[0], sigma_mm=0.12)
    other_circle = replace(circle, center=(500., 0., 0.3), plane_id=2, source="p2/cir0", name="other")
    unrelated, = merge_stickers([other_circle], sigma_mm=0.10).markers
    before = MarkerSet([restored, unrelated])
    after = MarkerSet([unrelated])
    undo = StickerUndo()
    edit = undo.track(circle.scan, [circle.plane_id])
    undo.planes_saved(circle.scan, "removed")
    undo.published({circle.scan: "removed"}, [circle.scan], saved=before, effective=before, after=after)
    undo.restore((edit,), after, lambda: None)
    assert undo.preview_previous(after, []) is after
    planned = undo.preview_previous(after, [circle.scan])
    assert {row.marker: row for row in planned} == {row.marker: row for row in before}
    assert undo.previous(after, {circle.scan: "removed"}, [circle.scan]) is after
    undo.planes_saved(circle.scan, "restored")

    assert undo.previous(after, {circle.scan: "different"}, [circle.scan]) is after
    previous = undo.previous(after, {circle.scan: "restored"}, [circle.scan])
    assert previous == planned
    result = merge_stickers([circle, other_circle], previous, sigma_mm=0.22, apply_sigma=apply_sigma)

    assert {row.marker: row.sigma_mm for row in result.markers} == dict(zip((restored.marker, "other"), expected))


@pytest.mark.parametrize(("apply_sigma", "expected"), [
    (False, (0.12, 0.081, 0.22, 0.22)),
    (True, (0.22, 0.22, 0.22, 0.22)),
], ids=["automatic", "explicit"])
def test_sigma_for_matched_merged_and_new_dots(excluded_observation, apply_sigma, expected):
    circle, previous = excluded_observation
    restored = replace(previous.observations[0], sigma_mm=0.12)
    merged = replace(circle, name="Merged", center=(10., 0., 0.3), face_xyz=(10., 0., 0.), plane_id=2,
                     merge_source="Prior plane/marker")
    without_sigma = replace(merged, name="Missing sigma", center=(20., 0., 0.3), face_xyz=(20., 0., 0.), plane_id=3,
                            merge_source="")
    new = replace(without_sigma, name="New", center=(30., 0., 0.3), face_xyz=(30., 0., 0.), plane_id=4)
    old_merged, old_without_sigma = merge_stickers([merged, without_sigma], sigma_mm=0.081).markers
    existing = MarkerSet([restored, old_merged, replace(old_without_sigma, sigma_mm=None)])

    result = merge_stickers([circle, merged, without_sigma, new], existing, sigma_mm=0.22, apply_sigma=apply_sigma)

    assert tuple(row.sigma_mm for row in result.markers) == expected
    first = result.by_circle[("a", 1, 0)]
    assert not first.use and first.note == "Rejected by hand"


@pytest.mark.parametrize("later", ["save", "publish"])
def test_saved_inverse_expires_after_a_later_write(excluded_observation, later):
    circle, before = excluded_observation
    scan = circle.scan
    empty = MarkerSet()
    undo = StickerUndo()
    edit = undo.track(scan, [circle.plane_id])
    undo.planes_saved(scan, "deleted")
    undo.published({scan: "deleted"}, [scan], saved=before, effective=before, after=empty)
    undo.restore((edit,), empty, lambda: None)
    undo.planes_saved(scan, "restored")

    assert undo.redo(edit) is edit and not undo.restores
    assert undo.previous(empty, {scan: "restored"}, [scan]) is empty
    if later == "save":
        undo.planes_saved(scan, "new")
    else:
        undo.published({scan: "restored"}, [scan], saved=empty, effective=empty, after=empty)
    undo.restore((edit,), empty, lambda: None)

    assert edit.inverse_generation is None
    assert undo.previous(empty, {scan: "restored"}, [scan]) is empty
    assert undo.previous(empty, {scan: "new"}, [scan]) is empty


def test_discard_only_cancels_unsaved_inverses_for_discarded_scans():
    undo = StickerUndo()
    drafts = [undo.track(scan, [1]) for scan in ("discarded", "saved", "other")]
    generations = {edit.scan: "before" for edit in drafts}
    empty = MarkerSet()
    for scan in generations:
        undo.planes_saved(scan, "before")
    undo.published(generations, generations.keys(), saved=empty, effective=empty, after=empty)
    undo.restore(tuple(drafts), empty, lambda: None)
    undo.planes_saved("saved", "restored")

    undo.discard_unsaved(["discarded", "saved"])

    assert undo.restores == drafts[1:]
    assert drafts[1].inverse_generation == "restored" and drafts[2].inverse_generation is None


def test_refit_with_same_name_uses_configured_sigma(excluded_observation):
    circle, previous = excluded_observation
    previous = MarkerSet([replace(previous.observations[0], sigma_mm=0.12)])
    empty = MarkerSet()
    undo = StickerUndo()
    edit = undo.track(circle.scan, [circle.plane_id])
    undo.planes_saved(circle.scan, "removed")
    undo.published({circle.scan: "removed"}, [circle.scan], saved=previous, effective=previous, after=empty)
    undo.restore((edit,), empty, lambda: None)
    moved = replace(circle, center=(0.05, 0., 0.3), face_xyz=(0.05, 0., 0.), diameter_mm=20.32)

    result = merge_stickers([moved], undo.preview_previous(empty, [circle.scan]), sigma_mm=0.22)

    observation = result.by_circle[("a", 1, 0)]
    assert (observation.marker, observation.use, observation.sigma_mm) == ("S001", True, 0.22)


def test_restore_preview_refuses_changed_observations(excluded_observation):
    circle, before = excluded_observation
    empty = MarkerSet()
    undo = StickerUndo()
    edit = undo.track(circle.scan, [circle.plane_id])
    undo.planes_saved(circle.scan, "removed")
    undo.published({circle.scan: "removed"}, [circle.scan], saved=before, effective=before, after=empty)
    undo.restore((edit,), empty, lambda: None)
    changed = MarkerSet([replace(before.observations[0], use=True, note="Different decision")])

    with pytest.raises(CalculationRefused, match="stickers changed after export"):
        undo.preview_previous(changed, [circle.scan])
    undo.planes_saved(circle.scan, "restored")
    with pytest.raises(CalculationRefused, match="stickers changed after export"):
        undo.previous(changed, {circle.scan: "restored"}, [circle.scan])


def test_later_export_does_not_adopt_changed_published_observations(excluded_observation):
    circle, before = excluded_observation
    original, = before.observations
    kept = replace(original, marker="Kept", circle_index=circle.circle_index + 1, use=True)
    previous = MarkerSet([original, kept])
    deleted = MarkerSet([kept])
    changed = MarkerSet([replace(kept, use=False, note="Reviewed after export")])
    undo = StickerUndo()
    edit = undo.track(circle.scan, [circle.plane_id])
    undo.planes_saved(circle.scan, "removed")
    undo.published({circle.scan: "removed"}, [circle.scan], saved=previous, effective=previous, after=deleted)
    undo.planes_saved(circle.scan, "later")
    undo.published({circle.scan: "later"}, [circle.scan], saved=changed, effective=changed, after=changed)

    with pytest.raises(CalculationRefused, match="stickers changed after export"):
        undo.restore((edit,), changed, lambda: pytest.fail("the edited plane was restored"))
    assert not undo.restores and edit.observations(deleted) == edit.published


def test_moved_dot_drops_old_exclusion(excluded_observation):
    """Moved dot does not inherit the previous exclusion."""
    circle, previous = excluded_observation
    moved = replace(circle, center=(0., 0.2, 0.3), face_xyz=(0., 0.2, 0.))

    result = merge_stickers([moved], previous)

    assert result.by_circle[("a", 1, 0)].use
    assert "no longer set not used" in " ".join(result.warnings)


def test_refit_keeps_automatic_name(excluded_observation):
    """Refitting a known sticker preserves its automatic name."""
    circle, previous = excluded_observation
    moved = replace(circle, center=(0.05, 0., 0.3), face_xyz=(0.05, 0., 0.), diameter_mm=20.32)

    result = merge_stickers([moved], previous)

    assert result.by_circle[("a", 1, 0)].marker == "S001"


def test_refit_requires_new_use_decision(excluded_observation):
    """Refitting a known sticker starts a new use decision."""
    circle, previous = excluded_observation
    moved = replace(circle, center=(0.05, 0., 0.3), face_xyz=(0.05, 0., 0.), diameter_mm=20.32)

    result = merge_stickers([moved], previous)

    assert result.by_circle[("a", 1, 0)].use


def test_coincident_dots_flag_ambiguity(excluded_observation):
    """Coincident new circles report an ambiguous exclusion."""
    circle, previous = excluded_observation
    left = replace(circle, plane_id=2, circle_index=4, source="p2/cir4")
    right = replace(circle, plane_id=3, circle_index=5, source="p3/cir5")

    result = merge_stickers([left, right], previous)

    assert all(row.use and row.marker != "S001" for row in result.markers)
    assert "S001: several observations give the same point" in " ".join(result.warnings)


def test_same_circle_wins_shared_dot(excluded_observation):
    """Same circle has priority when two circles share a dot."""
    circle, previous = excluded_observation
    second = replace(circle, plane_id=3, circle_index=4, source="p3/cir4")

    result = merge_stickers([second, circle], previous)

    assert not result.by_circle[("a", 1, 0)].use
    assert result.by_circle[("a", 3, 4)].use


def test_old_sticker_use_is_not_retained(tmp_path):
    """Read as not used only because its file is older: the export replaces it.

    A sticker of an older file is not kept unused by the export.
    """
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (0, 0, 0))])
    circles = sticker_observations(a, "scan_a")
    old = MarkerSet([Observation("scan_a", "S001", (0, 0, 0), use=False, kind="sticker",
                                 note="sticker without its silver-dot point")])
    o, = merge_stickers(circles, old).markers.observations
    assert o.use


def test_reexport_keeps_automatic_names(tmp_path):
    """Photogrammetry pairs and decisions refer to sticker names: a circle
    added, measured again (moved < match_mm) or removed does not rename the
    others, and a removed sticker's name is not given to another one.

    Unnamed stickers keep their names from one export to the next.
    """
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (100, 0, 0)), sticker_circle(1, (200, 0, 0)), sticker_circle(2, (300, 0, 0))])
    b = write_sticker_project(tmp_path / "b", [sticker_circle(0, (200.5, 0, 0))])
    first = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    was = {key: row.marker for key, row in first.by_circle.items()}
    assert len(set(was.values())) == 3

    # scan_a: a new sticker before the others, the second measured again, the third removed;
    # scan_b sees a new sticker where scan_a's first one is
    a2 = write_sticker_project(tmp_path / "a2", [sticker_circle(0, (0, 0, 0)), sticker_circle(1, (100, 0, 0)), sticker_circle(2, (201, 0, 0))])
    b2 = write_sticker_project(tmp_path / "b2", [sticker_circle(0, (200.5, 0, 0)), sticker_circle(1, (100.4, 0, 0))])
    second = merge_stickers(sticker_observations(a2, "scan_a") + sticker_observations(b2, "scan_b"),
                            first.markers)
    now = {key: row.marker for key, row in second.by_circle.items()}
    assert now[("scan_a", 0, 1)] == was[("scan_a", 0, 0)]
    assert now[("scan_a", 0, 2)] == was[("scan_a", 0, 1)] == now[("scan_b", 0, 0)]
    assert now[("scan_b", 0, 1)] == was[("scan_a", 0, 0)]  # joins the kept name
    assert now[("scan_a", 0, 0)] not in set(was.values())  # the removed S003 is not reused
    assert not second.warnings


def test_conflicting_names_warn(tmp_path):
    """Two circles of different scans that were two stickers and are now at
    one point (measured again): one sticker, the smaller name, said.

    A point that kept two names gets one with a warning.
    """
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (0, 0, 0))])
    b = write_sticker_project(tmp_path / "b", [sticker_circle(0, (10, 0, 0))])
    first = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    na, nb = first.by_circle[("scan_a", 0, 0)].marker, first.by_circle[("scan_b", 0, 0)].marker
    assert na < nb
    b2 = write_sticker_project(tmp_path / "b2", [sticker_circle(0, (1.0, 0, 0))])
    old = MarkerSet([o if o.scan == "scan_a" else Observation(o.scan, o.marker, (1.0, 0.0, 0.0), kind="sticker")
                     for o in first.markers.observations])  # scan_b's earlier point already here
    second = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b2, "scan_b"), old)
    assert second.by_circle[("scan_b", 0, 0)].marker == second.by_circle[("scan_a", 0, 0)].marker == na
    assert any(f"scan_b face/cir0: was {nb}, now {na}" in w for w in second.warnings)


@pytest.fixture
def matching_manual_name(tmp_path):
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (0, 0, 0))])
    b = write_sticker_project(tmp_path / "b", [sticker_circle(0, (8, 0, 0))])
    first = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    na, nb = first.by_circle[("scan_a", 0, 0)].marker, first.by_circle[("scan_b", 0, 0)].marker
    b2 = write_sticker_project(tmp_path / "b2", [sticker_circle(0, (8, 0, 0), na)])
    second = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b2, "scan_b"), first.markers)
    return second, na, nb


def test_reused_name_joins_observations(matching_manual_name):
    """Copying a previous name joins the sticker observations."""
    second, na, _ = matching_manual_name
    assert second.by_circle[("scan_a", 0, 0)].marker == second.by_circle[("scan_b", 0, 0)].marker == na


def test_warns_only_for_renamed_observation(matching_manual_name):
    """Only the renamed observation gets a name change warning."""
    second, na, nb = matching_manual_name
    assert any(f"scan_b face/cir0: was {nb}, now {na}" in w for w in second.warnings)
    assert not any("scan_a face/cir0: was" in w for w in second.warnings)


@pytest.fixture
def circles_farther_than_the_match_distance(tmp_path):
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (0, 0, 0), "M1"), sticker_circle(1, (300, 0, 0))])
    b = write_sticker_project(tmp_path / "b", [sticker_circle(0, (6, 0, 0), "M1"), sticker_circle(1, (308, 0, 0))])
    return merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))


def test_manual_names_match_at_distance(circles_farther_than_the_match_distance):
    """Stickers with the same manual name match at a distance."""
    out = circles_farther_than_the_match_distance
    by = {(o.scan, o.note): o.marker for o in out.markers}
    assert by[("scan_a", "face/cir0")] == by[("scan_b", "face/cir0")] == "M1"  # 6 mm apart, same name
    assert "M1: centers 6.00 mm apart" in "\n".join(out.warnings)


def test_nearby_unnamed_stickers_stay_apart(circles_farther_than_the_match_distance):
    """Nearby unnamed stickers stay separate with a warning."""
    out = circles_farther_than_the_match_distance
    by = {(o.scan, o.note): o.marker for o in out.markers}
    assert by[("scan_a", "face/cir1")] != by[("scan_b", "face/cir1")]  # unnamed, 8 mm: not merged
    near = [w for w in out.warnings if "give both the same name" in w]
    assert len(near) == 1 and "8.0 mm away" in near[0]


def test_merge_warns_on_wrong_names(tmp_path):
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (0, 0, 0), "M1"), sticker_circle(1, (100, 0, 0), "M1")])
    b = write_sticker_project(tmp_path / "b", [sticker_circle(0, (50, 0, 0), "M1")])
    out = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    text = " ".join(out.warnings)
    assert "used more than once in scan_a" in text
    assert "apart across scans" in text


def test_auto_names_do_not_override_geometry(tmp_path):
    """Auto names do not override position matching."""
    feat = {"reasons": ["circular_feature", "detect"], "status": "ok", "name_auto": True}
    a = write_sticker_project(tmp_path / "a", [sticker_circle(0, (0, 0, 0), "S001", **feat)])
    b = write_sticker_project(tmp_path / "b", [
        sticker_circle(0, (400, 0, 0), "S001", **feat),   # another sticker, same automatic label
        sticker_circle(1, (0.5, 0, 0), "S002", **feat),   # the sticker of scan_a
    ])
    out = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    by = {(o.scan, o.note): o.marker for o in out.markers}
    assert by[("scan_a", "face/cir0")] == by[("scan_b", "face/cir1")]
    assert by[("scan_b", "face/cir0")] != by[("scan_a", "face/cir0")]
    assert not out.warnings


def test_filters_clean_circles_by_diameter(tmp_path):
    """Select features keeps clean feature circles of one diameter."""
    feat = {"reasons": ["circular_feature", "click"], "status": "ok"}
    proj = write_sticker_project(tmp_path / "a", [
        sticker_circle(0, (0, 0, 0), **feat),
        sticker_circle(1, (100, 0, 0), **{**feat, "status": "warn"}),
        sticker_circle(2, (200, 0, 0)),                                   # rim fit, not a feature
        {**sticker_circle(3, (300, 0, 0), **feat), "diameter_mm": 12.0},
    ])
    pick = lambda **kw: [c.source for c in sticker_observations(proj, "s", select=select_features(**kw))]
    assert pick(diameter_mm=20.32) == ["face/cir0"]
    assert pick(diameter_mm=20.32, include_warned=True) == ["face/cir0", "face/cir1"]
    assert pick() == ["face/cir0", "face/cir3"]
    assert len(sticker_observations(proj, "s")) == 4


def test_circles_keep_dot_record(tmp_path):
    """Sticker circles carry the dot record."""
    proj = write_sticker_project(tmp_path / "a", [
        sticker_circle(0, (0, 0, 0), dot=dot_record((0, 0, 0.25), -0.2, normal=(0, 0, -1), n_dot=321)),
        {k: v for k, v in sticker_circle(1, (50, 0, 0)).items() if k != "dot"},   # not measured: left out
    ])
    (c,) = sticker_observations(proj, "s")
    assert c.center == pytest.approx((0.0, 0.0, 0.45)) and c.normal == (0.0, 0.0, -1.0)
    assert (c.offset_mm, c.face_xyz, c.offset_n, c.offset_sigma_mm) == (-0.2, (0.0, 0.0, 0.25), 321, 0.001)
    (o,) = merge_stickers([c]).markers.observations
    assert o.xyz == pytest.approx((0.0, 0.0, 0.45)) and o.face_xyz == (0.0, 0.0, 0.25)
    assert (o.normal, o.offset_mm, o.offset_n, o.offset_sigma_mm) == ((0.0, 0.0, -1.0), -0.2, 321, 0.001)


@pytest.fixture
def sticker_with_displaced_centre():
    return sticker_circle(
        0, (0.4, 0.0, 0.0),
        reasons=["circular_feature", "uv_selection"],
        diameter_mm=2 * STICKER_RADIUS_MM,
        dot=dot_record((0.4, 0.0, 0.0), 0.2),
    )


@pytest.fixture
def independently_measured_sticker(sticker_with_displaced_centre):
    points, order = scan_line_sticker_points(spacing=0.2, height_mm=0.2)
    check = rim_check(sticker_with_displaced_centre, points, order)
    return {**sticker_with_displaced_centre, "rim_check": check}


def test_rim_check_finds_second_centre(independently_measured_sticker):
    """Rim check finds the independent centre."""
    centre = independently_measured_sticker["rim_check"]["detect_center"]
    assert np.hypot(*centre[:2]) < 0.05


def _with_detect_centre(sticker, centre):
    return {**sticker, "rim_check": {**sticker["rim_check"], "detect_center": centre}}


def test_marker_moves_only_in_face(independently_measured_sticker):
    """Only the in face displacement moves the marker."""
    sticker = _with_detect_centre(independently_measured_sticker, [0.1, 0.05, 0.7])
    assert detect_marker_point(sticker) == pytest.approx((0.1, 0.05, 0.2))


def test_second_point_needs_second_centre(sticker_with_displaced_centre):
    """Without an independent centre there is no second point."""
    assert detect_marker_point(sticker_with_displaced_centre) is None


@pytest.mark.parametrize("max_move_mm, accepted", [(None, False), (2.0, True)])
def test_second_centre_respects_move_limit(independently_measured_sticker, max_move_mm, accepted):
    """Independent centre must be within the move limit."""
    sticker = _with_detect_centre(independently_measured_sticker, [1.5, 0.0, 0.0])
    options = {} if max_move_mm is None else {"max_move_mm": max_move_mm}
    assert (detect_marker_point(sticker, **options) is not None) == accepted


def test_export_keeps_both_marker_points(tmp_path, independently_measured_sticker):
    sticker = _with_detect_centre(independently_measured_sticker, [0.1, 0.05, 0.7])
    project = write_sticker_project(tmp_path / "a", [sticker])
    export = merge_stickers(sticker_observations(project, "scan_a"))
    save_markers(tmp_path, export.markers)
    (observation,) = load_markers(tmp_path).observations
    assert observation.xyz == pytest.approx((0.4, 0.0, 0.2))
    assert observation.xyz_detect == pytest.approx((0.1, 0.05, 0.2))


def test_rejects_nonfinite_second_point():
    """Nonfinite second marker point is rejected."""
    with pytest.raises(ValueError, match="xyz_detect"):
        Observation("scan_a", "S1", (0, 0, 0), xyz_detect=(0, float("nan"), 0))
