from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.core.plane_levels import split_by_height
from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_path, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations
from cloudet.data.operations.catalogue_picks import record_measured_pick
from cloudet.data.operations.catalogue_splits import apply_split_command, record_level_split, record_split_rejection
from cloudet.data.operations.operation_history import (
    OPERATION_HISTORY, operation_history_path, read_operation_history,
)
from tests.support.project_records import save_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, photogrammetry_path, save_photogrammetry
from cloudet.data.records import InvalidRecord, UnsupportedRecord, write_record
from cloudet.data.rules import RuleValues
from cloudet.data.scans import ScanSet
from cloudet.data.settings import load_settings
from cloudet.gui.project_catalogue import ProjectCatalogue, read_project_catalogue
from cloudet.gui.project_selection import FaceKey, ObjectKey
from cloudet.gui.register.objects_ops import proposal_flag, proposal_text
from cloudet.gui.register.objects_rows import registration_rows
from cloudet.gui.register.settings import settings_effects
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.rows import measure_timeline
from cloudet.register.object_tree import catalogue_label_changes, load_objects_browser, proposal_words
from cloudet.surfaces import level_proposals
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.surfaces.level_proposals import propose_levels
from tests.support.object_samples import named_photo_points, sample_objects


def tilted_levels(angle):
    yz = ((0, 0), (100, 0), (0, 100), (100, 100))
    points = [(0.0, y, z) for y, z in (*yz, (50, 50))]
    slope = np.tan(np.radians(angle))
    points.extend((25.0 + slope * y, y, z) for y, z in yz)
    return [f"point_{i}" for i in range(len(points))], np.asarray(points)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(("tilt", "display", "parallel"), [
    (0.996, 1.0, True), (1.004, 1.0, False), (1.006, 1.01, False),
])
def test_parallel_uses_unrounded_tilt(monkeypatch, sign, tilt, display, parallel):
    names, points = tilted_levels(tilt)
    rules = replace(RuleValues(), step_parallel_deg=1.0, step_plane_mm=2.0)
    fit = level_proposals.height_reference_plane

    def orient_normal(level):
        normal, centre = fit(level)
        return (sign * normal if centre[0] > 20 else normal), centre

    monkeypatch.setattr(level_proposals, "height_reference_plane", orient_normal)
    proposal = propose_levels("face", names, points, values=rules)

    assert level_proposals.largest_level_angle(proposal["levels"]) == display
    assert proposal["parallel"] is parallel
    tree, _ = proposal_words(proposal)
    assert ("not parallel (1.0°)" in tree) is not parallel
    assert ("1.0° apart" in proposal_flag(proposal)) is not parallel


def test_parallel_includes_exact_limit(monkeypatch):
    names, points = tilted_levels(1.0)
    rules = replace(RuleValues(), step_parallel_deg=1.0, step_plane_mm=2.0)
    degrees = np.degrees

    def exact_degree(radians):
        return 1.0 if degrees(radians) > 0.5 else degrees(radians)

    monkeypatch.setattr(level_proposals.np, "degrees", exact_degree)
    at_limit = propose_levels("face", names, points, values=rules)
    assert at_limit["parallel"]
    assert "not parallel" not in proposal_words(at_limit)[0]
    assert "° apart" not in proposal_flag(at_limit)
    tighter = replace(rules, step_parallel_deg=np.nextafter(1.0, 0.0))
    above_limit = propose_levels("face", names, points, values=tighter)
    assert not above_limit["parallel"]
    assert "not parallel (1.0°)" in proposal_words(above_limit)[0]
    assert "1.0° apart" in proposal_flag(above_limit)


def three_tilted_levels():
    rng = np.random.default_rng(0)
    points = []
    for level, (count, tilt) in enumerate(((5, 0), (4, 0.6), (4, 1.004))):
        slope = np.tan(np.radians(tilt))
        points.extend((30.0 * level + slope * y, y, z) for y, z in rng.integers(-100, 101, (count, 2)))
    return [f"point_{i}" for i in range(len(points))], np.asarray(points)


@pytest.mark.parametrize("level_count", [2, 3])
def test_parallel_limit_keeps_the_split(level_count):
    if level_count == 2:
        names, points = tilted_levels(1.004)
        thickness, groups, angles = 2.0, [names[:5], names[5:]], [0.0, 1.0]
    else:
        names, points = three_tilted_levels()
        thickness, groups, angles = 4.0, [names[:5], names[5:9], names[9:]], [0.0, 0.6, 1.0]
    rules = replace(RuleValues(), step_parallel_deg=1.0, step_plane_mm=thickness)
    uncached = np.asfortranarray(points)

    strict = propose_levels("face", names, points, values=rules)
    assert propose_levels("face", names, uncached, values=rules) == strict
    assert [level["photo"] for level in strict["levels"]] == groups
    assert [level["angle_deg"] for level in strict["levels"]] == angles
    assert strict["parallel"] is False

    looser = replace(rules, step_parallel_deg=1.01)
    relaxed = propose_levels("face", names, points, values=looser)
    assert propose_levels("face", names, uncached, values=looser) == relaxed
    assert relaxed == {**strict, "parallel": True}


def test_two_points_have_no_level_angle():
    names, points = tilted_levels(0.996)
    proposal = propose_levels("face", names[:7], points[:7])
    assert proposal["levels"][1]["angle_deg"] is None
    assert not proposal["parallel"]


@pytest.mark.parametrize(("parallel", "limit"), [(False, 1.01), (True, 0.99)])
def test_reads_saved_parallel_flag(tmp_path, parallel, limit):
    names, points = tilted_levels(0.996)
    saved = propose_levels("face", names, points, values=replace(RuleValues(), step_plane_mm=2.0))
    saved["parallel"] = parallel
    objects = Objects(unassigned=[Face("face", "Face", photo=tuple(names))], proposals=[saved])
    path = save_objects(tmp_path, objects)
    original = path.read_bytes()

    loaded = load_objects(tmp_path)
    read = loaded.proposal("face")
    assert level_proposals.largest_level_angle(read["levels"]) == 1.0
    assert read["parallel"] is parallel
    rules = replace(RuleValues(), step_parallel_deg=limit, step_plane_mm=2.0)
    assert level_proposals.level_proposals(loaded, {}, rules) == {}
    current = level_proposals.level_proposals(loaded, dict(zip(names, points)), rules)["face"]
    assert current["parallel"] is (not parallel)
    assert path.read_bytes() == original


@pytest.fixture
def two_saved_splits(tmp_path):
    points = named_photo_points()
    objects = sample_objects(points)
    original = objects.face("BL1_D")
    names = tuple(f"other-{name}" for name in original.photo)
    other = {new: points[old] + (500, 0, 0) for new, old in zip(names, original.photo)}
    objects.unassigned.append(Face("other", "Other", photo=names))
    objects.proposals.append(propose_levels("other", names, np.asarray(list(other.values()))))
    points.update(other)
    _save_photo_rows(tmp_path, points)
    save_objects(tmp_path, objects)
    return points


def _save_photo_rows(root, points, *, excluded=()):
    save_photogrammetry(root, PhotoSet([PhotoPoint(name, tuple(xyz), use=name not in excluded)
                                      for name, xyz in points.items()]))


def _browser_splits(root, previous=None):
    browser = load_objects_browser(root, previous)
    proposed = {}

    def visit(nodes):
        for node in nodes:
            if node.proposal is not None:
                proposed[node.data[1]] = node.proposal
            visit(node.children)

    visit(browser.tree)
    assert browser.summary.proposed == len(proposed)
    return browser, proposed


def test_real_catalogue_names_can_match_the_empty_photo_notice(tmp_path, two_saved_splits):
    objects = load_objects(tmp_path)
    objects.object("BL1").faces.append(Face("empty", "Empty"))
    save_objects(tmp_path, objects)
    previous = load_objects_browser(tmp_path)
    notice = "(no photogrammetry)"
    edit_objects(tmp_path, "rename object", "BL1", notice)
    edit_objects(tmp_path, "rename face", "BL1_D", notice)
    renamed = load_objects_browser(tmp_path, previous)
    changes = catalogue_label_changes(previous.tree, renamed.tree)
    assert {row.data for row in changes} == {("object", "BL1"), ("face", "BL1_D")}

    shown = registration_rows(replace(renamed, mark_links={("scan", 0): "BL1_D"}), ScanSet(), lambda _: None)
    owner, = (row for row in shown.rows if row.identity == ObjectKey("BL1"))
    face, empty = (next(row for row in owner.children if row.identity == FaceKey(key)) for key in ("BL1_D", "empty"))
    assert owner.name.text == face.name.text == ""
    assert face.detail.text == "Mark planes in 1 scan"
    assert face.detail.tooltip == proposal_words(shown.levels["BL1_D"])[1]
    child, = empty.children
    assert child.name.text == notice and child.selection == FaceKey("empty")
    assert child.identity != child.selection


@pytest.mark.parametrize(("damage", "count"), [("missing-file", 0), ("one-missing", 1), ("one-level", 1)])
@pytest.mark.parametrize("command", ["apply split", "reject split"])
def test_current_browser_preview_and_save_ignore_stored_splits_without_current_geometry(
        tmp_path, two_saved_splits, damage, count, command):
    previous, shown = _browser_splits(tmp_path)
    selected = shown["BL1_D"]
    assert set(shown) == {"BL1_D", "other"}
    assert [level["n"] for level in selected["levels"]] == [5, 4]
    assert abs(selected["levels"][1]["offset_mm"]) == 24.
    display = registration_rows(replace(previous, mark_links={("scan", 0): "BL1_D"}), ScanSet(), lambda _: None)
    face, = (row for group in display.rows for row in group.children if row.record == ("face", "BL1_D"))
    assert display.levels["BL1_D"] == selected
    assert face.detail.text == "Mark planes in 1 scan"
    assert face.detail.tooltip == proposal_words(selected)[1]
    photo = photogrammetry_path(tmp_path)
    points = two_saved_splits
    if damage == "missing-file":
        photo.unlink()
    elif damage == "one-missing":
        del points["ZBL1D11"]
        _save_photo_rows(tmp_path, points)
    else:
        _save_photo_rows(tmp_path, {name: (*xyz[:2], 1000.) if name.startswith("ZBL1D") else xyz
                                    for name, xyz in points.items()})
    catalogue = objects_path(tmp_path)
    original = catalogue.read_bytes()
    photo_before = photo.read_bytes() if photo.exists() else None

    _, current = _browser_splits(tmp_path, previous)
    assert current == ({"other": shown["other"]} if count else {})
    before = load_settings(tmp_path)
    after = replace(before, rules=replace(before.rules, step_gap_mm=30.))
    preview = settings_effects(tmp_path, ScanSet(), None, before, after)
    catalogue_view = read_project_catalogue(
        tmp_path, lambda _label, read, **_options: read(), ProjectCatalogue(), ("objects", "photo"),
    )
    assert settings_effects(tmp_path, ScanSet(), None, before, after, catalogue=catalogue_view) == preview
    assert f"{count} faces change whether they can be split" in preview
    assert load_objects(tmp_path).proposal("BL1_D") == selected
    with pytest.raises(ValueError, match="no split is proposed"):
        edit_objects(tmp_path, command, "BL1_D", selected)
    assert catalogue.read_bytes() == original
    assert (photo.read_bytes() if photo.exists() else None) == photo_before
    assert not operation_history_path(tmp_path).exists()


def test_replaced_coordinates_recompute_the_split_and_require_reselection(tmp_path, two_saved_splits):
    previous, shown = _browser_splits(tmp_path)
    moved = {name: xyz + (0, 0, 12) if name.startswith("ZBL1D2") else xyz
             for name, xyz in two_saved_splits.items()}
    _save_photo_rows(tmp_path, moved)
    original = objects_path(tmp_path).read_bytes()
    _, current = _browser_splits(tmp_path, previous)
    assert abs(current["BL1_D"]["levels"][1]["offset_mm"]) == 36.
    assert current["other"] == shown["other"]
    with pytest.raises(ValueError, match="split proposal changed"):
        edit_objects(tmp_path, "apply split", "BL1_D", shown["BL1_D"])
    assert objects_path(tmp_path).read_bytes() == original
    edited = edit_objects(tmp_path, "apply split", "BL1_D", current["BL1_D"])
    assert edited.proposals[0]["status"] == "applied"
    photo = photogrammetry_path(tmp_path)
    photo.unlink()
    restored = edit_objects(tmp_path, "undo split", "BL1_D")
    reloaded = load_objects(tmp_path)
    assert restored.face("BL1_D").photo == reloaded.face("BL1_D").photo
    assert reloaded.proposal("BL1_D") is not None and _browser_splits(tmp_path)[1] == {}


def test_excluded_photo_with_coordinates_still_supplies_existing_split_geometry(tmp_path, two_saved_splits):
    previous, shown = _browser_splits(tmp_path)
    _save_photo_rows(tmp_path, two_saved_splits, excluded=("ZBL1D11",))
    _, current = _browser_splits(tmp_path, previous)
    assert current == shown


@pytest.fixture
def proposal_with_a_linear_level():
    names = [f"ZRAILL1{index}" for index in range(1, 7)] + [f"ZRAILL2{index}" for index in range(1, 6)]
    points = [(0.0, y, z) for y, z in ((0, 0), (100, 0), (200, 0), (0, 100), (100, 100), (200, 100))]
    points += [(25.0, 50.0 * index, 50.0) for index in range(5)]
    return propose_levels("RAIL_L", names, np.array(points))


def test_line_has_no_plane_statistics(proposal_with_a_linear_level):
    """Linear level has no plane statistics."""
    proposal = proposal_with_a_linear_level
    line = next(level for level in proposal["levels"] if level["n"] == 5)
    assert line["line"] and line["angle_deg"] is None and line["flatness_mm"] is None
    assert [f"ZRAILL2{index}" for index in range(1, 6)] in proposal["levels_without_plane"]


def test_one_fit_has_no_tilt_comparison(proposal_with_a_linear_level):
    proposal = proposal_with_a_linear_level
    assert not proposal["parallel"]
    assert "25.0 mm apart, tilt unavailable" in proposal_flag(proposal)
    assert "25.0 mm, tilt unavailable" in proposal_words(proposal)[0]


@pytest.fixture
def levels_with_a_moved_photo_point(tmp_path):
    project = tmp_path
    points = named_photo_points()
    save_photogrammetry(project, PhotoSet([PhotoPoint(name, tuple(xyz)) for name, xyz in points.items()]))
    save_objects(project, sample_objects(points))
    objects = edit_objects(project, "move photo", "ZBOXL11", "BOX_U")
    return project, objects


def test_moving_point_records_change(levels_with_a_moved_photo_point):
    """Moving a photo point records the change."""
    project, objects = levels_with_a_moved_photo_point
    operation = read_operation_history(project).operations[-1]
    assert "ZBOXL11" in objects.face("BOX_U").photo and "ZBOXL11" not in objects.face("BOX_L").photo
    assert operation.values["previous_faces"] == {"ZBOXL11": "BOX_L"}


@pytest.fixture
def applied_split(tmp_path, levels_with_a_moved_photo_point):
    return edit_objects(tmp_path, "apply split", "BL1_D", at="t2")


def test_split_records_both_parts(tmp_path, applied_split):
    """Applying a split records its two parts."""
    operation = read_operation_history(tmp_path).operations[-1]
    proposal = operation.values["proposal"]
    assert "parts" not in proposal
    shown = [level["photo"] for level in proposal["levels"]]
    face_ids = operation.values["receipt"]["after"]["faces"]
    assert len(face_ids) == 2 and applied_split.proposals[0]["status"] == "applied"
    assert [list(applied_split.face(face_id).photo) for face_id in face_ids] == shown
    reloaded = load_objects(tmp_path)
    assert [list(reloaded.face(face_id).photo) for face_id in face_ids] == shown
    for group in shown:
        assert f"{len(group)} ({', '.join(group[:3])}" in proposal_text(proposal)


@pytest.mark.parametrize("form", ["parts only", "same parts", "reordered parts"])
def test_old_parts_are_refused_in_level_proposal_display_edit_and_replay(form):
    points = named_photo_points()
    current = sample_objects(points)
    proposal = current.proposal("BL1_D")
    levels = [level["photo"] for level in proposal["levels"]]
    previous = {**proposal, "parts": levels[::-1] if form == "reordered parts" else levels}
    if form == "parts only":
        del previous["levels"]
    before = object_catalogue_payload(current)
    reason = "unsupported parts list"
    for display in (proposal_flag, proposal_text, proposal_words):
        with pytest.raises(UnsupportedRecord, match=reason):
            display(previous)
    for change in (record_level_split, record_split_rejection):
        with pytest.raises(UnsupportedRecord, match=reason):
            change(current, "BL1_D", previous)
        assert object_catalogue_payload(current) == before

    operation, regions = record_level_split(current, "BL1_D", proposal)
    altered = replace(operation, values={**operation.values, "proposal": previous})
    replayed = sample_objects(points)
    with pytest.raises(UnsupportedRecord, match=reason):
        apply_split_command(replayed, altered, "BL1_D", base=None, regions=regions, split_receipts={})
    assert object_catalogue_payload(replayed) == before

    apply_split_command(replayed, operation, "BL1_D", base=None, regions=regions, split_receipts={})
    face_ids = operation.values["receipt"]["after"]["faces"]
    assert [list(replayed.face(face_id).photo) for face_id in face_ids] == levels


@pytest.mark.parametrize("command", ["apply split", "reject split"])
def test_level_split_command_refuses_an_old_displayed_proposal(levels_with_a_moved_photo_point, command):
    project, objects = levels_with_a_moved_photo_point
    proposal = objects.proposal("BL1_D")
    old = {**proposal, "parts": [level["photo"] for level in proposal["levels"]]}
    files = objects_path(project), operation_history_path(project)
    before = tuple(file.read_bytes() for file in files)
    with pytest.raises(UnsupportedRecord, match="unsupported parts list"):
        edit_objects(project, command, "BL1_D", old)
    assert tuple(file.read_bytes() for file in files) == before


@pytest.mark.parametrize("field", [
    "old parts order", "level order", "part order", "record identity", "record points", "duplicated point",
    "duplicated face", "case-colliding face", "missing face", "created face order", "pick destination",
    "operation source", "proposal source", "receipt source", "original record source",
])
def test_saved_level_split_rejects_disagreement_before_replay(tmp_path, applied_split, field):
    history = read_operation_history(tmp_path)
    action = history.operations[-1]
    values = deepcopy(action.values)
    proposal = values["proposal"]
    after = values["receipt"]["after"]
    first, second = after["faces"]
    creates, targets = action.creates, action.targets
    reason = "does not match its proposed faces and photogrammetry points"
    if field == "old parts order":
        proposal["parts"] = [level["photo"] for level in reversed(proposal["levels"])]
        reason = "unsupported parts list"
    elif field == "level order":
        proposal["levels"].reverse()
    elif field == "part order":
        after["parts"].reverse()
    elif field == "record identity":
        after["records"][first]["id"] = second
    elif field == "record points":
        after["records"][first]["photo"] = after["records"][second]["photo"]
    elif field == "duplicated point":
        after["parts"][0].append(after["parts"][0][0])
    elif field == "duplicated face":
        after["faces"][1] = first
    elif field == "case-colliding face":
        collision = first.upper()
        after["faces"][1] = collision
        after["records"][collision] = {**after["records"].pop(second), "id": collision}
        creates = creates[0], f"face:{collision}"
    elif field == "missing face":
        after["faces"].pop()
    elif field == "created face order":
        creates = creates[::-1]
    elif field == "pick destination":
        after["picks_to"] = second
        reason = "must assign the scan sources to its first face"
    else:
        other = "BOX_L"
        assert applied_split.face(other).id == other
        if field == "operation source":
            targets = (f"face:{other}", *targets[1:])
        elif field == "proposal source":
            proposal["face"] = other
        elif field == "receipt source":
            values["receipt"]["target"] = other
        else:
            values["receipt"]["before"]["original"]["face"]["id"] = other
        reason = "inconsistent original face identities"
    malformed = history.replacing(action.identity, replace(action, values=values, creates=creates, targets=targets))
    path, operations = objects_path(tmp_path), operation_history_path(tmp_path)
    original = path.read_bytes(), operations.read_bytes()
    picks = {file: file.read_bytes() for file in (path.parent / "picks").glob("*.npy")}

    with pytest.raises(InvalidRecord, match=reason):
        save_operation_history(tmp_path, malformed, expected_version=history.history_version)
    with pytest.raises(InvalidRecord, match=reason):
        replay_catalogue_operations(malformed, base=path.parent)
    assert (path.read_bytes(), operations.read_bytes()) == original
    assert load_objects(tmp_path).face(first).photo == applied_split.face(first).photo

    write_record(operations, OPERATION_HISTORY, malformed.record_values(), root=tmp_path)
    unsupported = operations.read_bytes()
    with pytest.raises(InvalidRecord, match=reason):
        read_operation_history(tmp_path)
    original_projection = path.rename(tmp_path / "original-catalogue.json")
    with pytest.raises(InvalidRecord, match=reason):
        load_objects(tmp_path)
    assert not path.exists() and original_projection.read_bytes() == original[0]
    assert operations.read_bytes() == unsupported
    assert {file: file.read_bytes() for file in (path.parent / "picks").glob("*.npy")} == picks


@pytest.fixture
def level_with_recorded_picks(levels_with_a_moved_photo_point):
    project, objects = levels_with_a_moved_photo_point
    face = objects.face("BL1_D")
    for points, count in (([1, 2, 8], 3), ([1, 2, 8, 10, 11], 2)):
        before = tuple(face.sources)
        face.sources = [Source("pick", "scan", region=np.asarray(points))]
        pick, regions = record_measured_pick(face, before, {"scan": count}, None, created=False, replacing=False)
        save_objects(project, objects, action=pick, additional_regions=regions)
    return project, pick


@pytest.mark.parametrize("change", ["first loses picks", "second gains picks", "picked rows swapped", "attachment count type"])
def test_level_split_refuses_inconsistent_saved_scan_sources(level_with_recorded_picks, change):
    project, _ = level_with_recorded_picks
    objects = load_objects(project)
    split, regions = record_level_split(objects, "BL1_D", objects.proposal("BL1_D"))
    values = deepcopy(split.values)
    after = values["receipt"]["after"]
    first, second = (after["records"][identity] for identity in after["faces"])
    assert first["sources"] and not second["sources"]
    if change in ("second gains picks", "picked rows swapped"):
        second["sources"] = first["sources"]
    if change in ("first loses picks", "picked rows swapped"):
        first["sources"] = []
    if change == "attachment count type":
        region = first["sources"][0]["region"]
        region["n"] = float(region["n"])

    path = objects_path(project)
    files = (path, operation_history_path(project), *sorted((path.parent / "picks").glob("*.npy")))
    before = tuple(file.read_bytes() for file in files)
    with pytest.raises(InvalidRecord, match="inconsistent scan sources"):
        save_objects(project, objects, action=replace(split, values=values), additional_regions=regions)
    assert (path, operation_history_path(project), *sorted((path.parent / "picks").glob("*.npy"))) == files
    assert tuple(file.read_bytes() for file in files) == before
    original, = load_objects(project).face("BL1_D").sources
    np.testing.assert_array_equal(original.region, [1, 2, 8, 10, 11])


def test_level_split_replays_and_restores_the_picks_left_by_a_changed_earlier_action(level_with_recorded_picks):
    project, pick = level_with_recorded_picks
    edit_objects(project, "apply split", "BL1_D")
    history = read_operation_history(project)
    split = history.operations[-1]
    receipt = split.values["receipt"]
    first, second = receipt["after"]["faces"]
    sources = receipt["before"]["original"]["face"]["sources"]
    assert sources == receipt["after"]["records"][first]["sources"]
    assert sources[0]["region"]["n"] == 5

    change_measure_action(project, history.history_version, pick.identity, TimelineCommand.SUPPRESS, {"suppressed": True})

    updated = read_operation_history(project)
    assert updated.operations[-1].values["receipt"] == receipt
    projected = load_objects(project)
    retained, = projected.face(first).sources
    np.testing.assert_array_equal(retained.region, [1, 2, 8])
    assert not projected.face(second).sources
    replayed = replay_catalogue_operations(updated, base=objects_path(project).parent)
    assert replayed.outcomes[-1].status is OperationStatus.APPLIED
    assert replayed.state == object_catalogue_payload(projected)

    edit_objects(project, "undo split", "BL1_D")
    restored, = load_objects(project).face("BL1_D").sources
    np.testing.assert_array_equal(restored.region, [1, 2, 8])


def test_level_split_accepts_different_point_orders_inside_the_same_level(tmp_path, applied_split):
    history = read_operation_history(tmp_path)
    action = history.operations[-1]
    values = deepcopy(action.values)
    receipt = values["receipt"]["after"]
    first, second = receipt["faces"]
    values["proposal"]["levels"][0]["photo"].reverse()
    receipt["parts"][1].reverse()
    receipt["records"][first]["photo"].reverse()
    revised = history.replacing(action.identity, replace(action, values=values))
    path = objects_path(tmp_path)
    save_operation_history(tmp_path, revised, expected_version=history.history_version)
    reloaded = read_operation_history(tmp_path)
    replayed = replay_catalogue_operations(reloaded, base=path.parent)
    assert replayed.outcomes[-1].status is OperationStatus.APPLIED
    path.rename(tmp_path / "original-catalogue.json")
    reconstructed = load_objects(tmp_path)
    for identity in (first, second):
        assert reconstructed.face(identity).photo == applied_split.face(identity).photo


@pytest.fixture
def undone_split(tmp_path, applied_split):
    return edit_objects(tmp_path, "undo split", "BL1_D", at="t3")


def test_undo_restores_the_unsplit_face(undone_split):
    assert [face.id for face in undone_split.object("BL1").faces] == ["BL1_D"]
    assert len(undone_split.face("BL1_D").photo) == 9
    assert undone_split.proposals[0]["status"] == "proposed"


@pytest.fixture
def rejected_split(tmp_path, undone_split):
    return edit_objects(tmp_path, "reject split", "BL1_D", at="t4")


def test_a_rejected_split_cannot_be_applied(tmp_path, rejected_split):
    assert rejected_split.proposals[0]["status"] == "rejected" and rejected_split.proposal("BL1_D") is None
    with pytest.raises(ValueError, match="no split is proposed"):
        edit_objects(tmp_path, "apply split", "BL1_D")


def test_reload_keeps_level_history(tmp_path, rejected_split):
    """Reloading keeps the history of level edits."""
    project = tmp_path
    edit_objects(project, "new object", "chamber", "Chamber", at="t5")
    edit_objects(project, "rename face", "BOX_U", "BOX upstream", at="t6")
    loaded = load_objects(project)
    assert not loaded.edits
    operations = read_operation_history(project).operations
    split = next(operation for operation in operations if operation.kind == "catalogue.apply_split")
    restored = next(operation for operation in operations if operation.kind == "catalogue.undo_split")
    assert restored.values["split"] == split.identity
    rejection = next(operation for operation in operations
                     if operation.kind == "catalogue.reject_split")
    assert rejection.values["proposal"]["face"] == "BL1_D"
    assert loaded.face("BOX_U").name == "BOX upstream" and loaded.object("chamber").name == "Chamber"


@pytest.mark.parametrize(("command", "value"), [
    ("move face", "fixture"), ("rename face", "Revised"), ("assume face error", 0.08),
])
def test_restore_uses_replayed_face(levels_with_a_moved_photo_point, command, value):
    project, objects = levels_with_a_moved_photo_point
    prior = objects.face("BL1_D")
    edit_objects(project, "new object", "fixture", "Fixture")
    edit_objects(project, command, prior.id, value, workspace="measure")
    edit_objects(project, "apply split", prior.id)
    edit_objects(project, "undo split", prior.id)
    history, rows = measure_timeline(project)
    edit, = rows

    change_measure_action(project, history.history_version, edit.operation.identity, TimelineCommand.SUPPRESS, {"suppressed": True})

    restored = load_objects(project)
    assert restored.owner(prior.id).id == "BL1"
    assert restored.face(prior.id).name == prior.name
    assert restored.face(prior.id).assumed_error_mm == prior.assumed_error_mm


def test_changed_parts_block_split_undo():
    """A split cannot be undone once its parts were changed."""
    objs = sample_objects(named_photo_points())
    split, regions = record_level_split(objs, "BL1_D", objs.proposal("BL1_D"))
    receipt = split.values["receipt"]
    part = objs.face(receipt["after"]["faces"][0])
    objs.place_photo(part.photo[0], "BOX_L")
    with pytest.raises(ValueError, match="changed since the split"):
        objs.restore_split_parts(receipt, regions=regions)


def test_moving_photo_invalidates_split():
    """Moving a photo point invalidates the proposed split."""
    objects = sample_objects(named_photo_points())
    objects.place_photo("ZBL1D11", "BOX_U")
    assert objects.proposals[0]["status"].startswith("stale") and objects.proposal("BL1_D") is None


def test_restore_allows_renamed_part():
    """Restore the original face even if one of the split parts was renamed."""
    objects = sample_objects(named_photo_points())
    split, regions = record_level_split(objects, "BL1_D", objects.proposal("BL1_D"))
    receipt = split.values["receipt"]
    lower, upper = receipt["after"]["faces"]
    objects.add_object("other")
    objects.move_face(upper, "other")
    with pytest.raises(ValueError, match="different objects"):
        objects.restore_split_parts(receipt, regions=regions)
    objects.move_face(upper, "BL1")
    objects.rename_face(lower, "lower plate")
    restored = objects.restore_split_parts(receipt, regions=regions)
    assert restored.name == "end"


def test_default_spacing_keeps_split(monkeypatch):
    """Default level spacing preserves the existing split."""
    points = named_photo_points()
    names = [name for name in points if name.startswith("ZBL1D")]
    xyz = np.asarray([points[name] for name in names]) + np.array([1.25, -2.75, 0.375])
    previous = [[names[i] for i in level] for level in split_by_height(xyz, level_mm=1.0)]
    calls = []

    def count_split(*args, **kwargs):
        calls.append(kwargs["gap_mm"])
        return split_by_height(*args, **kwargs)

    monkeypatch.setattr(level_proposals, "split_by_height", count_split)
    current = propose_levels("D", names, xyz)
    assert [level["photo"] for level in current["levels"]] == previous
    assert current == propose_levels("D", names, xyz, values=RuleValues())
    assert calls == [RuleValues().step_gap_mm]
    assert propose_levels("D", names, xyz, values=replace(RuleValues(), step_gap_mm=1000)) is None
    assert calls[-1] == 1000
    translated = xyz + np.array([5.5, 0, 0])
    assert [level["photo"] for level in propose_levels("D", names, translated)["levels"]] == previous
    assert len(calls) == 3


def test_level_names_use_project_rules():
    """Level names use only the projects rules."""
    sample = {name.replace("ZBL1", "ZAA"): xyz for name, xyz in named_photo_points().items() if name.startswith("ZBL1D")}
    face = Face("D", "end", photo=tuple(sample))
    objects = Objects(unassigned=[face])
    assert "follows_name_rules" not in level_proposals.level_proposals(objects, sample, RuleValues())["D"]
    rule = NameRules((ObjectRule("Frame", ("AA",), (FaceRule("end", "D"),
                                                   FaceRule("end plate", "D", "21–24"))),), PATTERN)
    assert level_proposals.level_proposals(objects, sample, RuleValues(), name_rules=rule)["D"]["follows_name_rules"]
    wrong_alias = NameRules((ObjectRule("Frame", ("BB",), (FaceRule("end", "D"),)),), PATTERN)
    assert "follows_name_rules" not in level_proposals.level_proposals(objects, sample, RuleValues(), name_rules=wrong_alias)["D"]


def test_line_cannot_be_reference_level():
    """A line cannot set the reference for proposed levels."""
    line = [(x, 0, 0) for x in (-100, -50, 0, 50, 100)]
    plane = [(x, y, 13) for x in (-50, 50) for y in (-15, 15)]
    points = line + plane
    names = [f"point_{number}" for number in range(len(points))]
    assert propose_levels("face", names, np.asarray(points, float)) is None
