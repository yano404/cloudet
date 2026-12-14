from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.operation_controls import SUPPRESS_OPERATION
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.catalogue_splits import record_level_split
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.surfaces import level_proposals
from cloudet.surfaces.level_proposals import propose_levels
from cloudet.gui.register.objects_ops import proposal_flag
from cloudet.measure.timeline import measure_timeline
from cloudet.measure.timeline_changes import change_measure_action
from cloudet.register.object_tree import proposal_words
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.object_samples import named_photo_points, sample_objects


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
    objects = edit_objects(project, "move photo", "ZBOXL11", "BOX_U", authored=True)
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


def test_split_records_both_parts(applied_split):
    """Applying a split records its two parts."""
    parts = [face.id for face in applied_split.object("BL1").faces if face.made.get("of") == "BL1_D"]
    assert len(parts) == 2 and applied_split.proposals[0]["status"] == "applied"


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
    edit_objects(project, "new object", "chamber", "Chamber", at="t5", authored=True)
    edit_objects(project, "rename face", "BOX_U", "BOX upstream", at="t6", authored=True)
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
    edit_objects(project, "new object", "fixture", "Fixture", authored=True)
    edit_objects(project, command, prior.id, value, authored="measure")
    edit_objects(project, "apply split", prior.id, authored=True)
    edit_objects(project, "undo split", prior.id, authored=True)
    history, rows = measure_timeline(project)
    edit, = rows

    change_measure_action(project, history.history_version, edit.operation.identity, SUPPRESS_OPERATION, {"suppressed": True})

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
    from cloudet.data.rules import RuleValues
    from cloudet.core.plane_levels import split_by_height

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
    assert current["parts"] == previous and current == propose_levels("D", names, xyz, values=RuleValues())
    assert calls == [RuleValues().step_gap_mm]
    assert propose_levels("D", names, xyz, values=replace(RuleValues(), step_gap_mm=1000)) is None
    assert calls[-1] == 1000
    translated = xyz + np.array([5.5, 0, 0])
    assert propose_levels("D", names, translated)["parts"] == previous
    assert len(calls) == 3


def test_level_names_use_project_rules():
    """Level names use only the projects rules."""
    from cloudet.data.object_faces import Face
    from cloudet.data.objects import Objects
    from cloudet.surfaces.level_proposals import level_proposals
    from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
    from cloudet.data.rules import RuleValues

    sample = {name.replace("ZBL1", "ZAA"): xyz for name, xyz in named_photo_points().items() if name.startswith("ZBL1D")}
    face = Face("D", "end", photo=tuple(sample))
    objects = Objects(unassigned=[face])
    assert "follows_name_rules" not in level_proposals(objects, sample, RuleValues())["D"]
    rule = NameRules((ObjectRule("Frame", ("AA",), (FaceRule("end", "D"),
                                                   FaceRule("end plate", "D", "21–24"))),), PATTERN)
    assert level_proposals(objects, sample, RuleValues(), name_rules=rule)["D"]["follows_name_rules"]
    wrong_alias = NameRules((ObjectRule("Frame", ("BB",), (FaceRule("end", "D"),)),), PATTERN)
    assert "follows_name_rules" not in level_proposals(objects, sample, RuleValues(), name_rules=wrong_alias)["D"]


def test_line_cannot_be_reference_level():
    """A line cannot set the reference for proposed levels."""
    line = [(x, 0, 0) for x in (-100, -50, 0, 50, 100)]
    plane = [(x, y, 13) for x in (-50, 50) for y in (-15, 15)]
    points = line + plane
    names = [f"point_{number}" for number in range(len(points))]
    assert propose_levels("face", names, np.asarray(points, float)) is None
