from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.data.object_storage import load_objects, save_objects
from cloudet.register.plane_levels import propose_levels
from object_samples import named_photo_points, sample_objects


def test_a_level_along_a_line_gets_no_angle_and_the_split_is_still_proposed():
    names = [f"ZRAILL1{k}" for k in range(1, 7)] + [f"ZRAILL2{k}" for k in range(1, 6)]
    P = [(0.0, y, z) for y, z in ((0, 0), (100, 0), (200, 0), (0, 100), (100, 100), (200, 100))]
    P += [(25.0, 50.0 * k, 50.0) for k in range(5)]  # one line, 25 mm off the plane x = 0
    pr = propose_levels("RAIL_L", names, np.array(P))
    line = next(lv for lv in pr["levels"] if lv["n"] == 5)
    assert line["line"] and line["angle_deg"] is None and line["flatness_mm"] is None
    assert [f"ZRAILL2{k}" for k in range(1, 6)] in pr["levels_without_plane"]
    assert pr["parallel"]  # the line's level does not count against it (no angle of its own)


def test_moving_a_sticker_confirming_turning_down_and_undoing_a_split_keep_every_change(tmp_path):
    objs = sample_objects(named_photo_points())
    save_objects(tmp_path, objs)
    from cloudet.register.object_edits import edit_objects

    o = edit_objects(tmp_path, "move photo", "ZBOXL11", "BOX_U", at="t1")
    assert "ZBOXL11" in o.face("BOX_U").photo and "ZBOXL11" not in o.face("BOX_L").photo
    assert o.edits[-1] == {"at": "t1", "op": "move photogrammetry point", "target": "ZBOXL11", "before": "BOX_L",
                           "after": "BOX_U"}
    o = edit_objects(tmp_path, "apply split", "BL1_D", at="t2")
    parts = [f.id for f in o.object("BL1").faces if f.made.get("of") == "BL1_D"]
    assert len(parts) == 2 and o.proposals[0]["status"] == "applied"
    o = edit_objects(tmp_path, "undo split", "BL1_D", at="t3")
    assert [f.id for f in o.object("BL1").faces] == ["BL1_D"] and len(o.face("BL1_D").photo) == 9
    assert o.proposals[0]["status"] == "proposed" and o.edits[-1]["op"] == "undo split"
    o = edit_objects(tmp_path, "reject split", "BL1_D", at="t4")
    assert o.proposals[0]["status"] == "rejected" and o.proposal("BL1_D") is None
    with pytest.raises(ValueError, match="no split is proposed"):
        edit_objects(tmp_path, "apply split", "BL1_D")
    o = edit_objects(tmp_path, "new object", "chamber", "Chamber", at="t5")
    o = edit_objects(tmp_path, "rename face", "BOX_U", "BOX upstream", at="t6")
    again = load_objects(tmp_path)  # every change written and kept
    assert [e["op"] for e in again.edits] == ["move photogrammetry point", "split face", "undo split", "reject split",
                                              "add object", "rename face"]
    assert again.face("BOX_U").name == "BOX upstream" and again.object("chamber").name == "Chamber"


def test_a_split_cannot_be_undone_once_its_parts_were_changed(tmp_path):
    objs = sample_objects(named_photo_points())
    part, _ = objs.apply_proposal("BL1_D")
    objs.move_photo(part.photo[0], "BOX_L")
    with pytest.raises(ValueError, match="changed since the split"):
        objs.undo_split("BL1_D")


def test_moving_a_sticker_makes_a_split_proposed_stale_and_undo_keeps_the_parts_as_they_were(tmp_path):
    objs = sample_objects(named_photo_points())
    objs.move_photo("ZBL1D11", "BOX_U")
    assert objs.proposals[0]["status"].startswith("stale") and objs.proposal("BL1_D") is None
    objs2 = sample_objects(named_photo_points())
    new = objs2.apply_proposal("BL1_D", names=["lower", "upper"])
    objs2.add_object("other")
    objs2.move_face(new[1].id, "other")
    with pytest.raises(ValueError, match="different objects"):
        objs2.undo_split("BL1_D")
    objs2.move_face(new[1].id, "BL1")
    objs2.rename_face(new[0].id, "lower plate")
    objs2.undo_split("BL1_D")
    before = objs2.edits[-1]["before"]["faces"]
    assert [f["name"] for f in before] == ["lower plate", "upper"] and all(f["photo"] for f in before)


def test_default_level_spacing_preserves_the_existing_split():
    from dataclasses import replace

    from cloudet.data.rules import RuleValues
    from cloudet.register.plane_levels import split_by_height

    points = named_photo_points()
    names = [name for name in points if name.startswith("ZBL1D")]
    xyz = np.asarray([points[name] for name in names])
    previous = [[names[i] for i in level] for level in split_by_height(xyz, level_mm=1.0)]
    current = propose_levels("D", names, xyz)
    assert current["parts"] == previous and current == propose_levels("D", names, xyz, values=RuleValues())
    assert propose_levels("D", names, xyz, values=replace(RuleValues(), step_gap_mm=1000)) is None


def test_level_names_use_only_the_projects_rules():
    from cloudet.data.object_faces import Face
    from cloudet.data.objects import Objects
    from cloudet.register.plane_levels import level_proposals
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


def test_a_line_cannot_set_the_reference_for_proposed_levels():
    line = [(x, 0, 0) for x in (-100, -50, 0, 50, 100)]
    plane = [(x, y, 13) for x in (-50, 50) for y in (-15, 15)]
    points = line + plane
    names = [f"point_{number}" for number in range(len(points))]
    assert propose_levels("face", names, np.asarray(points, float)) is None
