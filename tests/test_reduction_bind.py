"""A group's fit taken into a reduction session (cloudet.reduction.bind), without Qt."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.circle import Circle
from cloudet.core.cylinder import Cylinder
from cloudet.core.plane import Plane
from cloudet.project.schema import circle_to_json, cylinder_to_json, plane_to_json
from cloudet.reduction import ReductionSession
from cloudet.reduction.bind import FaceRefused, bind_fit, face_from_groups, fit_entry, parse_fit_key


def _group(gid=6, name="G6"):
    plane = plane_to_json(Plane(np.array([0.0, 0.0, 1.0]), -5.0)) | {
        "plane_index": 1, "status": "ok", "mad_sigma_mm": 0.03, "label": "top"}
    cyl = cylinder_to_json(Cylinder(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0]), 12.0)) | {
        "cylinder_index": 0, "n_points": 900}
    cir = circle_to_json(Circle(np.array([4.0, 5.0, 6.0]), np.array([0.0, 0.0, 1.0]), 20.32, True)) | {
        "circle_index": 2}
    return {"id": gid, "name": name, "fit": {"planes": [plane], "cylinders": [cyl], "circles": [cir]}}


def test_fit_keys():
    assert parse_fit_key("plane:6:1") == ("plane", 6, 1)
    assert parse_fit_key("Circle:6:2") == ("circle", 6, 2)
    assert parse_fit_key("6:1") == ("plane", 6, 1)  # the older plane key
    for bad in ("6", "box:6:0", "a:b:c:d"):
        with pytest.raises(ValueError):
            parse_fit_key(bad)


def test_each_kind_is_bound_with_its_group_index_and_quality():
    s, g = ReductionSession(), _group()
    assert bind_fit(s, g, "plane", 1, "top", anchor=np.array([0.0, 0.0, 5.0])) == "G6 / p1"
    assert bind_fit(s, g, "cylinder", 0, "axis") == "G6 / cyl0"
    assert bind_fit(s, g, "circle", 2, "dot") == "G6 / cir2"
    assert [s.kind_of(e) for e in ("top", "axis", "dot")] == ["plane", "line", "point"]
    top = s.record_of("top")
    assert (top["group_id"], top["plane_index"], top["quality"]) == (6, 1, {"status": "ok", "mad_sigma_mm": 0.03})
    np.testing.assert_allclose(s.anchors["top"], [0.0, 0.0, 5.0])
    np.testing.assert_allclose(s.line("axis").direction, [0.0, 1.0, 0.0])
    assert s.record_of("axis")["diameter_mm"] == 12.0 and s.record_of("axis")["quality"] == {"n_points": 900}
    np.testing.assert_allclose(s.point("dot"), [4.0, 5.0, 6.0])
    with pytest.raises(ValueError, match="no plane_index=0 on G6"):
        bind_fit(s, g, "plane", 0, "none")
    assert fit_entry(g, "circle", 2)["diameter_mm"] == 20.32 and fit_entry(g, "circle", 0) is None


def test_recipe_faces_come_from_the_groups_in_memory():
    groups = [_group(6, "G6"), {"id": 7, "name": "G7", "fit": None}]
    anchor = np.array([9.0, 9.0, 9.0])
    plane, record, at = face_from_groups("f", {"name": "G6", "plane_index": 1}, groups, lambda g: anchor)
    assert plane.d == -5.0 and record["group_name"] == "G6" and at is anchor
    kind, line, record, at = face_from_groups("c", {"group_id": 6, "kind": "cylinder", "diameter_mm": 10.0,
                                                    "diameter_fixed": True}, groups, lambda g: anchor)
    assert kind == "line" and record["diameter_mm"] == 10.0 and record["diameter_fixed"] is True
    kind, centre, record, at = face_from_groups("d", {"name": "G6", "kind": "circle", "circle_index": 2},
                                                groups, lambda g: anchor)
    assert kind == "point" and np.allclose(centre, [4, 5, 6]) and np.allclose(at, [4, 5, 6])
    # no such group, or a group without a fit: the saved groups are read instead
    assert face_from_groups("x", {"name": "G9"}, groups, lambda g: anchor) is None
    assert face_from_groups("x", {"name": "G7"}, groups, lambda g: anchor) is None


@pytest.mark.parametrize("spec, message", [
    ({"name": "G6", "scan": "a"}, "names a scan"),
    ({"name": "G6", "group_id": 6}, "not both"),
    ({}, "need name or group_id"),
    ({"name": "G6", "from": "file"}, "unsupported from"),
    ({"name": "G6", "kind": "cone"}, "unsupported kind"),
    ({"name": "G6", "plane_index": 4}, "no plane_index=4"),
    ({"name": "Twice"}, "multiple groups"),
])
def test_recipe_faces_that_cannot_be_resolved(spec, message):
    groups = [_group(6, "G6"), _group(8, "Twice"), _group(9, "Twice")]
    with pytest.raises(ValueError, match=message):
        face_from_groups("f", spec, groups, lambda g: np.zeros(3))


def test_a_broken_fit_is_a_bug_not_a_refusal():
    """A refusal (the recipe names what is not here) is FaceRefused, shown to the user; a fit entry that
    cannot be read is another error, reported as a bug."""
    g = _group()
    del g["fit"]["planes"][0]["normal"]
    with pytest.raises(Exception) as e:
        face_from_groups("f", {"name": "G6", "plane_index": 1}, [g], lambda g: np.zeros(3))
    assert not isinstance(e.value, FaceRefused)
    with pytest.raises(FaceRefused):
        face_from_groups("f", {"name": "G6", "plane_index": 9}, [_group()], lambda g: np.zeros(3))
