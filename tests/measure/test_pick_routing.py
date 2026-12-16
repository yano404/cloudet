"""Route surface picks by their saved or selected face."""

import numpy as np
import pytest

from cloudet.data.rules import RuleValues
from cloudet.measure.pick_routing import PickInfo, add_pick, face_geom, route_pick
from tests.support.object_samples import named_photo_points, sample_objects


def _geoms(objs, pts):
    return {f.id: face_geom(f.id, np.array([pts[n] for n in f.photo])) for _o, f in objs.faces() if len(f.photo) >= 3}


def _plane_pick(scan, idx, centre, u, v, normal, size=100.0, photo=()):
    c, u, v = (np.asarray(x, float) for x in (centre, u, v))
    g = np.linspace(-size / 2, size / 2, 5)
    P = np.array([c + a * u + b * v for a in g for b in g])
    return PickInfo(scan, np.asarray(idx), tuple(photo), np.asarray(normal, float), P)


@pytest.fixture
def pick_surfaces():
    points = named_photo_points()
    objects = sample_objects(points)
    return objects, _geoms(objects, points)


def _left_pick(*, stickers=(), scan="s6", indices=range(5), center=(0, 0, 500), normal=(1, 0, 0)):
    return _plane_pick(scan, indices, center, (0, 1, 0), (0, 0, 1), normal, photo=stickers)


def test_pick_follows_region_stickers(pick_surfaces):
    """Pick follows stickers within the region."""
    objects, faces = pick_surfaces
    pick = _left_pick(stickers=("ZBOXL11", "ZBOXL12"))
    routed = route_pick(objects, pick, faces)
    assert (routed.face, routed.rule) == ("BOX_L", 2) and not routed.notices


def test_pick_matches_plane_within_limits(pick_surfaces):
    """Pick matches a plane within the limits."""
    objects, faces = pick_surfaces
    pick = _left_pick(scan="s7", center=(2, 50, 480), normal=(1, 0, np.tan(.0019)))
    routed = route_pick(objects, pick, faces)
    assert (routed.face, routed.rule) == ("BOX_L", 3)


@pytest.mark.parametrize("values,rule", [
    (RuleValues(), 4), (RuleValues(same_plane_deg=20), 4), (RuleValues(pick_angle_mrad=3), 3),
], ids=["default", "review-tolerance", "pick-tolerance"])
def test_pick_uses_its_own_angular_tolerance(pick_surfaces, values, rule):
    objects, faces = pick_surfaces
    pick = _left_pick(scan="s7", center=(2, 50, 480), normal=(1, 0, np.tan(.0021)))
    assert route_pick(objects, pick, faces, values=values).rule == rule


@pytest.mark.parametrize("center,normal", [
    ((4.0, 0, 500), (1, 0, 0)),
    ((0, 0, 500), (1, 0, np.tan(np.radians(12)))),
    ((0, 0, 1500), (1, 0, 0)),
], ids=["too-far", "too-steep", "beside-the-face"])
def test_out_of_limits_requires_face(pick_surfaces, center, normal):
    """Pick outside the limits requires a face."""
    objects, faces = pick_surfaces
    pick = _left_pick(scan="s7", indices=[1], center=center, normal=normal)
    assert route_pick(objects, pick, faces).rule == 4


@pytest.fixture
def unassigned_pick(pick_surfaces):
    objects, faces = pick_surfaces
    lone = _plane_pick("s7", range(50), (5000, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    routed = route_pick(objects, lone, faces)
    assert (routed.face, routed.rule) == (None, 4)
    face, count = add_pick(objects, routed, lone)
    return objects, faces, face, lone, count


def test_unmatched_pick_creates_loose_face(unassigned_pick):
    """Unmatched pick creates an unassigned face."""
    objects, _, face, _, count = unassigned_pick
    assert face.name == "face 1" and objects.owner(face.id) is None and count == 50


def test_later_pick_joins_loose_face(unassigned_pick):
    """Later pick joins the unassigned face it overlaps."""
    objects, faces, face, lone, _ = unassigned_pick
    faces[face.id] = face_geom(face.id, lone.points)
    again = _plane_pick("s11", range(1000, 1020), (5010, 5, 1.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert route_pick(objects, again, faces).face == face.id


def test_manual_overrides_sticker(pick_surfaces):
    """Manual destination overrides sticker suggestion."""
    objects, _ = pick_surfaces
    pick = _left_pick(indices=[1], stickers=("ZBOXL11",))
    geometry = iter(lambda: pytest.fail("the sticker notice does not require face geometry"), None)
    routed = route_pick(objects, pick, geometry, add_to="BOX_U")
    assert (routed.face, routed.rule) == ("BOX_U", 1) and "BOX_L" in routed.notices[0]


def test_manual_overrides_overlap(pick_surfaces):
    """Manual destination overrides overlap suggestion."""
    objects, faces = pick_surfaces
    pick = _left_pick(indices=range(100))
    routed = route_pick(objects, pick, faces, add_to="FRAME_D")
    assert (routed.face, routed.rule) == ("FRAME_D", 1) and "overlaps BOX_L" in routed.notices[0]


def test_matching_destination_needs_no_tip(pick_surfaces):
    """No notice when the overlap matches the destination."""
    objects, faces = pick_surfaces
    assert not route_pick(objects, _left_pick(indices=range(100)), faces, add_to="BOX_L").notices


@pytest.mark.parametrize("extra,count", [((), 2), (("ZFRD11",), 3)])
def test_mixed_stickers_refuse_auto_pick(pick_surfaces, extra, count):
    """Automatic pick refuses stickers on different faces."""
    objects, _ = pick_surfaces
    pick = _left_pick(indices=[1], stickers=("ZBOXL11", "ZBOXL12", "ZBOXU11", *extra))
    geometry = iter(lambda: pytest.fail("a refused pick does not require face geometry"), None)
    routed = route_pick(objects, pick, geometry)
    assert routed.rule == "refused" and routed.face is None and f"{count} faces" in routed.why
    assert add_pick(objects, routed, pick) == (None, 0)


@pytest.mark.parametrize("extra,count", [((), 2), (("ZFRD11",), 3)])
def test_mixed_stickers_warn_manual_pick(pick_surfaces, extra, count):
    """Manual pick notifies about stickers on different faces."""
    objects, faces = pick_surfaces
    pick = _left_pick(indices=[1], stickers=("ZBOXL11", "ZBOXL12", "ZBOXU11", *extra))
    routed = route_pick(objects, pick, faces, add_to="BOX_L")
    assert routed.face == "BOX_L" and f"{count} faces" in routed.notices[0]


def test_repeat_pick_deduplicates_points():
    """The same place picked again is a union no point counted twice."""
    objs = sample_objects(named_photo_points())
    r = route_pick(objs, PickInfo("s6", np.arange(0, 100)), {}, add_to="BOX_L")
    f, n1 = add_pick(objs, r, PickInfo("s6", np.arange(0, 100)))
    _, n2 = add_pick(objs, r, PickInfo("s6", np.arange(50, 150)))  # half again
    _, n3 = add_pick(objs, r, PickInfo("s6", np.arange(0, 150)))  # all again
    _, n4 = add_pick(objs, r, PickInfo("s7", np.arange(0, 100)))  # another scan: its own source
    assert (n1, n2, n3, n4) == (100, 50, 0, 100)
    (s6,) = f.picks("s6")
    np.testing.assert_array_equal(s6.region, np.arange(150))
    assert [s.scan for s in f.sources] == ["s6", "s7"]
