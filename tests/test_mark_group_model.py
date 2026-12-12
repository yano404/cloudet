from __future__ import annotations

import numpy as np
import pytest
from cloudet.mark.group_model import Group, ScanDoc
from mark_model_testbed import fit_record, group, group_model


def test_group_is_deeply_immutable():
    g = group(0, fit=fit_record())
    with pytest.raises(Exception):
        g.name = "x"
    with pytest.raises(ValueError):
        g.indices[0] = 5
    with pytest.raises(TypeError):
        g.fit["planes"] = []
    with pytest.raises(TypeError):
        g.fit["planes"][0]["d"] = 1.0
    with pytest.raises(TypeError):
        g.fit["planes"].append({})
    with pytest.raises(TypeError):
        g.fit["planes"][0].pop("d")
    # reads and copies behave like plain dicts / lists
    assert isinstance(g.fit, dict) and isinstance(g.fit["planes"], list)
    copy = dict(g.fit)
    copy["planes"] = list(copy["planes"]) + [{}]
    assert len(g.fit["planes"]) == 1


def test_freeze_keeps_identity_of_frozen_parts():
    g = group(0, fit=fit_record(2))
    p0 = g.fit["planes"][0]
    fit = dict(g.fit)
    fit["planes"] = [*g.fit["planes"][:1], {"plane_index": 7, "normal": [0, 0, 1], "d": 0.0}]
    g2 = Group(id=0, name="G0", indices=g.indices, fit=fit)
    assert g2.fit["planes"][0] is p0
    assert g2.indices is g.indices


def test_to_dict_is_a_mutable_copy():
    g = group(0, fit=fit_record())
    d = g.to_dict()
    d["fit"]["planes"][0]["name"] = "renamed"
    d["name"] = "x"
    assert "name" not in g.fit["planes"][0]
    assert g.name == "G0"


@pytest.fixture
def loaded_group():
    d = {
        "id": 3, "name": "A", "indices": np.arange(4), "visible": False,
        "color": (1, 0, 0), "clicked": [1, 2, 3], "coarse_plane": None,
        "fit": fit_record(), "wall_s": 0.5,
    }
    return Group.from_dict(d)


def test_group_roundtrip_retains_extras(loaded_group):
    assert loaded_group.extras["wall_s"] == 0.5
    packed = loaded_group.to_dict()
    assert packed["wall_s"] == 0.5
    assert Group.from_dict(packed).digest == loaded_group.digest


def test_group_roundtrip_drops_view_keys(loaded_group):
    packed = loaded_group.to_dict()
    assert "visible" not in packed
    assert "color" not in packed


def test_digest_ignores_extras():
    base = group(0, fit=fit_record())
    with_timing = Group(id=0, name="G0", indices=np.arange(3), fit=fit_record(), extras={"wall_s": 1.0})
    assert base.digest == with_timing.digest


def test_digest_ignores_the_gui_cache():
    base = group(0, fit=fit_record())
    fit = fit_record()
    fit["planes"][0]["residual_hist"] = np.arange(10)
    assert Group(id=0, name="G0", indices=np.arange(3), fit=fit).digest == base.digest


def test_digest_sees_saved_content():
    base = group(0, fit=fit_record())
    assert Group(id=0, name="other", indices=np.arange(3), fit=fit_record()).digest != base.digest
    assert Group(id=0, name="G0", indices=np.arange(4), fit=fit_record()).digest != base.digest
    assert Group(id=0, name="G0", indices=np.arange(3), fit=fit_record(2)).digest != base.digest


def test_scandoc_normalizes_view():
    from cloudet.mark.group_model import ScanView

    d = ScanDoc.make(
        [group(2), group(5, fit=fit_record(1))],
        disk={},
        view=ScanView(active_group_id=9, hidden=frozenset({2, 7}), focus="plane", plane_index=3),
    )
    assert d.view.active_group_id == 2
    assert d.view.hidden == {2}
    assert d.view.focus == "group"  # group 2 has no planes
    assert d.next_group_id == 6
    d = ScanDoc.make([group(5, fit=fit_record(2, 1))], disk={}, view=ScanView(focus="circle", plane_index=9))
    assert (d.view.focus, d.view.plane_index, d.view.circle_index) == ("circle", 0, 0)
    with pytest.raises(ValueError):
        ScanDoc.make([group(1), group(1)], disk={})


def test_edit_survives_switch_away_and_back():
    m, _ = group_model(a=[group(0)], b=[group(0)])
    m.open_scan("a")
    m.update_group(0, name="edited")
    m.open_scan("b")
    m.open_scan("a")
    assert m.group(0).name == "edited"
    assert m.is_dirty("a") and not m.is_dirty("b")


def test_delete_all_stays_empty_and_dirty():
    m, repo = group_model(a=[group(0), group(1)], b=[])
    m.open_scan("a")
    m.delete_groups([0, 1])
    m.open_scan("b")
    m.open_scan("a")
    assert m.groups() == ()
    assert m.dirty_sids() == ["a"]
    assert m.active_group_id is None
    loads = repo.n_loads
    m.open_scan("b")
    m.open_scan("a")
    assert repo.n_loads == loads  # never re-read from disk while edits exist


def test_active_and_view_survive_switch():
    m, _ = group_model(a=[group(0), group(1, fit=fit_record(2))], b=[group(0)])
    m.open_scan("a")
    m.select(1, "plane", 1)
    m.set_hidden([0])
    m.open_scan("b")
    m.open_scan("a")
    v = m.view()
    assert (v.active_group_id, v.focus, v.plane_index, v.hidden) == (1, "plane", 1, {0})
    assert not m.is_dirty("a")  # view state is not content


def test_add_group_ids_never_reused():
    m, _ = group_model(a=[group(0), group(4)])
    m.open_scan("a")
    m.delete_groups([4])
    gid = m.add_group(np.arange(2))
    assert gid == 5
    assert m.active_group_id == 5


@pytest.fixture
def model_after_deleting_active_plane():
    m, _ = group_model(a=[group(0), group(1), group(2, fit=fit_record())])
    m.open_scan("a")
    m.select(2, "plane", 0)
    m.delete_groups([2])
    return m


def test_deleting_the_active_group_selects_the_first_remaining(model_after_deleting_active_plane):
    assert model_after_deleting_active_plane.active_group_id == 0


def test_deleting_the_active_group_discards_plane_focus(model_after_deleting_active_plane):
    assert model_after_deleting_active_plane.view().focus == "group"


def test_focus_follows_entity_removal():
    m, _ = group_model(a=[group(0, fit=fit_record(n_planes=2, n_circles=2))])
    m.open_scan("a")
    m.select(0, "circle", 1)
    m.update_group(0, fit=fit_record(n_planes=2, n_circles=1))
    assert (m.view().focus, m.view().circle_index) == ("circle", 0)
    m.update_group(0, fit=fit_record(n_planes=2, n_circles=0))
    assert m.view().focus == "plane"
    m.select(0, "plane", 1)
    m.update_group(0, fit=fit_record(n_planes=1))
    assert (m.view().focus, m.view().plane_index) == ("plane", 0)
    m.update_group(0, fit=None)
    assert m.view().focus == "group"


def test_selecting_group_row_resets_plane():
    m, _ = group_model(a=[group(0, fit=fit_record(n_planes=3))])
    m.open_scan("a")
    m.select(0, "plane", 2)
    m.select(0)
    assert (m.view().focus, m.view().plane_index) == ("group", 0)


def test_invalid_commands_raise_and_change_nothing():
    m, _ = group_model(a=[group(0)])
    m.open_scan("a")
    before = m.doc()
    with pytest.raises(KeyError):
        m.delete_groups([0, 9])
    with pytest.raises(KeyError):
        m.set_active(9)
    with pytest.raises(IndexError):
        m.select(0, "plane", 0)
    with pytest.raises(ValueError):
        m.select(0, "face")
    with pytest.raises(TypeError):
        m.update_group(0, id=7)
    assert m.doc() is before


def test_discard_closed_scan_becomes_unread_and_open_scan_reloads():
    m, _ = group_model(a=[group(0)], b=[group(0)])
    m.open_scan("b")
    m.update_group(0, name="b-edit", sid="b")
    m.open_scan("a")
    m.update_group(0, name="a-edit")
    m.discard("b")
    assert not m.is_loaded("b")
    m.discard()
    assert m.is_loaded("a") and m.group(0).name == "G0"
    assert m.dirty_sids() == []


def test_revert_to_disk_content_is_clean():
    m, _ = group_model(a=[group(0)])
    m.open_scan("a")
    m.update_group(0, name="x")
    m.update_group(0, name="G0")
    assert not m.is_dirty()


def test_queries_on_unread_scan_do_not_adopt():
    m, repo = group_model(a=[group(0)], b=[group(1)])
    m.open_scan("a")
    assert [s.id for s in m.summaries("b")] == [1]
    assert m.groups("b") == ()
    assert not m.is_loaded("b")
    assert m.dirty_sids() == []


def test_summaries_follow_edits_of_loaded_scans():
    m, _ = group_model(a=[group(0, fit=fit_record(1, 2))])
    m.open_scan("a")
    m.update_group(0, name="renamed")
    (s,) = m.summaries("a")
    assert (s.name, s.n_points, len(s.entities("circle"))) == ("renamed", 3, 2)
    assert s.doc()["group_id"] == 0
