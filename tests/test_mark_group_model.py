from __future__ import annotations

import numpy as np
import pytest
from cloudet.mark.group_model import Group, ScanDoc, ScanView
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


@pytest.fixture
def model_after_reopening_edited_scan():
    model, _ = group_model(a=[group(0)], b=[group(0)])
    model.open_scan("a")
    model.update_group(0, name="edited")
    model.open_scan("b")
    model.open_scan("a")
    return model


def test_unsaved_name_survives_reopening_a_scan(model_after_reopening_edited_scan):
    assert model_after_reopening_edited_scan.group(0).name == "edited"


def test_changing_scan_keeps_only_the_edited_scan_dirty(model_after_reopening_edited_scan):
    model = model_after_reopening_edited_scan
    assert model.is_dirty("a") and not model.is_dirty("b")


@pytest.fixture
def reopened_empty_scan():
    model, repository = group_model(a=[group(0), group(1)], b=[])
    model.open_scan("a")
    model.delete_groups([0, 1])
    model.open_scan("b")
    model.open_scan("a")
    return model, repository


def test_deleting_all_groups_survives_reopening(reopened_empty_scan):
    model, _ = reopened_empty_scan
    assert model.groups() == ()
    assert model.active_group_id is None


def test_deleting_all_groups_is_an_unsaved_change(reopened_empty_scan):
    model, _ = reopened_empty_scan
    assert model.dirty_sids() == ["a"]


def test_reopening_a_scan_with_edits_keeps_its_memory_copy(reopened_empty_scan):
    model, repository = reopened_empty_scan
    before = repository.n_loads
    model.open_scan("b")
    model.open_scan("a")
    assert repository.n_loads == before


@pytest.fixture
def reopened_scan_with_a_selection():
    model, _ = group_model(a=[group(0), group(1, fit=fit_record(2))], b=[group(0)])
    model.open_scan("a")
    model.select(1, "plane", 1)
    model.set_hidden([0])
    model.open_scan("b")
    model.open_scan("a")
    return model


def test_reopening_restores_the_selected_plane(reopened_scan_with_a_selection):
    view = reopened_scan_with_a_selection.view()
    assert (view.active_group_id, view.focus, view.plane_index) == (1, "plane", 1)


def test_reopening_restores_group_visibility(reopened_scan_with_a_selection):
    assert reopened_scan_with_a_selection.view().hidden == {0}


def test_changing_the_view_does_not_edit_the_scan(reopened_scan_with_a_selection):
    assert not reopened_scan_with_a_selection.is_dirty("a")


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


@pytest.mark.parametrize("method, args, kwargs, error", [
    ("delete_groups", ([0, 9],), {}, KeyError),
    ("set_active", (9,), {}, KeyError),
    ("select", (0, "plane", 0), {}, IndexError),
    ("select", (0, "face"), {}, ValueError),
    ("update_group", (0,), {"id": 7}, TypeError),
])
def test_invalid_commands_leave_the_model_unchanged(method, args, kwargs, error):
    model, _ = group_model(a=[group(0)])
    model.open_scan("a")
    before = model.doc()
    with pytest.raises(error):
        getattr(model, method)(*args, **kwargs)
    assert model.doc() is before


@pytest.fixture
def model_with_two_edits():
    model, _ = group_model(a=[group(0)], b=[group(0)])
    model.open_scan("b")
    model.update_group(0, name="b-edit", sid="b")
    model.open_scan("a")
    model.update_group(0, name="a-edit")
    return model


def test_discarding_a_closed_scan_releases_its_document(model_with_two_edits):
    model = model_with_two_edits
    model.discard("b")
    assert not model.is_loaded("b")


def test_discarding_the_open_scan_restores_its_original_groups(model_with_two_edits):
    model = model_with_two_edits
    model.discard()
    assert model.is_loaded("a") and model.group(0).name == "G0"


def test_discarding_both_scans_clears_the_dirty_list(model_with_two_edits):
    model = model_with_two_edits
    model.discard("b")
    model.discard()
    assert model.dirty_sids() == []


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
