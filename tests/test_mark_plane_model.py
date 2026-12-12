from __future__ import annotations

import numpy as np
import pytest
from cloudet.mark.plane_model import PlaneRegion, ScanDoc, ScanView
from mark_model_testbed import fit_record, plane_region, plane_model


def test_plane_is_deeply_immutable():
    region = plane_region(0, fit=fit_record())
    with pytest.raises(AttributeError):
        region.name = "x"
    with pytest.raises(ValueError):
        region.indices[0] = 5
    with pytest.raises(TypeError):
        region.fit["plane"] = None
    with pytest.raises(TypeError):
        region.fit["plane"]["d"] = 1.0
    with pytest.raises(TypeError):
        region.fit["plane"].pop("d")


def test_freeze_keeps_identity_of_frozen_parts():
    region = plane_region(0, fit=fit_record())
    fit = {**region.fit, "circles": [{"circle_index": 0}]}
    another = PlaneRegion(id=0, name="p0", indices=region.indices, fit=fit)
    assert another.fit["plane"] is region.fit["plane"]
    assert another.indices is region.indices


def test_to_dict_is_a_mutable_copy():
    g = plane_region(0, fit=fit_record())
    d = g.to_dict()
    d["fit"]["plane"]["name"] = "renamed"
    d["name"] = "x"
    assert "name" not in g.fit["plane"]
    assert g.name == "p0"


@pytest.fixture
def loaded_group():
    d = {
        "id": 3, "name": "A", "indices": np.arange(4), "visible": False,
        "color": (1, 0, 0), "clicked": [1, 2, 3], "coarse_plane": None,
        "fit": fit_record(), "wall_s": 0.5,
    }
    return PlaneRegion.from_dict(d)


def test_group_roundtrip_retains_extras(loaded_group):
    assert loaded_group.extras["wall_s"] == 0.5
    packed = loaded_group.to_dict()
    assert packed["wall_s"] == 0.5
    assert PlaneRegion.from_dict(packed).digest == loaded_group.digest


def test_group_roundtrip_drops_view_keys(loaded_group):
    packed = loaded_group.to_dict()
    assert "visible" not in packed
    assert "color" not in packed


def test_digest_ignores_extras():
    base = plane_region(0, fit=fit_record())
    with_timing = PlaneRegion(id=0, name="p0", indices=np.arange(3), fit=fit_record(), extras={"wall_s": 1.0})
    assert base.digest == with_timing.digest


def test_digest_ignores_the_gui_cache():
    base = plane_region(0, fit=fit_record())
    fit = fit_record()
    fit["plane"]["residual_hist"] = np.arange(10)
    assert PlaneRegion(id=0, name="p0", indices=np.arange(3), fit=fit).digest == base.digest


def test_digest_sees_saved_content():
    base = plane_region(0, fit=fit_record())
    assert PlaneRegion(id=0, name="other", indices=np.arange(3), fit=fit_record()).digest != base.digest
    assert PlaneRegion(id=0, name="p0", indices=np.arange(4), fit=fit_record()).digest != base.digest
    assert PlaneRegion(id=0, name="p0", indices=np.arange(3), fit=fit_record(0)).digest != base.digest


def test_scandoc_normalizes_view():
    d = ScanDoc.make(
        [plane_region(2), plane_region(5, fit=fit_record(1))],
        disk={},
        view=ScanView(active_plane_id=9, hidden=frozenset({2, 7}), focus="plane"),
    )
    assert d.view.active_plane_id == 2
    assert d.view.hidden == {2}
    assert d.view.focus == "plane"
    assert d.next_plane_id == 6
    d = ScanDoc.make([plane_region(5, fit=fit_record(2, 1))], disk={}, view=ScanView(focus="circle"))
    assert (d.view.focus, d.view.circle_index) == ("circle", 0)
    with pytest.raises(ValueError):
        ScanDoc.make([plane_region(1), plane_region(1)], disk={})


@pytest.fixture
def model_after_reopening_edited_scan():
    model, _ = plane_model(a=[plane_region(0)], b=[plane_region(0)])
    model.open_scan("a")
    model.update_plane(0, name="edited")
    model.open_scan("b")
    model.open_scan("a")
    return model


def test_unsaved_name_survives_reopening_a_scan(model_after_reopening_edited_scan):
    assert model_after_reopening_edited_scan.plane(0).name == "edited"


def test_changing_scan_keeps_only_the_edited_scan_dirty(model_after_reopening_edited_scan):
    model = model_after_reopening_edited_scan
    assert model.is_dirty("a") and not model.is_dirty("b")


@pytest.fixture
def reopened_empty_scan():
    model, repository = plane_model(a=[plane_region(0), plane_region(1)], b=[])
    model.open_scan("a")
    model.delete_planes([0, 1])
    model.open_scan("b")
    model.open_scan("a")
    return model, repository


def test_deleting_all_groups_survives_reopening(reopened_empty_scan):
    model, _ = reopened_empty_scan
    assert model.planes() == ()
    assert model.active_plane_id is None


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
    model, _ = plane_model(a=[plane_region(0), plane_region(1, fit=fit_record(2))], b=[plane_region(0)])
    model.open_scan("a")
    model.select(1, "plane")
    model.set_hidden([0])
    model.open_scan("b")
    model.open_scan("a")
    return model


def test_reopening_restores_the_selected_plane(reopened_scan_with_a_selection):
    view = reopened_scan_with_a_selection.view()
    assert (view.active_plane_id, view.focus) == (1, "plane")


def test_reopening_restores_group_visibility(reopened_scan_with_a_selection):
    assert reopened_scan_with_a_selection.view().hidden == {0}


def test_changing_the_view_does_not_edit_the_scan(reopened_scan_with_a_selection):
    assert not reopened_scan_with_a_selection.is_dirty("a")


def test_add_group_ids_never_reused():
    m, _ = plane_model(a=[plane_region(0), plane_region(4)])
    m.open_scan("a")
    m.delete_planes([4])
    gid = m.add_plane(np.arange(2))
    assert gid == 5
    assert m.active_plane_id == 5


@pytest.fixture
def model_after_deleting_active_plane():
    m, _ = plane_model(a=[plane_region(0), plane_region(1), plane_region(2, fit=fit_record())])
    m.open_scan("a")
    m.select(2, "plane", 0)
    m.delete_planes([2])
    return m


def test_deleting_the_active_group_selects_the_first_remaining(model_after_deleting_active_plane):
    assert model_after_deleting_active_plane.active_plane_id == 0


def test_deleting_the_active_group_discards_plane_focus(model_after_deleting_active_plane):
    assert model_after_deleting_active_plane.view().focus == "plane"


def test_focus_follows_entity_removal():
    m, _ = plane_model(a=[plane_region(0, fit=fit_record(n_planes=2, n_circles=2))])
    m.open_scan("a")
    m.select(0, "circle", 1)
    m.update_plane(0, fit=fit_record(n_planes=2, n_circles=1))
    assert (m.view().focus, m.view().circle_index) == ("circle", 0)
    m.update_plane(0, fit=fit_record(n_planes=2, n_circles=0))
    assert m.view().focus == "plane"

def test_selecting_plane_clears_circle_focus():
    model, _ = plane_model(a=[plane_region(0, fit=fit_record(n_circles=1))])
    model.open_scan("a")
    model.select(0, "circle", 0)
    model.select(0)
    assert model.view().focus == "plane"


@pytest.mark.parametrize("method, args, kwargs, error", [
    ("delete_planes", ([0, 9],), {}, KeyError),
    ("set_active", (9,), {}, KeyError),
    ("select", (0, "circle", 0), {}, IndexError),
    ("select", (0, "face"), {}, ValueError),
    ("update_plane", (0,), {"id": 7}, TypeError),
])
def test_invalid_commands_leave_the_model_unchanged(method, args, kwargs, error):
    model, _ = plane_model(a=[plane_region(0)])
    model.open_scan("a")
    before = model.doc()
    with pytest.raises(error):
        getattr(model, method)(*args, **kwargs)
    assert model.doc() is before


@pytest.fixture
def model_with_two_edits():
    model, _ = plane_model(a=[plane_region(0)], b=[plane_region(0)])
    model.open_scan("b")
    model.update_plane(0, name="b-edit", sid="b")
    model.open_scan("a")
    model.update_plane(0, name="a-edit")
    return model


def test_discarding_a_closed_scan_releases_its_document(model_with_two_edits):
    model = model_with_two_edits
    model.discard("b")
    assert not model.is_loaded("b")


def test_discarding_the_open_scan_restores_its_original_groups(model_with_two_edits):
    model = model_with_two_edits
    model.discard()
    assert model.is_loaded("a") and model.plane(0).name == "p0"


def test_discarding_both_scans_clears_the_dirty_list(model_with_two_edits):
    model = model_with_two_edits
    model.discard("b")
    model.discard()
    assert model.dirty_sids() == []


def test_revert_to_disk_content_is_clean():
    m, _ = plane_model(a=[plane_region(0)])
    m.open_scan("a")
    m.update_plane(0, name="x")
    m.update_plane(0, name="p0")
    assert not m.is_dirty()


def test_queries_on_unread_scan_do_not_adopt():
    m, repo = plane_model(a=[plane_region(0)], b=[plane_region(1)])
    m.open_scan("a")
    assert [s.id for s in m.summaries("b")] == [1]
    assert m.planes("b") == ()
    assert not m.is_loaded("b")
    assert m.dirty_sids() == []


def test_summaries_follow_edits_of_loaded_scans():
    m, _ = plane_model(a=[plane_region(0, fit=fit_record(1, 2))])
    m.open_scan("a")
    m.update_plane(0, name="renamed")
    (s,) = m.summaries("a")
    assert (s.name, s.n_points, len(s.entities("circle"))) == ("renamed", 3, 2)
    assert s.doc()["plane_id"] == 0
