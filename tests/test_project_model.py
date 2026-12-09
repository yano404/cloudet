"""ProjectModel: single source of truth for scan edit state (no Qt)."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from cloudet.mark.group_model import DiskGroupRepository, Group, ProjectModel, ScanDoc, fingerprint
from support import InMemoryRepository
from support import read_project_json
from cloudet.data.layout import PHASE_MEASURE, PHASE_REGISTER


def _g(gid: int, name: str | None = None, n: int = 3, fit=None) -> Group:
    return Group(id=gid, name=name or f"G{gid}", indices=np.arange(gid, gid + n), fit=fit)


def _fit(n_planes: int = 1, n_circles: int = 0) -> dict:
    return {
        "planes": [{"plane_index": k, "normal": [0.0, 0.0, 1.0], "d": float(k)} for k in range(n_planes)],
        "circles": [
            {"circle_index": k, "center": [k, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
            for k in range(n_circles)
        ],
    }


def _model(**scans) -> tuple[ProjectModel, InMemoryRepository]:
    repo = InMemoryRepository({(PHASE_REGISTER, sid): tuple(gs) for sid, gs in scans.items()})
    return ProjectModel(repo), repo


# -- values ------------------------------------------------------------------


def test_group_is_deeply_immutable():
    g = _g(0, fit=_fit())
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
    g = _g(0, fit=_fit(2))
    p0 = g.fit["planes"][0]
    fit = dict(g.fit)
    fit["planes"] = [*g.fit["planes"][:1], {"plane_index": 7, "normal": [0, 0, 1], "d": 0.0}]
    g2 = Group(id=0, name="G0", indices=g.indices, fit=fit)
    assert g2.fit["planes"][0] is p0
    assert g2.indices is g.indices


def test_to_dict_is_a_mutable_copy():
    g = _g(0, fit=_fit())
    d = g.to_dict()
    d["fit"]["planes"][0]["name"] = "renamed"
    d["name"] = "x"
    assert "name" not in g.fit["planes"][0]
    assert g.name == "G0"


def test_from_dict_roundtrip_drops_view_keys_and_keeps_extras():
    d = {
        "id": 3, "name": "A", "indices": np.arange(4), "visible": False,
        "color": (1, 0, 0), "clicked": [1, 2, 3], "coarse_plane": None,
        "fit": _fit(), "wall_s": 0.5,
    }
    g = Group.from_dict(d)
    assert g.extras["wall_s"] == 0.5
    back = g.to_dict()
    assert "visible" not in back and "color" not in back
    assert back["wall_s"] == 0.5
    assert Group.from_dict(back).digest == g.digest


def test_digest_ignores_extras_and_gui_caches():
    a = _g(0, fit=_fit())
    b = Group(id=0, name="G0", indices=np.arange(3), fit=_fit(), extras={"wall_s": 1.0})
    assert a.digest == b.digest
    fit = _fit()
    fit["planes"][0]["residual_hist"] = np.arange(10)  # GUI cache, not saved
    assert Group(id=0, name="G0", indices=np.arange(3), fit=fit).digest == a.digest


def test_digest_sees_saved_content():
    base = _g(0, fit=_fit())
    assert Group(id=0, name="other", indices=np.arange(3), fit=_fit()).digest != base.digest
    assert Group(id=0, name="G0", indices=np.arange(4), fit=_fit()).digest != base.digest
    assert Group(id=0, name="G0", indices=np.arange(3), fit=_fit(2)).digest != base.digest


def test_scandoc_normalizes_view():
    from cloudet.mark.group_model import ScanView

    d = ScanDoc.make(
        [_g(2), _g(5, fit=_fit(1))],
        disk={},
        view=ScanView(active_group_id=9, hidden=frozenset({2, 7}), focus="plane", plane_index=3),
    )
    assert d.view.active_group_id == 2
    assert d.view.hidden == {2}
    assert d.view.focus == "group"  # group 2 has no planes
    assert d.next_group_id == 6
    d = ScanDoc.make([_g(5, fit=_fit(2, 1))], disk={}, view=ScanView(focus="circle", plane_index=9))
    assert (d.view.focus, d.view.plane_index, d.view.circle_index) == ("circle", 0, 0)
    with pytest.raises(ValueError):
        ScanDoc.make([_g(1), _g(1)], disk={})


# -- commands ----------------------------------------------------------------


def test_edit_survives_switch_away_and_back():
    m, _ = _model(a=[_g(0)], b=[_g(0)])
    m.open_scan("a")
    m.update_group(0, name="edited")
    m.open_scan("b")
    m.open_scan("a")
    assert m.group(0).name == "edited"
    assert m.is_dirty("a") and not m.is_dirty("b")


def test_delete_all_stays_empty_and_dirty():
    m, repo = _model(a=[_g(0), _g(1)], b=[])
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
    m, _ = _model(a=[_g(0), _g(1, fit=_fit(2))], b=[_g(0)])
    m.open_scan("a")
    m.select(1, "plane", 1)
    m.set_hidden([0])
    m.open_scan("b")
    m.open_scan("a")
    v = m.view()
    assert (v.active_group_id, v.focus, v.plane_index, v.hidden) == (1, "plane", 1, {0})
    assert not m.is_dirty("a")  # view state is not content


def test_add_group_ids_never_reused():
    m, _ = _model(a=[_g(0), _g(4)])
    m.open_scan("a")
    m.delete_groups([4])
    gid = m.add_group(np.arange(2))
    assert gid == 5
    assert m.active_group_id == 5


def test_deleting_active_moves_to_lowest_remaining_and_drops_focus():
    m, _ = _model(a=[_g(0), _g(1), _g(2, fit=_fit())])
    m.open_scan("a")
    m.select(2, "plane", 0)
    m.delete_groups([2])
    assert m.active_group_id == 0
    assert m.view().focus == "group"


def test_focus_follows_entity_removal():
    m, _ = _model(a=[_g(0, fit=_fit(n_planes=2, n_circles=2))])
    m.open_scan("a")
    m.select(0, "circle", 1)
    m.update_group(0, fit=_fit(n_planes=2, n_circles=1))
    assert (m.view().focus, m.view().circle_index) == ("circle", 0)
    m.update_group(0, fit=_fit(n_planes=2, n_circles=0))
    assert m.view().focus == "plane"
    m.select(0, "plane", 1)
    m.update_group(0, fit=_fit(n_planes=1))
    assert (m.view().focus, m.view().plane_index) == ("plane", 0)
    m.update_group(0, fit=None)
    assert m.view().focus == "group"


def test_selecting_group_row_resets_plane():
    m, _ = _model(a=[_g(0, fit=_fit(n_planes=3))])
    m.open_scan("a")
    m.select(0, "plane", 2)
    m.select(0)
    assert (m.view().focus, m.view().plane_index) == ("group", 0)


def test_invalid_commands_raise_and_change_nothing():
    m, _ = _model(a=[_g(0)])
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


def test_save_marks_clean_and_writes_repository():
    m, repo = _model(a=[_g(0)])
    m.open_scan("a")
    m.update_group(0, name="x")
    assert m.save() is True
    assert not m.is_dirty()
    assert [g.name for g in repo.data[(PHASE_REGISTER, "a")]] == ["x"]
    assert m.save() is False


def test_save_failure_leaves_state_dirty():
    class Failing(InMemoryRepository):
        def save(self, phase, sid, groups, *, delete=()):
            raise OSError("disk full")

    m = ProjectModel(Failing({(PHASE_REGISTER, "a"): (_g(0),)}))
    m.open_scan("a")
    m.update_group(0, name="x")
    with pytest.raises(OSError):
        m.save()
    assert m.is_dirty() and m.group(0).name == "x"


def test_discard_closed_scan_becomes_unread_and_open_scan_reloads():
    m, _ = _model(a=[_g(0)], b=[_g(0)])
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
    m, _ = _model(a=[_g(0)])
    m.open_scan("a")
    m.update_group(0, name="x")
    m.update_group(0, name="G0")
    assert not m.is_dirty()


def test_phases_do_not_mix():
    repo = InMemoryRepository({
        (PHASE_REGISTER, "a"): (_g(0, "reg"),),
        (PHASE_MEASURE, "a"): (_g(0, "meas"),),
    })
    m = ProjectModel(repo)
    m.open_scan("a")
    m.update_group(0, name="reg-edit")
    m.set_phase(PHASE_MEASURE)
    assert m.group(0).name == "meas"
    assert m.dirty_sids() == []
    m.delete_groups([0])
    m.set_phase(PHASE_REGISTER)
    assert m.group(0).name == "reg-edit"
    assert m.dirty_sids() == ["a"]
    assert m.dirty_sids(phase=PHASE_MEASURE) == ["a"]


def test_queries_on_unread_scan_do_not_adopt():
    m, repo = _model(a=[_g(0)], b=[_g(1)])
    m.open_scan("a")
    assert [s.id for s in m.summaries("b")] == [1]
    assert m.groups("b") == ()
    assert not m.is_loaded("b")
    assert m.dirty_sids() == []


def test_summaries_follow_edits_of_loaded_scans():
    m, _ = _model(a=[_g(0, fit=_fit(1, 2))])
    m.open_scan("a")
    m.update_group(0, name="renamed")
    (s,) = m.summaries("a")
    assert (s.name, s.n_points, len(s.entities("circle"))) == ("renamed", 3, 2)
    assert s.doc()["group_id"] == 0


# -- notifications -----------------------------------------------------------


def test_one_notification_per_command_after_commit():
    m, _ = _model(a=[_g(0)])
    seen = []
    m.subscribe(lambda c: seen.append((c, m.groups())))
    m.open_scan("a")
    m.add_group(np.arange(2))
    assert len(seen) == 2
    change, groups_at_notify = seen[-1]
    assert change.kinds == {"groups"} and change.sids == {"a"}
    assert len(groups_at_notify) == 2  # state already committed


def test_command_from_notification_raises():
    m, _ = _model(a=[_g(0)])
    errors = []

    def listener(_c):
        try:
            m.set_active(0)
        except RuntimeError as e:
            errors.append(e)

    m.subscribe(listener)
    m.open_scan("a")
    assert errors


def test_failed_command_does_not_notify():
    m, _ = _model(a=[_g(0)])
    m.open_scan("a")
    seen = []
    m.subscribe(seen.append)
    with pytest.raises(KeyError):
        m.delete_groups([7])
    assert seen == []


def test_transaction_batches_and_rolls_back():
    m, _ = _model(a=[_g(0), _g(1)])
    m.open_scan("a")
    seen = []
    m.subscribe(seen.append)
    with m.transaction():  # merge = add + delete
        gid = m.add_group(np.arange(6))
        m.delete_groups([0, 1])
    assert len(seen) == 1 and m.doc().ids == (gid,)
    before = m.doc()
    with pytest.raises(KeyError):
        with m.transaction():
            m.add_group(np.arange(2))
            m.delete_groups([99])
    assert m.doc() is before and len(seen) == 1
    with pytest.raises(RuntimeError):
        with m.transaction():
            m.save()


# -- randomized sequences ----------------------------------------------------


def _check_invariants(m: ProjectModel, repo: InMemoryRepository) -> None:
    if m.open_sid is not None:
        assert m.is_loaded(m.open_sid)
    for (ph, sid), d in m._docs.items():
        ids = d.ids
        assert len(set(ids)) == len(ids)
        assert all(i < d.next_group_id for i in ids)
        assert (d.view.active_group_id is None) == (not ids)
        assert d.view.active_group_id is None or d.view.active_group_id in ids
        assert d.view.hidden <= set(ids)
        if d.view.active_group_id is not None:
            g = d.group(d.view.active_group_id)
            for kind in ("plane", "circle"):
                if g.entities(kind):
                    assert g.entity(kind, d.view.index(kind)) is not None
            if d.view.focus != "group":
                assert g.entities(d.view.focus)
        assert d.dirty == (fingerprint(d.groups) != d.disk_fp)
        if not d.dirty:
            assert fingerprint(repo.data.get((ph, sid), ())) == d.disk_fp


def _queries(m: ProjectModel) -> tuple:
    return (
        m.phase, m.open_sid, tuple(m.dirty_sids()), m.active_group_id,
        tuple((sid, tuple((x.id, x.name, x.n_points) for x in m.summaries(sid))) for sid in "abc"),
        tuple(m.is_dirty(sid) for sid in "abc"),
    )


@pytest.mark.parametrize("seed", range(40))
def test_random_sequences_keep_invariants(seed):
    rng = random.Random(seed)
    repo = InMemoryRepository({
        (ph, sid): tuple(_g(i, fit=_fit(rng.randint(0, 2), rng.randint(0, 2))) for i in range(rng.randint(0, 3)))
        for ph in (PHASE_REGISTER, PHASE_MEASURE) for sid in "abc"
    })
    m = ProjectModel(repo)
    m.open_scan("a")

    def any_gid():
        ids = m.doc().ids
        return rng.choice(ids) if ids else None

    for _ in range(80):
        snapshot = dict(m._docs)
        other_phase = {k: v for k, v in m._docs.items() if k[0] != m.phase}
        q1 = _queries(m)
        assert _queries(m) == q1  # queries are pure
        assert m._docs == snapshot

        op = rng.choice(["open", "add", "rename", "fit", "delete", "active", "focus",
                         "hide", "save", "save_all", "discard", "phase", "merge"])
        gid = any_gid()
        if op == "open":
            m.open_scan(rng.choice("abc"))
        elif op == "add":
            m.add_group(np.arange(rng.randint(1, 5)), fit=_fit(rng.randint(0, 2)))
        elif op == "rename" and gid is not None:
            m.update_group(gid, name=rng.choice(["x", "y", f"G{gid}"]))
        elif op == "fit" and gid is not None:
            m.update_group(gid, fit=_fit(rng.randint(0, 3), rng.randint(0, 2)))
        elif op == "delete" and gid is not None:
            m.delete_groups([gid])
        elif op == "active" and gid is not None:
            m.set_active(gid)
        elif op == "focus" and gid is not None:
            kind = rng.choice(["group", "plane", "circle"])
            idx = [int(e[f"{kind}_index"]) for e in m.group(gid).entities(kind)] if kind != "group" else []
            if kind == "group":
                m.select(gid)
            elif idx:
                m.select(gid, kind, rng.choice(idx))
        elif op == "hide" and gid is not None:
            m.set_hidden([gid], rng.random() < 0.5)
        elif op == "save":
            m.save()
        elif op == "save_all":
            m.save_all()
        elif op == "discard":
            m.discard(rng.choice("abc"))
        elif op == "phase":
            m.set_phase(rng.choice([PHASE_REGISTER, PHASE_MEASURE]))
        elif op == "merge" and len(m.doc().ids) >= 2:
            a, b = m.doc().ids[:2]
            with m.transaction():
                idx = np.union1d(m.group(a).indices, m.group(b).indices)
                m.delete_groups([a, b])
                m.add_group(idx)

        if op not in ("phase",):
            # a command in one phase never touches the other phase
            for k, v in other_phase.items():
                if k[0] != m.phase:
                    assert m._docs.get(k) is v
        _check_invariants(m, repo)


# -- disk repository ---------------------------------------------------------


def test_disk_repository_roundtrip(tmp_path):
    points = np.random.default_rng(0).normal(size=(50, 3))
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    assert repo.load(PHASE_REGISTER, "s1").groups == ()
    m = ProjectModel(repo)
    m.open_scan("s1")
    g0 = m.add_group(np.arange(10), coarse_plane=[0, 0, 1, 0], clicked=[0, 0, 0])
    m.add_group(np.arange(10, 30), name="wall")
    m.save()
    loaded = repo.load(PHASE_REGISTER, "s1").groups
    assert [g.name for g in loaded] == ["G0", "wall"]
    assert fingerprint(loaded) == m.doc().disk_fp
    m.delete_groups([g0])
    m.save()
    assert [g.name for g in repo.load(PHASE_REGISTER, "s1").groups] == ["wall"]
    assert not list((tmp_path / "scans" / "s1" / "groups").glob("group_000*"))


def test_disk_repository_rejects_out_of_range_indices(tmp_path):
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: np.zeros((5, 3)))
    with pytest.raises(ValueError):
        repo.save(PHASE_REGISTER, "s1", [_g(0, n=10)])
    assert not (tmp_path / "scans" / "s1" / "groups").exists()


# -- groups the repository cannot read ----------------------------------------


def _saved_scan(tmp_path, n_groups=3):
    points = np.random.default_rng(0).normal(size=(60, 3))
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    for k in range(n_groups):
        m.add_group(np.arange(10 * k, 10 * k + 10))
    m.save()
    return points, tmp_path / "scans" / "s1" / "groups"


def _snapshot(gdir):
    return {p.name: p.read_bytes() for p in sorted(gdir.iterdir())}


def _file(gdir, gid, key="indices_file"):
    """The file group ``gid``'s json names under ``key``."""
    import json

    return gdir / read_project_json(gdir / f"group_{gid:03d}.json")[key]


def test_unreadable_group_survives_saving_the_scan(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    _file(gdir, 1).unlink()  # lost
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    assert m.doc().ids == (0, 2)
    assert set(m.doc().unreadable) == {1} and "indices" in m.doc().unreadable[1]
    assert [s.id for s in m.summaries("s1")] == [0, 2]  # previews agree with load

    m.update_group(0, name="edited")
    m.save()
    assert (gdir / "group_001.json").exists() and _file(gdir, 1, "ply_file").exists()

    assert m.add_group(np.arange(5)) == 3  # the unreadable id is not reused
    m.delete_groups([2])
    m.save()
    assert not list(gdir.glob("group_002*"))
    assert (gdir / "group_001.json").exists()


def test_corrupt_group_json_does_not_hide_the_other_groups(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    (gdir / "group_007.json").write_text("{ not json", encoding="utf-8")
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1, 2)
    assert set(m.doc().unreadable) == {7}
    m.update_group(1, name="x")
    m.save()
    assert (gdir / "group_007.json").read_text(encoding="utf-8") == "{ not json"


def test_save_deletes_only_groups_deleted_in_the_session():
    calls = []

    class Recording(InMemoryRepository):
        def save(self, phase, sid, groups, *, delete=()):
            calls.append(sorted(delete))
            super().save(phase, sid, groups, delete=delete)

    m = ProjectModel(Recording({(PHASE_REGISTER, "a"): (_g(0), _g(1), _g(2))}))
    m.open_scan("a")
    m.delete_groups([1])
    new = m.add_group(np.arange(3))
    m.delete_groups([new])  # never on disk: nothing to delete
    m.save()
    m.delete_groups([2])
    m.save()
    assert calls == [[1], [2]]


def test_failed_save_leaves_the_files_as_they_were(tmp_path, monkeypatch):
    points, gdir = _saved_scan(tmp_path)
    before = _snapshot(gdir)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    for gid in (0, 1, 2):
        m.update_group(gid, indices=np.arange(gid, gid + 20))
    m.delete_groups([2])

    import cloudet.data.group_storage as store

    real = store.write_ply_xyz
    n = {"calls": 0}

    def flaky(path, pts, *a, **k):
        n["calls"] += 1
        if n["calls"] == 2:
            raise OSError("disk full")
        return real(path, pts, *a, **k)

    monkeypatch.setattr(store, "write_ply_xyz", flaky)
    with pytest.raises(OSError):
        m.save()
    assert _snapshot(gdir) == before
    assert not [p for p in gdir.parent.rglob("*") if "staging" in p.name or p.suffix == ".tmp"]
    assert m.is_dirty()


# -- one command at a time ------------------------------------------------------


def test_command_issued_while_saving_is_refused():
    """A click handled while save reads the cloud must not run a nested command."""
    refused = []

    class Slow(InMemoryRepository):
        def save(self, phase, sid, groups, *, delete=()):
            try:  # what an event loop pumped here would do
                m.update_group(0, name="clicked meanwhile", sid="a")
            except RuntimeError as e:
                refused.append(str(e))
            super().save(phase, sid, groups, delete=delete)

    m = ProjectModel(Slow({(PHASE_REGISTER, "a"): (_g(0),), (PHASE_REGISTER, "b"): (_g(0),)}))
    m.open_scan("a")
    m.update_group(0, name="edited")
    m.open_scan("b")
    assert m.save("a") is True
    assert refused and "another command" in refused[0]
    assert m.group(0, sid="a").name == "edited" and not m.is_dirty("a")


def test_command_issued_while_loading_is_refused():
    class Reentrant(InMemoryRepository):
        def load(self, phase, sid):
            if sid == "b":
                with pytest.raises(RuntimeError, match="another command"):
                    m.add_group(np.arange(3), sid="a")
            return super().load(phase, sid)

    m = ProjectModel(Reentrant({(PHASE_REGISTER, "a"): (_g(0),), (PHASE_REGISTER, "b"): ()}))
    m.open_scan("a")
    m.open_scan("b")
    assert m.doc("a").ids == (0,)


def test_transaction_still_nests_commands():
    m, _ = _model(a=[_g(0)])
    m.open_scan("a")
    with m.transaction():
        m.update_group(0, name="x")
        gid = m.add_group(np.arange(4))
        m.select(gid)
    assert [g.name for g in m.groups()] == ["x", f"G{gid}"]


# -- review 2: partial groups, foreign files, odd corruption, commit failures ---


def test_group_with_an_entity_that_cannot_be_read_is_kept_whole(tmp_path):
    import json

    points, gdir = _saved_scan(tmp_path, n_groups=2)
    doc = read_project_json(gdir / "group_000.json")
    doc["fit"] = {"planes": [{"axis": "invalid format"}]}
    (gdir / "group_000.json").write_text(json.dumps(doc), encoding="utf-8")
    before = _snapshot(gdir)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (1,)
    assert "planes" in m.doc().unreadable[0]
    m.update_group(1, name="renamed")
    m.save()
    after = _snapshot(gdir)
    assert {k: v for k, v in after.items() if k.startswith("group_000")} == {
        k: v for k, v in before.items() if k.startswith("group_000")
    }


def test_saving_rewrites_only_the_groups_that_changed(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    before = _snapshot(gdir)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(1, name="renamed")
    m.save()
    after = _snapshot(gdir)
    for name, data in before.items():
        if not name.startswith("group_001"):
            assert after[name] == data, name
    assert after["group_001.json"] != before["group_001.json"]


def test_files_cloudet_does_not_own_survive_saving(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    foreign = {"group_000.json.bak": b"backup", "group_001_notes.txt": b"notes", "README": b"x"}
    for name, data in foreign.items():
        (gdir / name).write_bytes(data)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(0, name="edited")
    m.delete_groups([1])
    m.save()
    for name, data in foreign.items():
        assert (gdir / name).read_bytes() == data, name
    assert not (gdir / "group_001.json").exists()


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda gdir: (gdir / "group_000.json").write_text("[]", encoding="utf-8"),
        lambda gdir: (gdir / "group_000.json").write_text('{"group_id": "zero"}', encoding="utf-8"),
        lambda gdir: _file(gdir, 0).write_bytes(b""),
        lambda gdir: _file(gdir, 0).write_bytes(b"\x93NUMPY garbage"),
    ],
    ids=["json-list", "json-bad-id", "indices-empty", "indices-garbage"],
)
def test_any_broken_group_is_unreadable_not_fatal(tmp_path, corrupt):
    points, gdir = _saved_scan(tmp_path)
    corrupt(gdir)
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points)
    m = ProjectModel(repo)
    m.open_scan("s1")
    assert m.doc().ids == (1, 2) and set(m.doc().unreadable) == {0}
    assert [s.id for s in repo.peek(PHASE_REGISTER, "s1")] == [1, 2]


def test_save_interrupted_between_the_two_renames_is_recovered_on_read(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    before = _snapshot(gdir)
    gdir.rename(gdir.parent / ".groups-old")  # what a crash between the renames leaves
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1, 2)
    assert _snapshot(gdir) == before


def test_unreadable_highest_id_is_not_reused(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    lost = _file(gdir, 2)
    lost.unlink()
    g2 = {p.name: p.read_bytes() for p in gdir.glob("group_002*")}
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (0, 1)
    assert m.add_group(np.arange(5)) == 3
    m.save()
    assert {p.name: p.read_bytes() for p in gdir.glob("group_002*")} == g2  # G2 untouched, still unreadable
    assert (gdir / "group_003.json").exists()


def test_scandoc_refuses_ids_of_unreadable_groups():
    with pytest.raises(ValueError, match="unreadable"):
        ScanDoc.make([_g(1)], disk={}, unreadable={1: "broken"})


def test_every_reader_agrees_on_which_groups_exist(tmp_path, caplog):
    """Registration and markers skip the groups the GUI cannot read (no crash on a bad one).

    A group written without point indices is readable everywhere but not
    editable in the GUI, which keeps it untouched.
    """
    import json

    from cloudet.data.store import load_group_docs
    from support import load_phase_docs

    points, gdir = _saved_scan(tmp_path)
    (gdir / "group_000.json").write_text("[]", encoding="utf-8")
    doc = read_project_json(gdir / "group_001.json")
    doc["fit"] = {"circles": [{"broken": True}]}
    (gdir / "group_001.json").write_text(json.dumps(doc), encoding="utf-8")
    doc2 = read_project_json(gdir / "group_002.json")
    (gdir / doc2["indices_file"]).unlink()  # written without point indices
    doc2["indices_file"] = None
    (gdir / "group_002.json").write_text(json.dumps(doc2), encoding="utf-8")
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == () and set(m.doc().unreadable) == {0, 1, 2}
    assert "not editable" in m.doc().unreadable[2]
    assert [d["group_id"] for d in load_phase_docs(tmp_path, "s1", PHASE_REGISTER)] == [2]
    assert [d["group_id"] for d in load_group_docs(tmp_path / "scans" / "s1")] == [2]
    assert "group 0" in caplog.text and "group 1" in caplog.text


def test_inlier_positions_match_the_reference_lookup(tmp_path):
    """load_group_fit maps saved inliers to group positions exactly as the dict lookup did."""
    from cloudet.data.store import load_group_fit
    from support import save_group

    rng = np.random.default_rng(4)

    def reference(gidx, src):
        lookup = {int(v): i for i, v in enumerate(gidx)}
        local = np.array([lookup[int(s)] for s in src if int(s) in lookup], dtype=np.int64)
        return local if len(local) == len(src) else None

    cases = [
        rng.permutation(5000)[:3000],  # unsorted, unique
        np.sort(rng.choice(10**7, 4000, replace=False)),  # sorted, sparse
        np.concatenate([np.arange(100), np.arange(50, 80)]),  # repeated values
    ]
    for k, gidx in enumerate(cases):
        d = tmp_path / f"p{k}"
        inl_ok = rng.choice(gidx, size=min(500, len(gidx)), replace=False)
        fit = {"planes": [{"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.0,
                           "inlier_source": inl_ok}]}
        save_group(d, 0, "g", np.zeros((len(gidx), 3)), gidx, None, None, fit_summary=fit)
        got = load_group_fit(d, 0, gidx)["planes"][0]
        want = reference(gidx, got["inlier_source"])
        assert want is not None and np.array_equal(got["inlier_local"], want)
        # an inlier outside the group: no local positions, as before
        bad = np.concatenate([got["inlier_source"], [int(gidx.max()) + 7]])
        with open(d / "groups" / "group_000_s1_p0_indices.npy", "wb") as f:
            np.save(f, bad)
        got = load_group_fit(d, 0, gidx)["planes"][0]
        assert reference(gidx, bad) is None and "inlier_local" not in got


# -- re-review: lossy layouts, untouched files, foreign names, manifest -------


def _set_fit(gdir, gid, fit):
    import json

    p = gdir / f"group_{gid:03d}.json"
    doc = read_project_json(p)
    doc["fit"] = fit
    p.write_text(json.dumps(doc), encoding="utf-8")


def test_older_flat_fit_is_not_editable_and_survives_saving(tmp_path):
    from support import load_phase_docs

    points, gdir = _saved_scan(tmp_path, n_groups=2)
    _set_fit(gdir, 0, {"normal": [0, 0, 1], "d": 0.5, "status": "ok"})  # what registration still reads
    before = (gdir / "group_000.json").read_bytes()
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    assert m.doc().ids == (1,) and "not editable" in m.doc().unreadable[0]
    m.update_group(1, name="renamed")
    m.save()
    assert (gdir / "group_000.json").read_bytes() == before
    assert 0 in [d["group_id"] for d in load_phase_docs(tmp_path, "s1", PHASE_REGISTER)]


def test_unchanged_groups_keep_their_files(tmp_path):
    """Saving rewrites only changed groups: the others keep the very same files (inodes)."""
    points, gdir = _saved_scan(tmp_path)
    inodes = {p.name: p.stat().st_ino for p in gdir.iterdir() if not p.name.startswith("group_001")}
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(1, name="renamed")
    m.save()
    assert {n: (gdir / n).stat().st_ino for n in inodes} == inodes


def test_files_near_cloudet_names_survive_saving_a_fitted_group(tmp_path):
    points, gdir = _saved_scan(tmp_path, n_groups=2)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")
    m.update_group(1, fit=_fit(1))
    m.save()
    keep = {"group_001_p0_backup_indices.npy": b"mine", "group_00.json": (gdir / "group_000.json").read_bytes(),
            "group_01.json": b"{}"}
    for name, data in keep.items():
        (gdir / name).write_bytes(data)
    m = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda sid: points))
    m.open_scan("s1")  # group_00.json is not a second group 0
    assert m.doc().ids == (0, 1)
    m.update_group(1, name="renamed")
    m.delete_groups([0])
    m.save()
    for name, data in keep.items():
        assert (gdir / name).read_bytes() == data, name


def test_save_reads_the_source_before_touching_groups(tmp_path):
    points, gdir = _saved_scan(tmp_path)
    before = _snapshot(gdir)

    def moved(sid):
        raise FileNotFoundError("the PLY was moved")

    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points, source_for=moved,
                               detection_for=lambda: None)
    m = ProjectModel(repo)
    m.open_scan("s1")
    m.delete_groups([2])
    with pytest.raises(FileNotFoundError):
        m.save()
    assert _snapshot(gdir) == before and m.is_dirty()


def test_manifest_failure_after_the_swap_does_not_fail_the_save(tmp_path, monkeypatch, caplog):
    import cloudet.mark.group_repository as repository
    from cloudet.core.picking import PickParams
    from cloudet.data.store import SourceInfo

    points, gdir = _saved_scan(tmp_path)
    repo = DiskGroupRepository(tmp_path, points_for=lambda sid: points,
                               source_for=lambda sid: SourceInfo(path="x.ply", n_points=len(points)),
                               detection_for=PickParams)

    def broken(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr(repository, "save_manifest", broken)
    m = ProjectModel(repo)
    m.open_scan("s1")
    m.delete_groups([2])
    assert m.save() is True and not m.is_dirty()
    assert not (gdir / "group_002.json").exists()
    assert "manifest.json could not be written" in caplog.text


def test_marker_table_reports_groups_it_cannot_read(tmp_path):
    from cloudet.mark.sticker_table import sticker_table

    points, gdir = _saved_scan(tmp_path)
    (gdir / "group_001.json").write_text("[]", encoding="utf-8")
    _rows, merged = sticker_table(tmp_path, ["s1"])
    # said, and the scan's stickers in markers.json kept as they are (a group not read removes nothing)
    assert any("s1: group 1 cannot be read" in w and "kept as they are" in w for w in merged.warnings), merged.warnings


def test_open_ignores_saved_cylinder_without_rewriting_group(tmp_path):
    points, folder = _saved_scan(tmp_path, n_groups=1)
    path = folder / "group_000.json"
    record = read_project_json(path)
    record["fit"] = {"cylinders": [{"axis": "old format"}]}
    path.write_text(json.dumps(record), encoding="utf-8")
    before = _snapshot(folder)

    model = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")

    assert model.doc().ids == (0,)
    assert "cylinders" not in (model.doc().group(0).fit or {})
    assert _snapshot(folder) == before


def test_saving_another_group_keeps_saved_cylinder_indices(tmp_path):
    points, folder = _saved_scan(tmp_path, n_groups=2)
    record_path = folder / "group_000.json"
    record = read_project_json(record_path)
    attachment = folder / record["indices_file"].replace("_indices.npy", "_cyl0_indices.npy")
    np.save(attachment, np.array([0, 2, 4]))
    record["fit"] = {"cylinders": [{"cylinder_index": 0, "inlier_indices_file": attachment.name}]}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    original = record_path.read_bytes(), attachment.read_bytes()
    model = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")

    model.update_group(1, name="renamed")
    model.save()

    assert (record_path.read_bytes(), attachment.read_bytes()) == original


def test_saving_the_group_retires_its_cylinder(tmp_path):
    points, folder = _saved_scan(tmp_path, n_groups=1)
    record_path = folder / "group_000.json"
    record = read_project_json(record_path)
    attachment = folder / record["indices_file"].replace("_indices.npy", "_cyl0_indices.npy")
    np.save(attachment, np.array([0, 2, 4]))
    record["fit"] = {"cylinders": [{"cylinder_index": 0, "inlier_indices_file": attachment.name}]}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    model = ProjectModel(DiskGroupRepository(tmp_path, points_for=lambda scan: points))
    model.open_scan("s1")

    model.update_group(0, name="renamed")
    model.save()

    saved = read_project_json(record_path)
    assert saved["name"] == "renamed"
    assert "cylinders" not in (saved["fit"] or {})
    assert not attachment.exists()
