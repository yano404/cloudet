from __future__ import annotations

import random
import numpy as np
import pytest
from cloudet.mark.plane_model import ProjectModel, fingerprint
from tests.support.project_records import InMemoryRepository
from tests.support.mark_model_testbed import fit_record, plane_region, plane_model


@pytest.fixture
def saved_edit():
    model, repository = plane_model(a=[plane_region(0)])
    model.open_scan("a")
    model.update_plane(0, name="x")
    assert model.save() is True
    return model, repository


def test_save_records_the_edited_group(saved_edit):
    _, repository = saved_edit
    assert [group.name for group in repository.data["a"]] == ["x"]


def test_saving_again_has_no_pending_edits(saved_edit):
    model, _ = saved_edit
    assert not model.is_dirty()
    assert model.save() is False


def test_save_failure_leaves_state_dirty():
    class Failing(InMemoryRepository):
        def save(self, sid, groups, *, delete=()):
            raise OSError("disk full")

    m = ProjectModel(Failing({"a": (plane_region(0),)}))
    m.open_scan("a")
    m.update_plane(0, name="x")
    with pytest.raises(OSError):
        m.save()
    assert m.is_dirty() and m.plane(0).name == "x"


def test_signals_once_after_commit():
    """One notification per command after commit."""
    m, _ = plane_model(a=[plane_region(0)])
    seen = []
    m.subscribe(lambda c: seen.append((c, m.planes())))
    m.open_scan("a")
    m.add_plane(np.arange(2))
    assert len(seen) == 2
    change, groups_at_notify = seen[-1]
    assert change.kinds == {"planes"} and change.sids == {"a"}
    assert len(groups_at_notify) == 2  # state already committed


def test_command_from_notification_raises():
    m, _ = plane_model(a=[plane_region(0)])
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
    m, _ = plane_model(a=[plane_region(0)])
    m.open_scan("a")
    seen = []
    m.subscribe(seen.append)
    with pytest.raises(KeyError):
        m.delete_planes([7])
    assert seen == []


@pytest.fixture
def transaction_model():
    model, _ = plane_model(a=[plane_region(0), plane_region(1)])
    model.open_scan("a")
    return model


def test_a_transaction_publishes_one_change(transaction_model):
    model = transaction_model
    changes = []
    model.subscribe(changes.append)
    with model.transaction():
        merged = model.add_plane(np.arange(6))
        model.delete_planes([0, 1])
    assert len(changes) == 1
    assert model.doc().ids == (merged,)


def test_failed_transaction_rolls_back(transaction_model):
    """A failed transaction rolls back without publishing."""
    model = transaction_model
    changes = []
    model.subscribe(changes.append)
    before = model.doc()
    with pytest.raises(KeyError):
        with model.transaction():
            model.add_plane(np.arange(2))
            model.delete_planes([99])
    assert model.doc() is before
    assert not changes


def test_pending_transaction_cannot_be_saved(transaction_model):
    with pytest.raises(RuntimeError):
        with transaction_model.transaction():
            transaction_model.save()


def _check_invariants(m: ProjectModel, repo: InMemoryRepository) -> None:
    if m.open_sid is not None:
        assert m.doc() is not None
    for sid in "abc":
        d = m.doc(sid)
        if d is None:
            continue
        ids = d.ids
        assert len(set(ids)) == len(ids)
        assert all(i < d.next_plane_id for i in ids)
        assert (d.view.active_plane_id is None) == (not ids)
        assert d.view.active_plane_id is None or d.view.active_plane_id in ids
        assert d.view.hidden <= set(ids)
        if d.view.active_plane_id is not None:
            g = d.plane(d.view.active_plane_id)
            if g.entities("circle"):
                assert g.entity("circle", d.view.circle_index) is not None
            if d.view.focus == "circle":
                assert g.entities("circle")
        assert d.dirty == (fingerprint(d.planes) != d.disk_fp)
        if not d.dirty:
            assert fingerprint(repo.data.get(sid, ())) == d.disk_fp


def _queries(m: ProjectModel) -> tuple:
    return (
        m.open_sid, tuple(m.dirty_sids()), m.view().active_plane_id,
        tuple((sid, tuple((x.id, x.name, x.n_points) for x in m.summaries(sid))) for sid in "abc"),
        tuple(m.is_dirty(sid) for sid in "abc"),
    )


@pytest.mark.parametrize("seed", range(40))
def test_random_sequences_keep_invariants(seed):
    rng = random.Random(seed)
    repo = InMemoryRepository({
        sid: tuple(plane_region(i, fit=fit_record(rng.randint(0, 2), rng.randint(0, 2))) for i in range(rng.randint(0, 3)))
        for sid in "abc"
    })
    m = ProjectModel(repo)
    m.open_scan("a")

    def any_gid():
        ids = m.doc().ids
        return rng.choice(ids) if ids else None

    for _ in range(80):
        snapshot = tuple(m.doc(scan) for scan in "abc")
        q1 = _queries(m)
        assert _queries(m) == q1  # queries are pure
        assert tuple(m.doc(scan) for scan in "abc") == snapshot

        op = rng.choice(["open", "add", "rename", "fit", "delete", "active", "focus",
                         "hide", "save", "save_all", "discard", "merge"])
        gid = any_gid()
        if op == "open":
            m.open_scan(rng.choice("abc"))
        elif op == "add":
            m.add_plane(np.arange(rng.randint(1, 5)), fit=fit_record(rng.randint(0, 2)))
        elif op == "rename" and gid is not None:
            m.update_plane(gid, name=rng.choice(["x", "y", f"p{gid}"]))
        elif op == "fit" and gid is not None:
            m.update_plane(gid, fit=fit_record(rng.randint(0, 3), rng.randint(0, 2)))
        elif op == "delete" and gid is not None:
            m.delete_planes([gid])
        elif op == "active" and gid is not None:
            m.set_active(gid)
        elif op == "focus" and gid is not None:
            kind = rng.choice(["plane", "circle"])
            idx = [int(e[f"{kind}_index"]) for e in m.plane(gid).entities(kind)] if kind == "circle" else []
            if kind == "plane":
                m.select(gid)
            elif idx:
                m.select(gid, kind, rng.choice(idx))
        elif op == "hide" and gid is not None:
            m.set_hidden([gid], rng.random() < 0.5)
        elif op == "save":
            m.save()
        elif op == "save_all":
            for scan in m.dirty_sids():
                m.save(scan)
        elif op == "discard":
            m.discard(rng.choice("abc"))
        elif op == "merge" and len(m.doc().ids) >= 2:
            a, b = m.doc().ids[:2]
            with m.transaction():
                idx = np.union1d(m.plane(a).indices, m.plane(b).indices)
                m.delete_planes([a, b])
                m.add_plane(idx)

        _check_invariants(m, repo)


def test_rejects_commands_during_save():
    """A click handled while save reads the cloud must not run a nested command.

    Command issued while saving is refused.
    """
    refused = []

    class Slow(InMemoryRepository):
        def save(self, sid, groups, *, delete=()):
            try:  # what an event loop pumped here would do
                m.update_plane(0, name="clicked meanwhile", sid="a")
            except RuntimeError as e:
                refused.append(str(e))
            super().save(sid, groups, delete=delete)

    m = ProjectModel(Slow({"a": (plane_region(0),), "b": (plane_region(0),)}))
    m.open_scan("a")
    m.update_plane(0, name="edited")
    m.open_scan("b")
    assert m.save("a") is True
    assert refused and "another command" in refused[0]
    assert m.plane(0, sid="a").name == "edited" and not m.is_dirty("a")


def test_rejects_commands_during_load():
    """Command issued while loading is refused."""
    class Reentrant(InMemoryRepository):
        def load(self, sid):
            if sid == "b":
                with pytest.raises(RuntimeError, match="another command"):
                    m.add_plane(np.arange(3), sid="a")
            return super().load(sid)

    m = ProjectModel(Reentrant({"a": (plane_region(0),), "b": ()}))
    m.open_scan("a")
    m.open_scan("b")
    assert m.doc("a").ids == (0,)


def test_transaction_still_nests_commands():
    m, _ = plane_model(a=[plane_region(0)])
    m.open_scan("a")
    with m.transaction():
        m.update_plane(0, name="x")
        gid = m.add_plane(np.arange(4))
        m.select(gid)
    assert [g.name for g in m.planes()] == ["x", f"p{gid}"]
