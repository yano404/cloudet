from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.data.registration_files import transforms_path
from support import read_project_json
from overlap_testbed import OVERLAP_SETTINGS, saved_adjustment_ids, unadjusted_copy, project_with_stickers, project


def test_adjust_keeps_the_one_before_and_restore_swaps_them(project, tmp_path):
    from dataclasses import replace

    from cloudet.register.results import previous_dir, restore_previous

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    first, prev = saved_adjustment_ids(root)
    assert prev is None
    adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False))
    second, prev = saved_adjustment_ids(root)
    assert prev == first and second != first
    assert (previous_dir(root) / "covariance.npz").is_file()
    doc = restore_previous(root)
    assert doc["adjustment_id"] == first and saved_adjustment_ids(root) == (first, second)
    assert load_registration(root)["used_observations"]["edges"] is True
    import numpy as np  # the covariance in use is the restored one's
    with np.load(root / "registration" / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == first
    restore_previous(root)
    assert saved_adjustment_ids(root) == (second, first)
    reg = root / "registration"
    assert sorted(p.name for p in reg.iterdir() if p.name.startswith("previous")) == ["previous"]


def test_a_keep_or_restore_cut_short_is_finished_or_undone(project, tmp_path):
    import shutil
    from dataclasses import replace

    from cloudet.register import results as r

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    first, _ = saved_adjustment_ids(root)
    reg = root / "registration"
    # 1. cut after the new covariance was written, before transforms.json: the one in use is put back whole
    other = adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False), save=False)
    assert r._stage_current(root)
    np.savez(reg / "covariance.npz", covariance=np.zeros((1, 1)), adjustment_id=np.array("mixed"))
    r.recover_previous(root)
    with np.load(reg / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == first
    assert not (reg / "previous.new").exists() and saved_adjustment_ids(root) == (first, None)
    # 2. cut after the new one was written, before previous.new/ replaced previous/: finished
    assert r._stage_current(root)
    r.save_registration(root, other)
    second, _ = saved_adjustment_ids(root)
    r.recover_previous(root)
    assert saved_adjustment_ids(root) == (second, first)
    # 3. cut between the two renames of the commit: previous.old/ is put back
    os.rename(reg / "previous", reg / "previous.old")
    r.recover_previous(root)
    assert saved_adjustment_ids(root) == (second, first)
    # 4. staging cut short (no complete.json): dropped, nothing else touched
    (reg / "previous.new").mkdir()
    shutil.copyfile(reg / "transforms.json", reg / "previous.new" / "transforms.json")
    r.recover_previous(root)
    assert not (reg / "previous.new").exists() and saved_adjustment_ids(root) == (second, first)


def _set_ids(reg):
    """(transforms id, {covariance file: id}) of the set in ``reg``."""
    import json as _json

    t = read_project_json(reg / "transforms.json").get("adjustment_id")
    cov = {}
    for name in ("covariance.npz", "covariance_perfect_photogrammetry.npz"):
        if (reg / name).is_file():
            with np.load(reg / name) as z:
                cov[name] = str(z["adjustment_id"])
    return t, cov


class _Faults:
    """Counts the file operations of results.py (saving, the previous adjustment) and raises at the n-th (0: never)."""

    def __init__(self, monkeypatch, at=0):
        import types

        from cloudet.register import results as r

        self.n, self.at = 0, at
        for mod_name, names in (("os", ("rename",)), ("shutil", ("rmtree",))):
            real = getattr(r, mod_name)
            proxy = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
            for k in names:
                setattr(proxy, k, self._wrap(getattr(real, k)))
            monkeypatch.setattr(r, mod_name, proxy)

    def before_publish(self, _source, _destination):
        self._count()

    def _count(self):
        self.n += 1
        if self.n == self.at:
            raise OSError(f"cut at operation {self.at}")

    def _wrap(self, fn):
        def run(*a, **k):
            self._count()
            return fn(*a, **k)
        return run


@pytest.mark.parametrize("undo", [True, False])
@pytest.mark.parametrize("what", ["adjust", "restore"])
def test_every_cut_point_of_adjust_and_restore_leaves_whole_sets(project, tmp_path, monkeypatch, what, undo):
    """A failure (undone at once) or a crash (recovered later) at each file operation: the set in use and
    the previous one are each whole (one id across their files) and are the ones before or after."""
    import shutil
    from dataclasses import replace

    from cloudet.data.files import track_publications
    from cloudet.register import results as r

    base = unadjusted_copy(project_with_stickers(project, tmp_path / "base"))
    adjust_project(base, OVERLAP_SETTINGS)
    a, _ = saved_adjustment_ids(base)
    adjust_project(base, replace(OVERLAP_SETTINGS, use_edges=False))
    b, _ = saved_adjustment_ids(base)

    def step(root):
        if what == "adjust":
            adjust_project(root, replace(OVERLAP_SETTINGS, use_stickers=False))
        else:
            r.restore_previous(root)

    probe = tmp_path / "probe"
    shutil.copytree(base, probe)
    with monkeypatch.context() as m:
        faults = _Faults(m)
        with track_publications(faults.before_publish):
            step(probe)
        total = faults.n
    assert total >= 8
    after = saved_adjustment_ids(probe)
    for at in range(1, total + 1):
        root = tmp_path / f"cut{at}"
        shutil.copytree(base, root)
        with monkeypatch.context() as m:
            if not undo:
                m.setattr(r, "_undo", lambda root: None)
            faults = _Faults(m, at)
            with track_publications(faults.before_publish), pytest.raises(OSError):
                step(root)
        r.recover_previous(root)
        reg = root / "registration"
        cur, prev = saved_adjustment_ids(root)
        done = after if what == "restore" else (cur, b) if cur not in (a, b) else None  # a new id each run
        assert (cur, prev) in {(b, a), done}, (at, cur, prev)
        for d in (reg, reg / "previous"):
            t, cov = _set_ids(d)
            assert set(cov.values()) <= {t}, (at, d.name, t, cov)
        assert sorted(p.name for p in reg.iterdir() if p.name.startswith("previous")) == ["previous"], at
        assert not list(reg.glob("*.tmp")), at


def test_an_adjustment_without_an_id_is_kept_and_recovered_by_its_content(project, tmp_path, monkeypatch):
    """Adjustments saved before the id existed: a save cut after the new covariance is undone from the
    staged copy, told by transforms.json's content."""
    import json as _json

    from cloudet.register import results as r

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    reg = root / "registration"
    doc = read_project_json(reg / "transforms.json")
    doc.pop("adjustment_id")
    (reg / "transforms.json").write_text(_json.dumps(doc))
    cov_before = (reg / "covariance.npz").read_bytes()
    t_before = (reg / "transforms.json").read_bytes()
    from cloudet.data import records

    real = records.write_json_atomic
    monkeypatch.setattr(records, "write_json_atomic",
                        lambda path, *a, **k: (_ for _ in ()).throw(OSError("cut")) if Path(path).name == "transforms.json"
                        else real(path, *a, **k))
    monkeypatch.setattr(r, "_undo", lambda root: None)  # a crash: nothing undone now
    with pytest.raises(OSError):
        adjust_project(root, OVERLAP_SETTINGS)
    monkeypatch.undo()
    assert (reg / "covariance.npz").read_bytes() != cov_before  # the mix the crash left
    r.recover_previous(root)
    assert (reg / "covariance.npz").read_bytes() == cov_before and (reg / "transforms.json").read_bytes() == t_before


def test_a_damaged_copy_is_never_installed(project, tmp_path):
    """A staged copy whose files do not match its record (a power cut on exFAT) is dropped, the set in use
    untouched; a damaged previous one is not restored."""
    from cloudet.register import results as r

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    reg = root / "registration"
    t_before, cov_before = (reg / "transforms.json").read_bytes(), (reg / "covariance.npz").read_bytes()
    assert r._stage_current(root)
    (reg / "previous.new" / "transforms.json").write_bytes(b"")  # complete.json says otherwise
    r.recover_previous(root)
    assert not (reg / "previous.new").exists()
    assert (reg / "transforms.json").read_bytes() == t_before and (reg / "covariance.npz").read_bytes() == cov_before
    adjust_project(root, OVERLAP_SETTINGS)
    (reg / "previous" / "covariance.npz").write_bytes(b"PK")
    t_now = (reg / "transforms.json").read_bytes()
    with pytest.raises(ValueError, match="damaged"):
        r.restore_previous(root)
    assert (reg / "transforms.json").read_bytes() == t_now


def test_a_restored_adjustment_keeps_its_time(project, tmp_path):
    """The stale check compares transforms.json's time with the inputs': a restored one keeps its own."""
    import os
    from dataclasses import replace

    from cloudet.register import results as r

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    os.utime(root / "registration" / "transforms.json", ns=(t_first, t_first - 1_000_000_000))
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False))
    r.restore_previous(root)
    assert (root / "registration" / "transforms.json").stat().st_mtime_ns == t_first


def test_adjusting_again_without_an_edge_follows_the_adjustment_in_use(project, tmp_path):
    """estimate-delta's re-adjustment (an edge left out) uses what the adjustment in use used, not the
    settings of now: with the edges off there, dropping one changes nothing."""
    from dataclasses import replace

    from cloudet.register.surface_error import accepted_overlap_pairs, pose_without_overlap

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    used = adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False)).adjustment
    assert accepted_overlap_pairs(root, OVERLAP_SETTINGS) == set()  # none used, though the settings of now accept them
    pose = pose_without_overlap(root, OVERLAP_SETTINGS, frozenset(("a", "b")))
    np.testing.assert_allclose(pose.covariance, used.covariance, rtol=1e-6, atol=1e-15)
    with_edges = adjust_project(root, OVERLAP_SETTINGS).adjustment
    assert accepted_overlap_pairs(root, OVERLAP_SETTINGS) == {frozenset(p) for p in (("a", "b"), ("a", "c"), ("b", "c"))}
    pose = pose_without_overlap(root, OVERLAP_SETTINGS, frozenset(("a", "b")))
    assert not np.allclose(pose.covariance, with_edges.covariance)


def test_a_transforms_json_that_cannot_be_read_is_not_taken_as_no_adjustment(project, tmp_path):
    from cloudet.register.adjustment_inputs import edge_exclusions_in_use

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    assert edge_exclusions_in_use(root) is None  # no adjustment: the record applies
    transforms_path(root).parent.mkdir(parents=True, exist_ok=True)
    transforms_path(root).write_text("{ not json")
    with pytest.raises(ValueError):
        edge_exclusions_in_use(root)


def test_switching_preserves_checks_from_older_projects(tmp_path):
    from cloudet.data.formats import CHECK, TRANSFORMS, store_payload
    from cloudet.data.registration_files import covariance_path
    from cloudet.register.loo import load_leave_one_out
    from cloudet.register.results import restore_previous, use_kept

    for name, identity in (("", "earlier"), ("kept", "later")):
        store_payload(transforms_path(tmp_path, name), TRANSFORMS,
                      {"adjustment_id": identity, "transforms": {}}, root=tmp_path)
        np.savez(covariance_path(tmp_path, name), adjustment_id=identity)
        suffix = f"_{name}" if name else ""
        path = tmp_path / "registration" / f"leave_one_out{suffix}.json"
        store_payload(path, CHECK,
                      {"version": 1, "adjustment_id": identity}, root=tmp_path)
    selected = use_kept(tmp_path, "kept")
    assert load_leave_one_out(tmp_path, selected)["adjustment_id"] == "later"
    restored = restore_previous(tmp_path)
    assert load_leave_one_out(tmp_path, restored)["adjustment_id"] == "earlier"
    assert (tmp_path / "registration" / "leave_one_out.json").is_file()
    assert (tmp_path / "registration" / "leave_one_out_kept.json").is_file()
