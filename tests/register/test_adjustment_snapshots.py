from __future__ import annotations

import os
import shutil
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.cli.registration import build_register_parser, run_register
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data import records
from cloudet.data.files import InterruptedProjectUpdate, track_publications
from cloudet.data.formats import CHECK, TRANSFORMS, store_payload
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.registration_files import (
    covariance_path,
    load_registration,
    pending_previous,
    perfect_photogrammetry_path,
    previous_dir,
    transforms_path,
)
from cloudet.migrate.project_formats import migrate_project
from cloudet.register import results as register_results
from cloudet.register.adjustment_inputs import edge_exclusions_in_use
from cloudet.register.loo import load_leave_one_out
from cloudet.register.results import (
    adjust_project,
    recover_registration_on_open,
    restore_previous,
    use_kept,
)
from cloudet.register.surface_error import accepted_overlap_pairs, pose_without_overlap

from tests.support.overlap_testbed import (
    OVERLAP_SETTINGS,
    project,
    project_with_stickers,
    saved_adjustment_ids,
    unadjusted_copy,
)
from tests.support.project_records import read_project_json, write_project_record
from tests.support.survey_testbed import fixed_adjustment


@pytest.fixture
def unadjusted_project(project, tmp_path):
    return unadjusted_copy(project_with_stickers(project, tmp_path))


@pytest.fixture
def first_adjustment(unadjusted_project):
    root = unadjusted_project
    adjust_project(root, OVERLAP_SETTINGS)
    first, previous = saved_adjustment_ids(root)
    return root, first, previous


def _stop_first_save(root):
    writer = """
from pathlib import Path
import os
import sys
from cloudet.data.files import track_publications
from cloudet.data.registration_files import transforms_path
from cloudet.register.results import adjust_project
from tests.support.overlap_testbed import OVERLAP_SETTINGS

root = Path(sys.argv[1])

def stop_before_transforms(_source, target):
    if target == transforms_path(root):
        os._exit(23)

with track_publications(stop_before_transforms):
    adjust_project(root, OVERLAP_SETTINGS)
"""
    stopped = subprocess.run([sys.executable, "-B", "-c", writer, str(root)], check=False)
    assert stopped.returncode == 23


@pytest.mark.parametrize("interruption", [None, "empty", "orphaned attachment"])
def test_first_save_leaves_a_complete_pose(unadjusted_project, interruption):
    """A first publication works even after interrupted publication and recovery."""
    root = unadjusted_project
    optional = perfect_photogrammetry_path(root)
    prior_attachment = b"earlier covariance" if interruption == "orphaned attachment" else None
    if prior_attachment is not None:
        optional.write_bytes(prior_attachment)
    if interruption is not None:
        _stop_first_save(root)
        assert covariance_path(root).is_file()
        with pytest.raises(InterruptedProjectUpdate):
            recover_registration_on_open(root, editable=False)
        recover_registration_on_open(root, editable=True)
        assert not transforms_path(root).exists()
        assert not covariance_path(root).exists()
        assert (optional.read_bytes() if optional.exists() else None) == prior_attachment

    adjust_project(root, OVERLAP_SETTINGS)

    assert len(read_pose_snapshot(root).registration["transforms"]) == 3
    assert not previous_dir(root).exists()


@pytest.fixture
def two_adjustments(first_adjustment):
    root, first, _ = first_adjustment
    adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False))
    second, _ = saved_adjustment_ids(root)
    return root, first, second


def test_second_keeps_first(two_adjustments):
    """Saving a second adjustment keeps the first one."""
    root, first, second = two_adjustments
    assert first != second
    assert saved_adjustment_ids(root) == (second, first)
    assert (previous_dir(root) / "covariance.npz").is_file()


def test_restore_recovers_transforms(two_adjustments):
    """Restoring uses the first adjustments transforms."""
    root, first, second = two_adjustments
    document = restore_previous(root)
    assert document["adjustment_id"] == first
    assert saved_adjustment_ids(root) == (first, second)
    assert load_registration(root)["used_observations"]["edges"] is True


def test_restore_recovers_covariance(two_adjustments):
    """Restoring uses the first adjustments covariance."""
    root, first, _ = two_adjustments
    restore_previous(root)
    with np.load(root / "registration" / "covariance.npz") as covariance:
        assert str(covariance["adjustment_id"]) == first


@pytest.mark.parametrize("fail_recovery", [False, True], ids=["one-failure", "two-failures"])
@pytest.mark.parametrize("via_cli", [False, True], ids=["api", "cli"])
def test_restore_reports_a_failed_recovery_separately(tmp_path, capsys, fail_recovery, via_cli):
    root = tmp_path
    fixed_adjustment(root, "earlier")
    fixed_adjustment(root, "in-use", name="s0001", height=1.)
    use_kept(root, "s0001")
    transform, covariance = transforms_path(root), covariance_path(root)
    before = transform.read_bytes(), covariance.read_bytes()
    replaced = (previous_dir(root) / covariance.name).read_bytes()
    primary = OSError("replacement stopped")
    cause = RuntimeError("original replacement cause")
    recovery = PermissionError("rollback write blocked")
    failures = []

    def before_publish(_source, target):
        if target == transform and not failures:
            failures.append(primary)
            raise primary from cause
        if target == covariance and fail_recovery and failures == [primary]:
            failures.append(recovery)
            raise recovery

    with track_publications(before_publish):
        if via_cli:
            args = build_register_parser().parse_args([str(root), "--restore-previous"])
            assert run_register(args) == 1
            captured = capsys.readouterr()
            assert not captured.out
            expected = ["error: replacement stopped"]
            if fail_recovery:
                expected += ["error: immediate recovery also failed: rollback write blocked",
                             "Open the project for editing to recover the interrupted restoration."]
            assert captured.err.splitlines() == expected
        else:
            with pytest.raises(OSError) as caught:
                restore_previous(root)
            assert caught.value is primary
            assert caught.value.__cause__ is cause
            assert any(entry.name == "before_publish" for entry in caught.traceback)
            assert getattr(caught.value, "restore_recovery_error", None) is (recovery if fail_recovery else None)

    assert failures == ([primary, recovery] if fail_recovery else [primary])
    if fail_recovery:
        assert pending_previous(root)
        assert (transform.read_bytes(), covariance.read_bytes()) == (before[0], replaced)
        with pytest.raises(CalculationRefused, match="different adjustments"):
            read_pose_snapshot(root)
        with pytest.raises(InterruptedProjectUpdate, match="Open the project for editing to recover it"):
            recover_registration_on_open(root, editable=False)
        assert pending_previous(root)
        assert (transform.read_bytes(), covariance.read_bytes()) == (before[0], replaced)
    else:
        assert (transform.read_bytes(), covariance.read_bytes()) == before
    recover_registration_on_open(root, editable=True)
    recover_registration_on_open(root, editable=False)
    assert not pending_previous(root)
    assert read_pose_snapshot(root).registration["adjustment_id"] == "in-use"
    assert (transform.read_bytes(), covariance.read_bytes()) == before


@pytest.mark.parametrize("control_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("during_recovery", [False, True], ids=["replacement", "recovery"])
def test_restore_propagates_control_exceptions(tmp_path, capsys, control_type, during_recovery):
    fixed_adjustment(tmp_path, "earlier")
    fixed_adjustment(tmp_path, "in-use", name="s0001", height=1.)
    use_kept(tmp_path, "s0001")
    transform, covariance = transforms_path(tmp_path), covariance_path(tmp_path)
    before = transform.read_bytes(), covariance.read_bytes()
    control = control_type(73)
    replacement_failure = OSError("replacement stopped")
    stopped = False
    undo_attempted = False

    def before_publish(_source, target):
        nonlocal stopped, undo_attempted
        if target == transform and not stopped:
            stopped = True
            if during_recovery:
                raise replacement_failure
            raise control
        if target == covariance and stopped:
            undo_attempted = True
            if during_recovery:
                raise control

    args = build_register_parser().parse_args([str(tmp_path), "--restore-previous"])
    with track_publications(before_publish), pytest.raises(control_type) as caught:
        run_register(args)
    assert undo_attempted and caught.value is control
    assert caught.value.__context__ is (replacement_failure if during_recovery else None)
    assert capsys.readouterr() == ("", "")
    assert pending_previous(tmp_path) is during_recovery
    recover_registration_on_open(tmp_path, editable=True)
    assert (transform.read_bytes(), covariance.read_bytes()) == before


@pytest.mark.parametrize("read_after_swap", [False, True], ids=["before-swap", "after-swap"])
def test_restore_does_not_report_rollback_when_no_recovery_was_attempted(tmp_path, monkeypatch, read_after_swap):
    fixed_adjustment(tmp_path, "earlier")
    fixed_adjustment(tmp_path, "in-use", name="s0001", height=1.)
    use_kept(tmp_path, "s0001")
    error = OSError("could not read the active adjustment")

    def refuse(_root):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(register_results, "load_registration" if read_after_swap else "recover_previous", refuse)
        with pytest.raises(OSError) as caught:
            restore_previous(tmp_path)
        assert caught.value is error
        assert not hasattr(caught.value, "restore_recovery_error")

    assert not pending_previous(tmp_path)
    expected_id = "earlier" if read_after_swap else "in-use"
    assert read_pose_snapshot(tmp_path).registration["adjustment_id"] == expected_id


def test_saved_adjustment_origins_survive_reading_switching_and_restore(unadjusted_project):
    root = unadjusted_project
    result = adjust_project(root, OVERLAP_SETTINGS, save=False)
    current = np.array([100000.00000050001, -1.000000499999, .0078125])
    kept = np.array([-100000.00000050001, 1.000000499999, -.0234375])
    for name, original, rounded in (("", current, [100000.000001, -1., .007812]),
                                    ("kept", kept, [-100000.000001, 1., -.023438])):
        register_results.save_registration(root, replace(result, adjustment=replace(result.adjustment, origin=original)),
                                           name=name)
        snapshot = read_pose_snapshot(root, name)
        assert snapshot.registration["origin"] == rounded
        assert np.array_equal(snapshot.pose.origin, original)

    use_kept(root, "kept")
    assert np.array_equal(read_pose_snapshot(root).pose.origin, kept)
    restore_previous(root)
    assert np.array_equal(read_pose_snapshot(root).pose.origin, current)


def test_restore_can_switch_back(two_adjustments):
    """Restoring again returns to the second adjustment."""
    root, first, second = two_adjustments
    restore_previous(root)
    restore_previous(root)
    assert saved_adjustment_ids(root) == (second, first)
    registration = root / "registration"
    assert sorted(item.name for item in registration.iterdir() if item.name.startswith("previous")) == ["previous"]


def test_recovers_interrupted_publication(project, tmp_path):
    """A keep or restore cut short is finished or undone."""

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    first, _ = saved_adjustment_ids(root)
    reg = root / "registration"
    # 1. cut after the new covariance was written, before transforms.json: the one in use is put back whole
    other = adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False), save=False)
    assert register_results._stage_current(root)
    np.savez(reg / "covariance.npz", covariance=np.zeros((1, 1)), adjustment_id=np.array("mixed"))
    register_results.recover_previous(root)
    with np.load(reg / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == first
    assert not (reg / "previous.new").exists() and saved_adjustment_ids(root) == (first, None)
    # 2. cut after the new one was written, before previous.new/ replaced previous/: finished
    assert register_results._stage_current(root)
    register_results.save_registration(root, other)
    second, _ = saved_adjustment_ids(root)
    register_results.recover_previous(root)
    assert saved_adjustment_ids(root) == (second, first)
    # 3. cut between the two renames of the commit: previous.old/ is put back
    os.rename(reg / "previous", reg / "previous.old")
    register_results.recover_previous(root)
    assert saved_adjustment_ids(root) == (second, first)
    # 4. staging cut short (no complete.json): dropped, nothing else touched
    (reg / "previous.new").mkdir()
    shutil.copyfile(reg / "transforms.json", reg / "previous.new" / "transforms.json")
    register_results.recover_previous(root)
    assert not (reg / "previous.new").exists() and saved_adjustment_ids(root) == (second, first)


def _set_ids(reg):
    """(transforms id, {covariance file: id}) of the set in ``reg``."""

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
        self.n, self.at = 0, at
        for mod_name, names in (("os", ("rename",)), ("shutil", ("rmtree",))):
            real = getattr(register_results, mod_name)
            proxy = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
            for k in names:
                setattr(proxy, k, self._wrap(getattr(real, k)))
            monkeypatch.setattr(register_results, mod_name, proxy)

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
def test_interruption_keeps_complete_sets(project, tmp_path, monkeypatch, what, undo):
    """A failure (undone at once) or a crash (recovered later) at each file operation: the set in use and
    the previous one are each whole (one id across their files) and are the ones before or after.

    Interrupted publication preserves whole adjustment sets.
    """

    base = unadjusted_copy(project_with_stickers(project, tmp_path / "base"))
    adjust_project(base, OVERLAP_SETTINGS)
    a, _ = saved_adjustment_ids(base)
    adjust_project(base, replace(OVERLAP_SETTINGS, use_edges=False))
    b, _ = saved_adjustment_ids(base)

    def step(root):
        if what == "adjust":
            adjust_project(root, replace(OVERLAP_SETTINGS, use_stickers=False))
        else:
            register_results.restore_previous(root)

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
                m.setattr(register_results, "_undo", lambda root: None)
            faults = _Faults(m, at)
            with track_publications(faults.before_publish), pytest.raises(OSError):
                step(root)
        register_results.recover_previous(root)
        reg = root / "registration"
        cur, prev = saved_adjustment_ids(root)
        done = after if what == "restore" else (cur, b) if cur not in (a, b) else None  # a new id each run
        assert (cur, prev) in {(b, a), done}, (at, cur, prev)
        for d in (reg, reg / "previous"):
            t, cov = _set_ids(d)
            assert set(cov.values()) <= {t}, (at, d.name, t, cov)
        assert sorted(p.name for p in reg.iterdir() if p.name.startswith("previous")) == ["previous"], at
        assert not list(reg.glob("*.tmp")), at


def test_recovery_matches_content(project, tmp_path, monkeypatch):
    """Adjustments saved before the id existed: a save cut after the new covariance is undone from the
    staged copy, told by transforms.json's content.

    Recovery identifies an earlier adjustment by its content.
    """

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    reg = root / "registration"
    doc = read_project_json(reg / "transforms.json")
    doc.pop("adjustment_id")
    write_project_record(reg / "transforms.json", TRANSFORMS, doc)
    cov_before = (reg / "covariance.npz").read_bytes()
    t_before = (reg / "transforms.json").read_bytes()

    pending = adjust_project(root, OVERLAP_SETTINGS, save=False)
    assert register_results._stage_current(root)
    real = records.write_json_atomic
    monkeypatch.setattr(records, "write_json_atomic",
                        lambda path, *a, **k: (_ for _ in ()).throw(OSError("cut")) if Path(path).name == "transforms.json"
                        else real(path, *a, **k))
    with pytest.raises(OSError):
        register_results.save_registration(root, pending)
    monkeypatch.undo()
    assert (reg / "covariance.npz").read_bytes() != cov_before  # the mix the crash left
    register_results.recover_previous(root)
    assert (reg / "covariance.npz").read_bytes() == cov_before and (reg / "transforms.json").read_bytes() == t_before


def test_a_damaged_copy_is_never_installed(project, tmp_path):
    """A staged copy whose files do not match its record (a power cut on exFAT) is dropped, the set in use
    untouched; a damaged previous one is not restored."""

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    reg = root / "registration"
    t_before, cov_before = (reg / "transforms.json").read_bytes(), (reg / "covariance.npz").read_bytes()
    assert register_results._stage_current(root)
    (reg / "previous.new" / "transforms.json").write_bytes(b"")  # complete.json says otherwise
    register_results.recover_previous(root)
    assert not (reg / "previous.new").exists()
    assert (reg / "transforms.json").read_bytes() == t_before and (reg / "covariance.npz").read_bytes() == cov_before
    adjust_project(root, OVERLAP_SETTINGS)
    (reg / "previous" / "covariance.npz").write_bytes(b"PK")
    t_now = (reg / "transforms.json").read_bytes()
    with pytest.raises(ValueError, match="damaged"):
        register_results.restore_previous(root)
    assert (reg / "transforms.json").read_bytes() == t_now


def test_restore_keeps_timestamp(project, tmp_path):
    """The stale check compares transforms.json's time with the inputs': a restored one keeps its own.

    A restored adjustment keeps its time.
    """

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS)
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    os.utime(root / "registration" / "transforms.json", ns=(t_first, t_first - 1_000_000_000))
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False))
    register_results.restore_previous(root)
    assert (root / "registration" / "transforms.json").stat().st_mtime_ns == t_first


def test_readjust_uses_current_pose(project, tmp_path):
    """estimate-delta's re-adjustment (an edge left out) uses what the adjustment in use used, not the
    settings of now: with the edges off there, dropping one changes nothing.

    Adjusting again without an edge follows the adjustment in use.
    """

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    used = adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False)).adjustment
    assert accepted_overlap_pairs(root, OVERLAP_SETTINGS) == set()  # none used, though the settings of now accept them
    pose = pose_without_overlap(root, OVERLAP_SETTINGS, frozenset(("a", "b")))
    np.testing.assert_allclose(pose.covariance, used.covariance, rtol=1e-6, atol=1e-15)
    with_edges = adjust_project(root, OVERLAP_SETTINGS).adjustment
    assert accepted_overlap_pairs(root, OVERLAP_SETTINGS) == {frozenset(p) for p in (("a", "b"), ("a", "c"), ("b", "c"))}
    pose = pose_without_overlap(root, OVERLAP_SETTINGS, frozenset(("a", "b")))
    assert not np.allclose(pose.covariance, with_edges.covariance)


def test_unreadable_pose_is_not_missing(project, tmp_path):
    """A transforms json that cannot be read is not taken as no adjustment."""

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    assert edge_exclusions_in_use(root) is None  # no adjustment: the record applies
    transforms_path(root).parent.mkdir(parents=True, exist_ok=True)
    transforms_path(root).write_text("{ not json")
    with pytest.raises(ValueError):
        edge_exclusions_in_use(root)


def test_switch_keeps_earlier_checks(tmp_path):
    """Switching preserves checks from older projects."""

    project = tmp_path
    for name, identity in (("", "earlier"), ("kept", "later")):
        store_payload(transforms_path(project, name), TRANSFORMS,
                      {"adjustment_id": identity, "transforms": {}}, root=project)
        np.savez(covariance_path(project, name), adjustment_id=identity, covariance=np.zeros((0, 0)),
                 origin=np.zeros(3), scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int))
        suffix = f"_{name}" if name else ""
        path = project / "registration" / f"leave_one_out{suffix}.json"
        store_payload(path, CHECK,
                      {"version": 1, "adjustment_id": identity}, root=project)
    migrate_project(project)
    selected = use_kept(project, "kept")
    assert load_leave_one_out(project, selected)["adjustment_id"] == "later"
    restored = restore_previous(project)
    assert load_leave_one_out(project, restored)["adjustment_id"] == "earlier"
    assert (project / "registration" / "leave_one_out.json").is_file()
    assert (project / "registration" / "leave_one_out_kept.json").is_file()
