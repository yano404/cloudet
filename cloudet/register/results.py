"""Adjusting and saving: :func:`adjust_project`, ``transforms.json`` / ``covariance.npz``, and the
previous adjustment kept whole in ``previous/`` (Restore swaps them)."""

from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.checks import archived_check_target, retain_check
from cloudet.data.settings import RegistrationParams, load_settings
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.overlap_exclusions import exclusions_doc
from cloudet.data.pose_files import active_adjustment_id, read_pose_snapshot
from cloudet.data.solution_catalogue import keep_in_use, measure_solution, next_solution_id, solution_doc, solution_names_path
from cloudet.data.solutions import solutions_dir
from cloudet.data.files import (
    InterruptedProjectUpdate,
    capture_reads,
    copy_atomic,
    file_digest,
    project_writer,
    remove_file,
    require_committed_update,
)
from cloudet.register.adjustment_diagnostics import Adjustment

from cloudet.data.registration_files import (
    ACTIVE_SOLUTION,
    ADJUSTMENT_FILES,
    CHECK_FILENAME,
    COMPLETE_FILENAME,
    covariance_path,
    load_registration,
    pending_previous,
    perfect_photogrammetry_path,
    previous_dir,
    registration_dir,
    registration_identity,
    require_converged_solution,
    transforms_path,
    verify_previous_files,
)
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.register.solution_commands import keep_solution
from cloudet.data.records import require_current_record, record_inputs
from cloudet.data.formats import COMPLETE, TRANSFORMS, load_payload, store_payload

__all__ = [
    "RegistrationResult",
    "adjust_project",
    "recover_previous",
    "restore_previous",
    "registration_doc",
    "save_registration",
    "use_in_measure",
    "use_kept",
]


from cloudet.register.registration_serialization import (
    registration_doc,
    save_registration,
)


@dataclass
class RegistrationResult:
    """Adjustment plus which edges were used (``edge_status[(a, b)] = (used, reason)``) and the scans
    left out of it (``excluded``: their positions are not determined by this adjustment)."""

    adjustment: Adjustment
    params: RegistrationParams
    edge_status: dict[tuple[str, str], tuple[bool, str]]
    excluded: tuple[str, ...] = ()
    edge_exclusions: tuple = ()  # the overlaps left out by a decision (edge_exclusions.py)
    inputs: tuple = ()
    snapshot: InputSnapshot | None = None
    saved_solution_id: str | None = None


def adjust_project(
    root: str | Path,
    params: RegistrationParams | None = None,
    *,
    save: bool = True,
    exclude: tuple[str, ...] | list[str] = (),
    exclude_edges=None,
) -> RegistrationResult:
    """Joint adjustment of the enabled scans from the kinds of observation the settings use
    (cones, stickers, accepted edges, photogrammetry; :func:`adjustment_inputs`).

    Reads versioned overlaps from disk. ``exclude``: scans left out of
    this adjustment (they get no transform). ``exclude_edges``: the overlaps left out
    (:class:`cloudet.data.overlap_exclusions.EdgeExclusion`; None: the project's record). Raises :class:`UndeterminedScans` when the
    observations leave some scans undetermined: the caller may adjust again without them. With
    ``save`` the adjustment in use is kept in ``previous/`` and the new one is written
    (``transforms.json`` and ``covariance.npz``); a save that fails is undone at once.
    """
    root = Path(root)
    params = params or RegistrationParams()
    out = _compute_adjustment(root, params, exclude=exclude, exclude_edges=exclude_edges)
    if save:
        with registration_writer(root):
            recover_project_update(root)
            recover_previous(root)
            out.snapshot.require_current()
            action = _adjustment_action(out)
            if not out.adjustment.converged:
                # Keep the result for diagnosis without replacing Measure's adjustment.
                # Load recovery and saved solution operations on the paths that manage their records.
                solution, _ = keep_solution(root, out, out.snapshot.versions(), adjustment_action=action)
                out.saved_solution_id = solution.id
                return out
            active = transforms_path(root).is_file()
            with publish_project_actions(root, (action,), _switch_targets(root, active, None)) as provenance:
                if active:
                    _retain_current_adjustment(root)
                save_registration(root, replace(out, inputs=(*out.inputs, provenance)))
    return out


def adjustment_with_inputs(root: str | Path, params: RegistrationParams) -> tuple[RegistrationResult, dict]:
    """Record an adjustment with its inputs before the operator chooses whether to keep it."""
    root = Path(root)
    with project_writer(root), capture_reads() as checked_records:
        if load_settings(root).registration != params:
            raise ValueError("Registration settings changed. Run Pre-check again.")
        result = _compute_adjustment(root, params)
        snapshot = InputSnapshot(root, checked_records)
        snapshot.require_current()
        operation = _adjustment_action(result)
        with publish_project_actions(root, (operation,), ()) as provenance:
            result.inputs = (*result.inputs, provenance)
        return result, snapshot.versions()


def _adjustment_action(result):
    adjustment = result.adjustment
    return record_operation("register.adjust", targets=tuple(adjustment.transforms), values={
        "settings": asdict(result.params), "inputs": list(result.inputs),
        "excluded_edges": exclusions_doc(result.edge_exclusions), "excluded_scans": list(result.excluded),
        "converged": adjustment.converged, "iterations": adjustment.iterations,
    })


def _compute_adjustment(root, params, *, exclude=(), exclude_edges=None) -> RegistrationResult:
    # Keep the calculation records distinct from the settings checked by the worker.
    with capture_reads(include_missing=True) as records:
        inp = adjustment_inputs(root, params, exclude=exclude, exclude_edges=exclude_edges, require_overlaps=True)
    inputs = record_inputs(root, records)
    return RegistrationResult(inp.adjust(params), params, inp.edge_status, inp.excluded, inp.edge_exclusions, inputs,
                             InputSnapshot(root, records))


#
# Two windows (two processes) may have one project open. The steps that replace the set in use (Adjust's save,
# Use in Measure, Restore) and the recovery of steps cut short must not interleave: a recovery run by one while
# the other is between its steps takes the other's half-written state for one cut short and undoes it under
# its feet. registration/writing.lock (made with O_EXCL, holding the writer's pid) says a writer is at work;
# recover_previous leaves everything alone while a live other process holds it; a second writer is refused.

_LOCK = "writing.lock"


def _lock_pid(root: Path) -> int | None:
    try:
        return int((registration_dir(root) / _LOCK).read_text().strip() or 0) or None
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def held_by_another_writer(root: str | Path) -> bool:
    """Whether a live other process is replacing the registration in use now."""
    pid = _lock_pid(Path(root))
    return pid is not None and pid != os.getpid() and _alive(pid)


@contextmanager
def _registration_writer(root: str | Path):
    """Hold registration/writing.lock while the set in use is replaced. Refused (ValueError, nothing done) when a
    live other process holds it; a lock left by a process that is gone is taken over."""
    reg = registration_dir(Path(root))
    reg.mkdir(parents=True, exist_ok=True)
    lock = reg / _LOCK
    for _attempt in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            pid = _lock_pid(Path(root))
            if pid is not None and pid != os.getpid() and _alive(pid):
                raise ValueError("the other window is changing the registration in use right now: nothing was "
                                 "changed; try again in a moment") from None
            lock.unlink(missing_ok=True)  # left by a process that is gone
    else:
        raise ValueError("registration/writing.lock cannot be taken")
    try:
        os.write(fd, str(os.getpid()).encode())
    finally:
        os.close(fd)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def registration_writer(root: str | Path):
    with project_writer(root), _registration_writer(root):
        yield


def use_in_measure(root: str | Path, sid: str) -> dict:
    """Use a complete kept adjustment in Measure and preserve the previous one."""
    with project_writer(root):
        if sid == ACTIVE_SOLUTION:
            raise ValueError("the solution in use is in use already")
        doc = solution_doc(root, sid)
        require_converged_solution(doc)
        adjustment = registration_identity(root, doc, sid)
        action = record_operation("register.solution.use", targets=(f"solution:{sid}", f"adjustment:{adjustment}"),
                                  values={"previous_adjustment": active_adjustment_id(root, load_registration(root))})
        return use_kept(root, sid, retain_in_use=True, operation=action)


def use_kept(root: str | Path, name: str, *, retain_in_use: bool = False, operation=None) -> dict:
    """Install a validated kept adjustment and preserve the one it replaces.

    With retain_in_use, record an uncatalogued active adjustment in Solutions.
    """
    root = Path(root)
    if not name:
        raise ValueError(f"no kept adjustment {name!r}")
    with registration_writer(root):
        read_pose_snapshot(root, name)
        recover_project_update(root)
        recover_previous(root)
        active = transforms_path(root).is_file()
        reserved = next_solution_id(root) if retain_in_use and active and measure_solution(root) == ACTIVE_SOLUTION else None
        targets = _switch_targets(root, active, reserved)
        transaction = (project_update(root, targets) if operation is None else
                       publish_project_actions(root, (operation,), targets))
        with transaction:
            if active:
                _retain_current_adjustment(root)
            if reserved is not None:
                keep_in_use(root, reserved=reserved)
            _install_kept(root, name)
        return load_registration(root)


def _switch_targets(root, active, reserved):
    registration = registration_dir(root)
    previous = previous_dir(root)
    targets = tuple(registration / name for name in ADJUSTMENT_FILES)
    if active:
        targets += tuple(previous / name for name in (*ADJUSTMENT_FILES, COMPLETE_FILENAME, CHECK_FILENAME))
        archive = archived_check_target(root, previous / CHECK_FILENAME)
        if archive is not None:
            targets += (archive,)
    if reserved is not None:
        targets += (transforms_path(root, reserved), covariance_path(root, reserved),
                    perfect_photogrammetry_path(root, reserved), solutions_dir(root) / f"{reserved}.json",
                    solution_names_path(root))
    return targets


def _retain_current_adjustment(root):
    previous = previous_dir(root)
    retain_check(root, previous / CHECK_FILENAME)
    remove_file(previous / CHECK_FILENAME)
    _copy_active_registration(root, previous)


def _install_kept(root: Path, name: str) -> None:
    reg = registration_dir(root)
    src = {"transforms.json": transforms_path(root, name), "covariance.npz": covariance_path(root, name),
           "covariance_perfect_photogrammetry.npz": perfect_photogrammetry_path(root, name)}
    require_current_record(reg / "transforms.json", TRANSFORMS)
    for filename in ADJUSTMENT_FILES[1:] + ADJUSTMENT_FILES[:1]:
        target = reg / filename
        if src[filename].is_file():
            copy_atomic(src[filename], target, preserve_metadata=True)
        else:
            remove_file(target)


#
# previous/ holds a copy of the adjustment that was in use before the last Adjust (or Restore).
# Every step leaves the adjustment in use whole: a copy of it is staged in previous.new/, each file
# synced, then complete.json (written last, synced) names each file's SHA-256; then the new one is
# written as always (covariance files first, transforms.json last); then previous.new/ replaces
# previous/. A copy is used only when its files match complete.json; whether the set in use was
# replaced is told by its transforms.json's content, not by an id it may lack. recover_previous
# finishes or undoes a sequence cut short; a failure undoes it at once.

def _sync(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _verified(d: Path) -> dict | None:
    """``{file: sha256}`` of the set in ``d`` when complete.json names a transforms.json and every
    file it names is there with that content; else None."""
    try:
        files = load_payload(d / COMPLETE_FILENAME, COMPLETE)["files"]
        verify_previous_files(d, files)
        return files
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _stage_current(root: Path) -> bool:
    """Copy the adjustment in use into previous.new/ (False: there is none)."""
    reg = registration_dir(root)
    if not (reg / "transforms.json").is_file():
        return False
    new = reg / "previous.new"
    shutil.rmtree(new, ignore_errors=True)
    _copy_active_registration(root, new)
    return True


def _copy_active_registration(root, destination):
    destination.mkdir(exist_ok=True)
    registration = registration_dir(root)
    files = {}
    for name in ADJUSTMENT_FILES:
        target = destination / name
        if (registration / name).is_file():
            copy_atomic(registration / name, target, preserve_metadata=True)
            files[name] = file_digest(target)
        else:
            remove_file(target)
    store_payload(destination / COMPLETE_FILENAME, COMPLETE, {"files": files}, root=root)
    _sync(destination / COMPLETE_FILENAME)


def _commit_previous(root: Path) -> None:
    reg = registration_dir(root)
    new, prev, old = reg / "previous.new", reg / "previous", reg / "previous.old"
    retain_check(root, old / CHECK_FILENAME)
    retain_check(root, prev / CHECK_FILENAME)
    shutil.rmtree(old, ignore_errors=True)
    if prev.exists():
        os.rename(prev, old)
    os.rename(new, prev)
    shutil.rmtree(old, ignore_errors=True)


def _install(src: Path, reg: Path, files: dict, *, explicit: bool = False) -> None:
    """Make the verified set in ``src`` the one in use (covariance files first, transforms.json last:
    readers refuse a mix until then)."""
    if explicit:
        load_payload(src / "transforms.json", TRANSFORMS)
        require_current_record(reg / "transforms.json", TRANSFORMS)
    for name in ADJUSTMENT_FILES[1:] + ADJUSTMENT_FILES[:1]:
        target = reg / name
        if name in files:
            copy_atomic(src / name, target, preserve_metadata=True)
        else:
            target.unlink(missing_ok=True)


def recover_previous(root: str | Path) -> None:
    """Finish or undo a keep / restore cut short (before the next one, after a failure, and when the
    dock opens the project)."""
    if held_by_another_writer(root):
        return  # the other window is between its steps: not cut short; it finishes or undoes them itself
    reg = registration_dir(Path(root))
    new, prev, old = reg / "previous.new", reg / "previous", reg / "previous.old"
    if old.exists():
        if prev.exists():
            retain_check(root, old / CHECK_FILENAME)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.rename(old, prev)  # cut between the two renames
    if not new.exists():
        return
    files = _verified(new)
    if files is None:
        shutil.rmtree(new, ignore_errors=True)  # staging cut short: nothing after it ran; the set in use stands
        return
    cur = reg / "transforms.json"
    if cur.is_file() and file_digest(cur) == files["transforms.json"]:
        if CHECK_FILENAME in files:
            retain_check(root, new / CHECK_FILENAME)
        _install(new, reg, files)  # its replacement was cut short: put back the files it may have mixed
        shutil.rmtree(new, ignore_errors=True)
    else:
        _commit_previous(Path(root))  # the replacement was written: the staged copy is the previous one


def recover_registration_on_open(root: str | Path, *, editable: bool) -> None:
    """Recover a stopped publication when the opener holds editing rights."""

    if not editable:
        require_committed_update(root)
        if pending_previous(root):
            raise InterruptedProjectUpdate("A solution save was interrupted. Open the project for editing to recover it.")
        return
    recover_project_update(root)
    if pending_previous(root):
        with registration_writer(root):
            recover_previous(root)


def _undo(root: Path) -> None:
    """After a failed keep / restore: back to a whole set at once (best effort; the next one retries)."""
    try:
        recover_previous(root)
    except Exception:  # noqa: BLE001 - the first error is the one raised
        pass


def restore_previous(root: str | Path) -> dict:
    """See :func:`_restore_previous`; done holding the registration's writer lock."""
    with registration_writer(root):
        return _restore_previous(root)


def _restore_previous(root: str | Path) -> dict:
    """Swap the adjustment in use and the previous one (the one replaced is kept as previous).
    Returns the restored document. A failure is undone at once."""
    root = Path(root)
    reg = registration_dir(root)
    recover_previous(root)
    prev = previous_dir(root)
    if not (prev / "transforms.json").is_file():
        raise ValueError("there is no previous adjustment")
    files = _verified(prev)
    if files is None:
        raise ValueError("the previous adjustment is damaged (its files do not match their record); "
                         "nothing was changed")
    require_converged_solution(load_payload(prev / "transforms.json", TRANSFORMS))
    try:
        staged = _stage_current(root)
        _install(prev, reg, files, explicit=True)
        if staged:
            _commit_previous(root)
        else:
            retain_check(root, prev / CHECK_FILENAME)
            shutil.rmtree(prev, ignore_errors=True)
    except BaseException:
        _undo(root)
        raise
    return load_registration(root)
