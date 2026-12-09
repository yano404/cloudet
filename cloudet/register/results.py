"""Adjusting and saving: :func:`adjust_project`, ``transforms.json`` / ``covariance.npz``, and the
previous adjustment kept whole in ``previous/`` (Restore swaps them)."""

from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.data.store import RegistrationParams
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.files import (
    capture_reads,
    file_digest,
    project_writer,
    publish_generation,
    read_json,
)
from cloudet.register.adjust import Adjustment

from cloudet.data.registration_files import (
    covariance_path,
    load_registration,
    perfect_photogrammetry_path,
    registration_dir,
    require_converged_solution,
    transforms_path,
)
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.data.records import preserve_legacy_record, record_inputs
from cloudet.data.formats import CHECK, COMPLETE, TRANSFORMS, load_payload, store_payload

__all__ = [
    "RegistrationResult",
    "adjust_project",
    "previous_dir",
    "pending_previous",
    "recover_previous",
    "has_previous",
    "load_previous",
    "restore_previous",
    "registration_doc",
    "save_registration",
    "use_kept",
]


from cloudet.register.registration_serialization import (
    registration_doc,
    save_registration,
    saved_test,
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
    with capture_reads(include_missing=True) as records:
        inp = adjustment_inputs(root, params, exclude=exclude, exclude_edges=exclude_edges, require_overlaps=True)
    inputs = record_inputs(root, records)
    out = RegistrationResult(inp.adjust(params), params, inp.edge_status, inp.excluded, inp.edge_exclusions, inputs,
                             InputSnapshot(root, records))
    if save:
        with registration_writer(root):
            out.snapshot.require_current()
            if not out.adjustment.converged:
                # Keep the result for diagnosis without replacing Measure's adjustment.
                from cloudet.register.solution_store import keep_solution

                solution, _ = keep_solution(root, out, out.snapshot.versions())
                out.saved_solution_id = solution.id
                return out
            recover_previous(root)
            try:
                staged = _stage_current(root)
                save_registration(root, out)
                if staged:
                    _commit_previous(root)
            except BaseException:
                _undo(root)
                raise
    return out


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


def use_kept(root: str | Path, name: str) -> dict:
    """See :func:`_use_kept`; done holding the registration's writer lock."""
    with registration_writer(root):
        return _use_kept(root, name)


def _use_kept(root: str | Path, name: str) -> dict:
    """Make the kept adjustment ``name`` (``transforms_<name>.json`` and its covariance files, saved by
    :func:`save_registration` with ``name``) the one in use: the files the old window's Measure and every
    reader of ``transforms.json`` read. The one in use before is kept whole in ``previous/`` (Restore swaps
    back), as Adjust keeps it; the steps and their recovery are Adjust's. Its exact check
    (``leave_one_out_<name>.json``), when there is one, becomes the check in use. Returns the new document."""
    from cloudet.register.loo import leave_one_out_path

    root = Path(root)
    reg = registration_dir(root)
    src = {"transforms.json": transforms_path(root, name), "covariance.npz": covariance_path(root, name),
           "covariance_perfect_photogrammetry.npz": perfect_photogrammetry_path(root, name)}
    check_path = leave_one_out_path(root, name)
    check = load_payload(check_path, CHECK) if name and check_path.is_file() else None
    if not name or not src["transforms.json"].is_file():
        raise ValueError(f"no kept adjustment {name!r}")
    doc = load_payload(src["transforms.json"], TRANSFORMS)
    require_converged_solution(doc)
    if check is not None and check.get("adjustment_id") != doc.get("adjustment_id"):
        raise ValueError(f"the kept adjustment {name!r}: its Check belongs to a different adjustment")
    with np.load(src["covariance.npz"]) as z:
        if str(z["adjustment_id"]) != doc.get("adjustment_id"):
            raise ValueError(f"the kept adjustment {name!r}: its covariance is another adjustment's; nothing changed")
    recover_previous(root)
    try:
        staged = _stage_current(root)
        preserve_legacy_record(reg / "transforms.json", TRANSFORMS)
        for filename in _SET[1:] + _SET[:1]:
            target = reg / filename
            if filename == "transforms.json":
                _install_record(root, src[filename], target, TRANSFORMS, doc)
            elif filename == _ACTIVE_CHECK and check is not None:
                preserve_legacy_record(target, CHECK)
                _install_record(root, check_path, target, CHECK, check)
            elif filename in src and src[filename].is_file():
                _install_copy(src[filename], target)
            else:
                target.unlink(missing_ok=True)
        if staged:
            _commit_previous(root)
    except BaseException:
        _undo(root)
        raise
    return load_registration(root)


#
# previous/ holds a copy of the adjustment that was in use before the last Adjust (or Restore).
# Every step leaves the adjustment in use whole: a copy of it is staged in previous.new/, each file
# synced, then complete.json (written last, synced) names each file's SHA-256; then the new one is
# written as always (covariance files first, transforms.json last); then previous.new/ replaces
# previous/. A copy is used only when its files match complete.json; whether the set in use was
# replaced is told by its transforms.json's content, not by an id it may lack. recover_previous
# finishes or undoes a sequence cut short; a failure undoes it at once.

_ACTIVE_CHECK = "leave_one_out.json"
_SET = ("transforms.json", "covariance.npz", "covariance_perfect_photogrammetry.npz", _ACTIVE_CHECK)
_COMPLETE = "complete.json"


def previous_dir(root: str | Path) -> Path:
    return registration_dir(root) / "previous"


def _sync(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _copy_synced(src: Path, dst: Path) -> None:
    """``src`` to ``dst`` with its modification time (the stale check compares it), on the disk."""
    shutil.copy2(src, dst)
    _sync(dst)


def _install_copy(src: Path, target: Path) -> None:
    temporary = target.with_name(target.name + ".tmp")
    _copy_synced(src, temporary)
    publish_generation(((temporary, target),))


def _install_record(root, src, target, kind, payload):
    if "format" in read_json(src):
        _install_copy(src, target)
    else:
        store_payload(target, kind, payload, root=root)


def _verified(d: Path) -> dict | None:
    """``{file: sha256}`` of the set in ``d`` when complete.json names a transforms.json and every
    file it names is there with that content; else None."""
    try:
        files = load_payload(d / _COMPLETE, COMPLETE)["files"]
        if "transforms.json" not in files:
            return None
        for name, digest in files.items():
            if name not in _SET or file_digest(d / name) != digest:
                return None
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
    new.mkdir()
    files = {}
    for name in _SET:
        if (reg / name).is_file():
            _copy_synced(reg / name, new / name)
            files[name] = file_digest(new / name)
    store_payload(new / _COMPLETE, COMPLETE, {"files": files, "check_tracked": True}, root=root)
    _sync(new / _COMPLETE)
    return True


def _commit_previous(root: Path) -> None:
    reg = registration_dir(root)
    new, prev, old = reg / "previous.new", reg / "previous", reg / "previous.old"
    shutil.rmtree(old, ignore_errors=True)
    if prev.exists():
        os.rename(prev, old)
    os.rename(new, prev)
    shutil.rmtree(old, ignore_errors=True)


def _install(src: Path, reg: Path, files: dict, *, explicit: bool = False) -> None:
    """Make the verified set in ``src`` the one in use (covariance files first, transforms.json last:
    readers refuse a mix until then)."""
    if explicit:
        original = src / "transforms.json"
        doc = load_payload(original, TRANSFORMS)
        preserve_legacy_record(reg / "transforms.json", TRANSFORMS)
    for name in _SET[1:] + _SET[:1]:
        target = reg / name
        if explicit and name == "transforms.json":
            _install_record(reg.parent, original, target, TRANSFORMS, doc)
        elif name in files:
            _install_copy(src / name, target)
        elif name == _ACTIVE_CHECK and not explicit:
            # An older recovery manifest did not record the Check.
            check_was_tracked = load_payload(src / _COMPLETE, COMPLETE).get("check_tracked", False)
            if check_was_tracked:
                target.unlink(missing_ok=True)
        else:
            target.unlink(missing_ok=True)


def pending_previous(root: str | Path) -> bool:
    """Whether a keep / restore was cut short (recover_previous has something to do)."""
    reg = registration_dir(root)
    return (reg / "previous.new").exists() or (reg / "previous.old").exists()


def recover_previous(root: str | Path) -> None:
    """Finish or undo a keep / restore cut short (before the next one, after a failure, and when the
    dock opens the project)."""
    if held_by_another_writer(root):
        return  # the other window is between its steps: not cut short; it finishes or undoes them itself
    reg = registration_dir(Path(root))
    new, prev, old = reg / "previous.new", reg / "previous", reg / "previous.old"
    if old.exists():
        if prev.exists():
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
        _install(new, reg, files)  # its replacement was cut short: put back the files it may have mixed
        shutil.rmtree(new, ignore_errors=True)
    else:
        _commit_previous(Path(root))  # the replacement was written: the staged copy is the previous one


def recover_registration_on_open(root: str | Path, *, editable: bool) -> None:
    """Recover a stopped publication when the opener holds editing rights."""
    from cloudet.data.project_updates import (
        InterruptedProjectUpdate, recover_project_update, require_committed_update,
    )

    if not editable:
        require_committed_update(root)
        if pending_previous(root):
            raise InterruptedProjectUpdate("A solution save was interrupted. Open the project for editing to recover it.")
        return
    recover_project_update(root)
    if pending_previous(root):
        with registration_writer(root):
            recover_previous(root)


_recover_previous = recover_previous  # the name the tests and older callers use


def _undo(root: Path) -> None:
    """After a failed keep / restore: back to a whole set at once (best effort; the next one retries)."""
    try:
        recover_previous(root)
    except Exception:  # noqa: BLE001 - the first error is the one raised
        pass


def has_previous(root: str | Path) -> bool:
    return (previous_dir(root) / "transforms.json").is_file()


def load_previous(root: str | Path) -> dict | None:
    """The previous adjustment's ``transforms.json`` document, or ``None`` when there is none.
    Raises ValueError when it is there but damaged (its files do not match its record)."""
    d = previous_dir(root)
    if not (d / "transforms.json").is_file():
        return None
    if _verified(d) is None:
        raise ValueError("the previous adjustment is damaged (its files do not match their record)")
    return load_payload(d / "transforms.json", TRANSFORMS)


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
            shutil.rmtree(prev, ignore_errors=True)
    except BaseException:
        _undo(root)
        raise
    return load_registration(root)
