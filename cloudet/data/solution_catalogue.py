"""Name saved adjustments, relate them to their inputs and identify the active one."""

from __future__ import annotations

import re
from pathlib import Path

from cloudet.data.registration_files import (
    ACTIVE_SOLUTION,
    covariance_path,
    load_registration,
    perfect_photogrammetry_path,
    registration_dir,
    registration_identity,
    transforms_path,
)
from cloudet.data.files import copy_atomic, project_writer, reserve_number
from cloudet.data.records import UnsupportedRecord, edit_entry
from cloudet.data.solutions import (
    NAMES_FILE,
    SavedSolution,
    check_solution,
    load_solution_entry,
    load_solutions,
    record_solution,
    save_solution,
    solution_owned_inputs,
    solutions_dir,
)
from cloudet.data.osfiles import glob_files
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.formats import SOLUTION_NAMES, load_payload, store_payload

__all__ = ["adjustment_labels", "check_solution_name", "initialize_solution_name", "keep_in_use", "measure_solution", "next_solution_id",
           "rename_solution", "solution_doc", "solution_label", "solution_names", "solution_stale"]

_ID = re.compile(r"^s(\d{4,})$")


def solution_names_path(root) -> Path:
    """Locate the saved solution display names."""
    return solutions_dir(root) / NAMES_FILE


def _load_names(root):
    path = solution_names_path(root)
    if path.is_file():
        return load_payload(path, SOLUTION_NAMES)
    if (Path(root) / "objects" / "run_names.json").is_file():
        raise UnsupportedRecord("Solution names need conversion. Run cloudet migrate before opening them.")
    return {"version": 1, "names": {}, "edits": []}


def solution_names(root: str | Path) -> dict:
    """Return the saved display names by solution ID."""
    return dict(_load_names(root).get("names") or {})


def adjustment_labels(root):
    """Resolve saved solution labels by adjustment ID."""
    labels = solution_names(root)
    return {solution.extra["adjustment_id"]: solution_label(solution.id, labels) for solution in load_solutions(root)
            if solution.extra.get("adjustment_id") is not None}


def check_solution_name(root: str | Path, name: str, sid: str | None = None) -> str:
    """The name, stripped, when a solution (``sid``; None: one about to be saved) may take it (ValueError: why
    not). Asked before anything is written."""
    name = str(name).strip()
    if not name:
        raise ValueError("a solution's name cannot be empty")
    if name in (label for identity, label in solution_names(root).items() if identity != sid):
        raise ValueError(f"another solution is called {name!r}")
    return name


def solution_stale(root: str | Path, sol: SavedSolution) -> tuple[bool, list[str]]:
    """Whether a solution's inputs changed since it read them, and which. The inputs it records itself (its
    settings, the overlaps it left out) do not count: the next Adjust's settings say nothing about it. A solution
    kept from before solutions were recorded does not know its inputs: never stale (said where it is shown)."""
    if sol.extra.get("inputs_unknown"):
        return False, []
    solution_inputs = solution_owned_inputs(sol.extra)
    _stale, checks = check_solution(root, sol)
    changed = [check.input for check in checks if check.status != "same" and check.input not in solution_inputs]
    return bool(changed), changed


def rename_solution(root: str | Path, sid: str, name: str, *, at: str | None = None) -> None:
    """Record the operator's chosen name for an existing solution."""
    with project_writer(root):
        path, document = _solution_name_edit(root, sid, name, at=at)
        action = record_operation("register.solution.rename", targets=(f"solution:{sid}",),
                                  values={"name": document["names"][sid]})
        with publish_project_actions(root, (action,), (path,)) as provenance:
            store_payload(path, SOLUTION_NAMES, document, root=root, inputs=(provenance,))


def initialize_solution_name(root, sid, name, *, inputs=()):
    """Publish the initial display name as part of keeping the solution."""
    with project_writer(root):
        path, document = _solution_name_edit(root, sid, name, initial=True)
        store_payload(path, SOLUTION_NAMES, document, root=root, inputs=inputs)


def _solution_name_edit(root, sid, name, *, at=None, initial=False):
    if sid not in {solution.id for solution in load_solutions(root)}:
        raise ValueError(f"no solution {sid!r}")
    name = check_solution_name(root, name, sid)
    document = _load_names(root)
    names = document.setdefault("names", {})
    if initial and sid in names:
        raise ValueError(f"solution {sid!r} already has a name")
    document.setdefault("edits", []).append(edit_entry("rename solution", sid, names.get(sid), name, at))
    names[sid] = name
    return solution_names_path(root), document


def solution_label(sid: str | None, names: dict) -> str:
    """Describe a saved solution, an unrecorded active one, or an empty choice."""
    if sid is None:
        return "—"
    if sid == ACTIVE_SOLUTION:
        return "in use (no record)"
    return names.get(sid, f"#{sid}")


def next_solution_id(root: str | Path) -> str:
    """Reserve a solution ID after the highest number in the records or files."""
    used_numbers = [int(match.group(1)) for solution in load_solutions(root) if (match := _ID.match(solution.id))]
    directory = registration_dir(root)
    transform_files = glob_files(directory, "transforms_s*.json") if directory.is_dir() else []
    used_numbers += [int(match.group(1)) for path in transform_files
                     if (match := _ID.match(path.stem[len("transforms_"):]))]
    number = reserve_number(root, solutions_dir(root) / ".next-id", max(used_numbers, default=0) + 1)
    return f"s{number:04d}"


def keep_in_use(root: str | Path, *, at: str | None = None, reserved=None) -> SavedSolution | None:
    """Keep an unrecorded active adjustment before it is replaced in Measure."""
    with project_writer(root):
        registration = load_registration(root)
        if registration is None or measure_solution(root) != ACTIVE_SOLUTION:
            return None
        solution_id = next_solution_id(root) if reserved is None else reserved
        for path_for in (covariance_path, perfect_photogrammetry_path, transforms_path):
            original = path_for(root)
            if original.is_file():
                copy_atomic(original, path_for(root, solution_id), preserve_metadata=True)
        created = str(registration.get("created", ""))
        solution = record_solution(
            solution_id, {}, at=at, adjustment_id=registration_identity(root, registration),
            transforms=transforms_path(root, solution_id).name, settings=registration.get("params") or {},
            excluded_edges=registration.get("excluded_edges") or [], excluded_scans=registration.get("excluded_scans") or [],
            inputs_unknown=True, made=created,
        )
        save_solution(root, solution)
        try:
            initialize_solution_name(root, solution_id, f"in use until {created[:10] or 'replaced'}")
        except (OSError, ValueError):
            pass  # kept all the same; a name can be given in the tab
        return solution


def solution_doc(root: str | Path, sid: str, *, solutions=None) -> dict:
    """A solution's adjustment (its kept transforms_<id>.json, checked to be the one its record names; ``ACTIVE_SOLUTION``:
    transforms.json)."""

    if sid == ACTIVE_SOLUTION:
        registration = load_registration(root)
        if registration is None:
            raise ValueError("there is no solution in use")
        return registration
    solution = (load_solution_entry(root, sid) if solutions is None
                else next((row for row in solutions if row.id == sid), None))
    if solution is None:
        raise ValueError(f"no solution {sid!r}")
    registration = load_registration(root, sid)
    if registration is None:
        raise ValueError(f"solution {sid}: transforms_{sid}.json is not there")
    expected = solution.extra.get("adjustment_id")
    actual = registration_identity(root, registration, sid) if expected else registration.get("adjustment_id")
    if actual != expected:
        raise ValueError(f"solution {sid}: transforms_{sid}.json is another adjustment than its record's")
    return registration


def measure_solution(root: str | Path, sols=None) -> str | None:
    """The solution Measure uses: the one whose adjustment id transforms.json carries (``ACTIVE_SOLUTION``: there is one,
    without a record; None: there is none)."""

    try:
        registration = load_registration(root)
    except (OSError, ValueError):
        return None
    return solution_for_registration(root, registration, sols)


def solution_for_registration(root, doc, solutions=None) -> str | None:
    """Identify the saved solution for a registration already read from the project."""
    if not doc:
        return None
    rows = load_solutions(root) if solutions is None else solutions
    identity = registration_identity(root, doc)
    return next((row.id for row in rows if saved_solution_identity(root, row) == identity), ACTIVE_SOLUTION)


def saved_solution_identity(root, entry):
    """Read the registered identity or derive it from a saved record without an ID."""
    identity = entry.extra.get("adjustment_id")
    if identity:
        return identity
    try:
        document = load_registration(root, entry.id)
        return registration_identity(root, document, entry.id) if document and not document.get("adjustment_id") else None
    except (OSError, ValueError):
        return None
