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
    p = solution_names_path(root)
    if p.is_file():
        return load_payload(p, SOLUTION_NAMES)
    if (Path(root) / "objects" / "run_names.json").is_file():
        raise UnsupportedRecord("Solution names need conversion. Run cloudet migrate before opening them.")
    return {"version": 1, "names": {}, "edits": []}


def solution_names(root: str | Path) -> dict:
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
    if name in (v for k, v in solution_names(root).items() if k != sid):
        raise ValueError(f"another solution is called {name!r}")
    return name


def solution_stale(root: str | Path, sol: SavedSolution) -> tuple[bool, list[str]]:
    """Whether a solution's inputs changed since it read them, and which. The inputs it records itself (its
    settings, the overlaps it left out) do not count: the next Adjust's settings say nothing about it. A solution
    kept from before solutions were recorded does not know its inputs: never stale (said where it is shown)."""
    if sol.extra.get("inputs_unknown"):
        return False, []
    own = solution_owned_inputs(sol.extra)
    _stale, checks = check_solution(root, sol)
    changed = [c.input for c in checks if c.status != "same" and c.input not in own]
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
    if sid is None:
        return "—"
    if sid == ACTIVE_SOLUTION:
        return "in use (no record)"
    return names.get(sid, f"#{sid}")


def next_solution_id(root: str | Path) -> str:

    n = [int(m.group(1)) for r in load_solutions(root) if (m := _ID.match(r.id))]
    reg = registration_dir(root)
    n += [int(m.group(1)) for f in (glob_files(reg, "transforms_s*.json") if reg.is_dir() else [])
          if (m := _ID.match(f.stem[len("transforms_"):]))]
    number = reserve_number(root, solutions_dir(root) / ".next-id", max(n, default=0) + 1)
    return f"s{number:04d}"


def keep_in_use(root: str | Path, *, at: str | None = None, reserved=None) -> SavedSolution | None:
    """The solution in use without a record (transforms.json made before solutions were recorded) kept as one,
    before anything replaces it in Measure: its files copied to transforms_<id>.json and its covariance files,
    its record marked as made before (its inputs' versions are not known). None when the one in use has a record
    or there is none."""
    with project_writer(root):


        doc = load_registration(root)
        if doc is None or measure_solution(root) != ACTIVE_SOLUTION:
            return None
        sid = next_solution_id(root) if reserved is None else reserved
        for path_for in (covariance_path, perfect_photogrammetry_path, transforms_path):
            if path_for(root).is_file():
                copy_atomic(path_for(root), path_for(root, sid), preserve_metadata=True)
        sol = record_solution(sid, {}, at=at, adjustment_id=registration_identity(root, doc), transforms=transforms_path(root, sid).name,
                              settings=doc.get("params") or {}, excluded_edges=doc.get("excluded_edges") or [],
                              excluded_scans=doc.get("excluded_scans") or [], inputs_unknown=True,
                              made=str(doc.get("created", "")))
        save_solution(root, sol)
        try:
            initialize_solution_name(root, sid, f"in use until {str(doc.get('created', ''))[:10] or 'replaced'}")
        except (OSError, ValueError):
            pass  # kept all the same; a name can be given in the tab
        return sol


def solution_doc(root: str | Path, sid: str, *, solutions=None) -> dict:
    """A solution's adjustment (its kept transforms_<id>.json, checked to be the one its record names; ``ACTIVE_SOLUTION``:
    transforms.json)."""

    if sid == ACTIVE_SOLUTION:
        doc = load_registration(root)
        if doc is None:
            raise ValueError("there is no solution in use")
        return doc
    rows = load_solutions(root) if solutions is None else solutions
    sol = next((row for row in rows if row.id == sid), None)
    if sol is None:
        raise ValueError(f"no solution {sid!r}")
    doc = load_registration(root, sid)
    if doc is None:
        raise ValueError(f"solution {sid}: transforms_{sid}.json is not there")
    expected = sol.extra.get("adjustment_id")
    actual = registration_identity(root, doc, sid) if expected else doc.get("adjustment_id")
    if actual != expected:
        raise ValueError(f"solution {sid}: transforms_{sid}.json is another adjustment than its record's")
    return doc


def measure_solution(root: str | Path, sols=None) -> str | None:
    """The solution Measure uses: the one whose adjustment id transforms.json carries (``ACTIVE_SOLUTION``: there is one,
    without a record; None: there is none)."""

    try:
        doc = load_registration(root)
    except (OSError, ValueError):
        return None
    return solution_for_registration(root, doc, sols)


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
