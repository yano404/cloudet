"""Name, keep and activate adjustment solutions and their input versions."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.files import project_writer, reserve_number
from cloudet.data.records import edit_timestamp
from cloudet.data.solutions import (
    NAMES_FILE,
    SavedSolution,
    check_solution,
    load_solutions,
    record_solution,
    save_solution,
    solutions_dir,
)
from cloudet.data.osfiles import glob_files
from cloudet.data.formats import SOLUTION_NAMES, load_payload, store_payload

__all__ = ["check_solution_name", "keep_in_use", "keep_solution", "measure_solution", "next_solution_id",
           "rename_solution", "solution_doc", "solution_label", "solution_names", "solution_stale", "use_in_measure"]

_ID = re.compile(r"^s(\d{4,})$")


def _names_path(root) -> Path:
    return solutions_dir(root) / NAMES_FILE


def _load_names(root):
    p = _names_path(root)
    if not p.is_file():
        p = Path(root) / "objects" / "run_names.json"
    return load_payload(p, SOLUTION_NAMES) if p.is_file() else {"version": 1, "names": {}, "edits": []}


def solution_names(root: str | Path) -> dict:
    return dict(_load_names(root).get("names") or {})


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
    own = {k for k, key in (("settings", "settings"), ("edge_exclusions", "excluded_edges")) if key in sol.extra}
    _stale, checks = check_solution(root, sol)
    changed = [c.input for c in checks if c.status != "same" and c.input not in own]
    return bool(changed), changed


def rename_solution(root: str | Path, sid: str, name: str, *, at: str | None = None) -> None:
    """Give a solution a name (the name before kept in the file's edits)."""
    with project_writer(root):
        if sid not in {r.id for r in load_solutions(root)}:
            raise ValueError(f"no solution {sid!r}")
        name = check_solution_name(root, name, sid)
        p = _names_path(root)
        doc = _load_names(root)
        names = doc.setdefault("names", {})
        doc.setdefault("edits", []).append({"at": at or edit_timestamp(), "op": "rename solution", "target": sid,
                                            "before": names.get(sid), "after": name})
        names[sid] = name
        store_payload(p, SOLUTION_NAMES, doc, root=root)


def solution_label(sid: str | None, names: dict) -> str:
    if sid is None:
        return "—"
    if sid == ACTIVE_SOLUTION:
        return "in use (no record)"
    return names.get(sid, f"#{sid}")


def next_solution_id(root: str | Path) -> str:
    from cloudet.data.registration_files import registration_dir

    n = [int(m.group(1)) for r in load_solutions(root) if (m := _ID.match(r.id))]
    reg = registration_dir(root)
    n += [int(m.group(1)) for f in (glob_files(reg, "transforms_s*.json") if reg.is_dir() else [])
          if (m := _ID.match(f.stem[len("transforms_"):]))]
    number = reserve_number(root, solutions_dir(root) / ".next-id", max(n, default=0) + 1)
    return f"s{number:04d}"


def keep_solution(root: str | Path, res, versions: dict, *, name: str = "", note: str = "") -> tuple[SavedSolution, str]:
    """Save an adjustment (:class:`cloudet.register.results.RegistrationResult`) as a solution: kept
    (transforms_<id>.json, not the one in use), then its record — once the record is written it is saved — then its
    name. Returns (the solution, why the name was not given: "" when it was). ``versions``: the inputs' versions
    taken when the adjustment read them. The name is checked before anything is written."""
    with project_writer(root):
        from cloudet.data.overlap_exclusions import exclusions_doc
        from cloudet.data.registration_files import load_registration, transforms_path
        from cloudet.register.adjustment_inputs import observation_kinds
        from cloudet.register.results import save_registration

        if name:
            name = check_solution_name(root, name)
        sid = next_solution_id(root)
        record_solution(sid, versions)  # its inputs readable, before anything is written
        save_registration(root, res, name=sid)
        doc = load_registration(root, sid)
        markers = getattr(res, "markers", None)
        left = sorted([o.scan, o.marker, o.kind] for o in (markers.observations if markers is not None else ())
                      if not o.use)
        sol = record_solution(sid, versions, note=note, adjustment_id=doc["adjustment_id"],
                              transforms=transforms_path(root, sid).name, settings=asdict(res.params),
                              kinds=observation_kinds(res.params), excluded_edges=exclusions_doc(res.edge_exclusions),
                              excluded_scans=list(res.excluded), left_out_markers=left,
                              **({"observation_versions": doc["observation_versions"]} if "observation_versions" in doc else {}))
        save_solution(root, sol, inputs=getattr(res, "inputs", ()))  # saved from here on
        if name:
            try:
                rename_solution(root, sid, name)
            except (OSError, ValueError) as e:
                return sol, str(e)
        return sol, ""


def keep_in_use(root: str | Path, *, at: str | None = None) -> SavedSolution | None:
    """The solution in use without a record (transforms.json made before solutions were recorded) kept as one,
    before anything replaces it in Measure: its files copied to transforms_<id>.json and its covariance files,
    its record marked as made before (its inputs' versions are not known). None when the one in use has a record
    or there is none."""
    with project_writer(root):
        import shutil

        from cloudet.data.registration_files import (
            covariance_path,
            load_registration,
            perfect_photogrammetry_path,
            transforms_path,
        )

        doc = load_registration(root)
        if doc is None or measure_solution(root) != ACTIVE_SOLUTION:
            return None
        sid = next_solution_id(root)
        for path_for in (covariance_path, perfect_photogrammetry_path, transforms_path):
            if path_for(root).is_file():
                target = path_for(root, sid)
                temporary = target.with_name(target.name + ".tmp")
                shutil.copy2(path_for(root), temporary)
                temporary.replace(target)
        sol = record_solution(sid, {}, at=at, adjustment_id=doc.get("adjustment_id"), transforms=transforms_path(root, sid).name,
                              settings=doc.get("params") or {}, excluded_edges=doc.get("excluded_edges") or [],
                              excluded_scans=doc.get("excluded_scans") or [], inputs_unknown=True,
                              made=str(doc.get("created", "")))
        save_solution(root, sol)
        try:
            rename_solution(root, sid, f"in use until {str(doc.get('created', ''))[:10] or 'replaced'}")
        except (OSError, ValueError):
            pass  # kept all the same; a name can be given in the tab
        return sol


def solution_doc(root: str | Path, sid: str, *, solutions=None) -> dict:
    """A solution's adjustment (its kept transforms_<id>.json, checked to be the one its record names; ``ACTIVE_SOLUTION``:
    transforms.json)."""
    from cloudet.data.registration_files import load_registration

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
    if doc.get("adjustment_id") != sol.extra.get("adjustment_id"):
        raise ValueError(f"solution {sid}: transforms_{sid}.json is another adjustment than its record's")
    return doc


def measure_solution(root: str | Path, sols=None) -> str | None:
    """The solution Measure uses: the one whose adjustment id transforms.json carries (``ACTIVE_SOLUTION``: there is one,
    without a record; None: there is none)."""
    from cloudet.data.registration_files import load_registration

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
    return next((row.id for row in rows if row.extra.get("adjustment_id") == doc.get("adjustment_id")), ACTIVE_SOLUTION)


def use_in_measure(root: str | Path, sid: str) -> dict:
    """Make a solution the one Measure uses (transforms.json): the one before kept in previous/. Refused when its
    adjustment is not whole."""
    with project_writer(root):
        from cloudet.data.registration_files import require_converged_solution
        from cloudet.register.results import use_kept

        if sid == ACTIVE_SOLUTION:
            raise ValueError("the solution in use is in use already")
        require_converged_solution(solution_doc(root, sid))
        keep_in_use(root)  # the one in use without a record is kept as a solution before it leaves Measure
        return use_kept(root, sid)
