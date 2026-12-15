"""Saved solutions and their recorded input versions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.input_versions import INPUTS, input_versions, observation_version_changes
from cloudet.data.records import UnsupportedRecord, edit_timestamp
from cloudet.data.osfiles import glob_files
from cloudet.data.formats import SOLUTION, load_payload, store_payload

__all__ = ["InputCheck", "NAMES_FILE", "SavedSolution", "check_solution", "load_solutions",
           "record_solution", "runs_left_behind", "save_solution", "solutions_dir"]

SOLUTION_VERSION = 1
NAMES_FILE = "names.json"  # the names given to the solutions, in the same folder (not a solution's record)
_RECORD_KEYS = ("version", "id", "created", "inputs", "note")


def solutions_dir(root: str | Path) -> Path:
    """Locate the directory of saved solutions for a project."""
    return Path(root) / "objects" / "solutions"


def runs_left_behind(root: str | Path) -> str:
    """Name old records shadowed by same-ID records in the current folder."""
    original_dir = Path(root) / "objects" / "runs"
    current_dir = solutions_dir(root)
    if not original_dir.is_dir() or not current_dir.is_dir():
        return ""
    labels = sorted(path.stem for path in glob_files(original_dir, "*.json")
                    if (current_dir / path.name).is_file() and not path.name.endswith(".bak.json"))
    return "Earlier copies of these solutions are kept in their original folder: " + ", ".join(labels) if labels else ""


@dataclass
class SavedSolution:
    """Store one adjustment's input versions and result metadata."""

    id: str
    created: str
    inputs: dict
    note: str = ""
    extra: dict = field(default_factory=dict)  # what the solution made (its transforms file, …): not read here

    def solution_payload(self) -> dict:
        """Encode the saved solution without losing extra fields."""
        extra = {key: value for key, value in self.extra.items() if key not in _RECORD_KEYS}
        return {**extra, "version": SOLUTION_VERSION, "id": self.id, "created": self.created,
                "inputs": self.inputs, **({"note": self.note} if self.note else {})}


def record_solution(solution_id: str, inputs: dict, *, note: str = "", at: str | None = None, **extra) -> SavedSolution:
    """A solution's record (not written: :func:`save_solution`). ``inputs``: :func:`input_versions` taken when it
    read its inputs — not now, so that a file changed while it computed is seen as changed."""
    unreadable = [kind for kind, version in inputs.items() if "error" in version]
    if unreadable:
        raise ValueError(f"solution {solution_id}: inputs that could not be read: {', '.join(unreadable)}")
    return SavedSolution(str(solution_id), at or edit_timestamp(), dict(inputs), note, dict(extra))


def save_solution(root: str | Path, sol: SavedSolution, *, inputs=()) -> Path:
    """Write one solution without replacing a previously used identity."""
    with project_writer(root):
        path = solutions_dir(root) / f"{sol.id}.json"
        if path.exists() or (Path(root) / "objects" / "runs" / path.name).exists() or sol.id == Path(NAMES_FILE).stem:
            raise FileExistsError(f"solution {sol.id} is recorded already (a solution's record is not rewritten)")
        return store_payload(path, SOLUTION, sol.solution_payload(), root=root, inputs=inputs)


def load_solutions(root: str | Path) -> list[SavedSolution]:
    """Return saved solutions ordered by their recorded creation time."""
    current = solutions_dir(root)
    paths = {path.name: path for path in _solution_records(current)}
    if any(path.name not in paths for path in _solution_records(Path(root) / "objects" / "runs")):
        raise UnsupportedRecord("Some solutions need conversion. Run cloudet migrate before opening them.")
    solutions = [_decode_solution_record(paths[name]) for name in sorted(paths)]
    return sorted(solutions, key=lambda entry: entry.created)


def _solution_records(directory):
    return (path for path in glob_files(directory, "*.json")
            if path.name != NAMES_FILE and not path.name.endswith(".bak.json"))


def load_solution_entry(root, identity):
    """Read one saved solution record, without reading the other selections."""
    if not identity or Path(identity).name != identity or identity == Path(NAMES_FILE).stem:
        return None
    filename = f"{identity}.json"
    path = solutions_dir(root) / filename
    if path.is_file():
        entry = _decode_solution_record(path)
        if entry.id != identity:
            raise ValueError(f"{path.name}: the solution ID differs from its filename")
        return entry
    if (Path(root) / "objects" / "runs" / filename).is_file():
        raise UnsupportedRecord(f"{filename}: run cloudet migrate before opening this solution.")
    return None


def _decode_solution_record(path):
    doc = load_payload(path, SOLUTION)
    if int(doc.get("version", 1)) > SOLUTION_VERSION:
        raise ValueError(f"{path.name}: solution record version {doc.get('version')} is newer than this cloudet reads")
    extra = {key: value for key, value in doc.items() if key not in _RECORD_KEYS}
    return SavedSolution(str(doc["id"]), str(doc["created"]), dict(doc["inputs"]), str(doc.get("note", "")), extra)


@dataclass(frozen=True)
class InputCheck:
    """Compare the recorded and current versions of a single input."""

    input: str
    status: str  # same | changed | gone | new | unreadable
    then: dict
    now: dict


def solution_owned_inputs(metadata):
    """List inputs kept in the solution independently of the project's next Adjust."""
    return {name for name, key in (("settings", "settings"), ("edge_exclusions", "excluded_edges"))
            if key in metadata}


def check_solution(root: str | Path, run: SavedSolution) -> tuple[bool, list[InputCheck]]:
    """Whether a solution is stale (any input not the same as it used, or not readable now), and each input's
    check."""
    observations = run.extra.get("observation_versions")
    if observations is not None:
        return _check_calculation_inputs(root, run, observations)
    current_inputs = input_versions(root, photo_objects="photo_objects" in run.inputs)
    checks = []
    for kind in sorted(set(current_inputs) | set(run.inputs)):
        recorded_input, current_input = run.inputs.get(kind, {"path": None}), current_inputs.get(kind, {"path": None})
        if "error" in current_input:
            status = "unreadable"
        elif recorded_input.get("path") is None and current_input.get("path") is None:
            status = "same"
        elif recorded_input.get("path") is None:
            status = "new"
        elif current_input.get("path") is None:
            status = "gone"
        else:
            status = "same" if recorded_input.get("sha256") == current_input.get("sha256") else "changed"
        checks.append(InputCheck(kind, status, recorded_input, current_input))
    return any(check.status != "same" for check in checks), checks


def _check_calculation_inputs(root, run, observations):
    changes = observation_version_changes(root, observations)
    checks = []
    for kind, path in INPUTS.items():
        if kind == "photo_objects" and "photo_objects" not in run.inputs:
            continue
        related_states = {state for observed, state in changes.items()
                          if observed == path or observed.startswith(path + "/")}
        status = "unreadable" if "unreadable" in related_states else "changed" if related_states else "same"
        recorded_input = run.inputs.get(kind, {"path": None})
        current_input = recorded_input if status == "same" else {"path": path}
        checks.append(InputCheck(kind, status, recorded_input, current_input))
    return bool(changes), checks
