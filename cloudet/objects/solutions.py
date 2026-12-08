"""A solution's record (``objects/solutions/<id>.json``): when it was made and the version of each input it used
(solutions sit side by side: they differ in what they use, none is made from another). The inputs are what the adjustment reads (``registration/inputs.py``, ``adjustment_inputs``): scans.json,
markers.json, the overlaps (``registration/edges/``) and those left out by a decision
(``registration/excluded_edges.json``), the photogrammetry table and its matches to the stickers, the settings — and the reference points' table (``objects/references.json``) once there is one. (Today's
cones_import.csv is not an input: the cones reach the adjustment through markers.json.)

A version is the SHA-256 of the input's content (of the settings, without the "view" section: how the view
draws changes no result; of the overlaps, of every file in the folder), so a file written again with the same
content is the same version and one changed under the same name is not. The versions are taken when the inputs
are read (:func:`input_versions`, by whoever reads them) and given to :func:`record_solution`: a file changed
while the solution computed is then seen as changed. :func:`check_solution` says, per input, whether it is the same, changed,
gone or new since.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from cloudet.project.files import project_writer
from cloudet.project.files import content_digest, read_json, write_json_atomic
from cloudet.objects.model import now
from cloudet.project.osfiles import glob_files

__all__ = ["INPUTS", "InputCheck", "NAMES_FILE", "Solution", "check_solution", "input_versions", "load_solutions",
           "migrate_runs", "record_solution", "runs_left_behind", "save_solution", "solutions_dir"]

SOLUTION_VERSION = 1
NAMES_FILE = "names.json"  # the names given to the solutions, in the same folder (not a solution's record)
# input -> the file (or folder) it is read from
INPUTS = {
    "scans": "scans.json",
    "markers": "registration/markers.json",
    "overlaps": "registration/edges",
    "photogrammetry": "registration/photogrammetry.json",
    "photogrammetry_matches": "registration/photogrammetry_matches.json",
    "settings": "settings.json",
    "references": "objects/references.json",
    "edge_exclusions": "registration/excluded_edges.json",
}
SETTINGS_LEFT_OUT = ("view", "name_rules", "rules")
_RECORD_KEYS = ("version", "id", "created", "inputs", "note")


def solutions_dir(root: str | Path) -> Path:
    return Path(root) / "objects" / "solutions"


def migrate_runs(root: str | Path) -> str:
    """objects/runs/ (and objects/run_names.json) of a project opened before solutions were named so, moved once to
    objects/solutions/ (and its names.json). Returns what it says ("" when there was nothing to move)."""
    root = Path(root)
    old, new = root / "objects" / "runs", solutions_dir(root)
    names_old = root / "objects" / "run_names.json"
    said = []
    if old.is_dir() and not new.exists():
        os.rename(old, new)
        said.append("objects/runs/ → objects/solutions/")
    if names_old.is_file() and new.is_dir() and not (new / NAMES_FILE).exists():
        os.rename(names_old, new / NAMES_FILE)
        said.append(f"objects/run_names.json → objects/solutions/{NAMES_FILE}")
    if said:
        return "moved once (runs are called solutions now): " + "; ".join(said)
    return runs_left_behind(root)


def runs_left_behind(root: str | Path) -> str:
    """What is said when objects/runs/ (or objects/run_names.json) is still there beside objects/solutions/: it is
    not read (its records were not moved: both folders were there); "" otherwise."""
    root = Path(root)
    left = [n for n in ("objects/runs", "objects/run_names.json") if (root / n).exists()]
    if left and solutions_dir(root).is_dir():
        return (f"{' and '.join(left)} still there beside objects/solutions/: not read (both were there, nothing "
                "was moved): move its records into objects/solutions/ by hand")
    return ""


def _digest(path: Path, kind: str, recorded=None) -> str:
    recorded = {} if recorded is None else recorded
    if path.is_dir():
        h = hashlib.sha256()
        files = sorted(f for f in recorded if f.parent == path.resolve())
        files = sorted(set(files) | {f.resolve() for f in glob_files(path, "*")})
        for f in files:
            if f in recorded or f.is_file():
                data = recorded[f] if f in recorded else f.read_bytes()
                h.update(f.name.encode("utf-8") + b"\0" + bytes.fromhex(content_digest(data)))
        return h.hexdigest()
    key = path.resolve()
    data = recorded[key] if key in recorded else path.read_bytes()
    if kind == "scans":
        doc = json.loads(data)
        if "positions" in doc:
            doc["positions"] = sorted(p["id"] for p in doc["positions"]
                                      if any(s.get("position_id") == p["id"] for s in doc["scans"]))
            data = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if kind == "settings":
        doc = json.loads(data.decode("utf-8"))
        doc = {k: v for k, v in doc.items() if k not in SETTINGS_LEFT_OUT}
        data = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return content_digest(data)


def input_versions(root: str | Path, *, recorded=None) -> dict:
    """Each input's version now: {"path", "sha256"}; {"path": None} when it is not there; {"path", "error"} when
    it cannot be read (said, not taken as any version)."""
    root = Path(root)
    out = {}
    for kind, name in INPUTS.items():
        f = root / name
        if not f.exists() and (recorded is None or f.resolve() not in recorded):
            out[kind] = {"path": None}
            continue
        try:
            out[kind] = {"path": name, "sha256": _digest(f, kind, recorded)}
        except (OSError, ValueError) as e:
            out[kind] = {"path": name, "error": f"{type(e).__name__}: {e}"}
    return out


@dataclass
class Solution:
    id: str
    created: str
    inputs: dict
    note: str = ""
    extra: dict = field(default_factory=dict)  # what the solution made (its transforms file, …): not read here

    def to_json(self) -> dict:
        extra = {k: v for k, v in self.extra.items() if k not in _RECORD_KEYS}
        return {**extra, "version": SOLUTION_VERSION, "id": self.id, "created": self.created,
                "inputs": self.inputs, **({"note": self.note} if self.note else {})}


def record_solution(solution_id: str, inputs: dict, *, note: str = "", at: str | None = None, **extra) -> Solution:
    """A solution's record (not written: :func:`save_solution`). ``inputs``: :func:`input_versions` taken when it
    read its inputs — not now, so that a file changed while it computed is seen as changed."""
    bad = [k for k, v in inputs.items() if "error" in v]
    if bad:
        raise ValueError(f"solution {solution_id}: inputs that could not be read: {', '.join(bad)}")
    return Solution(str(solution_id), at or now(), dict(inputs), note, dict(extra))


def save_solution(root: str | Path, sol: Solution) -> Path:
    with project_writer(root):
        path = solutions_dir(root) / f"{sol.id}.json"
        if path.exists() or sol.id == Path(NAMES_FILE).stem:
            raise FileExistsError(f"solution {sol.id} is recorded already (a solution's record is not rewritten)")
        return write_json_atomic(path, sol.to_json(), indent=1, sync=True)


def load_solutions(root: str | Path) -> list[Solution]:
    d = solutions_dir(root)
    out = []
    for f in sorted(glob_files(d, "*.json")) if d.is_dir() else ():
        if f.name == NAMES_FILE:
            continue
        doc = read_json(f, encoding="utf-8")
        if int(doc.get("version", 1)) > SOLUTION_VERSION:
            raise ValueError(f"{f.name}: solution record version {doc.get('version')} is newer than this cloudet reads")
        extra = {k: v for k, v in doc.items() if k not in _RECORD_KEYS}  # an old record's "parent" too: not read
        out.append(Solution(str(doc["id"]), str(doc["created"]), dict(doc["inputs"]), str(doc.get("note", "")), extra))
    return sorted(out, key=lambda r: r.created)


@dataclass(frozen=True)
class InputCheck:
    input: str
    status: str  # same | changed | gone | new | unreadable
    then: dict
    now: dict


def check_solution(root: str | Path, run: Solution) -> tuple[bool, list[InputCheck]]:
    """Whether a solution is stale (any input not the same as it used, or not readable now), and each input's
    check."""
    cur = input_versions(root)
    out = []
    for kind in sorted(set(cur) | set(run.inputs)):
        a, b = run.inputs.get(kind, {"path": None}), cur.get(kind, {"path": None})
        if "error" in b:
            st = "unreadable"
        elif a.get("path") is None and b.get("path") is None:
            st = "same"
        elif a.get("path") is None:
            st = "new"
        elif b.get("path") is None:
            st = "gone"
        else:
            st = "same" if a.get("sha256") == b.get("sha256") else "changed"
        out.append(InputCheck(kind, st, a, b))
    return any(c.status != "same" for c in out), out
