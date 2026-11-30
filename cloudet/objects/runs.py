"""A run's record (``objects/runs/<id>.json``): its parent run, when it was made, and the version of each input it
used — the photogrammetry table, the reference points' table, markers.json and the settings. A version is the
SHA-256 of the input's content (of the settings, without the "view" section: how the view draws changes no
result), so a file written again with the same content is the same version and one changed under the same
name is not. :func:`check_run` says, per input, whether it is the same, changed, gone or new since.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from cloudet.objects.model import now
from cloudet.project.osfiles import glob_files

__all__ = ["INPUTS", "InputCheck", "Run", "check_run", "input_versions", "load_runs", "record_run", "runs_dir",
           "save_run"]

RUN_VERSION = 1
# input -> the files it is read from, the first present one (the reference points: objects/references.json once
# there is one; until then the table Register reads them from)
INPUTS = {
    "photogrammetry": ("registration/photogrammetry.json",),
    "references": ("objects/references.json", "cones_import.csv"),
    "markers": ("registration/markers.json",),
    "settings": ("settings.json",),
}
SETTINGS_LEFT_OUT = ("view",)


def runs_dir(root: str | Path) -> Path:
    return Path(root) / "objects" / "runs"


def _digest(path: Path, kind: str) -> str:
    data = path.read_bytes()
    if kind == "settings":
        doc = json.loads(data.decode("utf-8"))
        doc = {k: v for k, v in doc.items() if k not in SETTINGS_LEFT_OUT}
        data = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def input_versions(root: str | Path) -> dict:
    """Each input's version now: {"path", "sha256", "size"}, or {"path": None} when none of its files is there."""
    root = Path(root)
    out = {}
    for kind, names in INPUTS.items():
        f = next((root / n for n in names if (root / n).is_file()), None)
        out[kind] = {"path": None} if f is None else \
            {"path": str(f.relative_to(root)), "sha256": _digest(f, kind), "size": f.stat().st_size}
    return out


@dataclass
class Run:
    id: str
    parent: str | None
    created: str
    inputs: dict
    note: str = ""
    extra: dict = field(default_factory=dict)  # what the run made (its transforms file, …): not read here

    def to_json(self) -> dict:
        return {"version": RUN_VERSION, "id": self.id, "parent": self.parent, "created": self.created,
                "inputs": self.inputs, **({"note": self.note} if self.note else {}), **self.extra}


def record_run(root: str | Path, run_id: str, *, parent: str | None = None, note: str = "",
               at: str | None = None, **extra) -> Run:
    """A run's record with its inputs' versions now (not written: :func:`save_run`)."""
    return Run(str(run_id), parent, at or now(), input_versions(root), note, dict(extra))


def save_run(root: str | Path, run: Run) -> Path:
    d = runs_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{run.id}.json"
    if path.exists():
        raise FileExistsError(f"run {run.id} is recorded already (a run's record is not rewritten)")
    tmp = path.with_name(path.name + ".writing")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run.to_json(), fh, indent=1, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def load_runs(root: str | Path) -> list[Run]:
    d = runs_dir(root)
    out = []
    for f in sorted(glob_files(d, "*.json")) if d.is_dir() else ():
        doc = json.loads(f.read_text(encoding="utf-8"))
        if int(doc.get("version", 1)) > RUN_VERSION:
            raise ValueError(f"{f.name}: run record version {doc.get('version')} is newer than this cloudet reads")
        extra = {k: v for k, v in doc.items() if k not in ("version", "id", "parent", "created", "inputs", "note")}
        out.append(Run(str(doc["id"]), doc.get("parent"), str(doc["created"]), dict(doc["inputs"]),
                       str(doc.get("note", "")), extra))
    return sorted(out, key=lambda r: r.created)


@dataclass(frozen=True)
class InputCheck:
    input: str
    status: str  # same | changed | gone | new | moved (read from another file now, same content or not)
    then: dict
    now: dict


def check_run(root: str | Path, run: Run) -> tuple[bool, list[InputCheck]]:
    """Whether ``run`` is stale (any input not the same as it used), and each input's check."""
    cur = input_versions(root)
    out = []
    for kind in sorted(set(cur) | set(run.inputs)):
        a, b = run.inputs.get(kind, {"path": None}), cur.get(kind, {"path": None})
        if a.get("path") is None and b.get("path") is None:
            st = "same"
        elif a.get("path") is None:
            st = "new"
        elif b.get("path") is None:
            st = "gone"
        elif a["path"] != b["path"]:
            st = "moved"
        else:
            st = "same" if a.get("sha256") == b.get("sha256") else "changed"
        out.append(InputCheck(kind, st, a, b))
    return any(c.status != "same" for c in out), out
