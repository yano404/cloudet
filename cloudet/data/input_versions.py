"""Identify the project inputs used by an operation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import content_digest, json_bytes, read_bytes
from cloudet.data.osfiles import glob_files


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


def _semantic_payload(doc):
    if isinstance(doc, dict) and "format" in doc:
        return {**doc["body"], "version": doc["version"], "units": doc["units"]}
    return doc


def _digest(path: Path, kind: str, recorded=None) -> str:
    recorded = {} if recorded is None else recorded
    if path.is_dir():
        h = hashlib.sha256()
        files = sorted(f for f in recorded if f.parent == path.resolve())
        files = sorted(set(files) | {f.resolve() for f in glob_files(path, "*")})
        for f in files:
            if not f.name.endswith('.bak.json') and (f in recorded or f.is_file()):
                data = recorded[f] if f in recorded else f.read_bytes()
                h.update(f.name.encode("utf-8") + b"\0" + bytes.fromhex(content_digest(data)))
        return h.hexdigest()
    key = path.resolve()
    data = recorded[key] if key in recorded else path.read_bytes()
    if kind == "scans":
        doc = _semantic_payload(json.loads(data))
        if "positions" in doc:
            doc["positions"] = sorted(p["id"] for p in doc["positions"]
                                      if any(s.get("position_id") == p["id"] for s in doc["scans"]))
            data = json_bytes(doc, separators=(",", ":"), ensure_ascii=False)
    if kind == "settings":
        doc = _semantic_payload(json.loads(data.decode("utf-8")))
        doc = {k: v for k, v in doc.items() if k not in SETTINGS_LEFT_OUT}
        data = json_bytes(doc, separators=(",", ":"), ensure_ascii=False)
    return content_digest(data)


def input_versions(root: str | Path, *, recorded=None, index_only: bool = False) -> dict:
    """Each input's version now: {"path", "sha256"}; {"path": None} when it is not there; {"path", "error"} when
    it cannot be read (said, not taken as any version)."""
    root = Path(root)
    recorded = {} if recorded is None else recorded
    out = {}
    for kind, name in INPUTS.items():
        f = root / name
        if not f.exists() and (recorded is None or f.resolve() not in recorded):
            out[kind] = {"path": None}
            continue
        try:
            if kind == "overlaps":
                index = f / "index.json"
                if index.is_file() or index.resolve() in recorded:
                    data = recorded.get(index.resolve())
                    data = read_bytes(index) if data is None else data
                    document = json.loads(data.decode("utf-8-sig"))
                    generation = document.get("body", document).get("generation")
                    if index_only:
                        out[kind] = {"path": name, "sha256": content_digest(data)}
                        continue
                elif index_only:
                    out[kind] = {"path": None}
                    continue
                else:
                    generation = None
            else:
                generation = None
            out[kind] = {"path": name, "sha256": _digest(f, kind, recorded)}
            if generation is not None:
                out[kind]["generation"] = generation
        except (OSError, ValueError) as e:
            out[kind] = {"path": name, "error": f"{type(e).__name__}: {e}"}
    return out


@dataclass(frozen=True)
class InputSnapshot:
    """Record bytes captured while reading the inputs of one operation."""

    root: Path
    records: dict[Path, bytes]

    def versions(self) -> dict:
        """Return input versions using the captured bytes where available."""
        return input_versions(self.root, recorded=self.records)

    def require(self, provenance: list[dict]) -> None:
        """Verify the observations read for a saved computation."""
        paths = set(INPUTS.values()) - {INPUTS["overlaps"], INPUTS["settings"], INPUTS["edge_exclusions"]}
        prefix = INPUTS["overlaps"] + "/"
        relevant = [entry for entry in provenance
                    if entry["path"] in paths or entry["path"].startswith(prefix)]
        if not relevant:
            raise ValueError("the solution has no verifiable inputs; Adjust again")
        for entry in relevant:
            path = (self.root / entry["path"]).resolve()
            data = self.records.get(path)
            if data is None or content_digest(data) != entry["digest"]:
                raise ValueError(f"adjusting again does not give this adjustment: {entry['path']} changed since "
                                 "the solution was made; Adjust again")

    def require_current(self) -> None:
        """Reject publication when a recorded project input has changed."""
        tracked = {(self.root / relative).resolve() for relative in INPUTS.values()}
        overlap_parent = (self.root / INPUTS["overlaps"]).resolve()
        for path, previous in self.records.items():
            if path not in tracked and path.parent != overlap_parent:
                continue
            try:
                current = read_bytes(path)
            except FileNotFoundError:
                current = None
            if current != previous:
                raise ValueError(f"{path.name} changed during the computation; its result was not saved")
