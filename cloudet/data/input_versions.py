"""Identify the project inputs used by an operation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import partial
from os.path import abspath
from pathlib import Path

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.calculation_values import VALUE_VERSION, calculation_input_version, registered_matching_frame
from cloudet.data.exports import EXPORT_CONVERSION_SOURCE, export_record, export_record_format
from cloudet.data.files import content_digest, json_bytes, read_bytes
from cloudet.data.formats import MARK_PLANE, MATCHES, OBJECTS, PHOTOGRAMMETRY, RECIPE, SETTINGS, load_payload
from cloudet.data.mark_planes.paths import PLANE_CONVERSION_ORIGIN, is_saved_plane_record
from cloudet.data.osfiles import glob_files
from cloudet.data.device_positions import same_converted_position_input
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import UnsupportedRecord, original_record_digest, record_backup_paths, record_inputs
from cloudet.data.registration_files import load_registration
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT


# input -> the file (or folder) it is read from
INPUTS = {
    "scans": "scans.json",
    "markers": "registration/markers.json",
    "overlaps": "registration/edges",
    "photogrammetry": "registration/photogrammetry.json",
    "photogrammetry_matches": "registration/photogrammetry_matches.json",
    "settings": "settings.json",
    "references": "objects/references.json",
    "photo_objects": "objects/objects.json",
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
        files = sorted(f for f, data in recorded.items() if data is not None and f.parent == path.resolve())
        files = sorted(set(files) | {f.resolve() for f in glob_files(path, "*")})
        for f in files:
            if not f.name.endswith(".bak.json"):
                data = recorded.get(f)
                if data is not None or (f not in recorded and f.is_file()):
                    h.update(f.name.encode("utf-8") + b"\0" + bytes.fromhex(
                        content_digest(data if data is not None else f.read_bytes())))
        return h.hexdigest()
    key = path.resolve()
    data = recorded[key] if key in recorded else path.read_bytes()
    return record_input_fingerprint(data, kind)


def record_input_fingerprint(data: bytes, kind: str) -> str:
    """Identify the content of a record in the file versions kept with a solution."""
    if kind == "scans":
        doc = _semantic_payload(json.loads(data))
        if "positions" in doc:
            doc["positions"] = sorted(p["id"] for p in doc["positions"]
                                      if any(s.get("position_id") == p["id"] for s in doc["scans"]))
            data = json_bytes(doc, separators=(",", ":"), ensure_ascii=False)
    if kind == "photo_objects":
        from cloudet.data.photo_exclusions import photo_objects_from_document

        objects = photo_objects_from_document(_semantic_payload(json.loads(data)))
        data = json_bytes(sorted((obj.id, sorted(obj.points)) for obj in objects), separators=(",", ":"),
                          ensure_ascii=False)
    if kind == "settings":
        doc = _semantic_payload(json.loads(data.decode("utf-8")))
        doc = {k: v for k, v in doc.items() if k not in SETTINGS_LEFT_OUT}
        data = json_bytes(doc, separators=(",", ":"), ensure_ascii=False)
    return content_digest(data)


def input_versions(root: str | Path, *, recorded=None, index_only: bool = False, photo_objects: bool = False) -> dict:
    """Each input's version now: {"path", "sha256"}; {"path": None} when it is not there; {"path", "error"} when
    it cannot be read (said, not taken as any version)."""
    root = Path(root)
    recorded = {} if recorded is None else recorded
    out = {}
    for kind, name in INPUTS.items():
        f = root / name
        key = f.resolve()
        if kind == "photo_objects" and not (photo_objects or key in recorded):
            continue
        if (key in recorded and recorded[key] is None) or (key not in recorded and not f.exists()):
            out[kind] = {"path": None}
            continue
        try:
            if kind == "overlaps":
                index = f / "index.json"
                key = index.resolve()
                if (key in recorded and recorded[key] is not None) or (key not in recorded and index.is_file()):
                    data = recorded[key] if key in recorded else read_bytes(index)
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


_OBSERVATION_PATHS = set(INPUTS.values()) - {INPUTS["overlaps"], INPUTS["settings"], INPUTS["edge_exclusions"]}


def is_observation_input(relative: str) -> bool:
    """Whether a project-relative record is an input to observation prediction."""
    return relative in _OBSERVATION_PATHS or relative.startswith(INPUTS["overlaps"] + "/")



def _saved_input_with_digest(backups, expected, kind):
    for path in backups:
        try:
            previous = read_bytes(path)
        except FileNotFoundError:
            continue
        if content_digest(previous) == expected:
            return backup_contents(path, kind, original=previous)
    return None


def _same_saved_input(root, relative, data, expected, kind, *, measurement=False):
    backups = record_backup_paths(Path(root) / relative)
    previous = _saved_input_with_digest(backups, expected, kind)
    return previous is not None and (calculation_input_version(root, relative, data, measurement=measurement)
                                     == calculation_input_version(root, relative, previous, measurement=measurement))


def _converted_backup_pairs(path, kind):
    for backup in record_backup_paths(path):
        try:
            original = read_bytes(backup)
        except FileNotFoundError:
            continue
        converted = backup_contents(backup, kind, original=original)
        if converted != original:
            yield original, converted


def same_converted_solution_settings(root, expected, current):
    """Compare an earlier settings fingerprint against its converted values."""
    path = Path(root) / INPUTS["settings"]
    try:
        return any(record_input_fingerprint(original, "settings") == expected
                   and record_input_fingerprint(converted, "settings") == current
                   for original, converted in _converted_backup_pairs(path, SETTINGS))
    except (OSError, ValueError, KeyError):
        return False


def _same_converted_measurement_settings(root, entry, data, acquisition):
    if data is None:
        return False
    relative = INPUTS["settings"]
    path = Path(root) / relative
    options = {"measurement": True, "acquisition": acquisition}
    for original, converted in _converted_backup_pairs(path, SETTINGS):
        if content_digest(original) == entry["digest"]:
            return (calculation_input_version(root, relative, data, **options) ==
                    calculation_input_version(root, relative, converted, **options))
    return False


def _matches_legacy_version(root, relative, data, expected):
    path = Path(root) / relative
    _, *backups = record_backup_paths(path)
    previous = _saved_input_with_digest(backups, expected, MATCHES)
    if previous is None:
        return False
    if calculation_input_version(root, relative, data) == calculation_input_version(root, relative, previous):
        return True
    return registered_matching_frame(root, load_registration(root), current=data, previous=previous)


def _observation_digest(root, relative: str, data: bytes | None, expected=None) -> str | None:
    if data is None:
        return None
    if expected is None:
        return calculation_input_version(root, relative, data)
    use_values = isinstance(expected, str) and expected.startswith(VALUE_VERSION)
    if use_values:
        digest = calculation_input_version(root, relative, data)
    else:
        kind = next((name for name in ("scans", "photo_objects") if INPUTS[name] == relative), "")
        digest = record_input_fingerprint(data, kind)
    if digest != expected and same_converted_position_input(root, relative, data, expected):
        return expected
    if use_values:
        return digest
    if digest != expected and relative == INPUTS["photogrammetry"]:
        if _same_saved_input(root, relative, data, expected, PHOTOGRAMMETRY):
            return expected
    if (digest != expected and relative == INPUTS["photogrammetry_matches"]
            and _matches_legacy_version(root, relative, data, expected)):
        return expected
    return digest


def _version_changes(root, versions, digest):
    changed = {}
    for relative, expected in versions.items():
        try:
            try:
                data = read_bytes(Path(root) / relative)
            except FileNotFoundError:
                data = None
            current = digest(relative, data, expected)
        except (OSError, ValueError):
            changed[relative] = "unreadable"
            continue
        if current != expected:
            changed[relative] = "changed"
    return changed


def observation_version_changes(root: str | Path, versions: dict[str, str | None]) -> dict[str, str]:
    """Compare the recorded observation versions, including those saved by older versions."""
    return _version_changes(root, versions, partial(_observation_digest, root))


def measurement_provenance(root, records):
    """Describe a measured input both as read and by its calculation values."""
    root = Path(root).resolve()
    versions = record_inputs(root, records)
    acquired = any(path.name == "face_acquisition.json" and data is not None for path, data in records.items())
    for version in versions:
        relative = version["path"]
        data = records[Path(abspath(root / relative))]
        acquisition = acquired and relative in (INPUTS["markers"], INPUTS["settings"])
        signature = calculation_input_version(root, relative, data, measurement=True,
                                              byte_digest=version["digest"], acquisition=acquisition)
        if signature is not None:
            version["values"] = signature
        if acquisition:
            version["face_acquisition"] = True
    return versions


def measurement_version_changes(root, provenance):
    """Find changes that can invalidate a saved measurement."""
    entries = {entry["path"]: entry for entry in provenance}
    versions = {path: entry.get("values", entry["digest"] if entry.get("present", True) else None)
                for path, entry in entries.items()}

    def digest(relative, data, expected):
        acquisition = entries[relative].get("face_acquisition") is True
        if isinstance(expected, str) and expected.startswith(VALUE_VERSION):
            current = calculation_input_version(root, relative, data, measurement=True,
                                                acquisition=acquisition)
        else:
            current = None if data is None else content_digest(data)
        if current != expected and same_converted_position_input(root, relative, data, expected,
                                                                 measurement=True, acquisition=acquisition):
            return expected
        if current != expected and relative == INPUTS["settings"]:
            if _same_converted_measurement_settings(root, entries[relative], data, acquisition):
                return expected
        if current != expected and _same_converted_geometry(root, relative, data, expected):
            return expected
        if current == expected or relative != INPUTS["photo_objects"] or data is None or expected is None:
            return current

        original_digest = entries[relative]["digest"]
        if content_digest(data) == original_digest:
            return expected
        if _same_saved_input(root, relative, data, original_digest, OBJECTS, measurement=True):
            return expected
        return current

    return _version_changes(root, versions, digest)


def _same_converted_geometry(root, relative, data, expected):
    path = Path(root) / relative
    if data is None or expected is None or path.suffix != ".json":
        return False
    if is_saved_plane_record(path):
        original = original_record_digest(path, MARK_PLANE, data, PLANE_CONVERSION_ORIGIN)
        return original is not None and expected in (original, VALUE_VERSION + original)
    if export_record(path, FACE_RECIPE_EXPORT, data) is not None:
        original = original_record_digest(path, export_record_format(FACE_RECIPE_EXPORT), data, EXPORT_CONVERSION_SOURCE)
        return original is not None and expected in (original, VALUE_VERSION + original)
    try:
        current = load_payload(path, RECIPE, contents=data)
    except UnsupportedRecord:
        return False
    for original, converted in _converted_backup_pairs(path, RECIPE):
        digest = content_digest(original)
        if expected in (digest, VALUE_VERSION + digest):
            return current == load_payload(path, RECIPE, contents=converted)
    return False


class AdjustmentInputsUnavailable(CalculationRefused):
    """The operation cannot verify the adjustment's original observation inputs."""


@dataclass(frozen=True)
class InputSnapshot:
    """Record bytes and known absences captured while reading one operation's inputs."""

    root: Path
    records: dict[Path, bytes | None]

    def versions(self) -> dict:
        """Return the project input versions using captured bytes where available."""
        return input_versions(self.root, recorded=self.records)

    def _observations(self) -> dict[str, bytes | None]:
        root = self.root.resolve()
        return {path.relative_to(root).as_posix(): data
                for path, data in self.records.items()
                if path.is_relative_to(root) and is_observation_input(path.relative_to(root).as_posix())}

    def observation_versions(self) -> dict[str, str | None]:
        """Return the versions of precisely the observation records this calculation read."""
        return {relative: _observation_digest(self.root, relative, data)
                for relative, data in self._observations().items()}

    def require(self, provenance: list[dict], *, observations: dict | None = None) -> None:
        """Verify the observation versions needed to reproduce an adjustment."""
        if observations is None:
            expected = {entry["path"]: entry["digest"] if entry.get("present", True) else None
                        for entry in provenance if is_observation_input(entry["path"])}
            actual = {relative: None if data is None else content_digest(data)
                      for relative, data in self._observations().items()}
        else:
            expected = observations
            actual = {relative: _observation_digest(self.root, relative, data, expected.get(relative))
                      for relative, data in self._observations().items()}
        if not expected:
            raise AdjustmentInputsUnavailable("the solution has no verifiable inputs; Adjust again")
        for relative in sorted(expected.keys() | actual.keys()):
            if actual.get(relative) != expected.get(relative):
                if relative.startswith(INPUTS["overlaps"] + "/"):
                    raise AdjustmentInputsUnavailable("The saved overlaps used by this solution have changed.")
                raise AdjustmentInputsUnavailable(f"adjusting again does not give this adjustment: {relative} changed since "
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
                raise AdjustmentInputsUnavailable(f"{path.name} changed during the computation; its result was not saved")
