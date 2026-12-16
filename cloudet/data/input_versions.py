"""Identify the project inputs used by an operation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from os.path import abspath
from pathlib import Path

from cloudet.data.photo_exclusions import photo_objects_from_document
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.calculation_values import calculation_input_version, fitted_photo_input_version, registration_settings_values
from cloudet.data.files import content_digest, json_bytes, json_digest, read_bytes
from cloudet.data.formats import (
    EXCLUSIONS, MARKERS, MATCHES, OBJECTS, PHOTOGRAMMETRY, REFERENCES, SCANS, SETTINGS, validate_current_payload,
)
from cloudet.data.osfiles import glob_files
from cloudet.data.overlap_files import read_overlap_index
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_from_payload, photogrammetry_path
from cloudet.data.records import UnsupportedRecord, read_record, record_inputs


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

_VALUE_FINGERPRINT_FORMATS = {"scans": SCANS, "photo_objects": OBJECTS, "settings": SETTINGS}
_FINGERPRINT_FORMATS = {
    **_VALUE_FINGERPRINT_FORMATS,
    "markers": MARKERS,
    "photogrammetry": PHOTOGRAMMETRY,
    "photogrammetry_matches": MATCHES,
    "references": REFERENCES,
    "edge_exclusions": EXCLUSIONS,
}


def overlap_folder_fingerprint(folder: Path, captured) -> str:
    """Identify the overlap files by name and bytes, using any captured contents."""
    digest = hashlib.sha256()
    folder = folder.resolve()
    captured_files = {entry for entry, data in captured.items() if data is not None and entry.parent == folder}
    disk_files = {entry.resolve() for entry in glob_files(folder, "*")}
    for entry in sorted(captured_files | disk_files):
        if not entry.name.endswith(".bak.json"):
            data = captured.get(entry)
            if data is not None or (entry not in captured and entry.is_file()):
                digest.update(entry.name.encode("utf-8") + b"\0" + bytes.fromhex(
                    content_digest(data if data is not None else entry.read_bytes())))
    return digest.hexdigest()


def _digest(path: Path, kind: str, captured) -> str:
    record_path = path.resolve()
    data = captured[record_path] if record_path in captured else path.read_bytes()
    record_format = _FINGERPRINT_FORMATS.get(kind)
    if record_format is None:
        return content_digest(data)
    document = read_record(path, record_format, contents=data)
    payload = validate_current_payload(path, record_format, document)
    if kind == "photogrammetry":
        photogrammetry_from_payload(path, payload)
    return _record_input_fingerprint(data, kind, {**document["body"], "version": document["version"], "units": document["units"]})


def file_states_version(files):
    """Identify the ordered file paths and stat evidence captured during a session."""
    return json_digest([(str(path), None if version is None else asdict(version)) for path, version in files])


def _record_input_fingerprint(data, kind, document):
    if kind == "scans":
        if "positions" in document:
            document["positions"] = sorted(
                position["id"] for position in document["positions"]
                if any(scan.get("position_id") == position["id"] for scan in document["scans"])
            )
            data = json_bytes(document, separators=(",", ":"), ensure_ascii=False)
    if kind == "photo_objects":
        objects = photo_objects_from_document(document)
        assignments = sorted((object_group.id, sorted(object_group.points)) for object_group in objects)
        data = json_bytes(assignments, separators=(",", ":"), ensure_ascii=False)
    if kind == "settings":
        document = registration_settings_values(document)
        data = json_bytes(document, separators=(",", ":"), ensure_ascii=False)
    return content_digest(data)


def input_versions(root: str | Path, *, recorded=None, index_only: bool = False, photo_objects: bool = False) -> dict:
    """Identify each input by the captured bytes where available, else by its file.

    An absent input has no path. An unreadable input has a path and error
    in place of a digest. A captured absence takes precedence over a file
    written after the capture.
    """
    root = Path(root)
    recorded = {} if recorded is None else recorded
    versions = {}
    for kind, relative_path in INPUTS.items():
        input_path = root / relative_path
        record_path = input_path.resolve()
        if kind == "photo_objects" and not (photo_objects or record_path in recorded):
            continue
        if (record_path in recorded and recorded[record_path] is None) or (record_path not in recorded and not input_path.exists()):
            versions[kind] = {"path": None}
            continue
        try:
            if kind == "overlaps":
                index_path = input_path / "index.json"
                record_path = index_path.resolve()
                if (record_path in recorded and recorded[record_path] is not None) or (record_path not in recorded and index_path.is_file()):
                    data = recorded[record_path] if record_path in recorded else read_bytes(index_path)
                    index, _ = read_overlap_index(index_path, contents=data)
                    generation = index.get("generation")
                    if index_only:
                        versions[kind] = {"path": relative_path, "sha256": content_digest(data)}
                        continue
                else:
                    versions[kind] = {"path": None}
                    continue
                fingerprint = overlap_folder_fingerprint(input_path, recorded)
            else:
                generation = None
                fingerprint = _digest(input_path, kind, recorded)
            versions[kind] = {"path": relative_path, "sha256": fingerprint}
            if generation is not None:
                versions[kind]["generation"] = generation
        except (OSError, ValueError) as error:
            versions[kind] = {"path": relative_path, "error": f"{type(error).__name__}: {error}"}
    return versions


_OBSERVATION_PATHS = set(INPUTS.values()) - {INPUTS["overlaps"], INPUTS["settings"], INPUTS["edge_exclusions"]}


def is_observation_input(relative: str) -> bool:
    """Whether a project-relative record is an input to observation prediction."""
    return relative in _OBSERVATION_PATHS or relative.startswith(INPUTS["overlaps"] + "/")


def _version_changes(root, versions, digest):
    changed = {}
    for relative, expected in versions.items():
        try:
            try:
                data = read_bytes(Path(root) / relative)
            except FileNotFoundError:
                data = None
            current = digest(relative, data)
        except (OSError, ValueError):
            changed[relative] = "unreadable"
            continue
        if current != expected:
            changed[relative] = "changed"
    return changed


def observation_version_changes(root: str | Path, versions: dict[str, str | None]) -> dict[str, str]:
    """Compare the recorded observation values with those in the project."""
    return _version_changes(root, versions, lambda relative, data: calculation_input_version(root, relative, data))


def measurement_provenance(root, records):
    """Describe a measured input both as read and by its calculation values."""
    root = Path(root).resolve()
    versions = record_inputs(root, records)
    has_acquisition = any(path.name == "face_acquisition.json" and data is not None for path, data in records.items())
    for version in versions:
        relative = version["path"]
        data = records[Path(abspath(root / relative))]
        if has_acquisition and relative in (INPUTS["markers"], INPUTS["settings"]):
            version["face_acquisition"] = True
        signature = measurement_input_version(root, version, data, byte_digest=version["digest"])
        if signature is not None:
            version["values"] = signature
    return versions


def measurement_input_version(root, entry, data, *, byte_digest=None):
    """Identify the values read for an input of a saved measurement."""
    return calculation_input_version(root, entry["path"], data, measurement=True, byte_digest=byte_digest,
                                     acquisition=entry.get("face_acquisition") is True)


def measurement_version_changes(root, provenance):
    """Find changes that can invalidate a saved measurement."""
    require_measurement_value_versions(provenance)
    entries = {entry["path"]: entry for entry in provenance}
    versions = {path: entry.get("values") for path, entry in entries.items()}

    return _version_changes(root, versions, lambda relative, data:
                            measurement_input_version(root, entries[relative], data))


def require_measurement_value_versions(provenance):
    """Refuse saved measurements that still describe inputs only by their file bytes."""
    for entry in provenance:
        if entry.get("present", True) and not isinstance(entry.get("values"), str):
            raise UnsupportedRecord("The saved measurement's input versions are unavailable.")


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
        return {relative: calculation_input_version(self.root, relative, data)
                for relative, data in self._observations().items()}

    def fitted_photo_version(self, names):
        """Identify the fitted photogrammetry without reading a later on-disk revision."""
        contents = self.records.get(photogrammetry_path(self.root).resolve())
        if contents is None:
            return None
        return fitted_photo_input_version(load_photogrammetry(self.root, contents=contents), names)

    def require_observations(self, expected: dict | None) -> None:
        """Verify the observation versions needed to reproduce an adjustment."""
        if not expected:
            raise AdjustmentInputsUnavailable("The solution's observation versions are unavailable. "
                                              "Run Adjust again.")
        actual = self.observation_versions()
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
