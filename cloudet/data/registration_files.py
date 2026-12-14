"""The files of a multi-scan project's registration: where they are, and the saved adjustment read back."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import content_digest, file_digest, json_digest, read_bytes
from cloudet.data.formats import TRANSFORMS, load_payload
from cloudet.data.records import read_record, record_input

__all__ = [
    "registration_dir",
    "edges_dir",
    "transforms_path",
    "covariance_path",
    "perfect_photogrammetry_path",
    "previous_dir",
    "pending_previous",
    "load_registration",
    "registration_identity",
    "load_transforms",
    "require_converged_solution",
]


# The active pose and covariance use filenames without a saved solution suffix.
ACTIVE_SOLUTION = ""
ADJUSTMENT_FILES = ("transforms.json", "covariance.npz", "covariance_perfect_photogrammetry.npz")
COMPLETE_FILENAME = "complete.json"
CHECK_FILENAME = "leave_one_out.json"
_CONVERSION_ORIGIN = "transforms_before_conversion"


def registration_dir(root: str | Path) -> Path:
    return Path(root) / "registration"


def edges_dir(root: str | Path) -> Path:
    return registration_dir(root) / "edges"


def previous_dir(root: str | Path) -> Path:
    """Locate the complete copy of the previously active adjustment."""
    return registration_dir(root) / "previous"


def pending_previous(root: str | Path) -> bool:
    """Tell whether an adjustment publication has an unfinished stage."""
    registration = registration_dir(root)
    return (registration / "previous.new").exists() or (registration / "previous.old").exists()


def verify_previous_files(folder: Path, files: dict) -> None:
    """Check the stored hashes before using or replacing an adjustment archive."""
    if not isinstance(files, dict) or ADJUSTMENT_FILES[0] not in files:
        raise ValueError("The previous record does not name the transforms file.")
    for name, digest in files.items():
        if name not in (*ADJUSTMENT_FILES, CHECK_FILENAME) or file_digest(folder / name) != digest:
            raise ValueError(f"The previous record's hash for {name} does not match.")


def _suffix(name: str) -> str:
    if name and not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"adjustment name {name!r}: use letters, digits, - and _")
    return f"_{name}" if name else ""


def transforms_path(root: str | Path, name: str = ACTIVE_SOLUTION) -> Path:
    """``transforms.json``, or ``transforms_<name>.json`` of a kept adjustment."""
    return registration_dir(root) / f"transforms{_suffix(name)}.json"


def covariance_path(root: str | Path, name: str = ACTIVE_SOLUTION) -> Path:
    return registration_dir(root) / f"covariance{_suffix(name)}.npz"


def perfect_photogrammetry_path(root: str | Path, name: str = ACTIVE_SOLUTION) -> Path:
    """The pose covariance of the same adjustment with a perfect photogrammetry (saved with it when it
    uses photogrammetry; the photogrammetry share of an uncertainty is the difference)."""
    return registration_dir(root) / f"covariance_perfect_photogrammetry{_suffix(name)}.npz"


def load_registration(root: str | Path, name: str = ACTIVE_SOLUTION) -> dict | None:
    """The saved ``transforms.json`` (or ``transforms_<name>.json``) document, or ``None``."""
    path = transforms_path(root, name)
    if not path.is_file():
        return None
    return load_payload(path, TRANSFORMS)


def registration_identity(root, document, name=ACTIVE_SOLUTION, *, contents=None):
    """Identify the saved adjustment by its ID or the bytes of a record without one."""
    identity = document.get("adjustment_id")
    if identity:
        return identity
    path = transforms_path(root, name)
    contents = read_bytes(path) if contents is None else contents
    envelope = read_record(path, TRANSFORMS, contents=contents)
    origin = next((entry for entry in envelope["inputs"] if entry["role"] == _CONVERSION_ORIGIN), None)
    if origin is not None and origin.get("body_digest") == json_digest(envelope["body"]):
        return origin["digest"]
    return content_digest(contents)


def transforms_conversion_origin(path, body, original):
    """Identify a converted transform record that predates adjustment IDs."""
    return {**record_input(_CONVERSION_ORIGIN, path.name, original), "body_digest": json_digest(body)}


def photogrammetry_placement(document):
    """Return the linear map and offset from photo coordinates to the saved registration."""
    similarity = ((document or {}).get("photogrammetry") or {}).get("similarity")
    if similarity is None:
        return None
    linear = float(similarity.get("scale", 1.0)) * np.asarray(similarity["rotation"], dtype=np.float64)
    return linear, np.asarray(similarity["translation"], dtype=np.float64)


def require_converged_solution(document: dict) -> None:
    """Refuse to use a recorded nonconverged adjustment as a pose."""
    if document.get("converged") is False:
        raise CalculationRefused("This solution did not converge and cannot be used in Measure.")


def load_transforms(root: str | Path) -> dict[str, np.ndarray] | None:
    """``{scan_id: 4×4}`` of the last saved registration, or ``None``."""
    doc = load_registration(root)
    if doc is None:
        return None
    require_converged_solution(doc)
    return {sid: np.asarray(T, dtype=np.float64) for sid, T in doc["transforms"].items()}


def registration_provenance(root: str | Path, name: str = ACTIVE_SOLUTION) -> list[dict]:
    """The input bytes named by the saved adjustment."""
    return [entry for entry in read_record(transforms_path(root, name), TRANSFORMS)["inputs"]
            if entry["role"] != _CONVERSION_ORIGIN]
