"""The files of a multi-scan project's registration: where they are, and the saved adjustment read back."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import TRANSFORMS, load_payload
from cloudet.data.records import read_record

__all__ = [
    "TRANSFORMS_VERSION",
    "registration_dir",
    "edges_dir",
    "transforms_path",
    "covariance_path",
    "perfect_photogrammetry_path",
    "load_registration",
    "load_transforms",
    "require_converged_solution",
]


TRANSFORMS_VERSION = 1


def registration_dir(root: str | Path) -> Path:
    return Path(root) / "registration"


def edges_dir(root: str | Path) -> Path:
    return registration_dir(root) / "edges"


def _suffix(name: str) -> str:
    if name and not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"adjustment name {name!r}: use letters, digits, - and _")
    return f"_{name}" if name else ""


def transforms_path(root: str | Path, name: str = "") -> Path:
    """``transforms.json``, or ``transforms_<name>.json`` of a kept adjustment."""
    return registration_dir(root) / f"transforms{_suffix(name)}.json"


def covariance_path(root: str | Path, name: str = "") -> Path:
    return registration_dir(root) / f"covariance{_suffix(name)}.npz"


def perfect_photogrammetry_path(root: str | Path, name: str = "") -> Path:
    """The pose covariance of the same adjustment with a perfect photogrammetry (saved with it when it
    uses photogrammetry; the photogrammetry share of an uncertainty is the difference)."""
    return registration_dir(root) / f"covariance_perfect_photogrammetry{_suffix(name)}.npz"


def load_registration(root: str | Path, name: str = "") -> dict | None:
    """The saved ``transforms.json`` (or ``transforms_<name>.json``) document, or ``None``."""
    path = transforms_path(root, name)
    if not path.is_file():
        return None
    doc = load_payload(path, TRANSFORMS)
    if doc.get("version") != TRANSFORMS_VERSION:
        raise ValueError(f"{path}: unsupported version {doc.get('version')}")
    return doc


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


def registration_provenance(root: str | Path, name: str = "") -> list[dict]:
    """The input bytes named by the saved adjustment."""
    return read_record(transforms_path(root, name), TRANSFORMS)["inputs"]
