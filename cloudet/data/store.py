"""Read the project manifest and expose settings and group records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


import cloudet
from cloudet.core.picking import PickParams
from cloudet.core.plane import Plane
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.formats import MANIFEST, load_payload, store_payload

__all__ = [
    "SourceInfo",
    "CloudetSettings",
    "MarkerSettings",
    "RegistrationParams",
    "FittedPlane",
    "FittedCylinder",
    "FittedCircle",
    "stage_group",
    "save_manifest",
    "load_manifest",
    "load_group_indices",
    "load_group_doc",
    "load_group_docs",
    "load_group_fit",
    "load_fitted_plane",
    "load_fitted_cylinder",
    "load_fitted_circle",
    "load_settings",
    "save_settings",
]


from cloudet.data.group_fits import (
    FittedCircle,
    FittedCylinder,
    FittedPlane,
    load_fitted_circle,
    load_fitted_cylinder,
    load_fitted_plane,
    load_group_doc,
    load_group_docs,
    load_group_fit,
)
from cloudet.data.group_storage import jsonable_fit_summary, load_group_indices, stage_group
from cloudet.data.settings import (
    CloudetSettings,
    MarkerSettings,
    PositionRegistrationParams,
    RegistrationParams,
    SETTINGS_SECTIONS,
    ViewSettings,
    load_settings,
    registration_fields,
    save_settings,
    save_settings_changes,
    save_settings_sections,
    with_registration_changes,
)


@dataclass(frozen=True)
class SourceInfo:
    path: str
    n_points: int
    size_bytes: int | None = None


def save_manifest(
    project_dir: str | Path,
    source: SourceInfo,
    detection: PickParams,
    n_groups: int,
) -> Path:
    path = Path(project_dir) / "manifest.json"
    kind = MANIFEST
    doc = {
        "version": 1,
        "units": "mm",
        "source": asdict(source),
        "detection": asdict(detection),
        "n_groups": n_groups,
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return store_payload(path, kind, doc)


def load_manifest(project_dir: str | Path) -> dict | None:
    path = Path(project_dir) / "manifest.json"
    if not path.exists():
        return None
    return load_payload(path, MANIFEST)
