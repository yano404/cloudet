"""Read and write the source cloud and plane count for a scan project."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


import cloudet
from cloudet.core.picking import PickParams
from cloudet.data.formats import MANIFEST, load_payload, store_payload

@dataclass(frozen=True)
class SourceInfo:
    """Identify the point file and the number of points it supplies."""

    path: str
    n_points: int
    size_bytes: int | None = None


def save_manifest(
    project_dir: str | Path,
    source: SourceInfo,
    detection: PickParams,
    n_planes: int,
) -> Path:
    """Record the source point file, detection settings and number of planes."""
    path = Path(project_dir) / "manifest.json"
    kind = MANIFEST
    doc = {
        "version": 1,
        "units": "mm",
        "source": asdict(source),
        "detection": asdict(detection),
        "n_planes": n_planes,
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return store_payload(path, kind, doc)


def load_manifest(project_dir: str | Path) -> dict | None:
    """Read the manifest when one has been saved."""
    path = Path(project_dir) / "manifest.json"
    if not path.exists():
        return None
    return load_payload(path, MANIFEST)
