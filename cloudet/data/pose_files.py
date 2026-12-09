"""Read the project's registered poses and pose covariance."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np

from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.files import read_bytes
from cloudet.data.registration_files import (
    covariance_path, load_registration, require_converged_solution, transforms_path,
)


@dataclass(frozen=True)
class PoseSnapshot:
    """The transforms and covariance of one saved adjustment."""

    registration: dict
    pose: PoseCovariance
    photo_names: tuple[str, ...] = ()
    photo_cross: np.ndarray | None = None
    photo_covariance: np.ndarray | None = None

    def matches(self, registration: dict | None) -> bool:
        """Tell whether a previously read registration names these poses."""
        if registration is None:
            return False
        saved_id = self.registration.get("adjustment_id")
        if saved_id != registration.get("adjustment_id"):
            return False
        return saved_id is not None or self.registration["transforms"] == registration["transforms"]


def _read_pose_covariance(registration: dict, archive, origin: np.ndarray) -> PoseCovariance:
    covariance = np.asarray(archive["covariance"])
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or covariance.dtype.kind not in "fiu" or not np.all(np.isfinite(covariance))
            or not np.allclose(covariance, covariance.T)):
        raise ValueError("covariance.npz: expected a finite symmetric covariance matrix")
    ids = archive["scan_ids"]
    columns = archive["scan_columns"]
    if (ids.ndim != 1 or columns.ndim != 1 or ids.shape != columns.shape or columns.dtype.kind not in "iu"
            or np.any(columns < 0) or np.any(columns + 6 > covariance.shape[0])):
        raise ValueError("covariance.npz: invalid scan columns")
    scan_columns = dict(zip(map(str, ids), map(int, columns)))
    if len(scan_columns) != len(ids) or not scan_columns.keys() <= registration["transforms"].keys():
        raise ValueError("covariance.npz: repeated or unknown scan ID")
    transforms = {scan: np.asarray(matrix, dtype=np.float64)
                  for scan, matrix in registration["transforms"].items()}
    fixed = frozenset(scan for scan, details in registration.get("scans", {}).items() if details.get("fixed") is True)
    return PoseCovariance(covariance, origin, scan_columns, transforms, fixed)


def _photo_covariance(archive, pose: PoseCovariance):
    names = archive["photo_names"]
    cross = archive["photo_cross"]
    covariance = archive["photo_covariance"]
    coordinates = 3 * names.size
    if names.ndim != 1 or len(set(map(str, names))) != names.size:
        raise ValueError("covariance.npz: invalid photogrammetry point names")
    if (cross.shape != (len(pose.covariance), coordinates) or covariance.shape != (coordinates, coordinates)
            or cross.dtype.kind not in "fiu" or covariance.dtype.kind not in "fiu"
            or not np.all(np.isfinite(cross)) or not np.all(np.isfinite(covariance))):
        raise ValueError("covariance.npz: invalid photogrammetry covariance")
    return tuple(map(str, names)), cross, covariance


def read_pose_snapshot(root: str | Path, name: str = "") -> PoseSnapshot:
    """Read one adjustment's poses and covariance, rejecting a mixed publication."""
    registration = load_registration(root, name)
    if registration is None:
        raise FileNotFoundError(f"no readable registration ({transforms_path(root, name)})")
    require_converged_solution(registration)
    with np.load(BytesIO(read_bytes(covariance_path(root, name))), allow_pickle=False) as archive:
        version = str(archive["adjustment_id"]) if "adjustment_id" in archive else None
        if version != registration.get("adjustment_id"):
            raise ValueError("transforms.json and covariance.npz are of different adjustments (a save cut short?): "
                             "adjust again")
        missing = {"covariance", "origin", "scan_ids", "scan_columns"} - set(archive.files)
        if missing:
            raise ValueError(f"covariance.npz: missing {', '.join(sorted(missing))}")
        origin = np.asarray(archive["origin"])
        if origin.shape != (3,) or origin.dtype.kind not in "fiu" or not np.all(np.isfinite(origin)):
            raise ValueError("covariance.npz: expected a finite 3D origin")
        if not np.allclose(np.asarray(registration.get("origin", origin), float), origin, atol=1e-6):
            raise ValueError("transforms.json and covariance.npz are of different adjustments (origins differ): "
                             "adjust again")
        pose = _read_pose_covariance(registration, archive, origin)
        if "photo_cross" in archive and archive["photo_cross"].size:
            if not {"photo_names", "photo_covariance"} <= set(archive.files):
                raise ValueError("covariance.npz: incomplete photogrammetry covariance")
            return PoseSnapshot(registration, pose, *_photo_covariance(archive, pose))
        return PoseSnapshot(registration, pose)


def load_pose_covariance(root: str | Path) -> PoseCovariance:
    """Return the covariance and transforms of the registration in use."""
    return read_pose_snapshot(root).pose


def lone_scan(root: str | Path) -> str | None:
    """The project's scan when it has exactly one enabled scan and no registration, else None: that scan is
    the frame, held fixed and known exactly (a project of one scan: Mark and Register skipped)."""
    from cloudet.data.scans import load_scans

    root = Path(root)
    if (transforms_path(root)).exists():
        return None
    scans = load_scans(root)
    enabled = [] if scans is None else [s.id for s in scans.enabled()]
    return enabled[0] if len(enabled) == 1 else None


def project_pose(root: str | Path) -> PoseCovariance:
    """The registration's poses and their covariance; a lone scan without one: its own frame, exact."""
    lone = lone_scan(root)
    if lone is not None:
        return PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {lone: np.eye(4)})
    return load_pose_covariance(root)
