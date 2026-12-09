"""Read the project's registered poses and pose covariance."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np

from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.files import read_bytes
from cloudet.data.registration_files import covariance_path, load_registration, transforms_path


@dataclass(frozen=True)
class PoseSnapshot:
    """The transforms and covariance of one saved adjustment."""

    registration: dict
    pose: PoseCovariance
    photo_names: tuple[str, ...] = ()
    photo_cross: np.ndarray | None = None
    photo_covariance: np.ndarray | None = None


def read_pose_snapshot(root: str | Path, name: str = "") -> PoseSnapshot:
    """Read one adjustment's poses and covariance, rejecting a mixed publication."""
    registration = load_registration(root, name)
    if registration is None:
        raise FileNotFoundError(f"no readable registration ({transforms_path(root, name)})")
    with np.load(BytesIO(read_bytes(covariance_path(root, name))), allow_pickle=False) as archive:
        version = str(archive["adjustment_id"]) if "adjustment_id" in archive else None
        if version != registration.get("adjustment_id"):
            raise ValueError("transforms.json and covariance.npz are of different adjustments (a save cut short?): "
                             "adjust again")
        origin = np.asarray(archive["origin"], dtype=np.float64)
        if not np.allclose(np.asarray(registration.get("origin", origin), float), origin, atol=1e-6):
            raise ValueError("transforms.json and covariance.npz are of different adjustments (origins differ): "
                             "adjust again")
        scan_columns = dict(zip(map(str, archive["scan_ids"]), map(int, archive["scan_columns"])))
        transforms = {scan: np.asarray(matrix, dtype=np.float64)
                      for scan, matrix in registration["transforms"].items()}
        pose = PoseCovariance(np.asarray(archive["covariance"], dtype=np.float64), origin, scan_columns, transforms)
        if "photo_cross" in archive and archive["photo_cross"].size:
            return PoseSnapshot(registration, pose, tuple(map(str, archive["photo_names"])),
                                archive["photo_cross"], archive["photo_covariance"])
        return PoseSnapshot(registration, pose)


def load_pose_covariance(root: str | Path) -> PoseCovariance:
    """Return the covariance and transforms of the registration in use."""
    return read_pose_snapshot(root).pose


def lone_scan(root: str | Path) -> str | None:
    """The project's scan when it has exactly one enabled scan and no registration, else None: that scan is
    the frame, held fixed and known exactly (a project of one scan: Mark and Register skipped, D57)."""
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
