"""Read the project's registered poses and pose covariance."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.registration_files import covariance_path, transforms_path


def load_pose_covariance(
    root: str | Path,
    *,
    transforms: dict[str, np.ndarray] | None = None,
) -> PoseCovariance:
    """Load ``registration/covariance.npz`` (and transforms if not given).

    When ``transforms`` is omitted, reads ``registration/transforms.json`` via
    :func:`cloudet.data.registration_files.load_transforms`.
    """
    root = Path(root)
    path = covariance_path(root)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        ids = [str(s) for s in z["scan_ids"]]
        cols = [int(c) for c in z["scan_columns"]]
        scan_columns = dict(zip(ids, cols))
        cov = np.asarray(z["covariance"], dtype=np.float64)
        origin = np.asarray(z["origin"], dtype=np.float64)
    if transforms is None:
        from cloudet.data.registration_files import load_transforms

        transforms = load_transforms(root)
        if transforms is None:
            raise FileNotFoundError(transforms_path(root))
    return PoseCovariance(
        covariance=cov,
        origin=origin,
        scan_columns=scan_columns,
        transforms=transforms,
    )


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
