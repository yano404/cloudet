"""Read the project's registered poses and pose covariance."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.covariance_numerics import SavedCovariance, symmetric_covariance, validate_saved_covariance
from cloudet.core.pose_uncertainty import PoseCovariance, largest_point_sigma, scan_block
from cloudet.core.se3 import transform_point
from cloudet.data.adjustment_ids import open_covariance_archive, require_covariance_adjustment, valid_adjustment_id
from cloudet.data.files import read_bytes
from cloudet.data.registration_files import (
    ACTIVE_SOLUTION,
    covariance_path, registration_identity, registration_origin_values, require_converged_solution,
    read_registration_file, transforms_path,
)
from cloudet.data.scans import load_scans


@dataclass(frozen=True)
class PoseSnapshot:
    """The transforms and covariance of one saved adjustment."""

    registration: dict
    pose: PoseCovariance
    photo_names: tuple[str, ...] = ()
    photo_cross: np.ndarray | None = None
    photo_covariance: np.ndarray | None = None
    fixed_scan: str | None = None
    name: str = ACTIVE_SOLUTION

    def matches(self, registration: dict | None) -> bool:
        """Tell whether a previously read registration names these poses."""
        if registration is None:
            return False
        saved_id = self.registration.get("adjustment_id")
        current_id = registration.get("adjustment_id")
        return valid_adjustment_id(saved_id) and valid_adjustment_id(current_id) and saved_id == current_id


def validate_covariance(value, source: str) -> np.ndarray:
    """Require a finite symmetric positive-semidefinite covariance matrix."""
    covariance = np.asarray(value)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or covariance.dtype.kind not in "fiu" or not np.all(np.isfinite(covariance))):
        raise CalculationRefused(f"{source}: expected a finite square covariance matrix")
    if validate_saved_covariance(covariance, source) is SavedCovariance.ZERO:
        return covariance
    return symmetric_covariance(covariance)


def _scan_columns(registration: dict, ids, columns, size: int, source: str) -> dict[str, int]:
    if (ids.ndim != 1 or columns.ndim != 1 or ids.shape != columns.shape or columns.dtype.kind not in "iu"
            or np.any(columns < 0) or np.any(columns > size - 6)):
        raise CalculationRefused(f"{source}: invalid scan columns")
    result = dict(zip(map(str, ids), map(int, columns)))
    if len(result) != len(ids) or not result.keys() <= registration["transforms"].keys():
        raise CalculationRefused(f"{source}: repeated or unknown scan ID")
    return result


def _validate_pose_blocks(registration: dict, columns: dict[str, int], fixed: frozenset[str], source: str) -> None:
    positions = registration.get("device_positions", {})
    groups, occupied = {}, {}
    for scan, column in columns.items():
        if scan in fixed:
            raise CalculationRefused(f"{source}: fixed scan {scan} has estimated covariance columns")
        position = positions.get(scan, scan)
        if groups.setdefault(position, column) != column:
            raise CalculationRefused(f"{source}: scans at one position have different covariance columns")
        for index in range(column, column + 6):
            if occupied.setdefault(index, position) != position:
                raise CalculationRefused(f"{source}: different device positions share covariance columns")


def pose_from_covariance_archive(registration: dict, archive, source: str) -> PoseCovariance:
    """Read covariance for the given registration, checking its identity and layout."""
    require_covariance_adjustment(registration, archive, source)
    missing = {"covariance", "origin", "scan_ids", "scan_columns"} - set(archive)
    if missing:
        raise CalculationRefused(f"{source}: missing {', '.join(sorted(missing))}")
    origin = np.asarray(archive["origin"])
    if origin.shape != (3,) or origin.dtype.kind not in "fiu" or not np.all(np.isfinite(origin)):
        raise CalculationRefused(f"{source}: expected a finite 3D origin")
    if "origin" in registration and not np.array_equal(registration["origin"], registration_origin_values(origin)):
        raise CalculationRefused(f"transforms.json and {source} are of different adjustments (origins differ): adjust again")
    covariance = validate_covariance(archive["covariance"], source)
    columns = _scan_columns(registration, archive["scan_ids"], archive["scan_columns"], len(covariance), source)
    transforms = {scan: np.asarray(matrix, dtype=np.float64)
                  for scan, matrix in registration["transforms"].items()}
    fixed = frozenset(scan for scan, details in registration.get("scans", {}).items() if details.get("fixed") is True)
    _validate_pose_blocks(registration, columns, fixed, source)
    return PoseCovariance(covariance, origin, columns, transforms, fixed)


def _photo_covariance(archive, pose: PoseCovariance, cross):
    names = archive["photo_names"]
    covariance = archive["photo_covariance"]
    coordinates = 3 * names.size
    if names.ndim != 1 or len(set(map(str, names))) != names.size:
        raise CalculationRefused("covariance.npz: invalid photogrammetry point names")
    if (cross.shape != (len(pose.covariance), coordinates) or covariance.shape != (coordinates, coordinates)
            or cross.dtype.kind not in "fiu" or covariance.dtype.kind not in "fiu"
            or not np.all(np.isfinite(cross)) or not np.all(np.isfinite(covariance))):
        raise CalculationRefused("covariance.npz: invalid photogrammetry covariance")
    covariance = validate_covariance(covariance, "photogrammetry point covariance")
    return tuple(map(str, names)), cross, covariance


def read_pose_snapshot(root: str | Path, name: str = ACTIVE_SOLUTION) -> PoseSnapshot:
    """Read one adjustment's poses and covariance, rejecting a mixed publication."""
    return read_pose_snapshot_files(transforms_path(root, name), covariance_path(root, name), name=name)


def read_pose_snapshot_files(transforms, covariance, *, name=ACTIVE_SOLUTION):
    """Validate the saved pose files, including a pair in a recovery directory."""
    registration = read_registration_file(transforms)
    require_converged_solution(registration)
    with open_covariance_archive(BytesIO(read_bytes(covariance)), covariance.name) as archive:
        return pose_snapshot_from_arrays(registration, archive, covariance.name, name=name)


def pose_snapshot_from_arrays(registration, arrays, source, *, name=ACTIVE_SOLUTION):
    """Validate poses and photo uncertainty from the same arrays used in the main NPZ."""
    pose = pose_from_covariance_archive(registration, arrays, source)
    cross = arrays["photo_cross"] if "photo_cross" in arrays else None
    if cross is not None and cross.size:
        if not {"photo_names", "photo_covariance"} <= set(arrays):
            raise CalculationRefused("covariance.npz: incomplete photogrammetry covariance")
        return PoseSnapshot(registration, pose, *_photo_covariance(arrays, pose, cross), name=name)
    return PoseSnapshot(registration, pose, name=name)


def load_pose_covariance(root: str | Path) -> PoseCovariance:
    """Return the covariance and transforms of the registration in use."""
    return read_pose_snapshot(root).pose


def centre_sigmas(snapshot: PoseSnapshot) -> dict[str, float]:
    """Calculate position uncertainties at the saved centres, in millimetres."""
    pose = snapshot.pose
    sigmas = {}
    for scan, details in snapshot.registration.get("scans", {}).items():
        if scan not in pose.scan_columns:
            continue
        centre = details.get("center")
        if not isinstance(centre, (list, tuple)) or len(centre) != 3:
            continue
        if not all(type(coordinate) in (float, int) for coordinate in centre) or not np.isfinite(centre).all():
            continue
        placed_centre = transform_point(pose.transforms[scan], centre)
        sigmas[scan], _ = largest_point_sigma(scan_block(pose, scan, scan), placed_centre, pose.origin)
    return sigmas


def _estimated_centres(document):
    return tuple(scan for scan, details in document.get("scans", {}).items() if not details.get("fixed"))


def read_saved_centre_sigmas(root, document, *, name=ACTIVE_SOLUTION) -> dict[str, float]:
    """Verify the saved adjustment and derive every estimated centre uncertainty."""
    source = covariance_path(root, name)
    try:
        snapshot = read_pose_snapshot(root, name)
        if not snapshot.matches(document):
            raise CalculationRefused("the saved solution changed while reading its covariance")
        sigmas = centre_sigmas(snapshot)
    except FileNotFoundError as error:
        missing = Path(error.filename).name if error.filename else source.name
        raise CalculationRefused(f"{missing}: the saved file is missing") from error
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        raise CalculationRefused(str(error)) from error
    missing = [scan for scan in _estimated_centres(document) if scan not in sigmas]
    if missing:
        raise CalculationRefused(f"{source.name}: cannot derive centre uncertainty for {', '.join(missing)}")
    return sigmas


def with_centre_sigmas(document: dict | None, sigmas: dict[str, float]) -> dict | None:
    """Present only verified centre uncertainties for estimated positions."""
    if document is None or document.get("converged") is False:
        return document
    estimated = _estimated_centres(document)
    if not estimated:
        return document
    scans = dict(document["scans"])
    for scan in estimated:
        details = dict(scans[scan])
        if scan in sigmas:
            details["translation_std_max_mm"] = sigmas[scan]
        else:
            details.pop("translation_std_max_mm", None)
        scans[scan] = details
    return {**document, "scans": scans}


def lone_scan(root: str | Path, scans=None) -> str | None:
    """The project's scan when it has exactly one enabled scan and no registration, else None: that scan is
    the frame, held fixed and known exactly (a project of one scan: Mark and Register skipped)."""
    root = Path(root)
    if (transforms_path(root)).exists():
        return None
    scans = load_scans(root) if scans is None else scans
    enabled = [] if scans is None else [s.id for s in scans.enabled()]
    return enabled[0] if len(enabled) == 1 else None


def active_adjustment_id(project, registration, scans=None):
    """Identify the poses in use without opening their covariance or measured results."""

    if registration is not None:
        return registration_identity(project, registration)
    fixed = lone_scan(project, scans)
    return f"scan-{fixed}" if fixed is not None else None


def read_project_pose_snapshot(root: str | Path, name: str = ACTIVE_SOLUTION, *, scans=None) -> PoseSnapshot:
    """Read a converged adjustment or use the sole unregistered scan as a fixed frame."""
    fixed_scan = lone_scan(root, scans) if not name else None
    if fixed_scan is None:
        return read_pose_snapshot(root, name)
    registration = {"adjustment_id": f"scan-{fixed_scan}", "reference": {"kind": "scan"},
                    "scans": {fixed_scan: {"fixed": True}}}
    pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {fixed_scan: np.eye(4)}, frozenset({fixed_scan}))
    return PoseSnapshot(registration, pose, fixed_scan=fixed_scan)


def project_pose(root: str | Path) -> PoseCovariance:
    """The project's poses and their covariance, including the single-scan frame."""
    return read_project_pose_snapshot(root).pose
