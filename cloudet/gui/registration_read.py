"""Read the active registration and validate its covariance before publication."""

from dataclasses import dataclass
from zipfile import BadZipFile

import numpy as np

from cloudet.data.files import FileVersion, project_reader
from cloudet.data.pose_files import active_adjustment_id, centre_sigmas, read_pose_snapshot
from cloudet.data.registration_files import ACTIVE_SOLUTION, covariance_path, load_registration, transforms_path


_RECORD_ERRORS = (OSError, ValueError, KeyError, TypeError, BadZipFile)


@dataclass(frozen=True)
class CovarianceRead:
    """Remember the validation result for one covariance file version."""

    version: tuple | None = None
    error: Exception | None = None
    sigmas: dict[str, float] | None = None


@dataclass(frozen=True)
class RegistrationRead:
    """The current placement or an explanation of why it could not be read."""

    document: dict | None = None
    identity: str | None = None
    transforms: dict | None = None
    covariance: CovarianceRead | None = None
    error: Exception | None = None


def read_registration_view(root, scans, previous_covariance):
    """Read and validate the related pose records from one locked view of the project."""
    try:
        with project_reader(root):
            document = load_registration(root)
            identity = active_adjustment_id(root, document, scans)
            matrices = (document or {}).get("transforms") or {}
            transforms = {scan: np.asarray(matrix, float) for scan, matrix in matrices.items()}
            covariance = read_registration_covariance(root, document, previous_covariance)
    except _RECORD_ERRORS as error:
        return RegistrationRead(error=error)
    return RegistrationRead(document, identity, transforms, covariance)


def read_registration_covariance(root, document, previous, *, name=ACTIVE_SOLUTION):
    """Read centre uncertainties and cache them for one version of the pose records."""
    if not document or document.get("converged") is False:
        return None
    path = covariance_path(root, name)
    try:
        revision = (path, document.get("adjustment_id"), FileVersion.from_stat(path.stat()),
                    FileVersion.from_stat(transforms_path(root, name).stat()))
    except FileNotFoundError:
        return None
    except OSError as error:
        return CovarianceRead(error=error)
    if previous is not None and previous.version == revision:
        return previous
    try:
        snapshot = read_pose_snapshot(root, name)
        if not snapshot.matches(document):
            raise ValueError("the solution changed while reading its covariance")
        return CovarianceRead(revision, sigmas=centre_sigmas(snapshot))
    except _RECORD_ERRORS as error:
        return CovarianceRead(revision, error)
