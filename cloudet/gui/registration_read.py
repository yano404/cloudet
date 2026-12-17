"""Read the active registration and validate its covariance before publication."""

from dataclasses import dataclass
from zipfile import BadZipFile

import numpy as np

from cloudet.data.files import FileVersion, project_reader
from cloudet.data.pose_files import active_adjustment_id, read_saved_centre_sigmas
from cloudet.data.registration_files import ACTIVE_SOLUTION, covariance_path, load_registration, transforms_path


_RECORD_ERRORS = (OSError, ValueError, KeyError, TypeError, BadZipFile)


@dataclass(frozen=True)
class CovarianceRead:
    """Remember the validation result for one covariance file version."""

    version: tuple | None = None
    error: Exception | None = None
    sigmas: dict[str, float] | None = None


def covariance_for_retry(previous: CovarianceRead | None) -> CovarianceRead | None:
    """Discard a failed read when the user explicitly requests another attempt."""
    return previous if previous is not None and previous.error is None else None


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
    revision = (path, document.get("adjustment_id"), FileVersion.at_path(path),
                FileVersion.at_path(transforms_path(root, name)))
    if previous is not None and previous.version == revision:
        return previous
    try:
        return CovarianceRead(revision, sigmas=read_saved_centre_sigmas(root, document, name=name))
    except _RECORD_ERRORS as error:
        return CovarianceRead(revision, error)
