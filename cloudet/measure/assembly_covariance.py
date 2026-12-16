"""Prepare the original uncertainty sources used by constructed geometry."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from cloudet.core.covariance_numerics import require_positive_covariance
from cloudet.measure.face_covariance import SharedErrorResponse, shared_error_basis


@dataclass(frozen=True)
class IndependentFaceErrors:
    """One fitted face's response to its independent source errors."""

    gain: np.ndarray
    fit: np.ndarray
    photo: np.ndarray


@dataclass(frozen=True)
class AssemblyErrors:
    """Source errors in the same face order as the geometry's derivatives."""

    connection: SharedErrorResponse
    photogrammetry: SharedErrorResponse
    independent: tuple[IndependentFaceErrors, ...]
    assumed: np.ndarray | None

    def validate(self):
        """Check the matrices before applying any output derivative."""
        require_positive_covariance(self.connection.covariance, "assembly connection")
        require_positive_covariance(self.photogrammetry.covariance, "assembly photogrammetry")
        for source in self.independent:
            require_positive_covariance(source.fit, "assembly fit")
            require_positive_covariance(source.photo, "assembly independent photo")
        if self.assumed is not None:
            require_positive_covariance(self.assumed, "assembly assumed error")


def assembly_covariance_parts(faces, shared):
    """Prepare one source basis for all geometry and measurements in the assembly."""
    derivative = np.vstack([face.derivative for face in faces])
    connection, photogrammetry = shared_error_basis(derivative, shared, "assembly")
    independent = []
    for face in faces:
        fit = block_diag(*[source.fit for source in face.sources])
        photo = block_diag(*[source.photo_noise for source in face.sources])
        independent.append(IndependentFaceErrors(face.gain, fit, photo))
    assumed = None
    if any(face.assumed_error_mm is not None for face in faces):
        assumed = np.diag([(face.assumed_error_mm or 0.) ** 2 for face in faces])
    return AssemblyErrors(connection, photogrammetry, tuple(independent), assumed)
