"""Photogrammetry model."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from cloudet.data.photo_matches import Similarity
from cloudet.core.se3 import rotate_scaled_covariance, rotate_point_blocks, skew, so3_exp
from cloudet.register.adjustment_diagnostics import PhotoResidual, PhotoResult
from cloudet.register.adjustment_types import SolverState
from cloudet.register.observation_linearization import (
    Linear,
    PHOTO,
    ObservationKind,
    dense_jacobian,
    prediction_test,
)


@dataclass
class PhotogrammetryObservations(ObservationKind):
    """Point ``p`` (photogrammetry frame) is sticker ``m``: ``s R p + t − X_m = 0``, all points weighted
    together by the inverse of one covariance (correlations allowed; class ``photogrammetry``). The
    similarity (R, t, s) photogrammetry → common frame is unknown (7 columns, 6 with the scale held, 0
    in the photogrammetry frame where it is held at ``initial``); t is that of the points' centroid,
    shifted by −o. Only the points of stickers a scan observes are used (``unused``: the others)."""

    names: list
    markers: list
    centroid: np.ndarray
    P: np.ndarray  # points about their centroid
    C: np.ndarray  # their covariance (photogrammetry frame)
    initial: object  # photogrammetry.Similarity
    fixed_scale: bool
    datum: bool  # the photogrammetry frame: held at initial
    unused: list = field(default_factory=list)
    W0: np.ndarray | None = None
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    s: float = 1.0
    col: int = 0

    @classmethod
    def from_points(cls, photo, observed: set, datum: bool) -> "PhotogrammetryObservations":
        """Use only photo points paired to an observed sticker."""
        keep = [i for i, m in enumerate(photo.markers) if m in observed]
        unused = [photo.names[i] for i in range(len(photo.names)) if i not in set(keep)]
        if keep:
            rows = np.array([3 * i + k for i in keep for k in range(3)])
            selected_points = photo.xyz[keep]
            selected_covariance = photo.covariance[np.ix_(rows, rows)]
            centroid = selected_points.mean(axis=0)
            return cls(
                [photo.names[i] for i in keep], [photo.markers[i] for i in keep], centroid,
                selected_points - centroid, selected_covariance,
                photo.initial, photo.fixed_scale, datum, unused, np.linalg.inv(selected_covariance),
            )
        return cls([], [], np.zeros(3), np.zeros((0, 3)), np.zeros((0, 0)), photo.initial, photo.fixed_scale,
                   datum, unused)

    @property
    def k(self) -> int:
        """Count the photo points participating in the adjustment."""
        return len(self.markers)

    @property
    def width(self) -> int:
        """Count the free rotation, translation and scale parameters."""
        return 0 if (self.datum or not self.k) else 6 if self.fixed_scale else 7

    def classes(self) -> list:
        """Describe the number and rank of the photo observations."""
        return [(PHOTO, self.k, 3 * self.k)] if self.k else []

    def ties(self, by_marker: dict) -> list:
        """Link every scan that sees at least one of the paired stickers."""
        return [set().union(*(by_marker.get(m, set()) for m in self.markers))] if self.k else []

    def datum_scans(self, by_marker: dict) -> set:
        """Identify scans directly constrained by the fixed photo frame."""
        return set().union(*(by_marker.get(m, set()) for m in self.markers)) if self.datum and self.k else set()

    def extra_width(self) -> int:
        """Reserve solving columns for the free similarity parameters."""
        return self.width

    def extra_names(self) -> list:
        """Name the rotation, translation and optional scale columns."""
        return [f"photogrammetry[{k}]" for k in ("rx", "ry", "rz", "tx", "ty", "tz", "scale")[: self.width]]

    def start(self, o, column: int) -> None:
        """Initialize the similarity about the centroid in the solving frame."""
        if not self.k:
            return
        self.col = column
        initial_similarity = self.initial
        self.R = np.asarray(initial_similarity.rotation, dtype=np.float64)
        self.s = 1.0 if self.fixed_scale else float(initial_similarity.scale)
        self.t = self.s * self.R @ self.centroid + np.asarray(initial_similarity.translation, dtype=np.float64) - o

    def update(self, delta: np.ndarray) -> None:
        """Apply the rotation, translation and optional logarithmic scale step."""
        if not self.width:
            return
        column = self.col
        self.R = so3_exp(delta[column : column + 3]) @ self.R
        self.t = self.t + delta[column + 3 : column + 6]
        if self.width == 7:
            self.s = self.s * float(np.exp(delta[column + 6]))

    def covariance_common(self) -> np.ndarray:
        """The points' covariance in the common frame, where their residuals are (s R p: the
        photogrammetry frame's covariance turned and scaled)."""
        return self.s ** 2 * rotate_point_blocks(self.C, self.R)

    def weight_common(self) -> np.ndarray:
        """The inverse of :meth:`covariance_common`: an anisotropic σ weighs the residual along the
        photogrammetry's own axes."""
        return rotate_point_blocks(self.W0, self.R) / self.s ** 2

    def _jacobian(self, sol: SolverState, rotated_points: np.ndarray) -> tuple[list, np.ndarray]:
        """Build the residual derivatives for the similarity and sticker positions."""
        blocks = []
        coordinates = 3 * self.k
        if self.width:
            similarity_jacobian = np.zeros((coordinates, self.width))
            for i in range(self.k):
                similarity_jacobian[3 * i : 3 * i + 3, :3] = -skew(rotated_points[i])
                similarity_jacobian[3 * i : 3 * i + 3, 3:6] = np.eye(3)
                if self.width == 7:
                    similarity_jacobian[3 * i : 3 * i + 3, 6] = rotated_points[i]
            blocks.append((self.col, similarity_jacobian))
        for i, marker in enumerate(self.markers):
            sticker_jacobian = np.zeros((coordinates, 3))
            sticker_jacobian[3 * i : 3 * i + 3] = -np.eye(3)
            blocks.append((sol.marker_col[marker], sticker_jacobian))
        return dense_jacobian(blocks)

    def linearize(self, sol: SolverState) -> Linear:
        """Linearize the photo residuals with their joint weight matrix."""
        rotated_points = self.s * self.P @ self.R.T
        residual = (rotated_points + self.t - np.array([sol.X[m] for m in self.markers])).ravel()
        columns, jacobian = self._jacobian(sol, rotated_points)
        units = [slice(3 * i, 3 * i + 3) for i in range(self.k)]
        return Linear(residual, columns, jacobian, [(PHOTO, sol.scale[PHOTO] * self.weight_common())], units)

    def datum_motion(self, o) -> np.ndarray | None:
        """Return the unshifted photo-to-solving transform when the photo frame is fixed."""
        if not (self.datum and self.k):
            return None
        datum_transform = np.eye(4)
        datum_transform[:3, :3], datum_transform[:3, 3] = self.R, self.t + o - self.R @ self.centroid
        return datum_transform

    def report(self, sol: SolverState, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        """Report the common-frame residuals and the fitted similarity in output coordinates."""
        if not self.k:
            ctx["photogrammetry"] = PhotoResult(self.initial, np.zeros((0, 0)), np.zeros(3), [], self.unused)
            return
        normals: dict = {}
        for marker, measured_normal in ctx["normals"]:
            normals.setdefault(marker, []).append(measured_normal)
        predicted_points = self.s * self.P @ self.R.T + self.t
        used_covariance = self.covariance_common() / sol.scale[PHOTO]  # in the common frame, as the residuals
        residuals = []
        for i, (name, marker) in enumerate(zip(self.names, self.markers)):
            reported_normal = None
            if marker in normals:
                summed_normal = np.sum(normals[marker], axis=0)
                reported_normal = (Rg.T @ summed_normal / np.linalg.norm(summed_normal)
                                   if np.linalg.norm(summed_normal) > 0 else None)
            residuals.append(PhotoResidual(
                name, marker, Rg.T @ (predicted_points[i] - sol.X[marker]),
                Rg.T @ used_covariance[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] @ Rg,
                reported_normal, tests[i],
            ))
        if self.datum:  # held at the identity: known exactly
            similarity, similarity_covariance = Similarity(np.eye(3), np.zeros(3), 1.0), np.zeros((6, 6))
        else:
            column = self.col
            similarity = Similarity(self.R, self.t + sol.o - self.s * self.R @ self.centroid, self.s)
            similarity_covariance = sol.Ninv[column : column + self.width, column : column + self.width].copy()
        ctx["photogrammetry"] = PhotoResult(similarity, similarity_covariance, self.centroid.copy(), residuals, self.unused)

    def point_prediction_test(self, b: SolverState, marker: str, p, C_point, weight_scale: float):
        """A point left out, against adjustment ``b`` (this object: b's photogrammetry): its sticker's
        estimate there, with b's similarity. ``C_point``: its 3 × 3 covariance (photogrammetry frame)."""
        if marker not in b.marker_col or not self.k:
            return None
        rotated_point = self.s * self.R @ (np.asarray(p, dtype=np.float64) - self.centroid)
        blocks = [(b.marker_col[marker], -np.eye(3))]
        if self.width:
            blocks.append((self.col, np.hstack(
                [-skew(rotated_point), np.eye(3)] + ([rotated_point[:, None]] if self.width == 7 else [])
            )))
        columns, jacobian = dense_jacobian(blocks)
        covariance = rotate_scaled_covariance(self.R, C_point, self.s) / weight_scale
        return prediction_test(rotated_point + self.t - b.X[marker], jacobian, columns, covariance, b.Ninv)
