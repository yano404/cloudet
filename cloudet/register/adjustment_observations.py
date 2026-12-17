"""The kinds of observation of the joint adjustment, in one form.

Every kind (a scan's marker observation, an ICP edge, the photogrammetry points) answers the same
questions, and :func:`cloudet.register.adjust.adjust`, its quick tests and the exact check
(:mod:`cloudet.register.loo`) ask only these:

* :meth:`linearize` — at the current solution: the residual ``r``, its Jacobian over the unknowns
  (columns), and its weight split by variance class (``Σ W_c = W``); the rows tested together
  (``units``: one per observation; one per point for the photogrammetry);
* :meth:`classes` — its variance classes with how many observations and degrees of freedom each;
* :meth:`sightings` / :meth:`ties` / :meth:`datum_scans` — which scans it links (who is determined);
* :meth:`extra_width`, :meth:`start`, :meth:`update` — unknowns of its own (the photogrammetry's
  similarity);
* :meth:`report` — what the adjustment returns for it; :meth:`prediction_test` — the exact test
  against an adjustment made without it.

Frames: the adjustment solves about an origin ``o``, every frame shifted by −o
(:func:`cloudet.core.se3.pose_in_shifted_frames`). A scan's correction is a twist applied on
the left in the shifted common frame; ``T`` (exported → common, shifted) and the markers ``X``
(shifted) are the solution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.data.markers import DEFAULT_CLASS
from cloudet.core.se3 import (
    adjoint_of,
    information_rank,
    pose_from_shifted_frames,
    pose_in_shifted_frames,
    relative_pose_residual,
    rotate_scaled_covariance,
    rotate_vector,
    shift_information,
    skew,
    transform_point,
    translate,
)
from cloudet.register.adjustment_diagnostics import EdgeResidual, ObservationResidual
from cloudet.register.adjustment_types import SolverState


__all__ = [
    "EDGES",
    "MARKERS",
    "PHOTO",
    "EdgeObservation",
    "Linear",
    "MarkerObservation",
    "PhotogrammetryObservations",
    "SolverState",
    "build",
    "class_order",
    "group_test",
    "marker_class_key",
    "prediction_test",
]


from cloudet.register.observation_linearization import (
    EDGES,
    Linear,
    MARKERS,
    PHOTO,
    ObservationKind,
    ClassScales,
    dense_jacobian,
    class_order,
    group_test,
    marker_class_key,
    prediction_test,
)
from cloudet.register.photogrammetry_model import (
    PhotogrammetryObservations,
)


@dataclass
class MarkerObservation(ObservationKind):
    """Scan ``scan`` measured marker ``marker`` at ``x`` (its exported frame): ``T_s x − X_m = 0``,
    weighted ``1/σ²`` per coordinate. A sticker with a normal has covariance
    ``σ_n² n nᵀ + σ_t² (I − n nᵀ)`` and separate normal and tangent variance classes.
    The normal ``n`` rotates with its scan.
    """

    scan: str
    marker: str
    x: np.ndarray
    sigma: float  # isotropic σ; for a sticker with a normal the rms per coordinate of σ_n, σ_t
    kind: str
    direction: tuple | None = None  # (unit normal in the scan's frame, σ_n, σ_t)
    xs: np.ndarray | None = None  # x in the shifted frame (start)
    reading_id: str = ""

    @property
    def parts(self) -> list:
        """List the variance classes and the number of directions in each."""
        key = marker_class_key(self.kind)
        return [(key, 3)] if self.direction is None else [(f"{key}:normal", 1), (f"{key}:tangent", 2)]

    def classes(self) -> list:
        """Count this observation once in each of its variance classes."""
        return [(class_name, 1, dimensions) for class_name, dimensions in self.parts]

    def parents(self) -> dict:
        """Group directional sticker classes under the same marker kind."""
        if self.direction is None:
            return {}
        key = marker_class_key(self.kind)
        return {f"{key}:normal": key, f"{key}:tangent": key}

    def sightings(self) -> list:
        """Identify the scan and marker at the measured coordinates."""
        return [(self.scan, self.marker, self.x)]

    def start(self, o, column: int) -> None:
        """Shift the measured coordinates to the solver origin."""
        self.xs = self.x - o

    def weights(self, R: np.ndarray, scale: dict) -> list:
        """``[(class, 3 × 3 weight)]`` (``R``: its scan's rotation)."""
        if self.direction is None:
            ((class_name, _),) = self.parts
            return [(class_name, scale[class_name] / self.sigma ** 2 * np.eye(3))]
        registered_normal = R @ self.direction[0]
        normal_projection = np.outer(registered_normal, registered_normal)
        (normal_class, _), (tangent_class, _) = self.parts
        return [
            (normal_class, scale[normal_class] / self.direction[1] ** 2 * normal_projection),
            (tangent_class, scale[tangent_class] / self.direction[2] ** 2 * (np.eye(3) - normal_projection)),
        ]

    def registered(self, sol: SolverState) -> np.ndarray:
        """Place the measured point in the shifted common frame."""
        transform = sol.T[self.scan]
        return transform_point(transform, self._corrected(sol, self.xs))

    def _shift_position(self, sol: SolverState) -> str | None:
        position = sol.position_of.get(self.scan, self.scan)
        return position if self.kind == DEFAULT_CLASS and position in sol.cone_shift_columns else None

    def _corrected(self, sol: SolverState, x) -> np.ndarray:
        position = self._shift_position(sol)
        return x if position is None else x - sol.cone_shifts[position]

    def _shift_block(self, sol: SolverState, blocks: list) -> None:
        if (position := self._shift_position(sol)) is not None:
            blocks.append((sol.cone_shift_columns[position], -sol.T[self.scan][:3, :3]))

    def linearize(self, sol: SolverState) -> Linear:
        """Compute the position residual and sensitivities to pose, marker and cone shift."""
        registered_point = self.registered(sol)
        residual = registered_point - sol.X[self.marker]
        blocks = []
        if self.scan in sol.scan_col:
            blocks.append((sol.scan_col[self.scan], np.hstack([-skew(registered_point), np.eye(3)])))
        blocks.append((sol.marker_col[self.marker], -np.eye(3)))
        self._shift_block(sol, blocks)
        columns, jacobian = dense_jacobian(blocks)
        return Linear(residual, columns, jacobian, self.weights(sol.T[self.scan][:3, :3], sol.scale), [slice(0, 3)])

    def normals(self, sol: SolverState) -> list:
        """Rotate the sticker's measured normal into the common frame."""
        return [] if self.direction is None else [(self.marker, rotate_vector(sol.T[self.scan], self.direction[0]))]

    def report(self, sol: SolverState, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        """Report the point residual and its optional normal in the output frame."""
        test = tests[0] if tests else None
        placed = self.registered(sol)
        residual = Rg.T @ (placed - sol.X[self.marker])
        if self.direction is None:
            observation = ObservationResidual(
                self.scan, self.marker, residual, self.sigma, self.kind, test=test, reading_id=self.reading_id,
            )
        else:
            direction = self.direction
            observation = ObservationResidual(
                self.scan, self.marker, residual, self.sigma, self.kind,
                Rg.T @ sol.T[self.scan][:3, :3] @ direction[0], direction[1], direction[2],
                test=test, reading_id=self.reading_id,
            )
        ctx["observations"].append(observation)

    def prediction_test(self, b: SolverState, scales: dict, photo: PhotogrammetryObservations | None = None,
                        photo_point: tuple | None = None):
        """Against adjustment ``b`` made without this observation (``scales``: its variance classes'
        weight scales; a class it lacks weighs 1): the marker's estimate there, or, when no other scan
        sees it, its photogrammetry point moved by b's similarity (``photo``: b's photogrammetry,
        ``photo_point``: (its xyz, its 3 × 3 covariance in the photogrammetry frame)). None when nothing
        predicts it."""
        if self.scan not in b.T:
            return None
        transform = b.T[self.scan]
        registered_point = transform_point(transform, self._corrected(b, self.x - b.o))
        blocks = []
        if self.scan in b.scan_col:
            blocks.append((b.scan_col[self.scan], np.hstack([-skew(registered_point), np.eye(3)])))
        prediction_covariance = np.zeros((3, 3))
        if self.marker in b.marker_col:
            predicted_point = b.X[self.marker]
            blocks.append((b.marker_col[self.marker], -np.eye(3)))
        elif photo is not None and photo_point is not None and photo.k:
            photo_coordinates, photo_covariance = photo_point
            scaled_displacement = photo.s * photo.R @ (np.asarray(photo_coordinates, dtype=np.float64) - photo.centroid)
            predicted_point = scaled_displacement + photo.t
            prediction_covariance = rotate_scaled_covariance(photo.R, photo_covariance, photo.s) / scales.get(PHOTO, 1.0)
            if photo.width:
                scale_column = [scaled_displacement[:, None]] if photo.width == 7 else []
                photo_jacobian = np.hstack([-skew(scaled_displacement), np.eye(3)] + scale_column)
                blocks.append((photo.col, -photo_jacobian))
        else:
            return None
        self._shift_block(b, blocks)
        weight = sum(class_weight for _, class_weight in self.weights(transform[:3, :3], ClassScales(scales)))
        columns, jacobian = dense_jacobian(blocks)
        return prediction_test(
            registered_point - predicted_point, jacobian, columns, np.linalg.inv(weight) + prediction_covariance, b.Ninv,
        )


@dataclass
class EdgeObservation(ObservationKind):
    """ICP between ``source`` and ``target`` gave ``T_ij`` (``T_ij x_source ≈ x_target``, exported frames)
    and a 6 × 6 information on a correction of the source relative to the target about its
    information origin. Residual :func:`~cloudet.core.se3.relative_pose_residual`."""

    edge: object  # adjust.PairEdge
    Tij: np.ndarray | None = None  # shifted frames (start)
    H: np.ndarray | None = None  # about the origin

    @property
    def source(self) -> str:
        """Identify the scan being transformed by this overlap."""
        return self.edge.source

    @property
    def target(self) -> str:
        """Identify the scan the overlap transformation maps into."""
        return self.edge.target

    def classes(self) -> list:
        """Count one overlap with as many observed directions as its information rank."""
        return [(EDGES, 1, information_rank(self.edge.information))]  # the rank does not depend on the origin

    def ties(self, by_marker: dict) -> list:
        """Link the two scans that contribute the relative pose."""
        return [{self.source, self.target}]

    def start(self, o, column: int) -> None:
        """Express the measured transform and information about the solver origin."""
        self.Tij = pose_in_shifted_frames(self.edge.transform, o)
        self.H = shift_information(self.edge.information, self.edge.information_origin, o)

    def _relative_jacobian(self, scan_columns, target_adjoint):
        """Assign the relative correction to the nonfixed pose columns."""
        source_column = scan_columns.get(self.source)
        target_column = scan_columns.get(self.target)
        blocks = []
        if source_column != target_column:
            if source_column is not None:
                blocks.append((source_column, target_adjoint))
            if target_column is not None:
                blocks.append((target_column, -target_adjoint))
        return dense_jacobian(blocks)

    def linearize(self, sol: SolverState) -> Linear:
        """Compare the relative pose with the ICP observation in the target frame."""
        residual = relative_pose_residual(sol.T[self.source], self.Tij, sol.T[self.target])
        target_adjoint = adjoint_of(np.linalg.inv(sol.T[self.target]))  # correction in the target's frame
        columns, jacobian = self._relative_jacobian(sol.scan_col, target_adjoint)
        return Linear(residual, columns, jacobian, [(EDGES, sol.scale[EDGES] * self.H)], [slice(0, 6)])

    def report(self, sol: SolverState, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        """Report the overlap's residual, weighted error and test."""
        test = tests[0] if tests else None
        if self.source not in sol.scan_col and self.target not in sol.scan_col:
            test = self.prediction_test(sol, sol.scale[EDGES])
        residual = relative_pose_residual(sol.T[self.source], self.Tij, sol.T[self.target])
        ctx["edges"].append(EdgeResidual(
            self.source, self.target, residual, float(residual @ (sol.scale[EDGES] * self.H) @ residual),
            information_rank(self.H), test,
        ))

    def prediction_test(self, b: SolverState, weight_scale: float):
        """Against adjustment ``b`` made without the edge, in the frame its information is given in: the
        target's exported frame about the edge's information origin p (there the information applies as
        given, and its rank is read reliably), only in the directions it observes; its covariance
        ``information⁻¹ / weight_scale``. None when a scan is not in ``b`` or the edge observes nothing."""

        if self.source not in b.T or self.target not in b.T:
            return None
        information_origin = np.asarray(self.edge.information_origin, dtype=np.float64)
        source_pose = pose_in_shifted_frames(pose_from_shifted_frames(b.T[self.source], b.o), information_origin)
        target_pose = pose_in_shifted_frames(pose_from_shifted_frames(b.T[self.target], b.o), information_origin)
        measured_pose = pose_in_shifted_frames(self.edge.transform, information_origin)
        gap = relative_pose_residual(source_pose, measured_pose, target_pose)
        information = weight_scale * self.edge.information
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (information + information.T))
        observed_directions = (
            eigenvalues > eigenvalues.max() * 1e-12
            if eigenvalues.size and eigenvalues.max() > 0 else np.zeros(6, dtype=bool)
        )
        if not observed_directions.any():
            return None
        # Express the predicted correction twist in the target frame about the information origin.
        unshifted_target_pose = pose_from_shifted_frames(b.T[self.target], b.o)
        target_adjoint = adjoint_of(
            translate(-information_origin) @ np.linalg.inv(unshifted_target_pose) @ translate(b.o),
        )
        columns, jacobian = self._relative_jacobian(b.scan_col, target_adjoint)
        observed_basis = eigenvectors[:, observed_directions]
        covariance = observed_basis @ np.diag(1.0 / eigenvalues[observed_directions]) @ observed_basis.T
        return prediction_test(gap, jacobian, columns, covariance, b.Ninv, observed=observed_basis)


def marker_observations(markers, known: set, in_use: set, default_sigma_mm: float | None) -> list:
    """The used marker observations of the enabled scans (an unknown scan is an error)."""
    observations = []
    if markers is None:
        return observations
    for reading in markers.used():
        if reading.scan not in known:
            raise ValueError(f"marker {reading.marker!r}: unknown scan {reading.scan!r}")
        if reading.scan not in in_use:
            continue
        directional = reading.normal is not None and reading.sigma_n_mm is not None
        sigma = markers.sigma_of(reading)
        if sigma is None:
            sigma = default_sigma_mm
        if directional:  # the sigma it is weighted with, per coordinate (sigma_mm is not used)
            sigma = float(np.sqrt((reading.sigma_n_mm**2 + 2 * reading.sigma_t_mm**2) / 3))
        if sigma is None:
            raise ValueError(
                f"{reading.scan}/{reading.marker}: no sigma_mm (set it in markers.json or pass default_sigma_mm)"
            )
        observations.append(MarkerObservation(
            reading.scan, reading.marker, np.asarray(reading.xyz, dtype=np.float64), float(sigma), reading.kind,
            (np.asarray(reading.normal, dtype=np.float64), float(reading.sigma_n_mm), float(reading.sigma_t_mm))
            if directional else None, reading_id=reading.reading_id,
        ))
    return observations


def edge_observations(edges, known: set, in_use: set) -> list:
    """The edges between enabled scans (an unknown scan is an error)."""
    observations = []
    for edge in edges:
        for scan_id in (edge.source, edge.target):
            if scan_id not in known:
                raise ValueError(f"edge {edge.source}->{edge.target}: unknown scan {scan_id!r}")
        if edge.source in in_use and edge.target in in_use:
            observations.append(EdgeObservation(edge))
    return observations


def build(known: set, in_use: set, *, markers=None, edges=(), photogrammetry=None,
          default_sigma_mm: float | None = None, photogrammetry_datum: bool = False) -> list:
    """Every observation of an adjustment, in the order they are reported: the marker observations,
    the photogrammetry (its points of stickers a scan observes), the edges. ``known``: every scan of
    the project; ``in_use``: the enabled ones (observations touching another are left out)."""
    if photogrammetry_datum:
        if photogrammetry is None:
            raise ValueError("the photogrammetry frame needs photogrammetry points matched to stickers")
        if not photogrammetry.fixed_scale:
            raise ValueError("the photogrammetry frame needs the photogrammetry scale held at 1")
    observations: list = marker_observations(markers, known, in_use, default_sigma_mm)
    if photogrammetry is not None:
        observed = {marker for observation in observations for _s, marker, _x in observation.sightings()}
        group = PhotogrammetryObservations.from_points(photogrammetry, observed, photogrammetry_datum)
        if photogrammetry_datum and not group.k:
            raise ValueError("the photogrammetry frame needs photogrammetry points on stickers the scans observe")
        observations.append(group)
    return observations + edge_observations(edges, known, in_use)
