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
        keep = [i for i, m in enumerate(photo.markers) if m in observed]
        unused = [photo.names[i] for i in range(len(photo.names)) if i not in set(keep)]
        if keep:
            rows = np.array([3 * i + k for i in keep for k in range(3)])
            P = photo.xyz[keep]
            C = photo.covariance[np.ix_(rows, rows)]
            centroid = P.mean(axis=0)
            return cls([photo.names[i] for i in keep], [photo.markers[i] for i in keep], centroid, P - centroid, C,
                       photo.initial, photo.fixed_scale, datum, unused, np.linalg.inv(C))
        return cls([], [], np.zeros(3), np.zeros((0, 3)), np.zeros((0, 0)), photo.initial, photo.fixed_scale,
                   datum, unused)

    @property
    def k(self) -> int:
        return len(self.markers)

    @property
    def width(self) -> int:
        return 0 if (self.datum or not self.k) else 6 if self.fixed_scale else 7

    def classes(self) -> list:
        return [(PHOTO, self.k, 3 * self.k)] if self.k else []

    def ties(self, by_marker: dict) -> list:
        # the photogrammetry ties every scan that sees one of its stickers
        return [set().union(*(by_marker.get(m, set()) for m in self.markers))] if self.k else []

    def datum_scans(self, by_marker: dict) -> set:
        # the photogrammetry frame: the scans that see one of its stickers are one link from it
        return set().union(*(by_marker.get(m, set()) for m in self.markers)) if self.datum and self.k else set()

    def extra_width(self) -> int:
        return self.width

    def extra_names(self) -> list:
        return [f"photogrammetry[{k}]" for k in ("rx", "ry", "rz", "tx", "ty", "tz", "scale")[: self.width]]

    def start(self, o, column: int) -> None:
        if not self.k:
            return
        self.col = column
        S0 = self.initial
        self.R = np.asarray(S0.rotation, dtype=np.float64)
        self.s = 1.0 if self.fixed_scale else float(S0.scale)
        self.t = self.s * self.R @ self.centroid + np.asarray(S0.translation, dtype=np.float64) - o

    def update(self, delta: np.ndarray) -> None:
        if not self.width:
            return
        c = self.col
        self.R = so3_exp(delta[c : c + 3]) @ self.R
        self.t = self.t + delta[c + 3 : c + 6]
        if self.width == 7:
            self.s = self.s * float(np.exp(delta[c + 6]))

    def covariance_common(self) -> np.ndarray:
        """The points' covariance in the common frame, where their residuals are (s R p: the
        photogrammetry frame's covariance turned and scaled)."""
        return self.s ** 2 * rotate_point_blocks(self.C, self.R)

    def weight_common(self) -> np.ndarray:
        """The inverse of :meth:`covariance_common`: an anisotropic σ weighs the residual along the
        photogrammetry's own axes."""
        return rotate_point_blocks(self.W0, self.R) / self.s ** 2

    def _jacobian(self, sol: SolverState, Y: np.ndarray) -> tuple[list, np.ndarray]:
        blocks = []
        k3 = 3 * self.k
        if self.width:
            Js = np.zeros((k3, self.width))
            for i in range(self.k):
                Js[3 * i : 3 * i + 3, :3] = -skew(Y[i])
                Js[3 * i : 3 * i + 3, 3:6] = np.eye(3)
                if self.width == 7:
                    Js[3 * i : 3 * i + 3, 6] = Y[i]
            blocks.append((self.col, Js))
        for i, m in enumerate(self.markers):
            Jm = np.zeros((k3, 3))
            Jm[3 * i : 3 * i + 3] = -np.eye(3)
            blocks.append((sol.marker_col[m], Jm))
        return dense_jacobian(blocks)

    def linearize(self, sol: SolverState) -> Linear:
        Y = self.s * self.P @ self.R.T
        r = (Y + self.t - np.array([sol.X[m] for m in self.markers])).ravel()
        cols, J = self._jacobian(sol, Y)
        units = [slice(3 * i, 3 * i + 3) for i in range(self.k)]
        return Linear(r, cols, J, [(PHOTO, sol.scale[PHOTO] * self.weight_common())], units)

    def datum_motion(self, o) -> np.ndarray | None:
        """In the photogrammetry frame: G, photogrammetry → solving frame (unshifted); every result is
        moved by G⁻¹. None otherwise."""
        if not (self.datum and self.k):
            return None
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = self.R, self.t + o - self.R @ self.centroid
        return G

    def report(self, sol: SolverState, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        # The adjustment solver imports this observation model to construct its system.
        if not self.k:
            ctx["photogrammetry"] = PhotoResult(self.initial, np.zeros((0, 0)), np.zeros(3), [], self.unused)
            return
        normals: dict = {}
        for m, nm in ctx["normals"]:
            normals.setdefault(m, []).append(nm)
        Y = self.s * self.P @ self.R.T + self.t
        C_used = self.covariance_common() / sol.scale[PHOTO]  # in the common frame, as the residuals
        residuals = []
        for i, (name, m) in enumerate(zip(self.names, self.markers)):
            nm = None
            if m in normals:
                v = np.sum(normals[m], axis=0)
                nm = Rg.T @ v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else None
            residuals.append(PhotoResidual(name, m, Rg.T @ (Y[i] - sol.X[m]),
                                           Rg.T @ C_used[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] @ Rg, nm, tests[i]))
        if self.datum:  # held at the identity: known exactly
            sim, cov_sim = Similarity(np.eye(3), np.zeros(3), 1.0), np.zeros((6, 6))
        else:
            c = self.col
            sim = Similarity(self.R, self.t + sol.o - self.s * self.R @ self.centroid, self.s)
            cov_sim = sol.Ninv[c : c + self.width, c : c + self.width].copy()
        ctx["photogrammetry"] = PhotoResult(sim, cov_sim, self.centroid.copy(), residuals, self.unused)

    def point_prediction_test(self, b: SolverState, marker: str, p, C_point, weight_scale: float):
        """A point left out, against adjustment ``b`` (this object: b's photogrammetry): its sticker's
        estimate there, with b's similarity. ``C_point``: its 3 × 3 covariance (photogrammetry frame)."""
        if marker not in b.marker_col or not self.k:
            return None
        Y = self.s * self.R @ (np.asarray(p, dtype=np.float64) - self.centroid)
        blocks = [(b.marker_col[marker], -np.eye(3))]
        if self.width:
            blocks.append((self.col, np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if self.width == 7 else []))))
        cols, J = dense_jacobian(blocks)
        C = rotate_scaled_covariance(self.R, C_point, self.s) / weight_scale
        return prediction_test(Y + self.t - b.X[marker], J, cols, C, b.Ninv)
