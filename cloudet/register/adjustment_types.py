"""Adjustment types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.photo_matches import Similarity


@dataclass
class SolverState:
    """Hold the current unknowns and covariance in the solver's shifted frames."""

    o: np.ndarray
    T: dict  # scan → 4×4 exported → common
    X: dict  # marker → 3
    scan_col: dict  # free scan → its first column (6)
    marker_col: dict  # marker → its first column (3)
    scale: dict  # variance class → weight scale
    n: int = 0
    Ninv: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    position_of: dict[str, str] = field(default_factory=dict)
    cone_shift_columns: dict[str, int] = field(default_factory=dict)
    cone_shifts: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class AdjustOptions:
    """Choose the datum, starting values, and weights for the adjustment.

    ``fixed_variance`` keeps the weights of the specified classes and their
    subclasses unchanged during variance component estimation. The
    ``initial_weights`` and ``initial_transforms`` can warm-start a solve.
    A photogrammetry datum requires fixed scale and uses the survey frame
    in place of a fixed scan. It solves near the exported scan frames and
    projects poses, markers and covariance back into the survey frame.
    """

    default_sigma_mm: float | None = None
    centers: Mapping[str, Sequence[float]] | None = None
    origin: Sequence[float] | None = None
    variance_components: bool = False
    fixed_variance: Sequence[str] = ()
    photogrammetry_datum: bool = False
    initial_weights: Mapping[str, float] | None = None
    initial_transforms: Mapping[str, np.ndarray] | None = None
    cone_position_shifts: bool = False
    shift_positions: Sequence[str] | None = None
    max_iterations: int = 50
    tol: float = 1e-9


class AdjustmentCancelled(Exception):
    """The caller stopped the adjustment before it could produce a result."""


class UndeterminedScans(CalculationRefused):
    """The observations leave these scans' positions undetermined: not linked to a fixed scan,
    or linked too weakly (``scans``: their ids). Adjusting without them is the caller's choice."""

    def __init__(self, message: str, scans):
        super().__init__(message)
        self.scans = tuple(scans)


@dataclass(frozen=True)
class PairEdge:
    """ICP result between two scans (exported frames, mm).

    ``transform`` maps source points onto the target: ``T @ x_source ≈ x_target``.
    ``information`` is 6×6 on a twist ``(omega, t)`` of the source relative to
    the target, about ``information_origin``.
    """

    source: str
    target: str
    transform: np.ndarray
    information: np.ndarray
    information_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.source == self.target:
            raise ValueError(f"edge {self.source!r}: source and target are the same scan")
        T = np.asarray(self.transform, dtype=np.float64)
        H = np.asarray(self.information, dtype=np.float64)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError(f"edge {self.source}->{self.target}: transform must be finite 4×4")
        if H.shape != (6, 6) or not np.all(np.isfinite(H)):
            raise ValueError(f"edge {self.source}->{self.target}: information must be finite 6×6")
        object.__setattr__(self, "transform", T)
        object.__setattr__(self, "information", 0.5 * (H + H.T))
        object.__setattr__(
            self, "information_origin", tuple(float(v) for v in self.information_origin)
        )


@dataclass(frozen=True)
class PhotoObservations:
    """Photogrammetry points matched to stickers.

    ``xyz`` (N×3, mm) in the photogrammetry frame; point ``names[i]`` is
    sticker ``markers[i]``. ``covariance`` (3N×3N, mm²) over all points:
    block-diagonal for independent points, full for correlated ones.
    ``initial``: the similarity photogrammetry → common frame to start from
    (the matching's). ``fixed_scale``: the scale is held at 1.
    """

    names: tuple[str, ...]
    markers: tuple[str, ...]
    xyz: np.ndarray
    covariance: np.ndarray
    initial: Similarity
    fixed_scale: bool = False

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float64).reshape(-1, 3)
        C = np.asarray(self.covariance, dtype=np.float64)
        n = len(xyz)
        if len(self.names) != n or len(self.markers) != n:
            raise ValueError("photogrammetry: names, markers and xyz must have the same length")
        if len(set(self.markers)) != n or len(set(self.names)) != n:
            raise ValueError("photogrammetry: a point or a sticker is used twice")
        if C.shape != (3 * n, 3 * n) or not np.all(np.isfinite(C)):
            raise ValueError("photogrammetry: covariance must be a finite 3N×3N matrix")
        C = 0.5 * (C + C.T)
        try:
            np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            raise ValueError("photogrammetry: covariance must be positive definite") from None
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "covariance", C)
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "markers", tuple(self.markers))
