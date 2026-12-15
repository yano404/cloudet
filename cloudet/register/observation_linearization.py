"""Linearize observations and test their residuals."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import chi2 as chi2_dist
from cloudet.data.markers import DEFAULT_CLASS
from cloudet.register.adjustment_diagnostics import OutlierTest
from cloudet.register.adjustment_types import SolverState


MARKERS = "markers"


EDGES = "edges"


PHOTO = "photogrammetry"


def marker_class_key(kind: str) -> str:
    """Variance class of marker kind ``kind``: cones (the default kind) ``"markers"``, the others
    ``"markers:<kind>"`` (e.g. ``"markers:sticker"``)."""
    return MARKERS if kind == DEFAULT_CLASS else f"{MARKERS}:{kind}"


def class_order(keys) -> list[str]:
    """The variance classes in the order reported: cones, the other marker kinds (sorted), the
    photogrammetry when there is one, the edges (always)."""
    keys = set(keys)
    return [MARKERS] + sorted(keys - {MARKERS, PHOTO, EDGES}) + ([PHOTO] if PHOTO in keys else []) + [EDGES]


@dataclass
class Linear:
    """One observation group linearised: residual ``r`` (k), Jacobian ``J`` (k × len(cols)) over the
    unknowns ``cols``, weight parts ``[(class, k × k)]``, the rows tested together (``units``)."""

    r: np.ndarray
    cols: list
    J: np.ndarray
    weights: list
    units: list

    def __post_init__(self) -> None:
        # the normal equations add J's columns at cols with fancy indexing: a column twice would be
        # overwritten, not added (two parts of one kind on the same unknowns must be summed first)
        if len(set(self.cols)) != len(self.cols):
            raise ValueError("an observation's Jacobian names an unknown twice")

    @property
    def W(self) -> np.ndarray:
        """Sum the contributions of all variance classes to the weight matrix."""
        return sum(Wc for _c, Wc in self.weights)


def dense_jacobian(blocks: list) -> tuple[list, np.ndarray]:
    """``[(first column, k × w block)]`` → (the columns one by one, the k × Σw Jacobian)."""
    if not blocks:
        return [], np.zeros((0, 0))
    cols = [c + i for c, B in blocks for i in range(B.shape[1])]
    return cols, np.hstack([B for _c, B in blocks])


def group_test(M: np.ndarray, v: np.ndarray, W: np.ndarray):
    """Baarda's test of one observation group: ``v`` = its rows of W r, ``M`` = its block of
    W Q_vv W (Q_vv: the residuals' cofactor), ``W`` its own weight block. The directions with
    a redundancy below 1 % are not tested (nothing else checks them); None when none is left."""
    w, U = np.linalg.eigh(W)
    S = U @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-300))) @ U.T  # W^(-1/2)
    lam, V = np.linalg.eigh(S @ M @ S)  # the redundancy numbers of its directions
    z = V.T @ (S @ v)
    ok = lam > 0.01
    if not ok.any():
        return None
    x2 = float(np.sum(z[ok] ** 2 / lam[ok]))
    dof = int(ok.sum())
    return OutlierTest(x2, dof, float(chi2_dist.sf(x2, dof)))


def quick_tests(lin: Linear, Ninv: np.ndarray) -> list:
    """Each unit of a linearised group against the rest, every weight kept (:func:`group_test`)."""
    if not lin.cols:
        return [None] * len(lin.units)
    W = lin.W
    WJ = W @ lin.J
    v = W @ lin.r
    Q = Ninv[np.ix_(lin.cols, lin.cols)]
    out = []
    for rows in lin.units:
        M = W[rows, rows] - WJ[rows] @ Q @ WJ[rows].T
        out.append(group_test(0.5 * (M + M.T), v[rows], W[rows, rows]))
    return out


def prediction_test(gap: np.ndarray, J: np.ndarray, cols: list, C_obs: np.ndarray, Ninv: np.ndarray,
                    observed: np.ndarray | None = None):
    """The exact test of an observation left out: ``gap`` (observation − prediction of the adjustment
    made without it) over ``C_obs + J Q Jᵀ`` (Q: that adjustment's covariance of ``cols``). With
    ``observed`` (orthonormal columns), only those directions are tested (an edge says nothing along
    the others)."""
    C = C_obs + (J @ Ninv[np.ix_(cols, cols)] @ J.T if cols else 0.0)
    g = gap
    if observed is not None:
        C = observed.T @ C @ observed
        g = observed.T @ gap
    x2 = float(g @ np.linalg.solve(C, g))
    dof = len(g)
    return OutlierTest(x2, dof, float(chi2_dist.sf(x2, dof)))


class ClassScales(dict):
    """Weight scales by variance class; a class not there weighs 1."""

    def __missing__(self, key):
        return 1.0


class ObservationKind:
    """Defaults: no unknowns of its own, links nothing by itself, gives no marker points."""

    def classes(self) -> list:
        """Return triples of variance class, observation count and direction count."""
        return []

    def parents(self) -> dict:
        """Map detailed variance classes to their reported parent classes."""
        return {}

    def sightings(self) -> list:
        """Return triples of scan ID, marker ID and measured coordinates."""
        return []

    def ties(self, by_marker: dict) -> list:
        """Return sets of scans whose positions are linked by the observation."""
        return []

    def datum_scans(self, by_marker: dict) -> set:
        """Identify scans with a direct tie to the reference coordinate frame."""
        return set()

    def extra_width(self) -> int:
        """Count the adjustment unknowns owned by this observation group."""
        return 0

    def extra_names(self) -> list:
        """Name the extra unknowns in their column order."""
        return []

    def start(self, o, column: int) -> None:
        """Prepare the group for the working origin and its first unknown column."""
        pass

    def update(self, delta: np.ndarray) -> None:
        """Apply this group's part of the adjustment correction."""
        pass

    def normals(self, sol: SolverState) -> list:
        """Return marker IDs and normal vectors in the common frame."""
        return []
