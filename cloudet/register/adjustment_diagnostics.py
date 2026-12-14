"""Adjustment diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from cloudet.data.rules import RuleValues
from cloudet.data.photo_matches import Similarity
from cloudet.register.adjustment_types import SolverState
from cloudet.core.pose_uncertainty import point_covariance
from cloudet.core.se3 import transform_point


@dataclass(frozen=True)
class OutlierTest:
    """One observation (3 coordinates) against the adjustment without it: ``chi2`` of its gap to
    the prediction over the predicted covariance (the observation's own as weighted plus that of
    the prediction), ``dof`` the directions the others determine (3 unless some are not
    checked by anything else), ``p`` its chi-square tail probability. Computed exactly for the
    linearised model (Baarda's test for the group: the same as adjusting again without it with
    the weights kept)."""

    chi2: float
    dof: int
    p: float

    @property
    def level(self) -> str:
        """Classify the test with the default project rules."""
        return RuleValues().test_level(self.p)

    def to_doc(self, rules: RuleValues | None = None) -> dict:
        """Serialize the test with the rules used to judge it."""
        probability = float(f"{self.p:.4g}") if rules is None else float(self.p)
        return {"chi2": round(float(self.chi2), 4), "dof": int(self.dof), "p": probability,
                "level": (rules or RuleValues()).test_level(self.p)}


def _vec(v, nd: int = 6) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(v).ravel()]


def _test_doc(t) -> dict | None:
    return None if t is None else t.to_doc()


@dataclass(frozen=True)
class PhotoResidual:
    """A photogrammetry point moved into the common frame minus its sticker's
    estimated position. ``normal``: the sticker's normal (registered);
    ``covariance``: the point's 3×3 block as weighted."""

    name: str
    marker: str
    residual_mm: np.ndarray
    covariance: np.ndarray
    normal: np.ndarray | None = None
    test: OutlierTest | None = None  # None: nothing else checks it (its sticker has no other observation)

    @property
    def residual_normal_mm(self) -> float | None:
        return None if self.normal is None else float(self.residual_mm @ self.normal)

    @property
    def residual_tangent_mm(self) -> float | None:
        if self.normal is None:
            return None
        return float(np.linalg.norm(self.residual_mm - (self.residual_mm @ self.normal) * self.normal))

    @property
    def normalized(self) -> float:
        return float(np.sqrt(self.residual_mm @ np.linalg.solve(self.covariance, self.residual_mm)))

    def to_doc(self) -> dict:
        """As saved in transforms.json's photogrammetry points."""
        return {"name": self.name, "marker": self.marker, "residual_mm": _vec(self.residual_mm, 5),
                "residual_normal_mm": None if self.normal is None else round(self.residual_normal_mm, 5),
                "residual_tangent_mm": None if self.normal is None else round(self.residual_tangent_mm, 5),
                "normalized": round(self.normalized, 3),
                "sigma_mm": round(float(np.sqrt(np.trace(self.covariance) / 3)), 6), "test": _test_doc(self.test)}


@dataclass
class PhotoResult:
    """The estimated similarity photogrammetry → common frame and its
    covariance over (rotation, translation of the photogrammetry centroid,
    ln scale) (6×6 with the scale held)."""

    similarity: Similarity
    covariance: np.ndarray
    centroid: np.ndarray  # of the used points, photogrammetry frame
    residuals: list[PhotoResidual] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)  # points of stickers no scan observes

    @property
    def rotation_std_rad(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.covariance[:3, :3])[-1], 0.0)))

    @property
    def translation_std_mm(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.covariance[3:6, 3:6])[-1], 0.0)))

    @property
    def scale_std(self) -> float | None:
        """Relative (= of ln scale); None with the scale held."""
        return None if self.covariance.shape[0] < 7 else float(np.sqrt(max(self.covariance[6, 6], 0.0)))

    def to_doc(self) -> dict:
        """As saved in transforms.json (``{"unused", "points": []}`` when no point was used)."""
        if not self.covariance.size:
            return {"unused": list(self.unused), "points": []}
        S = self.similarity
        return {
            "similarity": {"rotation": [_vec(row, 12) for row in S.rotation], "translation": _vec(S.translation, 6),
                           "scale": round(float(S.scale), 12)},
            "centroid": _vec(self.centroid, 6),
            "std": {"rotation_urad": round(self.rotation_std_rad * 1e6, 3),
                    "translation_mm": round(self.translation_std_mm, 6),
                    "scale_ppm": None if self.scale_std is None else round(self.scale_std * 1e6, 3)},
            "unused": list(self.unused),
            "points": [r.to_doc() for r in self.residuals],
        }


@dataclass(frozen=True)
class ClassStats:
    """Fit of one observation class (``markers``, ``markers:<kind>`` or ``edges``).

    ``variance_factor`` estimates ``sigma0**2`` with the given weights, or is absent
    when the class has no redundancy. With variance component
    estimation, ``weight_scale`` is what the weights were divided by.
    """

    count: int
    dof: int
    chi2: float
    redundancy: float
    variance_factor: float | None
    weight_scale: float


@dataclass(frozen=True)
class ScanDiagnostics:
    """Per-scan result. Lengths in mm, angles in rad, at ``center``."""

    scan: str
    fixed: bool
    hops: int
    center: np.ndarray
    displacement: np.ndarray
    rotation_rad: float
    translation_std_max_mm: float
    translation_weak_direction: np.ndarray
    rotation_std_max_rad: float


@dataclass(frozen=True)
class EdgeResidual:
    source: str
    target: str
    residual: np.ndarray  # (omega, t) about the adjustment origin
    chi2: float
    dof: int
    test: OutlierTest | None = None  # Baarda's test of the edge's 6 numbers (None: nothing else checks it)

    def to_doc(self) -> dict:
        """Its part of the edge's entry in transforms.json."""
        return {"chi2": round(float(self.chi2), 4), "dof": int(self.dof), "test": _test_doc(self.test)}


@dataclass(frozen=True)
class ObservationResidual:
    """``sigma_mm``: the isotropic sigma; for an anisotropic sticker the rms per
    coordinate of ``sigma_normal_mm`` / ``sigma_tangent_mm`` it was weighted
    with. ``normal``: the sticker's normal, registered."""

    scan: str
    marker: str
    residual_mm: np.ndarray  # registered observation - estimated marker
    sigma_mm: float
    kind: str = "cone"
    normal: np.ndarray | None = None
    sigma_normal_mm: float | None = None
    sigma_tangent_mm: float | None = None
    test: OutlierTest | None = None  # None: nothing else checks it (a marker seen once)

    @property
    def residual_normal_mm(self) -> float | None:
        return None if self.normal is None else float(self.residual_mm @ self.normal)

    @property
    def residual_tangent_mm(self) -> float | None:
        if self.normal is None:
            return None
        return float(np.linalg.norm(self.residual_mm - (self.residual_mm @ self.normal) * self.normal))

    @property
    def normalized(self) -> float:
        if self.sigma_normal_mm is not None:
            return float(np.hypot(self.residual_normal_mm / self.sigma_normal_mm,
                                  self.residual_tangent_mm / self.sigma_tangent_mm))
        return float(np.linalg.norm(self.residual_mm) / self.sigma_mm)

    def to_doc(self) -> dict:
        """As saved in transforms.json's observations."""
        d = {"scan": self.scan, "marker": self.marker, "kind": self.kind, "residual_mm": _vec(self.residual_mm, 5),
             "sigma_mm": float(self.sigma_mm), "normalized": round(self.normalized, 3), "test": _test_doc(self.test)}
        if self.sigma_normal_mm is not None:
            d.update(normal=_vec(self.normal, 6), sigma_normal_mm=float(self.sigma_normal_mm),
                     sigma_tangent_mm=float(self.sigma_tangent_mm),
                     residual_normal_mm=round(float(self.residual_normal_mm), 5),
                     residual_tangent_mm=round(float(self.residual_tangent_mm), 5))
        return d


@dataclass
class Adjustment:
    """Report solved poses, their covariance and the observations used to fit them."""

    transforms: dict[str, np.ndarray]
    markers: dict[str, np.ndarray]
    origin: np.ndarray
    iterations: int
    converged: bool
    sigma0_sq: float | None
    classes: dict[str, ClassStats]
    scans: dict[str, ScanDiagnostics]
    edges: list[EdgeResidual] = field(default_factory=list)
    observations: list[ObservationResidual] = field(default_factory=list)
    photogrammetry: PhotoResult | None = None
    covariance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    scan_columns: dict[str, int] = field(default_factory=dict)
    marker_columns: dict[str, int] = field(default_factory=dict)
    # the solution in the frames it was solved in and its observations (for the exact leave-one-out test)
    solution: SolverState | None = field(default=None, repr=False, compare=False)
    kinds: list = field(default_factory=list, repr=False, compare=False)
    # Cov(unknowns, photogrammetry points as given): rows as ``covariance``, columns 3 per point of
    # ``photo_names`` (photogrammetry frame); ``photo_covariance``: those points' covariance as weighted
    # (the given one over the class's weight scale). Empty without photogrammetry.
    photo_cross: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False, compare=False)
    photo_names: tuple = ()
    photo_covariance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False, compare=False)
    cone_shifts: dict[str, dict] = field(default_factory=dict)
    device_positions: dict[str, str] = field(default_factory=dict)
    pose_converged: bool | None = None
    vce_status: str = "not requested"

    def scan_covariance(self, scan: str) -> np.ndarray:
        """6×6 covariance of the scan's correction twist about :attr:`origin`."""
        if scan not in self.scan_columns:
            return np.zeros((6, 6))
        k = self.scan_columns[scan]
        return self.covariance[k : k + 6, k : k + 6].copy()

    def point_covariance(self, scan: str, xyz) -> np.ndarray:
        """3×3 covariance of ``transforms[scan] @ xyz`` (``xyz`` in the scan's exported frame).

        From the inverse normal matrix with the weights as used: the
        posterior covariance after variance component estimation, otherwise
        the a-priori one (multiply by :attr:`sigma0_sq` for the posterior).
        Fixed scans give zeros.
        """
        if scan not in self.scan_columns:
            return np.zeros((3, 3))
        point_world = transform_point(self.transforms[scan], np.asarray(xyz, dtype=np.float64))
        return point_covariance(self.scan_covariance(scan), point_world, self.origin)
