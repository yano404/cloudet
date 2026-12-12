"""Identify the saved faces that need an operator's attention."""

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
import numpy as np
from scipy.ndimage import label

from cloudet.data.object_storage import load_objects
from cloudet.measure.face_block_fit import fit_block_plane
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.face_residuals import read_face_residuals
from cloudet.measure.face_scope import face_point_digest
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.measure.review_sources import review_sources


class IssueKind(Enum):
    """The conditions that put a face or scan in the Inspect list."""

    SCAN = "scan off"
    REPEATED = "scan off on several faces"
    PATCH = "residual patch"
    SPLIT = "split in two"


@dataclass(frozen=True, eq=False)
class FacePatch:
    """One connected group of bins beside the fitted plane."""

    cells: np.ndarray
    u_edges: np.ndarray
    v_edges: np.ndarray
    height_mm: float
    fraction: float
    tilt_mrad: float | None = None
    separation_mm: float | None = None

    def contains(self, uv):
        """Select the points in this patch in the fitted face's coordinates."""
        horizontal = np.clip(self.u_edges.searchsorted(uv[:, 0], side="right") - 1, 0, self.cells.shape[0] - 1)
        vertical = np.clip(self.v_edges.searchsorted(uv[:, 1], side="right") - 1, 0, self.cells.shape[1] - 1)
        inside = (uv[:, 0] >= self.u_edges[0]) & (uv[:, 0] <= self.u_edges[-1])
        inside &= (uv[:, 1] >= self.v_edges[0]) & (uv[:, 1] <= self.v_edges[-1])
        return inside & self.cells[horizontal, vertical]


@dataclass(frozen=True)
class InspectionIssue:
    """A named trigger with the measured difference or marked region."""

    kind: IssueKind
    faces: tuple[str, ...]
    scan: str | None = None
    difference_mm: float | None = None
    p: float | None = None
    patch: FacePatch | None = None

    @property
    def key(self):
        """Remember a list selection by its issue and affected inputs."""
        return self.kind, self.scan, self.faces


def scan_issues(record, identity, rules):
    """Find scan positions beyond both the error goal and the p threshold."""
    issues = {}
    for row in review_sources(record, identity):
        comparison = row.comparison
        delta, probability = comparison.difference_mm, comparison.position_p
        if (row.scan is None or delta is None or probability is None or
                abs(delta) <= rules.inspect_scan_offset_mm or probability >= rules.inspect_scan_p):
            continue
        issue = InspectionIssue(IssueKind.SCAN, (identity,), row.scan, delta, probability)
        if row.scan not in issues or abs(delta) > abs(issues[row.scan].difference_mm):
            issues[row.scan] = issue
    return tuple(issues.values())


def group_scan_issues(issues, minimum_faces):
    """Collapse a scan's repeated errors into one registration issue."""
    affected = defaultdict(list)
    for issue in issues:
        if issue.kind is IssueKind.SCAN:
            affected[issue.scan].append(issue)
    repeated = {scan: entries for scan, entries in affected.items() if len(entries) >= minimum_faces}
    groups = [
        InspectionIssue(IssueKind.REPEATED, tuple(face for entry in entries for face in entry.faces), scan,
                        max((entry.difference_mm for entry in entries), key=abs))
        for scan, entries in repeated.items()
    ]
    return (*groups, *(issue for issue in issues if issue.kind is not IssueKind.SCAN or issue.scan not in repeated))


def residual_patches(residuals, rules):
    """Keep connected high or low residuals covering enough measured bins."""
    mean = residuals.mean_mm
    covered = np.count_nonzero(np.isfinite(mean))
    if not covered:
        return ()
    patches = []
    for sign in (-1, 1):
        components, total = label(sign * mean >= rules.inspect_patch_height_mm)
        sizes = np.bincount(components.ravel())
        for component in range(1, total + 1):
            fraction = sizes[component] / covered
            if fraction < rules.inspect_patch_fraction:
                continue
            mask = components == component
            patches.append(FacePatch(mask, residuals.u_edges_mm, residuals.v_edges_mm,
                                     float(np.median(mean[mask])), fraction))
    return tuple(sorted(patches, key=lambda patch: (-patch.fraction, -abs(patch.height_mm))))


def _split_values(patch, summaries, sigma):
    in_patch, outside = [], []
    for points in summaries.values():
        mask = patch.contains(points.uv)
        in_patch.append(points.xyz[mask])
        outside.append(points.xyz[~mask])
    try:
        first, second = (fit_block_plane(np.concatenate(parts)) for parts in (in_patch, outside))
    except (CalculationRefused, ValueError):
        return None
    if first.covariance is None or second.covariance is None:
        return None
    left, right = first.chart, second.chart
    normal_product = abs(left.normal @ right.normal)
    angle = np.arccos(np.clip(normal_product, 0., 1.))
    normal = right.normal if left.normal @ right.normal > 0 else -right.normal
    centre = (left.origin + right.origin) / 2
    distance = abs((centre - left.origin) @ left.normal - (centre - right.origin) @ normal)
    cov = first.covariance + second.covariance
    if distance <= sigma * np.sqrt(cov[0, 0]) or angle <= sigma * np.sqrt(np.trace(cov[1:, 1:])):
        return None
    return float(distance), float(angle * 1e3)


def _patch_issue(identity, residuals, rules):
    patches = residual_patches(residuals, rules)
    for patch in patches:
        values = _split_values(patch, residuals.scan_points, rules.inspect_split_sigma)
        if values is not None:
            distance, angle = values
            split = FacePatch(patch.cells, patch.u_edges, patch.v_edges, patch.height_mm, patch.fraction, angle, distance)
            return InspectionIssue(IssueKind.SPLIT, (identity,), patch=split)
    return InspectionIssue(IssueKind.PATCH, (identity,), patch=patches[0]) if patches else None


@dataclass(frozen=True)
class InspectionResult:
    """The remaining issues and the faces explicitly checked for this result."""

    issues: tuple[InspectionIssue, ...] = ()
    approved: frozenset[str] = frozenset()


def inspect_faces(root, record, rules, *, cancelled):
    """Read the current fitted faces, excluding approvals for unchanged inputs."""
    if record is None or not record.is_current:
        return InspectionResult()
    objects = load_objects(root)
    if objects is None:
        return InspectionResult()
    issues, approved = [], set()
    for _, face in objects.faces():
        if cancelled():
            return InspectionResult()
        identity = face.id
        fit = record.face(identity)
        if fit is None or fit.plane is None:
            continue
        approval = face.decisions.approved
        if approval is not None and approval.adjustment == record.solution.identity:
            sources = measured_faces(root, approval.adjustment, objects, only=identity)[0][1]
            if face_point_digest(root, sources) == approval.point_digest:
                approved.add(identity)
                continue
        issues.extend(scan_issues(record, identity, rules))
        residuals = read_face_residuals(root, record, identity)
        if residuals is not None and residuals.has_scan_residuals:
            issue = _patch_issue(identity, residuals, rules)
            if issue is not None:
                issues.append(issue)
    return InspectionResult(group_scan_issues(issues, rules.inspect_scan_faces), frozenset(approved))
