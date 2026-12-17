"""Identify the saved faces that need an operator's attention."""

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import Enum
import numpy as np
from scipy.ndimage import label

from cloudet.core.plane_opening import PlaneOpening
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.measure.compute_backend import measure_compute_backend
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.face_residuals import read_face_samples
from cloudet.data.survey.face_scope import face_point_digest
from cloudet.measure.inspection_planes import split_opening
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
    opening: PlaneOpening | None = None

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
    repeated = {scan: entries for scan, entries in affected.items() if len(entries) > 1 and len(entries) >= minimum_faces}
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


def _patch_issue(identity, samples, rules, compute_backend):
    patches = residual_patches(samples.residual_field(), rules)
    frame = samples.fitted.selection_frame
    for patch in patches:
        opening = split_opening(patch, samples, frame, compute_backend=compute_backend)
        if opening is not None and opening.lower_mm > rules.inspect_opening_mm:
            split = replace(patch, opening=opening)
            return InspectionIssue(IssueKind.SPLIT, (identity,), patch=split)
    return InspectionIssue(IssueKind.PATCH, (identity,), patch=patches[0]) if patches else None


@dataclass(frozen=True)
class InspectionResult:
    """The remaining issues and the faces explicitly checked for this result."""

    issues: tuple[InspectionIssue, ...] = ()
    approved: frozenset[str] = frozenset()
    individual: tuple[InspectionIssue, ...] | None = None

    def with_approval(self, identity, minimum_faces):
        """Remove one approved face and regroup the existing scan findings."""
        return self.with_face_review(identity, InspectionResult(approved=frozenset((identity,))), minimum_faces)

    def with_face_review(self, identity, review, minimum_faces, *, face_order=()):
        """Replace only one face's findings, then regroup the combined list."""
        raw = self.issues if self.individual is None else self.individual
        checked = review.issues if review.individual is None else review.individual
        combined = (*(issue for issue in raw if identity not in issue.faces), *checked)
        if face_order:
            order = {face: index for index, face in enumerate(face_order)}
            combined = tuple(sorted(combined, key=lambda issue: order.get(issue.faces[0], len(order))))
        approved = (self.approved - {identity}) | review.approved
        return InspectionResult(group_scan_issues(combined, minimum_faces), approved, combined)


def inspect_faces(root, record, rules, *, cancelled, only=None, catalogue=None):
    """Read the displayed fitted faces, excluding approvals for unchanged inputs."""
    if record is None or not record.is_current:
        return InspectionResult()
    objects = load_objects(root) if catalogue is None else catalogue.objects
    if objects is None:
        return InspectionResult()
    compute_backend = measure_compute_backend()
    issues, approved = [], set()
    for _, face in objects.faces():
        if only is not None and face.id != only:
            continue
        if cancelled():
            return InspectionResult()
        identity = face.id
        fit = record.face(identity)
        if fit is None or fit.plane is None:
            continue
        approval = face.decisions.approved
        if approval is not None and approval.adjustment == record.solution.identity:
            snapshot = read_project_pose_snapshot(root, record.solution.suffix or "") if catalogue is not None else None
            sources = measured_faces(root, approval.adjustment, catalogue if catalogue is not None else objects,
                                     only=identity, snapshot=snapshot)[0][1]
            if face_point_digest(root, sources) == approval.point_digest:
                if catalogue is not None:
                    read_face_samples(root, record, identity, catalogue=catalogue)
                approved.add(identity)
                continue
        issues.extend(scan_issues(record, identity, rules))
        samples = read_face_samples(root, record, identity, catalogue=catalogue)
        if samples is not None and samples.scans:
            issue = _patch_issue(identity, samples, rules, compute_backend)
            if issue is not None:
                issues.append(issue)
    return InspectionResult(group_scan_issues(issues, rules.inspect_scan_faces), frozenset(approved), tuple(issues))
