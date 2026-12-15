"""Consistency checks for ``scans.json`` and ``registration/markers.json``.

Checks never raise for problems in the data: they return a list of
:class:`Issue` so the GUI can show them in a table and the CLI can print them.
``error`` means registration cannot run as described; ``warning`` means it can
but the result is weak or suspicious; ``info`` is for the record.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from cloudet.data.cone_sources import is_polyworks_cones, source_file
from cloudet.data.markers import STICKER_CLASS, MarkerSet, load_markers
from cloudet.data.scans import ScanSet, known_scan_ids, load_scans

__all__ = [
    "Issue",
    "MarkerLink",
    "check_markers",
    "marker_links",
    "marker_positions",
]

# A rigid transform needs three non-collinear points; below this transverse
# spread (rms distance from the best-fit line, mm) the rotation about that line
# is practically undetermined.
_MIN_TRANSVERSE_SPREAD_MM = 5.0


@dataclass(frozen=True)
class Issue:
    """One finding. ``code`` is stable and machine-readable."""

    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    scan: str | None = None
    marker: str | None = None

    def __str__(self) -> str:
        return f"{self.severity}: {self.message}"


@dataclass(frozen=True)
class MarkerLink:
    """Two scans that measured at least one common marker."""

    a: str
    b: str
    markers: tuple[str, ...]
    transverse_spread_mm: float  # rms distance of the shared markers from their best-fit line

    @property
    def n_shared(self) -> int:
        """Count the distinct markers measured by both scans."""
        return len(self.markers)

    def is_rigid(self, min_shared: int = 3) -> bool:
        """Enough well-spread shared markers to fix a rigid transform alone."""
        return (
            self.n_shared >= min_shared
            and self.transverse_spread_mm >= _MIN_TRANSVERSE_SPREAD_MM
        )


def _transverse_spread(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    centered = points - points.mean(axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    residual_sum = singular_values[1] ** 2 + (singular_values[2] ** 2 if len(singular_values) > 2 else 0.0)
    return float(np.sqrt(residual_sum / len(points)))


def marker_positions(observations, enabled_scans=None):
    """Group used coordinates by marker and scan, keeping the first observed position."""
    by_marker: dict[str, dict[str, tuple[float, float, float]]] = defaultdict(dict)
    for observation in observations:
        if enabled_scans is None or observation.scan in enabled_scans:
            by_marker[observation.marker].setdefault(observation.scan, observation.xyz)
    return by_marker


def marker_links(positions) -> list[MarkerLink]:
    """Return scan pairs that share marker coordinates from the grouped observations."""
    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for marker, per_scan in positions.items():
        for pair in itertools.combinations(sorted(per_scan), 2):
            shared[pair].append(marker)

    links = []
    for (first, second), names in sorted(shared.items()):
        points = np.array([positions[marker][first] for marker in names], dtype=float)
        links.append(MarkerLink(first, second, tuple(names), _transverse_spread(points)))
    return links


def _components(scans: list[str], rigid_links: list[tuple[str, str]]) -> list[list[str]]:
    parent = dict(zip(scans, scans))

    def representative(scan: str) -> str:
        while parent[scan] != scan:
            parent[scan] = parent[parent[scan]]
            scan = parent[scan]
        return scan

    for first, second in rigid_links:
        parent[representative(first)] = representative(second)
    groups: dict[str, list[str]] = defaultdict(list)
    for scan in scans:
        groups[representative(scan)].append(scan)
    return list(groups.values())


def check_markers(
    markers: MarkerSet,
    scans: ScanSet | None = None,
    *,
    min_shared: int = 3,
    max_disagreement_mm: float = 1.0,
) -> list[Issue]:
    """Check marker observations (against ``scans`` when given).

    ``max_disagreement_mm``: two scans' coordinates for the same marker are in
    the same frame, so they should agree to within the survey's repeatability
    (well under 1 mm). Larger differences usually mean a mislabeled marker or a
    mixed-up scan id / coordinate frame.
    """
    if len(markers) == 0:
        return [Issue("error", "no_observations", "markers.json has no observations")]

    issues: list[Issue] = []
    if scans is not None:
        for scan in markers.scans():
            if scan not in scans:
                issues.append(
                    Issue(
                        "error",
                        "unknown_scan",
                        f"observations refer to scan {scan!r}, which is not in scans.json",
                        scan=scan,
                    )
                )

    used = markers.used()
    issues.extend(_duplicate_observations(used))
    enabled = None if scans is None else [scan.id for scan in scans.enabled()]
    positions = marker_positions(used, None if enabled is None else set(enabled))
    if enabled is not None:
        issues.extend(_scan_coverage(positions, enabled, min_shared))
    issues.extend(_position_checks(positions, max_disagreement_mm))
    issues.extend(_link_checks(positions, enabled, min_shared))
    return issues


def _duplicate_observations(used):
    kinds = defaultdict(list)
    for observation in used:
        kinds[(observation.scan, observation.marker)].append(observation.kind)
    for (scan, name), observed in kinds.items():
        count = len(observed)
        if count > 1 and any(kind != "cone" for kind in observed):
            yield Issue(
                "error",
                "duplicate_observation",
                f"scan {scan!r} has {count} used observations of marker {name!r}",
                scan=scan,
                marker=name,
            )


def _scan_coverage(positions, enabled, min_shared):
    per_scan = defaultdict(set)
    for marker, observations in positions.items():
        for scan in observations:
            per_scan[scan].add(marker)
    for scan in enabled:
        count = len(per_scan.get(scan, ()))
        if count == 0:
            yield Issue(
                "warning",
                "scan_without_markers",
                f"scan {scan!r} has no marker observations; it can only be "
                "tied to the others through point-cloud overlap",
                scan=scan,
            )
        elif count < min_shared:
            yield Issue(
                "warning",
                "few_markers",
                f"scan {scan!r} has {count} marker(s); {min_shared} are needed "
                "to fix a rigid transform",
                scan=scan,
            )


def _position_checks(positions, max_disagreement_mm):
    issues = []
    single_scan_markers = sorted(name for name, per_scan in positions.items() if len(per_scan) == 1)
    if single_scan_markers:
        shown = ", ".join(single_scan_markers[:10]) + (" ..." if len(single_scan_markers) > 10 else "")
        issues.append(
            Issue(
                "info",
                "single_scan_markers",
                f"{len(single_scan_markers)} marker(s) were measured by one scan only and add no "
                f"constraint: {shown}",
            )
        )

    for name, per_scan in positions.items():
        if len(per_scan) < 2:
            continue
        points = np.array(list(per_scan.values()), dtype=float)
        spread = float(np.max(np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)))
        if spread > max_disagreement_mm:
            issues.append(
                Issue(
                    "warning",
                    "marker_disagreement",
                    f"marker {name!r}: scans {', '.join(map(repr, per_scan))} differ by "
                    f"{spread:.3f} mm (> {max_disagreement_mm:g} mm); check the "
                    "marker name, scan id and coordinate frame",
                    marker=name,
                )
            )
    return issues


def _link_checks(positions, enabled, min_shared):
    issues = []
    links = marker_links(positions)
    for link in links:
        if link.n_shared < min_shared:
            issues.append(
                Issue(
                    "warning",
                    "weak_link",
                    f"scans {link.a!r} and {link.b!r} share only {link.n_shared} "
                    f"marker(s); {min_shared} are needed to fix their relative position",
                    scan=link.a,
                )
            )
        elif link.transverse_spread_mm < _MIN_TRANSVERSE_SPREAD_MM:
            issues.append(
                Issue(
                    "warning",
                    "collinear_link",
                    f"scans {link.a!r} and {link.b!r}: the {link.n_shared} shared "
                    "markers lie almost on a line; rotation about it is undetermined",
                    scan=link.a,
                )
            )

    if enabled is not None:
        rigid_links = [(link.a, link.b) for link in links if link.is_rigid(min_shared)]
        connected_groups = _components(enabled, rigid_links)
        if len(connected_groups) > 1:
            parts = "; ".join("{" + ", ".join(sorted(group)) + "}" for group in connected_groups)
            issues.append(
                Issue(
                    "warning",
                    "disconnected",
                    f"markers alone do not connect all scans; groups: {parts}. "
                    "Point-cloud overlap has to tie them together.",
                )
            )
    return issues


def check_manual_markers(root: str | Path, manual: Sequence) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for replacing the hand-entered observations by ``manual``.

    Stickers come from the fitted circles. Only cones allow repeated
    observations of a marker in one scan. The checks flag unknown scans
    and warn if a hand-entered marker differs by more than 1 mm across scans.
    """
    scans = load_scans(root)
    known = set(known_scan_ids(scans))
    errors, warnings = [], []
    position_ids = {position.id for position in scans.positions} if scans is not None else set()
    for observation in manual:
        label = f"{observation.scan}/{observation.marker}"
        if observation.kind == STICKER_CLASS:
            errors.append(f"{label}: class 'sticker' comes from the fitted circles; use another class")
        retained_file = observation.kind == "cone" and is_polyworks_cones(source_file(observation.source))
        if observation.scan not in known and observation.position_id not in position_ids and not retained_file:
            errors.append(f"{label}: scan {observation.scan!r} is not in scans.json")
    stickers = [observation for observation in (load_markers(root) or MarkerSet()).observations
                if observation.kind == STICKER_CLASS]
    combined = MarkerSet(list(manual) + stickers)
    names = {observation.marker for observation in manual}
    for issue in check_markers(combined, scans):
        if issue.code == "duplicate_observation" and issue.marker in names:
            errors.append(issue.message)
        elif issue.code == "marker_disagreement" and issue.marker in names:
            warnings.append(issue.message)
    return errors, warnings
