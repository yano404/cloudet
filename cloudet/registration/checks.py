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

import numpy as np

from cloudet.registration.markers import MarkerSet
from cloudet.registration.scans import ScanSet, cloud_key, resolve_cloud_path

__all__ = [
    "Issue",
    "MarkerLink",
    "check_markers",
    "check_scans",
    "has_errors",
    "marker_links",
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


def has_errors(issues: list[Issue]) -> bool:
    return any(i.severity == "error" for i in issues)


def check_scans(
    scans: ScanSet,
    project_dir: str | Path | None = None,
) -> list[Issue]:
    """Check a scan list; with ``project_dir`` also check that files exist."""
    out: list[Issue] = []
    if len(scans) == 0:
        return [Issue("error", "no_scans", "scans.json lists no scans")]

    enabled = scans.enabled()
    if not enabled:
        out.append(Issue("error", "no_enabled_scans", "every scan is disabled"))

    for s in scans.scans:
        if s.fixed and not s.enabled:
            out.append(
                Issue(
                    "error",
                    "fixed_disabled",
                    f"scan {s.id!r} is both fixed (reference) and disabled",
                    scan=s.id,
                )
            )
    if enabled and not any(s.fixed for s in enabled):
        out.append(
            Issue(
                "error",
                "no_fixed_scan",
                "no enabled scan is marked fixed; registration needs one scan "
                "to define the reference frame",
            )
        )

    by_cloud: dict[str, list[str]] = defaultdict(list)
    for s in scans.scans:
        by_cloud[cloud_key(s.cloud)].append(s.id)
    for cloud, ids in by_cloud.items():
        if len(ids) > 1:
            out.append(
                Issue(
                    "error",
                    "duplicate_cloud",
                    f"scans {', '.join(map(repr, ids))} use the same file {cloud!r}",
                    scan=ids[0],
                )
            )

    if project_dir is not None:
        for s in scans.scans:
            if not resolve_cloud_path(project_dir, s).is_file():
                out.append(
                    Issue(
                        "error" if s.enabled else "warning",
                        "missing_cloud",
                        f"scan {s.id!r}: file not found: {s.cloud}",
                        scan=s.id,
                    )
                )
    return out


@dataclass(frozen=True)
class MarkerLink:
    """Two scans that measured at least one common marker."""

    a: str
    b: str
    markers: tuple[str, ...]
    transverse_spread_mm: float  # rms distance of the shared markers from their best-fit line

    @property
    def n_shared(self) -> int:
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
    c = points - points.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    # rms distance from the best-fit line = sqrt((s1^2 + s2^2) / n)
    return float(np.sqrt((s[1] ** 2 + (s[2] ** 2 if len(s) > 2 else 0.0)) / len(points)))


def marker_links(
    markers: MarkerSet,
    scans: ScanSet | None = None,
) -> list[MarkerLink]:
    """Scan pairs sharing used markers (only enabled scans when ``scans`` is given)."""
    allowed = None if scans is None else {s.id for s in scans.enabled()}
    seen: dict[str, dict[str, tuple[float, float, float]]] = defaultdict(dict)
    for o in markers.used():
        if allowed is not None and o.scan not in allowed:
            continue
        seen[o.marker].setdefault(o.scan, o.xyz)  # first row wins; duplicates are reported elsewhere

    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for marker, per_scan in seen.items():
        for a, b in itertools.combinations(sorted(per_scan), 2):
            shared[(a, b)].append(marker)

    links = []
    for (a, b), names in sorted(shared.items()):
        pts = np.array([seen[m][a] for m in names], dtype=float)
        links.append(MarkerLink(a, b, tuple(names), _transverse_spread(pts)))
    return links


def _components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = defaultdict(list)
    for n in nodes:
        groups[find(n)].append(n)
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
    out: list[Issue] = []
    if len(markers) == 0:
        return [Issue("error", "no_observations", "markers.json has no observations")]

    if scans is not None:
        for sid in markers.scans():
            if sid not in scans:
                out.append(
                    Issue(
                        "error",
                        "unknown_scan",
                        f"observations refer to scan {sid!r}, which is not in scans.json",
                        scan=sid,
                    )
                )

    counts: dict[tuple[str, str], int] = defaultdict(int)
    for o in markers.used():
        counts[(o.scan, o.marker)] += 1
    for (sid, name), n in counts.items():
        if n > 1:
            out.append(
                Issue(
                    "error",
                    "duplicate_observation",
                    f"scan {sid!r} has {n} used observations of marker {name!r}",
                    scan=sid,
                    marker=name,
                )
            )

    enabled_ids = (
        None if scans is None else {s.id for s in scans.enabled()}
    )
    used = [
        o
        for o in markers.used()
        if enabled_ids is None or o.scan in enabled_ids
    ]

    per_scan: dict[str, set[str]] = defaultdict(set)
    per_marker: dict[str, dict[str, tuple[float, float, float]]] = defaultdict(dict)
    for o in used:
        per_scan[o.scan].add(o.marker)
        per_marker[o.marker].setdefault(o.scan, o.xyz)

    if scans is not None:
        for s in scans.enabled():
            n = len(per_scan.get(s.id, ()))
            if n == 0:
                out.append(
                    Issue(
                        "warning",
                        "scan_without_markers",
                        f"scan {s.id!r} has no marker observations; it can only be "
                        "tied to the others through point-cloud overlap",
                        scan=s.id,
                    )
                )
            elif n < min_shared:
                out.append(
                    Issue(
                        "warning",
                        "few_markers",
                        f"scan {s.id!r} has {n} marker(s); {min_shared} are needed "
                        "to fix a rigid transform",
                        scan=s.id,
                    )
                )

    single = sorted(m for m, ps in per_marker.items() if len(ps) == 1)
    if single:
        shown = ", ".join(single[:10]) + (" ..." if len(single) > 10 else "")
        out.append(
            Issue(
                "info",
                "single_scan_markers",
                f"{len(single)} marker(s) were measured by one scan only and add no "
                f"constraint: {shown}",
            )
        )

    for name, ps in per_marker.items():
        if len(ps) < 2:
            continue
        pts = np.array(list(ps.values()), dtype=float)
        spread = float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))
        if spread > max_disagreement_mm:
            out.append(
                Issue(
                    "warning",
                    "marker_disagreement",
                    f"marker {name!r}: scans {', '.join(map(repr, ps))} differ by "
                    f"{spread:.3f} mm (> {max_disagreement_mm:g} mm); check the "
                    "marker name, scan id and coordinate frame",
                    marker=name,
                )
            )

    links = marker_links(markers, scans)
    for link in links:
        if link.n_shared < min_shared:
            out.append(
                Issue(
                    "warning",
                    "weak_link",
                    f"scans {link.a!r} and {link.b!r} share only {link.n_shared} "
                    f"marker(s); {min_shared} are needed to fix their relative position",
                    scan=link.a,
                )
            )
        elif link.transverse_spread_mm < _MIN_TRANSVERSE_SPREAD_MM:
            out.append(
                Issue(
                    "warning",
                    "collinear_link",
                    f"scans {link.a!r} and {link.b!r}: the {link.n_shared} shared "
                    "markers lie almost on a line; rotation about it is undetermined",
                    scan=link.a,
                )
            )

    if scans is not None:
        nodes = [s.id for s in scans.enabled()]
        edges = [(l.a, l.b) for l in links if l.is_rigid(min_shared)]
        comps = _components(nodes, edges)
        if len(comps) > 1:
            parts = "; ".join("{" + ", ".join(sorted(c)) + "}" for c in comps)
            out.append(
                Issue(
                    "warning",
                    "disconnected",
                    f"markers alone do not connect all scans; groups: {parts}. "
                    "Point-cloud overlap has to tie them together.",
                )
            )
    return out
