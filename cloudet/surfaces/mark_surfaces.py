"""Associate fitted Mark surfaces with stickers and paired points."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.data.files import capture_reads, content_digest
from cloudet.data.mark_assignment import MarkPlane
from cloudet.data.mark_planes.catalogue import SavedMarkPlane, register_planes
from cloudet.data.mark_planes.reader import PlaneFiles
from cloudet.data.markers import load_markers
from cloudet.data.photo_matches import current_matches, load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.rules import RuleValues


def mark_planes(root: Path, *, values=None) -> list[MarkPlane]:
    """List the marked planes and their named markers and photogrammetry points."""

    markers = load_markers(root)
    matches = current_matches(load_matches(root), load_photogrammetry(root), markers)
    return [surface.mark for surface in read_mark_surfaces(root, markers, matches, values or RuleValues())]


@dataclass(frozen=True)
class MarkSurface:
    """A saved plane's attachments and its pairs, read at the same version."""

    mark: MarkPlane
    files: PlaneFiles


def read_mark_surfaces(root, markers, matches, rules, *, plane_ids=None, scans=None):
    """Read the fitted planes and resolve the pairs that sit on each surface."""
    with capture_reads() as records:
        planes = tuple(register_planes(root, plane_ids=plane_ids, scans=scans))
    saved = tuple(SavedMarkPlane(scan, record, content_digest(records[record.source.resolve()]))
                  for scan, record in planes)
    return surfaces_from_marks(saved, markers, matches, rules)


def surfaces_from_marks(planes, markers, matches, rules):
    """Associate saved plane references with the current stickers and pairs."""
    marker_of = {(row.scan, row.plane_id, row.circle_index): row.marker
                 for row in (markers.observations if markers is not None else ())
                 if row.kind == "sticker" and row.plane_id is not None and row.circle_index is not None}
    photo_of = {} if matches is None else {pair.marker: pair.photo for pair in matches.used_pairs()}
    out = []
    for saved in planes:
        scan, record = saved.scan, saved.record
        fit = record.doc.get("fit") or {}
        geometry = fit.get("plane")
        if geometry is None:
            continue
        circle_ids = tuple(sorted(int(circle.get("circle_index", 0)) for circle in fit.get("circles", ())
                                  if _on_plane(circle, geometry, rules)))
        names = tuple(sorted({marker_of[scan, record.plane_id, index] for index in circle_ids
                              if (scan, record.plane_id, index) in marker_of}))
        photos = tuple(sorted({photo_of[name] for name in names if name in photo_of}))
        label = str(record.doc.get("name", f"p{record.plane_id}"))
        mark = MarkPlane(scan, record.plane_id, label, len(circle_ids), names, photos, circle_ids, saved.fingerprint)
        out.append(MarkSurface(mark, record))
    return out


def _on_plane(circle, plane, rules):
    if circle.get("center") is None:
        return False
    centre = np.asarray(circle["center"], float)
    circle_normal = np.asarray(circle.get("normal") or [0, 0, 1], float)
    normal = np.asarray(plane["normal"], float)
    normal /= np.linalg.norm(normal)
    distance = abs(float(normal @ centre + float(plane["d"])))
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(normal @ circle_normal) / np.linalg.norm(circle_normal))))))
    return distance <= rules.circle_plane_mm and angle <= rules.circle_plane_deg
