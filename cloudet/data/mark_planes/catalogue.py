"""List the fitted Mark planes stored for enabled scans."""

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import capture_reads, content_digest
from cloudet.data.mark_planes.reader import PlaneFiles, UnreadablePlaneInliers

from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.files import scan_planes_folder
from cloudet.data.mark_planes.paths import planes_dir
from cloudet.data.scans import load_scans


def register_planes(root: Path, *, plane_ids=None, scans=None, require_inliers=False):
    """Read fitted planes and optionally report a declared but unreadable inlier file."""

    scans = load_scans(root) if scans is None else scans
    for scan in scans.enabled() if scans is not None else ():
        if plane_ids is not None and scan.id not in plane_ids:
            continue
        requested = None if plane_ids is None else plane_ids[scan.id]
        inlier_errors = {} if require_inliers else None
        found, _bad = scan_planes_folder(planes_dir(scan_dir(root, scan.id)), plane_ids=requested,
                                        inlier_errors=inlier_errors)
        if inlier_errors:
            raise UnreadablePlaneInliers(f"{scan.id} › {next(iter(inlier_errors.values()))}")
        yield from ((scan.id, plane) for plane in found)


@dataclass(frozen=True)
class SavedMarkPlane:
    """One plane's saved metadata and the content identity of its record."""

    scan: str
    record: PlaneFiles
    fingerprint: str


def saved_mark_planes(root, scans, *, only=None):
    """Capture the saved plane references without reading their outline points."""
    with capture_reads() as reads:
        records = tuple(register_planes(root, scans=scans, plane_ids=None if only is None else dict.fromkeys(only)))
    return tuple(SavedMarkPlane(scan, record, content_digest(reads[record.source.resolve()]))
                 for scan, record in records)
