"""List the fitted Mark planes stored for enabled scans."""

from pathlib import Path

from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.files import scan_planes_folder
from cloudet.data.mark_planes.paths import planes_dir
from cloudet.data.scans import load_scans


def register_planes(root: Path, *, plane_ids=None, scans=None):
    """Read the fitted planes of the enabled scans without recovering files."""

    scans = load_scans(root) if scans is None else scans
    for scan in scans.enabled() if scans is not None else ():
        if plane_ids is not None and scan.id not in plane_ids:
            continue
        requested = None if plane_ids is None else plane_ids[scan.id]
        found, _bad = scan_planes_folder(planes_dir(scan_dir(root, scan.id)), plane_ids=requested)
        yield from ((scan.id, plane) for plane in found)
