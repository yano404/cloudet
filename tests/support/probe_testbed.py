"""Small projects for testing probe observation edits and exports."""

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.mark.sticker_table import export_markers, sticker_table
from cloudet.register.reference_points import apply_cone_rows, load_reference_points, save_reference_points, validate_cone_rows

STICKER = Observation("scan_5", "S001", (10.0, 0.0, 0.3), kind="sticker", normal=(0.0, 0.0, 1.0),
                      face_xyz=(10.0, 0.0, 0.0), offset_mm=0.3)


def probe_project(parent, cones=()):
    root = parent / "proj"
    (root / "ply").mkdir(parents=True)
    scans = []
    for k, sid in enumerate(("scan_5", "scan_6")):
        write_ply_xyz(root / "ply" / f"{sid}.ply", np.zeros((5, 3)))
        scans.append(Scan(sid, f"ply/{sid}.ply", fixed=k == 0))
    save_scans(root, ScanSet(scans))
    save_markers(root, MarkerSet(list(cones) + [STICKER], sigma_mm=0.03))
    return root


CONES = (Observation("scan_5", "T1", (1.0, 2.0, 3.0)), Observation("scan_6", "T1", (1.0, 2.0, 3.1), sigma_mm=0.02),
         Observation("scan_6", "T2", (5.0, 5.0, 5.0), note="probe"))


@pytest.fixture
def reference_and_marker_exports(tmp_path):
    a = probe_project(tmp_path / "a")
    b = probe_project(tmp_path / "b")
    st = load_reference_points(a)
    rows = [{"scan": o.scan, "id": o.marker, "x": str(o.xyz[0]), "y": str(o.xyz[1]), "z": str(o.xyz[2]),
             "sigma": "" if o.sigma_mm is None else str(o.sigma_mm), "use": "true", "class": "cone", "note": o.note,
             "source": "typed"} for o in CONES]
    parsed, _ = validate_cone_rows(rows, ["scan_5", "scan_6"])
    save_reference_points(a, apply_cone_rows(st.references, rows, parsed))
    export_markers(b, sticker_table(b, [], manual=list(CONES))[1])  # Mark: Enter markers… then Export
    return a, b
