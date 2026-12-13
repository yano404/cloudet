"""Multi-scan projects with groups, markers and a Mark window."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.manifest import SourceInfo, save_manifest
from tests.support.project_records import save_plane
from cloudet.core.picking import PickParams
from cloudet.data.scans import Scan, ScanSet
from cloudet.data.scans import save_scans
from PySide6.QtCore import Qt
from cloudet.gui.window import ProjectWindow


def sticker_feature(i, center, *, name=None, status="ok", diameter=20.32):
    return {
        "circle_index": i,
        "center": list(center),
        "normal": [0.0, 0.0, 1.0],
        "diameter_mm": diameter,
        "diameter_fixed": True,
        "name": name or f"S{i + 1:03d}",
        "name_auto": name is None,
        "status": status,
        "reasons": ["circular_feature", "uv_selection"],  # a rim fit: exportable
        "center_sigma_mm": 0.02,
        "normal_offset_mm": 0.3,
        "feature_normal": [0.0, 0.0, 1.0],
        "feature_quality": {"feature_height_mm": 0.3, "center_sigma_mm": 0.02, "mismatch": 0.03,
                            "warnings": [] if status == "ok" else ["feature only partly covered"]},
        "dot": dot_measurement_record(center, 0.3),
    }


def dot_measurement_record(face_xyz, h, n_dot=500, **extra):
    """A circle's ``dot`` record (core.circle.marker_dot): marker point = face_xyz + h · z."""
    return {"face_xyz": [float(x) for x in face_xyz], "normal": [0.0, 0.0, 1.0], "height_mm": h,
            "n_dot": n_dot, "height_sigma_mm": None if h is None else 0.002, "n_ring": 400,
            "ring_rms_mm": 0.03, "ring_coverage": 1.0,
            "params": {"ring": [1.3, 2.1], "dot_radius_mm": 3.0, "slab_mm": 2.0}, **extra}


def plane_fit_record():
    return {"normal": [0.0, 0.0, 1.0], "d": 0.0, "n_points": 10,
            "status": "ok", "mad_sigma_mm": 0.01, "threshold_mm": 0.5}


def write_saved_features(d: Path, circles, *, gid=0, n_points=100):
    pts = np.zeros((10, 3))
    save_plane(d, gid, f"p{gid}", points=pts, indices=np.arange(10), coarse_plane=None,
               clicked=None, fit_summary={"plane": plane_fit_record(), "circles": circles})
    save_manifest(d, SourceInfo(path="x.ply", n_points=n_points), PickParams(), n_planes=1)


def write_scan_project(tmp_path, ids=("scan_5", "scan_6"), n_points=100):
    root = tmp_path / "proj"
    (root / "ply").mkdir(parents=True)
    scans = []
    for k, sid in enumerate(ids):
        write_ply_xyz(root / "ply" / f"{sid}.ply", np.random.default_rng(k).normal(size=(n_points, 3)))
        scans.append(Scan(sid, f"ply/{sid}.ply", fixed=k == 0))
    save_scans(root, ScanSet(scans))
    return root


@pytest.fixture
def open_mark(qapp):
    windows = []

    def open_project(root):
        window = ProjectWindow(root)
        windows.append(window)
        window.show()
        messages = []
        window.statusBar().messageChanged.connect(messages.append)
        window.actions.raise_errors = True
        window.set_workspace("mark")
        host = window.mark_page
        host.status_messages = messages
        return host

    yield open_project
    for window in windows:
        if not window.closed:
            window.project_state.mark.discard_all()
            window.close()


def replace_groups(window, dicts):
    """Replace the open scan's groups (as the GUI would, through commands)."""
    with window.window().project_state.mark.transaction():
        window.window().project_state.mark.delete_planes(window.window().project_state.mark.doc().ids)
        for d in dicts:
            window.window().project_state.mark.add_plane(d["indices"], name=d["name"], fit=d["fit"])


def open_scan(window, sid):
    window.scans.open_cloud_now(sid)


def scan_rows(window):
    tree = window.browser.tree
    return {row.data(0, Qt.UserRole)[1]: row
            for index in range(tree.topLevelItemCount()) if (row := tree.topLevelItem(index)).data(0, Qt.UserRole)}
