"""Multi-scan projects: import, prune, fingerprint, sticker table / export, GUI switching."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.project.store import SourceInfo, prune_groups, save_group, save_manifest
from cloudet.fit.picking import PickParams
from cloudet.registration import MarkerSet, Observation, Scan, ScanSet, load_markers, save_markers
from cloudet.registration.multiscan import (
    groups_fingerprint,
    import_single_project,
    is_multiscan,
    load_scan_docs,
    scan_dir,
    sticker_table,
    write_stickers,
)
from cloudet.registration.scans import save_scans
from cloudet.registration.stickers import merge_stickers, StickerCircle


def _feature(i, center, *, name=None, status="ok", diameter=20.32):
    return {
        "circle_index": i,
        "center": list(center),
        "normal": [0.0, 0.0, 1.0],
        "diameter_mm": diameter,
        "diameter_fixed": True,
        "name": name or f"S{i + 1:03d}",
        "name_auto": name is None,
        "status": status,
        "reasons": ["circular_feature", "click"],
        "center_sigma_mm": 0.02,
        "normal_offset_mm": 0.3,
        "feature_normal": [0.0, 0.0, 1.0],
        "feature_quality": {"feature_height_mm": 0.3, "center_sigma_mm": 0.02, "mismatch": 0.03,
                            "warnings": [] if status == "ok" else ["feature only partly covered"]},
    }


def _plane():
    return {"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.0, "n_points": 10,
            "status": "ok", "mad_sigma_mm": 0.01, "threshold_mm": 0.5}


def _save_project(d: Path, circles, *, gid=0, n_points=100):
    pts = np.zeros((10, 3))
    save_group(d, gid, f"G{gid}", points=pts, indices=np.arange(10), coarse_plane=None,
               clicked=None, fit_summary={"planes": [_plane()], "circles": circles})
    save_manifest(d, SourceInfo(path="x.ply", n_points=n_points), PickParams(), n_groups=1)


def _root(tmp_path, ids=("scan_5", "scan_6"), n_points=100):
    root = tmp_path / "proj"
    (root / "ply").mkdir(parents=True)
    scans = []
    for k, sid in enumerate(ids):
        write_ply_xyz(root / "ply" / f"{sid}.ply", np.random.default_rng(k).normal(size=(n_points, 3)))
        scans.append(Scan(sid, f"ply/{sid}.ply", fixed=k == 0))
    save_scans(root, ScanSet(scans))
    return root


def test_import_single_project_checks_size_and_refuses_overwrite(tmp_path):
    root = _root(tmp_path)
    src = tmp_path / "single"
    _save_project(src, [_feature(0, (0, 0, 0))])
    with pytest.raises(ValueError, match="100"):
        import_single_project(root, "scan_5", src, expected_n_points=99)
    dest = import_single_project(root, "scan_5", src, expected_n_points=100)
    assert dest == scan_dir(root, "scan_5")
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert (dest / "manifest.json").is_file()
    with pytest.raises(FileExistsError):
        import_single_project(root, "scan_5", src, expected_n_points=100)
    assert is_multiscan(root) and not is_multiscan(src)
    assert load_scan_docs(root, "scan_6") == []


def test_prune_groups_removes_all_files_of_dropped_ids(tmp_path):
    d = tmp_path / "p"
    _save_project(d, [_feature(0, (0, 0, 0))], gid=1)
    _save_project(d, [], gid=10)
    removed = prune_groups(d, [10])
    assert removed and all(p.name.startswith("group_001") for p in removed)
    assert sorted(p.name for p in (d / "groups").glob("group_*.json")) == ["group_010.json"]


def test_groups_fingerprint_tracks_saved_content():
    g = [{"id": 0, "name": "G0", "indices": np.arange(5), "visible": True,
          "fit": {"planes": [_plane()], "circles": [_feature(0, (1, 2, 3))]}}]
    fp = groups_fingerprint(g)
    g[0]["visible"] = False  # display state is not saved
    assert groups_fingerprint(g) == fp
    g[0]["fit"]["circles"][0]["name"] = "P_A"
    assert groups_fingerprint(g) != fp
    g[0]["fit"]["circles"][0]["name"] = "S001"
    g[0]["indices"] = np.arange(6)
    assert groups_fingerprint(g) != fp


def test_merge_stickers_clears_scans_without_circles():
    old = MarkerSet([
        Observation("scan_6", "S009", (0.0, 0.0, 0.0), kind="sticker", sigma_mm=0.1),
        Observation("scan_6", "T1", (1.0, 0.0, 0.0)),
    ], sigma_mm=0.02)
    c = StickerCircle("scan_5", None, (5.0, 0.0, 0.0), (0, 0, 1.0), None, None, "G0/cir0")
    keep = merge_stickers([c], old)
    assert {o.marker for o in keep.markers.observations} == {"S009", "T1", "S001"}
    cleared = merge_stickers([c], old, scans=["scan_5", "scan_6"])
    assert {o.marker for o in cleared.markers.observations} == {"T1", "S001"}


def test_sticker_table_matches_by_position_and_export_keeps_cones(tmp_path):
    root = _root(tmp_path)
    save_markers(root, MarkerSet([Observation("scan_5", "T1", (9.0, 9.0, 9.0))], sigma_mm=0.02))
    _save_project(scan_dir(root, "scan_5"), [
        _feature(0, (100.0, 0.0, 0.0)),
        _feature(1, (300.0, 0.0, 0.0), status="warn"),
        _feature(2, (500.0, 0.0, 0.0), diameter=12.0),
    ])
    live = {"scan_6": [{"group_id": 0, "name": "G0", "fit": {"planes": [_plane()], "circles": [
        _feature(0, (100.9, 0.2, 0.0)), _feature(1, (200.0, 0.0, 0.0), name="P_B")]}}]}
    rows, merged = sticker_table(root, ["scan_5", "scan_6"], live, sigma_mm=0.1)
    by = {(r.scan, r.source): r for r in rows}
    a5, a6 = by[("scan_5", "G0/cir0")], by[("scan_6", "G0/cir0")]
    assert a5.used and a6.used and a5.export_name == a6.export_name and a5.n_scans == 2
    assert not by[("scan_5", "G0/cir1")].used  # warned
    assert not by[("scan_5", "G0/cir2")].used  # other diameter
    assert by[("scan_6", "G0/cir1")].export_name == "P_B"

    path = write_stickers(root, merged)
    m = load_markers(root)
    assert {o.marker for o in m.observations if o.kind == "cone"} == {"T1"}
    st = [o for o in m.observations if o.kind == "sticker"]
    assert len(st) == 3 and all(o.sigma_mm == 0.1 for o in st)
    assert path.with_name("markers.json.bak").is_file()

    _, warned = sticker_table(root, ["scan_5", "scan_6"], live, include_warned=True)
    assert sum(1 for o in warned.markers.observations if o.kind == "sticker") == 4


# --- GUI: scan switching ---------------------------------------------------------

pytest.importorskip("PySide6")
if "pyvista" not in sys.modules:
    sys.modules["pyvista"] = MagicMock()

from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget  # noqa: E402

from cloudet.core.plyio import read_ply_xyz  # noqa: E402
from cloudet.project.store import load_group_docs  # noqa: E402
from cloudet.ui.app_common import AppCommonMixin  # noqa: E402
from cloudet.ui.scans_mixin import MultiScanMixin  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


class _Harness(MultiScanMixin, AppCommonMixin, QMainWindow):
    """Scan row + Markers dock; cloud / group I/O reduced to the essentials."""

    def __init__(self, root: Path):
        super().__init__()
        self.project_dir = root
        self.full_points = np.zeros((0, 3))
        self.groups: list[dict] = []
        self.grid = None
        self._base_display_xyz = None
        self._view_frame = None
        self._groups_synced_dir = None
        self.answers: list[str] = []
        self.saved = 0
        w = QWidget()
        lay = QVBoxLayout(w)
        self._build_scan_row(lay)
        self.setCentralWidget(w)
        self._build_markers_dock()
        self._ms_setup(root)

    def _status(self, msg):
        pass

    def _guard(self, fn, *, busy=True):
        return fn()

    def _ms_ask_unsaved(self, action):
        return self.answers.pop(0)

    def _clear_all(self):
        self.groups = []

    def _load_cloud(self):
        self.full_points = read_ply_xyz(self.cloud_edit_path)

    def _load_all(self):
        self.groups = [
            {"id": int(d["group_id"]), "name": d["name"], "indices": np.arange(10), "fit": d["fit"]}
            for d in load_group_docs(self.project_dir)
        ]
        self._groups_synced_dir = self.project_dir
        self._ms_mark_saved()

    def _save_all(self):
        self.saved += 1
        for g in self.groups:
            save_group(self.project_dir, g["id"], g["name"], points=np.zeros((10, 3)),
                       indices=g["indices"], coarse_plane=None, clicked=None, fit_summary=g["fit"])
        save_manifest(self.project_dir, SourceInfo("x.ply", len(self.full_points)), PickParams(), len(self.groups))
        prune_groups(self.project_dir, [g["id"] for g in self.groups])
        self._ms_mark_saved()

    def _update_project_labels(self):
        pass


def _choose(win, sid):
    win._on_scan_chosen(win.scan_combo.findData(sid))


def test_switching_asks_for_unsaved_groups_and_reloads(qapp, tmp_path):
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_6"), [_feature(0, (100.9, 0.2, 0.0))])
    win = _Harness(root)
    assert win.ms_row.isVisibleTo(win) and win.scan_combo.count() == 3

    _choose(win, "scan_5")
    assert win.project_dir == scan_dir(root, "scan_5") and len(win.full_points) == 100
    assert win.groups == [] and not win._ms_dirty()

    win.groups = [{"id": 0, "name": "G0", "indices": np.arange(10),
                   "fit": {"planes": [_plane()], "circles": [_feature(0, (100.0, 0.0, 0.0))]}}]
    win._markers_refresh()
    assert win.mk_table.rowCount() == 2  # one live in scan_5, one saved in scan_6
    assert win._ms_dirty()

    win.answers = ["cancel"]
    _choose(win, "scan_6")
    assert win._ms_current == "scan_5" and win.scan_combo.currentData() == "scan_5"

    win.answers = ["save"]
    _choose(win, "scan_6")
    assert win.saved == 1 and win._ms_current == "scan_6"
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert len(win.groups) == 1 and not win._ms_dirty()
    assert "1 circles" in win.scan_combo.itemText(win.scan_combo.findData("scan_5"))

    win.groups = []
    win.answers = ["discard"]
    _choose(win, "scan_5")
    assert win.saved == 1 and len(load_scan_docs(root, "scan_6")) == 1
    assert len(win.groups) == 1

    win.groups = []
    win.answers = ["save"]
    _choose(win, "scan_6")
    assert load_scan_docs(root, "scan_5") == []  # deleted groups do not come back


def test_single_project_folder_hides_scan_row(qapp, tmp_path):
    d = tmp_path / "single"
    d.mkdir()
    win = _Harness(d)
    assert not win.ms_row.isVisibleTo(win)
    assert not win._ms_dirty()
