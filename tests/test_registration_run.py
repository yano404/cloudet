from __future__ import annotations

import json
import os

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.project.store import RegistrationParams, load_settings, save_settings
from cloudet.registration import Scan, ScanSet, save_scans
from cloudet.registration.run import estimate_overlap, voxel_downsample
from cloudet.registration.se3 import apply, make_transform, so3_exp


def test_voxel_downsample_averages_each_cube():
    pts = np.array([[0.1, 0.1, 0.1], [0.3, 0.5, 0.9], [5.2, 0.0, 0.0]])
    out = voxel_downsample(pts, 2.0)
    out = out[np.argsort(out[:, 0])]
    np.testing.assert_allclose(out, [[0.2, 0.3, 0.5], [5.2, 0.0, 0.0]])


def test_overlap_estimate():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 300, size=(40000, 3))
    assert estimate_overlap(a, a + 0.5, 3.0) == pytest.approx(len(a), rel=0.01)
    assert estimate_overlap(a, a + 1000.0, 3.0) == 0
    half = estimate_overlap(a, a[a[:, 0] < 150], 3.0)
    assert 0.45 * len(a) < half < 0.6 * len(a)


def test_registration_settings_round_trip(tmp_path):
    s = load_settings(tmp_path)
    assert s.registration == RegistrationParams()
    assert (s.registration.voxel_mm, s.registration.block_mm, s.registration.long_sigma_mm) == (2.0, 100.0, 0.05)
    from dataclasses import replace

    s.registration = replace(s.registration, block_mm=50.0, long_sigma_mm=0.02)
    save_settings(tmp_path, s)
    assert load_settings(tmp_path).registration.block_mm == 50.0
    assert json.loads((tmp_path / "settings.json").read_text())["registration"]["long_sigma_mm"] == 0.02


# ---------------------------------------------------------------- pipeline

pytest.importorskip("open3d")

from cloudet.registration import run as run_mod  # noqa: E402
from cloudet.registration.run import (  # noqa: E402
    adjust_project,
    compute_edges,
    load_edges,
    load_transforms,
    transforms_path,
)

TRUE = {
    "a": np.eye(4),
    "b": make_transform(so3_exp([4e-4, -3e-4, 5e-4]), [0.4, -0.3, 0.5]),
    "c": make_transform(so3_exp([-2e-4, 5e-4, 1e-4]), [-0.6, 0.2, 0.3]),
}
CROP = {"a": (0, 0.0, 350.0), "b": (0, 150.0, 500.0), "c": (1, 0.0, 350.0)}
PARAMS = RegistrationParams(min_overlap_points=500, block_mm=50.0, min_blocks=5, min_inliers=1000)


def _world(rng, n=60000):
    """Three orthogonal 500 mm walls and a Φ114.3 duct."""
    out = []
    for axis in range(3):
        p = rng.uniform(0.0, 500.0, size=(n, 3))
        p[:, axis] = 0.0
        out.append(p)
    th = rng.uniform(0.0, 2 * np.pi, n // 3)
    z = rng.uniform(0.0, 300.0, n // 3)
    out.append(np.c_[250.0 + 57.15 * np.cos(th), 250.0 + 57.15 * np.sin(th), z])
    return np.vstack(out) + np.array([2000.0, -500.0, 1000.0])


def _project(tmp_path):
    rng = np.random.default_rng(1)
    base = np.array([2000.0, -500.0, 1000.0])
    (tmp_path / "ply").mkdir()
    for sid, (axis, lo, hi) in CROP.items():
        w = _world(rng)
        u = w[:, axis] - base[axis]
        w = w[(u >= lo) & (u <= hi)]
        w = w + rng.normal(scale=0.01, size=w.shape)
        write_ply_xyz(tmp_path / "ply" / f"{sid}.ply", apply(np.linalg.inv(TRUE[sid]), w))
    save_scans(
        tmp_path,
        ScanSet([Scan(sid, f"ply/{sid}.ply", fixed=(sid == "a")) for sid in CROP]),
    )
    return tmp_path


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = _project(tmp_path_factory.mktemp("reg"))
    edges = compute_edges(root, PARAMS)
    return root, edges


def test_edges_and_adjustment_recover_the_poses(project):
    root, edges = project
    assert sorted(edges.records) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert all(r.status == "ok" for r in edges.records.values())
    assert set(edges.centers) == {"a", "b", "c"}

    res = adjust_project(root, PARAMS)
    assert all(ok for ok, _ in res.edge_status.values())
    probe = np.array([[2100.0, -400.0, 1100.0], [2450.0, -50.0, 1300.0]])
    for sid, T in res.adjustment.transforms.items():
        err = np.linalg.norm(apply(T, probe) - apply(TRUE[sid], probe), axis=1)
        assert err.max() < 0.02, sid

    saved = load_transforms(root)
    for sid in TRUE:
        np.testing.assert_allclose(saved[sid], res.adjustment.transforms[sid], atol=1e-8)
    doc = json.loads(transforms_path(root).read_text())
    assert doc["params"]["block_mm"] == 50.0
    assert {(e["source"], e["target"]) for e in doc["edges"] if e["used"]} == set(edges.records)
    assert doc["scans"]["a"]["fixed"] is True
    with np.load(root / "registration" / "covariance.npz") as z:
        assert set(z["scan_ids"]) == {"b", "c"}
        assert z["covariance"].shape[0] >= 12


def test_cached_edges_are_reused_until_a_cloud_or_icp_setting_changes(project, monkeypatch):
    from dataclasses import replace

    root, _ = project
    calls = []
    real = run_mod.pair_icp

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(run_mod, "pair_icp", counting)

    again = compute_edges(root, replace(PARAMS, long_sigma_mm=0.01, min_blocks=3))
    assert calls == [] and len(again.accepted(PARAMS)) == 3

    loaded = load_edges(root)
    r0, r1 = loaded.records[("a", "b")].result, again.records[("a", "b")].result
    np.testing.assert_allclose(r0.information, r1.information)
    np.testing.assert_allclose(r0.shape_information, r1.shape_information)

    st = os.stat(root / "ply" / "c.ply")
    os.utime(root / "ply" / "c.ply", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    compute_edges(root, PARAMS)
    assert len(calls) == 2  # a-c and b-c only

    compute_edges(root, replace(PARAMS, block_mm=60.0))
    assert len(calls) == 5
    compute_edges(root, PARAMS, force=True)
    assert len(calls) == 8


def test_gates_and_delta_apply_without_icp(project):
    from dataclasses import replace

    root, edges = project
    ok, why = edges.records[("a", "b")].acceptance(replace(PARAMS, min_inliers=10**9))
    assert not ok and "inliers" in why
    with pytest.raises(ValueError, match="not linked"):
        adjust_project(root, replace(PARAMS, min_blocks=10**6), edges, save=False)

    no_delta = adjust_project(root, replace(PARAMS, long_sigma_mm=0.0, variance_components=False), edges, save=False)
    with_delta = adjust_project(root, replace(PARAMS, long_sigma_mm=0.2, variance_components=False), edges, save=False)
    assert with_delta.adjustment.scans["b"].rotation_std_max_rad > no_delta.adjustment.scans["b"].rotation_std_max_rad


def test_cli_adjusts_with_cached_edges(project, capsys):
    from dataclasses import replace

    from cloudet.cli import main
    from cloudet.project.store import CloudetSettings

    root, _ = project
    save_settings(root, CloudetSettings(registration=PARAMS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    out = capsys.readouterr().out
    assert "edge a -> b: used" in out and "wrote" in out

    save_settings(root, CloudetSettings(registration=replace(PARAMS, min_blocks=10**6)))
    assert main(["register", str(root), "--adjust-only"]) == 1
    assert "not linked" in capsys.readouterr().err


def test_no_overlap_pairs_are_recorded(tmp_path):
    rng = np.random.default_rng(2)
    w = _world(rng, 20000)
    write_ply_xyz(tmp_path / "a.ply", w)
    write_ply_xyz(tmp_path / "b.ply", w + 5000.0)
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")]))
    edges = compute_edges(tmp_path, PARAMS)
    rec = edges.records[("a", "b")]
    assert rec.status == "no_overlap" and rec.result is None
    assert rec.acceptance(PARAMS) == (False, "no overlap")


# ---------------------------------------------------------------- GUI

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget  # noqa: E402

from cloudet.project.store import CloudetSettings  # noqa: E402
from cloudet.ui.app_common import AppCommonMixin  # noqa: E402
from cloudet.ui.edit_state import EditStateMixin  # noqa: E402
from cloudet.ui.registration_mixin import RegistrationMixin  # noqa: E402
from cloudet.ui.scans_mixin import MultiScanMixin  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


class _Harness(MultiScanMixin, RegistrationMixin, AppCommonMixin, EditStateMixin, QMainWindow):
    def __init__(self, root):
        super().__init__()
        self.project_dir = root
        self.settings = load_settings(root)
        self._view_frame = None
        self.messages: list[str] = []
        w = QWidget()
        self._build_scan_row(QVBoxLayout(w))
        self.setCentralWidget(w)
        self._build_markers_dock()
        self._build_registration_dock()
        self._ms_setup(root)

    def _status(self, msg):
        self.messages.append(msg)

    def _guard(self, fn, *, busy=True):
        return fn()

    def _update_project_labels(self):
        pass

    def _reset_scan_view(self):
        pass

    def _check_groups_fit_cloud(self):
        pass

    def _reduction_enter_scan(self, key):
        return ""

    def _reduction_forget_sessions(self):
        pass

    def _reduction_unsaved(self):
        return []

    # Stand-ins for the parts of the window this harness leaves out.
    def _ws_apply_docks(self):
        register = self._ms_root is not None and not self._ms_is_measure()
        for dock in (self.markers_dock, self.registration_dock):  # None before they are built
            if dock is not None:
                dock.setVisible(register)

    def _ws_title_suffix(self):
        return ""

    def _ws_fill_browser(self):
        pass

    def _ws_on_project_changed(self):
        pass

    def _refresh_base_actor(self):
        pass

    def _refresh_group_actors(self):
        pass

    def _sync_group_actors(self):
        pass

    def _refresh_tree(self):
        pass

    def _show_uv_for_selection(self):
        pass

    def _reduction_fill_bind_combo(self):
        pass

    def _sync_action_states(self):
        pass

    def _update_source_meta(self):
        pass

    def _cancel_grid_worker(self):
        pass

    def _schedule_grid_build(self):
        pass

    def _source_cloud_path(self):
        return ""

    def _load_cloud(self, *, ensure_grid=None):
        from cloudet.core.plyio import read_ply_xyz
        from cloudet.registration.scans import resolve_cloud_path

        scan = self._ms_scans.get(self._ms_current)
        self._set_cloud(read_ply_xyz(resolve_cloud_path(self._ms_root, scan)))


def test_registration_dock_computes_adjusts_and_places_overlays(qapp, project):
    from dataclasses import replace

    root, _ = project
    save_settings(root, CloudetSettings(registration=PARAMS))
    win = _Harness(root)
    assert not win.registration_dock.isHidden()
    assert win._rg_params() == PARAMS
    assert win.rg_edge_table.rowCount() == 3
    assert {win.rg_edge_table.item(i, 2).text() for i in range(3)} == {"yes"}

    win.rg_inputs["min_inliers"].setValue(10**8 - 1)
    assert {win.rg_edge_table.item(i, 2).text() for i in range(3)} == {"no"}
    assert "0 used" in win.rg_summary.text()
    win._rg_adjust()
    assert "Adjustment failed" in win.rg_summary.text() and "not linked" in win.rg_summary.text()
    assert load_settings(root).registration.min_inliers == 10**8 - 1

    win.rg_inputs["min_inliers"].setValue(PARAMS.min_inliers)
    win.rg_inputs["hold_sticker_sigma"].setChecked(False)
    win._rg_adjust()
    assert load_settings(root).registration == replace(PARAMS, hold_sticker_sigma=False)
    texts = {win.rg_scan_table.item(i, 0).text(): win.rg_scan_table.item(i, 2).text() for i in range(3)}
    assert texts["a"] == "fixed" and float(texts["b"]) > 0.1
    assert "Last adjustment" in win.rg_summary.text()
    assert win.sc_reg_cb.isEnabled()

    win.model.open_scan("b")
    assert win._ms_overlay_matrix("c") is None  # not checked: as exported
    win.sc_reg_cb.setChecked(True)
    T = load_transforms(root)
    np.testing.assert_allclose(win._ms_overlay_matrix("c"), np.linalg.inv(T["b"]) @ T["c"], atol=1e-12)

    win._rg_compute(wait=True)
    qapp.processEvents()
    assert win._rg_worker is None and win.rg_edges_btn.isEnabled()
    assert any("edges done" in m for m in win.messages)
    assert win.rg_edge_table.rowCount() == 3

    from cloudet.registration.multiscan import PHASE_MEASURE

    win._ms_set_phase(PHASE_MEASURE)
    assert win.sc_reg_cb.isChecked() and not win.sc_reg_cb.isEnabled()
    assert win.registration_dock.isHidden() and win.markers_dock.isHidden()
    np.testing.assert_allclose(win._ms_overlay_matrix("c"), np.linalg.inv(T["b"]) @ T["c"], atol=1e-12)
