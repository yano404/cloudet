from __future__ import annotations

import os
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.core.se3 import apply
from cloudet.register import overlaps as edges_mod
from cloudet.register.results import adjust_project
from cloudet.register.overlaps import compute_edges, load_edges
from cloudet.data.registration_files import load_transforms, transforms_path
from support import read_project_json
from overlap_testbed import OVERLAP_SETTINGS, TRUE_POSES, overlapping_walls, project


def test_computing_overlaps_prepares_review_points(project):
    from cloudet.data.block_cache import has_source_blocks

    root, edges = project
    participating = {scan for pair, edge in edges.records.items() if edge.result is not None for scan in pair}
    assert participating
    assert all(has_source_blocks(root, scan) for scan in participating)


def test_edges_and_adjustment_recover_the_poses(project):
    root, edges = project
    assert sorted(edges.records) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert all(r.status == "ok" for r in edges.records.values())
    assert set(edges.centers) == {"a", "b", "c"}

    res = adjust_project(root, OVERLAP_SETTINGS)
    assert all(ok for ok, _ in res.edge_status.values())
    probe = np.array([[2100.0, -400.0, 1100.0], [2450.0, -50.0, 1300.0]])
    for sid, T in res.adjustment.transforms.items():
        err = np.linalg.norm(apply(T, probe) - apply(TRUE_POSES[sid], probe), axis=1)
        assert err.max() < 0.02, sid

    saved = load_transforms(root)
    for sid in TRUE_POSES:
        np.testing.assert_allclose(saved[sid], res.adjustment.transforms[sid], atol=1e-8)
    doc = read_project_json(transforms_path(root))
    assert doc["params"]["icp_block_mm"] == 50.0
    assert {(e["source"], e["target"]) for e in doc["edges"] if e["used"]} == set(edges.records)
    assert doc["scans"]["a"]["fixed"] is True
    with np.load(root / "registration" / "covariance.npz") as z:
        assert set(z["scan_ids"]) == {"b", "c"}
        assert z["covariance"].shape[0] >= 12


def test_cached_edges_are_reused_until_a_cloud_or_icp_setting_changes(project, monkeypatch):
    from dataclasses import replace

    root, _ = project
    calls = []
    real = edges_mod.pair_icp

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(edges_mod, "pair_icp", counting)

    again = compute_edges(root, replace(OVERLAP_SETTINGS, icp_shared_sigma_mm=0.01, min_blocks=3))
    assert calls == [] and len(again.accepted(OVERLAP_SETTINGS)) == 3

    loaded = load_edges(root)
    r0, r1 = loaded.records[("a", "b")].result, again.records[("a", "b")].result
    np.testing.assert_allclose(r0.information, r1.information)
    np.testing.assert_allclose(r0.shape_information, r1.shape_information)

    st = os.stat(root / "ply" / "c.ply")
    os.utime(root / "ply" / "c.ply", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    compute_edges(root, OVERLAP_SETTINGS)
    assert calls == []  # touched, not changed: the same cloud
    from cloudet.core.plyio import read_ply_xyz

    write_ply_xyz(root / "ply" / "c.ply", read_ply_xyz(root / "ply" / "c.ply") + 1e-9)  # changed
    compute_edges(root, OVERLAP_SETTINGS)
    assert len(calls) == 2  # a-c and b-c only

    compute_edges(root, replace(OVERLAP_SETTINGS, icp_block_mm=60.0))
    assert len(calls) == 5
    compute_edges(root, OVERLAP_SETTINGS, force=True)
    assert len(calls) == 8


def test_os_files_in_the_registration_folders_change_nothing(project, tmp_path):
    """exFAT on macOS: ._<name> beside every file, .DS_Store in every folder."""
    import shutil

    from cloudet.data.scans import load_scans

    root, _ = project
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    for d in [copy, copy / "ply", copy / "registration", copy / "registration" / "edges"]:
        for f in list(d.iterdir()):
            (d / f"._{f.name}").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 60)
        (d / ".DS_Store").write_bytes(b"Bud1")
    a, b = load_edges(root), load_edges(copy)
    assert sorted(a.records) == sorted(b.records)
    assert all(b.records[p].status == a.records[p].status == "ok" for p in a.records)
    assert [s.id for s in load_scans(copy).scans] == [s.id for s in load_scans(root).scans]
    res = adjust_project(copy, OVERLAP_SETTINGS)
    assert all(ok for ok, _ in res.edge_status.values())


def test_edges_are_not_computed_again_when_the_project_and_its_clouds_move(project, tmp_path, monkeypatch):
    """A moved or copied project (new paths, new mtimes) keeps its ICP edges and thinned clouds."""
    import os
    import shutil

    root, edges = project
    copy = tmp_path / "moved"
    shutil.copytree(root, copy)
    for ply in (copy / "ply").glob("*.ply"):
        st = ply.stat()
        os.utime(ply, ns=(st.st_atime_ns, st.st_mtime_ns + 7_000_000_000))
    calls = []
    real = edges_mod.pair_icp
    monkeypatch.setattr(edges_mod, "pair_icp", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    moved = compute_edges(copy, OVERLAP_SETTINGS)
    assert calls == []
    assert sorted(moved.records) == sorted(edges.records)


def test_edges_recorded_with_absolute_paths_still_match_clouds_in_place(project, tmp_path, monkeypatch):
    """An index written before the identity was by content is reused while its clouds have not moved."""
    import json
    import shutil

    root, _ = project
    copy = tmp_path / "legacy"
    shutil.copytree(root, copy)  # mtimes kept: the clouds as they were when it was written
    index = copy / "registration" / "edges" / "index.json"
    doc = read_project_json(index)
    for sid, fp in doc["scans"].items():
        ply = (copy / "ply" / f"{sid}.ply").resolve()
        doc["scans"][sid] = {"cloud": str(ply), "size": ply.stat().st_size, "mtime_ns": ply.stat().st_mtime_ns}
    index.write_text(json.dumps(doc))
    from cloudet.register.overlap_cache import edge_freshness

    assert not edge_freshness(copy, OVERLAP_SETTINGS).stale
    moved = tmp_path / "moved"
    shutil.copytree(copy, moved)  # the older records name clouds that are not these: unverifiable, not "changed"
    f = edge_freshness(moved, OVERLAP_SETTINGS)
    assert f.stale and f.legacy_unverified and sorted(f.stale_scans) == ["a", "b", "c"]
    calls = []
    real = edges_mod.pair_icp
    monkeypatch.setattr(edges_mod, "pair_icp", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    compute_edges(copy, OVERLAP_SETTINGS)
    assert calls == []
    from cloudet.core.plyio import read_ply_xyz

    a_ply = copy / "ply" / "a.ply"
    write_ply_xyz(a_ply, read_ply_xyz(a_ply) + 0.001)  # a cloud that did change (same size)
    compute_edges(copy, OVERLAP_SETTINGS)
    assert calls  # its edges are computed again


def test_gates_and_delta_apply_without_icp(project):
    from dataclasses import replace

    root, edges = project
    ok, why = edges.records[("a", "b")].acceptance(replace(OVERLAP_SETTINGS, min_inliers=10**9))
    assert not ok and "inliers" in why
    with pytest.raises(ValueError, match="not linked"):
        adjust_project(root, replace(OVERLAP_SETTINGS, min_blocks=10**6), save=False)

    no_delta = adjust_project(root, replace(OVERLAP_SETTINGS, icp_shared_sigma_mm=0.0, variance_components=False), save=False)
    with_delta = adjust_project(root, replace(OVERLAP_SETTINGS, icp_shared_sigma_mm=0.2, variance_components=False), save=False)
    assert with_delta.adjustment.scans["b"].rotation_std_max_rad > no_delta.adjustment.scans["b"].rotation_std_max_rad


def test_edges_left_after_a_cancelled_run_are_stale(project, tmp_path):
    """A cancelled (or failed) compute_edges leaves pairs to compute: the edges are not fresh."""
    import shutil

    from cloudet.core.plyio import read_ply_xyz
    from cloudet.register.overlap_cache import edge_freshness

    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    assert not edge_freshness(root, OVERLAP_SETTINGS).stale
    write_ply_xyz(root / "ply" / "b.ply", read_ply_xyz(root / "ply" / "b.ply") + 1e-9)
    assert edge_freshness(root, OVERLAP_SETTINGS).stale_scans == ["b"]
    compute_edges(root, OVERLAP_SETTINGS, cancelled=lambda: True)  # stopped before any pair
    f = edge_freshness(root, OVERLAP_SETTINGS)
    assert f.stale and sorted(f.missing_pairs) == [("a", "b"), ("b", "c")]
    compute_edges(root, OVERLAP_SETTINGS)
    assert not edge_freshness(root, OVERLAP_SETTINGS).stale


def test_no_overlap_pairs_are_recorded(tmp_path):
    rng = np.random.default_rng(2)
    w = overlapping_walls(rng, 20000)
    write_ply_xyz(tmp_path / "a.ply", w)
    write_ply_xyz(tmp_path / "b.ply", w + 5000.0)
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")]))
    edges = compute_edges(tmp_path, OVERLAP_SETTINGS)
    rec = edges.records[("a", "b")]
    assert rec.status == "no_overlap" and rec.result is None
    assert rec.acceptance(OVERLAP_SETTINGS) == (False, "no overlap")


def test_compute_replaces_a_damaged_overlap(project, tmp_path):
    import shutil

    root = tmp_path / "project"
    shutil.copytree(project[0], root)
    folder = root / "registration" / "edges"
    cached = folder / "a__b.npz"
    cached.write_bytes(b"invalid")
    result = compute_edges(root, OVERLAP_SETTINGS)
    assert result.records[("a", "b")].result is not None
    assert load_edges(root).records[("a", "b")].result is not None


@pytest.mark.parametrize("points", [np.empty((0, 3)), np.array([[0.0, 0.0, np.nan]])])
def test_recomputes_an_invalid_thinned_cloud(project, tmp_path, points):
    import shutil

    from cloudet.data.cache_paths import registration_points_paths

    root = tmp_path / "project"
    shutil.copytree(project[0], root)
    cached, metadata = registration_points_paths(root, "a", OVERLAP_SETTINGS.voxel_mm)
    assert metadata.is_file()
    np.save(cached, points)
    overlaps = compute_edges(root, OVERLAP_SETTINGS, force=True)
    assert np.isfinite(overlaps.centers["a"]).all()
    assert len(np.load(cached, allow_pickle=False)) > 0
