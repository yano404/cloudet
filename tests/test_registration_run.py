from __future__ import annotations

import json
import os
from pathlib import Path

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
    assert (s.registration.voxel_mm, s.registration.icp_block_mm, s.registration.icp_shared_sigma_mm) == (2.0, 100.0, 0.05)
    # the a-priori sticker noise (the starting point of variance component
    # estimation, which estimates both parts by default)
    assert (s.registration.sticker_sigma_normal_mm, s.registration.sticker_sigma_tangent_mm) == (0.10, 0.21)
    assert (s.registration.hold_sticker_normal, s.registration.hold_sticker_tangent) == (False, False)
    assert not hasattr(s.registration, "hold_sticker_sigma")
    from dataclasses import replace

    s.registration = replace(s.registration, icp_block_mm=50.0, icp_shared_sigma_mm=0.02)
    save_settings(tmp_path, s)
    assert load_settings(tmp_path).registration.icp_block_mm == 50.0
    assert json.loads((tmp_path / "settings.json").read_text())["registration"]["icp_shared_sigma_mm"] == 0.02


def test_legacy_error_settings_keep_their_numbers_by_role(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"registration": {
        "long_sigma_mm": 0.08, "block_mm": 120.0, "face_gap_block_mm": 90.0,
    }}))
    settings = load_settings(tmp_path)
    params = settings.registration
    assert params.icp_shared_sigma_mm == params.face_gap_surface_sigma_mm == params.face_sigma_mm == 0.08
    assert params.icp_block_mm == 120.0
    assert params.face_gap_block_mm == 90.0
    save_settings(tmp_path, settings)
    saved = json.loads(path.read_text())["registration"]
    assert not {"long_sigma_mm", "block_mm"} & saved.keys()
    assert load_settings(tmp_path).registration == params


@pytest.mark.parametrize("held", [True, False])
def test_the_old_hold_sticker_sigma_setting_holds_both_parts(tmp_path, held):
    (tmp_path / "settings.json").write_text(json.dumps({"version": 1, "registration": {"hold_sticker_sigma": held}}))
    warned = []
    r = load_settings(tmp_path, warn=warned.append).registration
    assert (r.hold_sticker_normal, r.hold_sticker_tangent) == (held, held) and warned == []
    (tmp_path / "settings.json").write_text(json.dumps(
        {"version": 1, "registration": {"hold_sticker_sigma": True, "hold_sticker_tangent": False}}))
    r = load_settings(tmp_path, warn=warned.append).registration  # the new keys win
    assert (r.hold_sticker_normal, r.hold_sticker_tangent) == (False, False)


# ---------------------------------------------------------------- pipeline

pytest.importorskip("open3d")

from cloudet.registration import edges as edges_mod  # noqa: E402
from cloudet.registration import run as run_mod  # noqa: E402
from cloudet.registration.run import (  # noqa: E402
    adjust_project,
    compute_edges,
    load_edges,
    load_registration,
    load_transforms,
    transforms_path,
)

TRUE = {
    "a": np.eye(4),
    "b": make_transform(so3_exp([4e-4, -3e-4, 5e-4]), [0.4, -0.3, 0.5]),
    "c": make_transform(so3_exp([-2e-4, 5e-4, 1e-4]), [-0.6, 0.2, 0.3]),
}
CROP = {"a": (0, 0.0, 350.0), "b": (0, 150.0, 500.0), "c": (1, 0.0, 350.0)}
PARAMS = RegistrationParams(min_overlap_points=500, icp_block_mm=50.0, face_gap_block_mm=50.0,
                            min_blocks=5, min_inliers=1000)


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

    again = compute_edges(root, replace(PARAMS, icp_shared_sigma_mm=0.01, min_blocks=3))
    assert calls == [] and len(again.accepted(PARAMS)) == 3

    loaded = load_edges(root)
    r0, r1 = loaded.records[("a", "b")].result, again.records[("a", "b")].result
    np.testing.assert_allclose(r0.information, r1.information)
    np.testing.assert_allclose(r0.shape_information, r1.shape_information)

    st = os.stat(root / "ply" / "c.ply")
    os.utime(root / "ply" / "c.ply", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    compute_edges(root, PARAMS)
    assert calls == []  # touched, not changed: the same cloud
    from cloudet.core.plyio import read_ply_xyz

    write_ply_xyz(root / "ply" / "c.ply", read_ply_xyz(root / "ply" / "c.ply") + 1e-9)  # changed
    compute_edges(root, PARAMS)
    assert len(calls) == 2  # a-c and b-c only

    compute_edges(root, replace(PARAMS, icp_block_mm=60.0))
    assert len(calls) == 5
    compute_edges(root, PARAMS, force=True)
    assert len(calls) == 8


def test_os_files_in_the_registration_folders_change_nothing(project, tmp_path):
    """exFAT on macOS: ._<name> beside every file, .DS_Store in every folder."""
    import shutil

    from cloudet.registration.scans import load_scans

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
    res = adjust_project(copy, PARAMS)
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
    moved = compute_edges(copy, PARAMS)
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
    doc = json.loads(index.read_text())
    for sid, fp in doc["scans"].items():
        ply = (copy / "ply" / f"{sid}.ply").resolve()
        doc["scans"][sid] = {"cloud": str(ply), "size": ply.stat().st_size, "mtime_ns": ply.stat().st_mtime_ns}
    index.write_text(json.dumps(doc))
    from cloudet.registration.edge_cache import edge_freshness

    assert not edge_freshness(copy, PARAMS).stale
    moved = tmp_path / "moved"
    shutil.copytree(copy, moved)  # the older records name clouds that are not these: unverifiable, not "changed"
    f = edge_freshness(moved, PARAMS)
    assert f.stale and f.legacy_unverified and sorted(f.stale_scans) == ["a", "b", "c"]
    calls = []
    real = edges_mod.pair_icp
    monkeypatch.setattr(edges_mod, "pair_icp", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    compute_edges(copy, PARAMS)
    assert calls == []
    from cloudet.core.plyio import read_ply_xyz

    a_ply = copy / "ply" / "a.ply"
    write_ply_xyz(a_ply, read_ply_xyz(a_ply) + 0.001)  # a cloud that did change (same size)
    compute_edges(copy, PARAMS)
    assert calls  # its edges are computed again


def test_gates_and_delta_apply_without_icp(project):
    from dataclasses import replace

    root, edges = project
    ok, why = edges.records[("a", "b")].acceptance(replace(PARAMS, min_inliers=10**9))
    assert not ok and "inliers" in why
    with pytest.raises(ValueError, match="not linked"):
        adjust_project(root, replace(PARAMS, min_blocks=10**6), edges, save=False)

    no_delta = adjust_project(root, replace(PARAMS, icp_shared_sigma_mm=0.0, variance_components=False), edges, save=False)
    with_delta = adjust_project(root, replace(PARAMS, icp_shared_sigma_mm=0.2, variance_components=False), edges, save=False)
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
    err = capsys.readouterr().err
    assert "positions of b, c are not determined; nothing was written" in err and "--leave-out-undetermined" in err


def test_cli_leaves_kinds_and_undetermined_scans_out_and_restores_the_previous(project, tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.project.store import CloudetSettings

    root = _with_stickers(project, tmp_path)
    _stickers_of(root, lambda o: o.scan != "c")
    save_settings(root, CloudetSettings(registration=PARAMS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    first, before = _ids(root)
    capsys.readouterr()
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 1
    assert "positions of c are not determined" in capsys.readouterr().err
    assert _ids(root) == (first, before)  # nothing moved
    assert main(["register", str(root), "--adjust-only", "--no-edges", "--leave-out-undetermined"]) == 0
    out = capsys.readouterr().out
    assert "leaving out c" in out and "observations: cones, stickers, photogrammetry; left out (no transform): c" in out
    assert "edge a -> b: not used (edges not used)" in out
    second, prev = _ids(root)
    assert prev == first and load_registration(root)["excluded_scans"] == ["c"]
    assert load_settings(root).registration == PARAMS  # the run's choice is not saved
    assert main(["register", str(root), "--restore-previous", "--no-edges"]) == 1
    assert "does not take --no-edges" in capsys.readouterr().err and _ids(root) == (second, first)
    assert main(["register", str(root), "--restore-previous"]) == 0
    assert "(cones, stickers, ICP edges, photogrammetry)" in capsys.readouterr().out
    assert _ids(root) == (first, second)


def test_edges_left_after_a_cancelled_run_are_stale(project, tmp_path):
    """A cancelled (or failed) compute_edges leaves pairs to compute: the edges are not fresh."""
    import shutil

    from cloudet.core.plyio import read_ply_xyz
    from cloudet.registration.edge_cache import edge_freshness

    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    assert not edge_freshness(root, PARAMS).stale
    write_ply_xyz(root / "ply" / "b.ply", read_ply_xyz(root / "ply" / "b.ply") + 1e-9)
    assert edge_freshness(root, PARAMS).stale_scans == ["b"]
    compute_edges(root, PARAMS, cancelled=lambda: True)  # stopped before any pair
    f = edge_freshness(root, PARAMS)
    assert f.stale and sorted(f.missing_pairs) == [("a", "b"), ("b", "c")]
    compute_edges(root, PARAMS)
    assert not edge_freshness(root, PARAMS).stale


def test_cli_report_alone_says_nothing_was_computed_and_which_edges_are_stale(project, tmp_path, capsys):
    """register --report FILE alone writes the report of what is saved; it says so, and says when
    the saved ICP edges do not match the clouds or the ICP settings any more (and how to fix it)."""
    import shutil
    from dataclasses import replace

    from cloudet.cli import main
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.project.store import CloudetSettings

    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    save_settings(root, CloudetSettings(registration=PARAMS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    capsys.readouterr()
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    out = capsys.readouterr()
    assert "nothing was computed" in out.out and "transforms.json" in out.out
    assert "stale" not in out.err
    write_ply_xyz(root / "ply" / "b.ply", read_ply_xyz(root / "ply" / "b.ply") + 1e-9)  # a cloud changed
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    err = capsys.readouterr().err
    assert "ICP edges are stale" in err and "b" in err and f"cloudet register {root}" in err
    assert main(["register", str(root), "--adjust-only"]) == 0  # adjusting with them: said too
    assert "ICP edges are stale" in capsys.readouterr().err
    save_settings(root, CloudetSettings(registration=replace(PARAMS, icp_block_mm=61.0)))
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    assert "ICP settings changed" in capsys.readouterr().err
    save_settings(root, CloudetSettings(registration=PARAMS))
    compute_edges(root, PARAMS, cancelled=lambda: True)  # b's pairs left to compute
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    err = capsys.readouterr().err
    assert "ICP edges are stale" in err and "changed since" not in err
    assert "2 pair(s) were never computed" in err


# ---------------------------------------------------------------- sticker weights


def _with_stickers(project, tmp_path):
    """A copy of ``project`` with 15 stickers seen by every scan: noise 0.05 mm
    along each sticker's normal and 0.4 mm in its face."""
    import shutil

    from cloudet.registration.markers import MarkerSet, Observation, save_markers

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    rng = np.random.default_rng(7)
    obs = []
    for k in range(15):
        m = np.array([2000.0, -500.0, 1000.0]) + rng.uniform(50, 450, 3)
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        for sid, T in TRUE.items():
            e = rng.normal(size=3)
            e = n * 0.05 * rng.normal() + 0.4 * (e - n * (e @ n))  # 0.4 per face coordinate
            R = T[:3, :3]
            x = apply(np.linalg.inv(T), (m + e)[None])[0]
            ns = R.T @ n
            obs.append(Observation(
                sid, f"S{k:03d}", tuple(x), kind="sticker", normal=tuple(ns), offset_mm=0.3,
                face_xyz=tuple(x - 0.3 * ns), offset_n=40, offset_sigma_mm=0.01,
            ))
    save_markers(root, MarkerSet(obs, sigma_mm=0.05))
    return root


def test_stickers_are_weighted_with_the_sigmas_of_the_settings(project, tmp_path):
    from dataclasses import replace

    root = _with_stickers(project, tmp_path)
    p = replace(PARAMS, variance_components=False, sticker_sigma_normal_mm=0.12, sticker_sigma_tangent_mm=0.33)
    res = adjust_project(root, p, project[1], save=False)
    got = {(o.scan, o.marker): (o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations}
    assert set(got.values()) == {(0.12, 0.33)}


def test_sticker_sigmas_written_by_an_older_export_do_not_override_the_settings(project, tmp_path):
    """An earlier export wrote the then-settings (0.03 / 0.3) into every
    sticker; stickers come only from the export, so the settings are the one
    source of their noise: those values are dropped on reading."""
    from dataclasses import replace

    from cloudet.registration.markers import load_markers

    root = _with_stickers(project, tmp_path)
    path = root / "registration" / "markers.json"
    doc = json.loads(path.read_text())
    for o in doc["observations"]:
        o["sigma_n_mm"], o["sigma_t_mm"] = 0.03, 0.3
    path.write_text(json.dumps(doc))
    assert all(o.sigma_n_mm is None for o in load_markers(root).observations)
    p = replace(PARAMS, variance_components=False)
    res = adjust_project(root, p, project[1], save=False)
    assert {(o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations} == {(0.10, 0.21)}


@pytest.mark.parametrize("hold_n, hold_t", [(False, False), (True, False), (False, True), (True, True)])
def test_each_part_of_the_sticker_noise_is_held_or_estimated(project, tmp_path, hold_n, hold_t):
    from dataclasses import replace

    root = _with_stickers(project, tmp_path)
    p = replace(PARAMS, hold_sticker_normal=hold_n, hold_sticker_tangent=hold_t)
    cls = adjust_project(root, p, project[1], save=False).adjustment.classes
    for part, held in (("normal", hold_n), ("tangent", hold_t)):
        scale = cls[f"markers:sticker:{part}"].weight_scale
        assert (scale == 1.0) == held, (part, scale)
    # estimated from the data: noise 0.05 along the normal, 0.4 in the face
    if not hold_n:
        assert 0.03 < 0.10 / np.sqrt(cls["markers:sticker:normal"].weight_scale) < 0.08
    if not hold_t:
        assert 0.3 < 0.21 / np.sqrt(cls["markers:sticker:tangent"].weight_scale) < 0.55


def test_cli_holds_a_part_of_the_sticker_noise_for_one_run(project, tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.project.store import CloudetSettings

    root = _with_stickers(project, tmp_path)
    save_settings(root, CloudetSettings(registration=PARAMS))
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-normal"]) == 0
    doc = json.loads(transforms_path(root).read_text())
    assert doc["params"]["hold_sticker_normal"] is True and doc["params"]["hold_sticker_tangent"] is False
    assert doc["classes"]["markers:sticker:normal"]["weight_scale"] == 1.0
    assert doc["classes"]["markers:sticker:tangent"]["weight_scale"] != 1.0
    assert load_settings(root).registration == PARAMS  # the flag is for this run, not saved
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-tangent", "--sticker-sigma-tangent", "0.4"]) == 0
    doc = json.loads(transforms_path(root).read_text())
    assert doc["params"]["sticker_sigma_tangent_mm"] == 0.4
    assert doc["classes"]["markers:sticker:tangent"]["weight_scale"] == 1.0
    capsys.readouterr()
    from dataclasses import replace

    save_settings(root, CloudetSettings(registration=replace(PARAMS, variance_components=False)))
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-normal"]) == 0
    assert "variance components are off" in capsys.readouterr().err


def test_transforms_json_has_the_normal_and_tangent_residuals(project, tmp_path):
    root = _with_stickers(project, tmp_path)
    res = adjust_project(root, PARAMS, project[1])
    doc = json.loads(transforms_path(root).read_text())
    o = next(o for o in res.adjustment.observations if (o.scan, o.marker) == ("b", "S003"))
    d = next(d for d in doc["observations"] if (d["scan"], d["marker"]) == ("b", "S003"))
    assert d["residual_normal_mm"] == pytest.approx(o.residual_normal_mm, abs=1e-5)
    assert d["residual_tangent_mm"] == pytest.approx(o.residual_tangent_mm, abs=1e-5)
    assert (d["sigma_normal_mm"], d["sigma_tangent_mm"]) == (0.10, 0.21)
    assert d["normalized"] == pytest.approx(o.normalized, abs=1e-3)


def test_a_comparison_adjustment_is_saved_under_its_own_name(project, tmp_path):
    from cloudet.registration.run import load_registration, save_registration

    root = _with_stickers(project, tmp_path)
    main_res = adjust_project(root, PARAMS, project[1])
    other = adjust_project(root, PARAMS, project[1], save=False)
    path = save_registration(root, other, name="cones_edges")
    assert path.name == "transforms_cones_edges.json"
    assert (root / "registration" / "covariance_cones_edges.npz").is_file()
    assert load_registration(root)["sigma0_sq"] == pytest.approx(main_res.adjustment.sigma0_sq, rel=1e-6)
    assert load_registration(root, name="cones_edges")["transforms"].keys() == {"a", "b", "c"}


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


# ---------------------------------------------------------------- the kinds used, scans left out, the previous one


def _stickers_of(root, keep):
    """Keep only the sticker observations ``keep(obs)`` says to."""
    from dataclasses import replace

    from cloudet.registration.markers import load_markers, save_markers

    ms = load_markers(root)
    save_markers(root, replace(ms, observations=[o for o in ms.observations if keep(o)]))


def test_kinds_of_observation_left_out_are_not_used_nor_reported(project, tmp_path):
    from dataclasses import replace

    root = _with_stickers(project, tmp_path)
    no_edges = adjust_project(root, replace(PARAMS, use_edges=False), project[1], save=False)
    assert set(no_edges.adjustment.classes) == {"markers:sticker:normal", "markers:sticker:tangent"}
    assert no_edges.adjustment.edges == []
    assert {why for _, why in no_edges.edge_status.values()} == {"edges not used"}
    no_stickers = adjust_project(root, replace(PARAMS, use_stickers=False), project[1], save=False)
    assert set(no_stickers.adjustment.classes) == {"edges"} and no_stickers.adjustment.observations == []
    both = adjust_project(root, PARAMS, project[1])
    assert set(both.adjustment.classes) == {"markers:sticker:normal", "markers:sticker:tangent", "edges"}
    doc = load_registration(root)
    assert doc["used_observations"] == {"cones": True, "stickers": True, "edges": True, "photogrammetry": True}
    assert doc["excluded_scans"] == []


def test_scans_the_kinds_used_leave_undetermined_are_named_and_can_be_left_out(project, tmp_path):
    from dataclasses import replace

    from cloudet.registration.run import UndeterminedScans

    root = _unadjusted(_with_stickers(project, tmp_path))
    _stickers_of(root, lambda o: o.scan != "c")  # c is linked by its edges only
    p = replace(PARAMS, use_edges=False)
    with pytest.raises(UndeterminedScans) as e:
        adjust_project(root, p, project[1])
    assert e.value.scans == ("c",)
    assert not transforms_path(root).exists()  # nothing written
    res = adjust_project(root, p, project[1], exclude=["c"])
    assert res.excluded == ("c",) and set(res.adjustment.transforms) == {"a", "b"}
    doc = load_registration(root)
    assert doc["excluded_scans"] == ["c"] and set(doc["transforms"]) == {"a", "b"}
    assert doc["used_observations"]["edges"] is False
    with_edges = adjust_project(root, PARAMS, project[1], exclude=["c"], save=False)
    assert {p: why for p, (ok, why) in with_edges.edge_status.items() if "c" in p} == {
        ("a", "c"): "scan left out", ("b", "c"): "scan left out"}
    with pytest.raises(ValueError, match="fixed"):
        adjust_project(root, PARAMS, project[1], exclude=["a"], save=False)


def _unadjusted(root):
    """``root`` without the adjustment the module's earlier tests saved in the shared project."""
    import shutil

    reg = root / "registration"
    for f in list(reg.glob("transforms*.json")) + list(reg.glob("covariance*.npz")):
        f.unlink()
    shutil.rmtree(reg / "previous", ignore_errors=True)
    return root


def _ids(root):
    from cloudet.registration.run import load_previous

    cur, prev = load_registration(root), load_previous(root)
    return (cur or {}).get("adjustment_id"), (prev or {}).get("adjustment_id")


def test_adjust_keeps_the_one_before_and_restore_swaps_them(project, tmp_path):
    from dataclasses import replace

    from cloudet.registration.run import has_previous, previous_dir, restore_previous

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, project[1])
    first, prev = _ids(root)
    assert prev is None and not has_previous(root)
    adjust_project(root, replace(PARAMS, use_edges=False), project[1])
    second, prev = _ids(root)
    assert prev == first and second != first
    assert (previous_dir(root) / "covariance.npz").is_file()
    doc = restore_previous(root)
    assert doc["adjustment_id"] == first and _ids(root) == (first, second)
    assert load_registration(root)["used_observations"]["edges"] is True
    import numpy as np  # the covariance in use is the restored one's
    with np.load(root / "registration" / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == first
    restore_previous(root)
    assert _ids(root) == (second, first)
    reg = root / "registration"
    assert sorted(p.name for p in reg.iterdir() if p.name.startswith("previous")) == ["previous"]


def test_a_keep_or_restore_cut_short_is_finished_or_undone(project, tmp_path):
    import shutil
    from dataclasses import replace

    from cloudet.registration import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, project[1])
    first, _ = _ids(root)
    reg = root / "registration"
    # 1. cut after the new covariance was written, before transforms.json: the one in use is put back whole
    other = adjust_project(root, replace(PARAMS, use_edges=False), project[1], save=False)
    assert r._stage_current(root)
    np.savez(reg / "covariance.npz", covariance=np.zeros((1, 1)), adjustment_id=np.array("mixed"))
    r._recover_previous(root)
    with np.load(reg / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == first
    assert not (reg / "previous.new").exists() and _ids(root) == (first, None)
    # 2. cut after the new one was written, before previous.new/ replaced previous/: finished
    assert r._stage_current(root)
    r.save_registration(root, other)
    second, _ = _ids(root)
    r._recover_previous(root)
    assert _ids(root) == (second, first)
    # 3. cut between the two renames of the commit: previous.old/ is put back
    os.rename(reg / "previous", reg / "previous.old")
    r._recover_previous(root)
    assert _ids(root) == (second, first)
    # 4. staging cut short (no complete.json): dropped, nothing else touched
    (reg / "previous.new").mkdir()
    shutil.copyfile(reg / "transforms.json", reg / "previous.new" / "transforms.json")
    r._recover_previous(root)
    assert not (reg / "previous.new").exists() and _ids(root) == (second, first)


def _set_ids(reg):
    """(transforms id, {covariance file: id}) of the set in ``reg``."""
    import json as _json

    t = _json.loads((reg / "transforms.json").read_text()).get("adjustment_id")
    cov = {}
    for name in ("covariance.npz", "covariance_perfect_photogrammetry.npz"):
        if (reg / name).is_file():
            with np.load(reg / name) as z:
                cov[name] = str(z["adjustment_id"])
    return t, cov


class _Faults:
    """Counts the file operations of results.py (saving, the previous adjustment) and raises at the n-th (0: never)."""

    def __init__(self, monkeypatch, at=0):
        import types

        from cloudet.registration import results as r

        self.n, self.at = 0, at
        for mod_name, names in (("os", ("replace", "rename")), ("shutil", ("copy2", "rmtree")), ("np", ("savez",))):
            real = getattr(r, mod_name)
            proxy = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
            for k in names:
                setattr(proxy, k, self._wrap(getattr(real, k)))
            monkeypatch.setattr(r, mod_name, proxy)
        monkeypatch.setattr(r, "write_json_atomic", self._wrap(r.write_json_atomic))

    def _wrap(self, fn):
        def run(*a, **k):
            self.n += 1
            if self.n == self.at:
                raise OSError(f"cut at operation {self.at}")
            return fn(*a, **k)
        return run


@pytest.mark.parametrize("undo", [True, False])
@pytest.mark.parametrize("what", ["adjust", "restore"])
def test_every_cut_point_of_adjust_and_restore_leaves_whole_sets(project, tmp_path, monkeypatch, what, undo):
    """A failure (undone at once) or a crash (recovered later) at each file operation: the set in use and
    the previous one are each whole (one id across their files) and are the ones before or after."""
    import shutil
    from dataclasses import replace

    from cloudet.registration import results as r

    base = _unadjusted(_with_stickers(project, tmp_path / "base"))
    adjust_project(base, PARAMS, project[1])
    a, _ = _ids(base)
    adjust_project(base, replace(PARAMS, use_edges=False), project[1])
    b, _ = _ids(base)

    def step(root):
        if what == "adjust":
            adjust_project(root, replace(PARAMS, use_stickers=False), project[1])
        else:
            r.restore_previous(root)

    probe = tmp_path / "probe"
    shutil.copytree(base, probe)
    with monkeypatch.context() as m:
        faults = _Faults(m)
        step(probe)
        total = faults.n
    assert total >= 8
    after = _ids(probe)
    for at in range(1, total + 1):
        root = tmp_path / f"cut{at}"
        shutil.copytree(base, root)
        with monkeypatch.context() as m:
            if not undo:
                m.setattr(r, "_undo", lambda root: None)
            _Faults(m, at)
            with pytest.raises(OSError):
                step(root)
        r.recover_previous(root)
        reg = root / "registration"
        cur, prev = _ids(root)
        done = after if what == "restore" else (cur, b) if cur not in (a, b) else None  # a new id each run
        assert (cur, prev) in {(b, a), done}, (at, cur, prev)
        for d in (reg, reg / "previous"):
            t, cov = _set_ids(d)
            assert set(cov.values()) <= {t}, (at, d.name, t, cov)
        assert sorted(p.name for p in reg.iterdir() if p.name.startswith("previous")) == ["previous"], at
        assert not list(reg.glob("*.tmp")), at


def test_an_adjustment_without_an_id_is_kept_and_recovered_by_its_content(project, tmp_path, monkeypatch):
    """Adjustments saved before the id existed: a save cut after the new covariance is undone from the
    staged copy, told by transforms.json's content."""
    import json as _json

    from cloudet.registration import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, project[1])
    reg = root / "registration"
    doc = _json.loads((reg / "transforms.json").read_text())
    doc.pop("adjustment_id")
    (reg / "transforms.json").write_text(_json.dumps(doc))
    cov_before = (reg / "covariance.npz").read_bytes()
    t_before = (reg / "transforms.json").read_bytes()
    real = r.write_json_atomic
    monkeypatch.setattr(r, "write_json_atomic",
                        lambda path, *a, **k: (_ for _ in ()).throw(OSError("cut")) if Path(path).name == "transforms.json"
                        else real(path, *a, **k))
    monkeypatch.setattr(r, "_undo", lambda root: None)  # a crash: nothing undone now
    with pytest.raises(OSError):
        adjust_project(root, PARAMS, project[1])
    monkeypatch.undo()
    assert (reg / "covariance.npz").read_bytes() != cov_before  # the mix the crash left
    r.recover_previous(root)
    assert (reg / "covariance.npz").read_bytes() == cov_before and (reg / "transforms.json").read_bytes() == t_before


def test_a_damaged_copy_is_never_installed(project, tmp_path):
    """A staged copy whose files do not match its record (a power cut on exFAT) is dropped, the set in use
    untouched; a damaged previous one is not restored."""
    from cloudet.registration import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, project[1])
    reg = root / "registration"
    t_before, cov_before = (reg / "transforms.json").read_bytes(), (reg / "covariance.npz").read_bytes()
    assert r._stage_current(root)
    (reg / "previous.new" / "transforms.json").write_bytes(b"")  # complete.json says otherwise
    r.recover_previous(root)
    assert not (reg / "previous.new").exists()
    assert (reg / "transforms.json").read_bytes() == t_before and (reg / "covariance.npz").read_bytes() == cov_before
    adjust_project(root, PARAMS, project[1])
    (reg / "previous" / "covariance.npz").write_bytes(b"PK")
    t_now = (reg / "transforms.json").read_bytes()
    with pytest.raises(ValueError, match="damaged"):
        r.restore_previous(root)
    with pytest.raises(ValueError, match="damaged"):
        r.load_previous(root)
    assert (reg / "transforms.json").read_bytes() == t_now


def test_a_restored_adjustment_keeps_its_time(project, tmp_path):
    """The stale check compares transforms.json's time with the inputs': a restored one keeps its own."""
    import time as _time
    from dataclasses import replace

    from cloudet.registration import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, project[1])
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    _time.sleep(0.05)
    adjust_project(root, replace(PARAMS, use_edges=False), project[1])
    r.restore_previous(root)
    assert (root / "registration" / "transforms.json").stat().st_mtime_ns == t_first


def test_adjusting_again_without_an_edge_follows_the_adjustment_in_use(project, tmp_path):
    """estimate-delta's re-adjustment (an edge left out) uses what the adjustment in use used, not the
    settings of now: with the edges off there, dropping one changes nothing."""
    from dataclasses import replace

    from cloudet.registration.faces import _edge_pairs, _pose_without

    root = _unadjusted(_with_stickers(project, tmp_path))
    used = adjust_project(root, replace(PARAMS, use_edges=False), project[1]).adjustment
    assert _edge_pairs(root, PARAMS) == set()  # none used, though the settings of now accept them
    pose = _pose_without(root, PARAMS, frozenset(("a", "b")))
    np.testing.assert_allclose(pose.covariance, used.covariance, rtol=1e-6, atol=1e-15)
    with_edges = adjust_project(root, PARAMS, project[1]).adjustment
    assert _edge_pairs(root, PARAMS) == {frozenset(p) for p in (("a", "b"), ("a", "c"), ("b", "c"))}
    pose = _pose_without(root, PARAMS, frozenset(("a", "b")))
    assert not np.allclose(pose.covariance, with_edges.covariance)



# ---------------------------------------------------------------- overlaps left out by a decision


def test_the_record_of_overlaps_left_out_is_read_back_and_refuses_what_it_cannot_keep(tmp_path):
    from cloudet.registration.edge_exclusions import (
        add_edge_exclusion, exclusions_path, load_edge_exclusions, parse_pair, remove_edge_exclusion,
        save_edge_exclusions, temporary_exclusions,
    )

    assert load_edge_exclusions(tmp_path) == []
    e = add_edge_exclusion(tmp_path, "scan_13", "scan_12", "no surface fixes the pose", date="2026-11-28")
    assert e.scans == ("scan_12", "scan_13")  # a pair has no direction
    doc = json.loads(exclusions_path(tmp_path).read_text())
    assert doc == {"version": 1, "excluded_edges": [
        {"scans": ["scan_12", "scan_13"], "reason": "no surface fixes the pose", "date": "2026-11-28"}]}
    assert load_edge_exclusions(tmp_path) == [e]
    with pytest.raises(ValueError, match="already recorded"):
        add_edge_exclusion(tmp_path, "scan_12", "scan_13", "again")
    with pytest.raises(ValueError, match="reason is required"):
        add_edge_exclusion(tmp_path, "a", "b", "  ")
    with pytest.raises(ValueError, match="itself"):
        add_edge_exclusion(tmp_path, "a", "a", "why")
    with pytest.raises(ValueError, match="temporary"):
        save_edge_exclusions(tmp_path, temporary_exclusions([("a", "b")]))
    assert load_edge_exclusions(tmp_path) == [e]  # nothing refused was written
    assert parse_pair("scan_13-scan_12") == ("scan_13", "scan_12")
    assert parse_pair("s-1-s-2", known={"s-1", "s-2"}) == ("s-1", "s-2")
    with pytest.raises(ValueError):
        parse_pair("s-1-s-2")  # which "-"?
    with pytest.raises(ValueError):
        parse_pair("scan_13-scan_99", known={"scan_13", "scan_12"})
    assert remove_edge_exclusion(tmp_path, "scan_12", "scan_13") == e
    assert load_edge_exclusions(tmp_path) == []
    with pytest.raises(ValueError, match="not recorded"):
        remove_edge_exclusion(tmp_path, "scan_12", "scan_13")
    exclusions_path(tmp_path).write_text('{"version": 1, "excluded_edges": [{"scans": ["a", "b"]}]}')
    with pytest.raises(ValueError, match="reason"):  # not taken as none
        load_edge_exclusions(tmp_path)


def test_adjust_and_check_leave_a_recorded_overlap_out_and_computing_the_icp_again_keeps_it_out(project, tmp_path):
    from cloudet.project.store import CloudetSettings
    from cloudet.registration.edge_exclusions import add_edge_exclusion, exclusions_path
    from cloudet.registration.files import edges_dir
    from cloudet.registration.run import leave_one_out

    root = _unadjusted(_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=PARAMS))
    index = (edges_dir(root) / "index.json").read_bytes()
    add_edge_exclusion(root, "b", "a", "flat targets only", date="2026-11-28")
    assert (edges_dir(root) / "index.json").read_bytes() == index  # the edges' cache is not touched
    res = adjust_project(root, PARAMS)
    assert res.edge_status[("a", "b")] == (False, "excluded 2026-11-28: flat targets only")
    assert res.edge_status[("a", "c")][0] and res.edge_status[("b", "c")][0]
    assert {frozenset((e.source, e.target)) for e in res.adjustment.edges} == {frozenset("ac"), frozenset("bc")}
    doc = load_registration(root)
    assert doc["excluded_edges"] == [{"scans": ["a", "b"], "reason": "flat targets only", "date": "2026-11-28"}]
    assert next(e for e in doc["edges"] if (e["source"], e["target"]) == ("a", "b"))["used"] is False
    # Check adjusts the same again (it refuses an adjustment it does not reproduce) and tests the used edges only
    loo = leave_one_out(root, PARAMS, kinds=("edges",))
    assert set(loo["edges"]) <= {"a/c", "b/c"} and "a/b" not in loo["edges"]
    # the ICP computed again: the pair is back in the cache, still left out
    edges = compute_edges(root, PARAMS, force=True)
    assert edges.records[("a", "b")].status == "ok"
    again = adjust_project(root, PARAMS, edges)
    assert again.edge_status[("a", "b")][0] is False
    assert json.loads(exclusions_path(root).read_text())["excluded_edges"][0]["reason"] == "flat targets only"


def test_check_follows_the_overlaps_the_adjustment_in_use_left_out_not_the_record_of_now(project, tmp_path):
    from cloudet.registration.edge_exclusions import add_edge_exclusion, temporary_exclusions
    from cloudet.registration.run import edge_exclusions_in_use, leave_one_out

    root = _unadjusted(_with_stickers(project, tmp_path))
    once = adjust_project(root, PARAMS, exclude_edges=temporary_exclusions([("b", "c")]))  # this run only
    assert once.edge_status[("b", "c")] == (False, "excluded: left out for this run only (--exclude-edge)")
    assert [e.pair for e in edge_exclusions_in_use(root)] == [frozenset("bc")]
    add_edge_exclusion(root, "a", "c", "decided after the adjustment")
    loo = leave_one_out(root, PARAMS, kinds=("edges",))  # raises if it adjusted otherwise than the one in use
    assert "b/c" not in loo["edges"] and "a/c" in loo["edges"]  # a–c was used by it: tested


def test_cli_records_lists_and_removes_overlaps_left_out_and_leaves_one_out_for_a_run(project, tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.project.store import CloudetSettings
    from cloudet.registration.edge_exclusions import load_edge_exclusions

    root = _unadjusted(_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=PARAMS))
    with pytest.raises(SystemExit):  # --reason is required
        main(["edge-exclusions", str(root), "add", "a-b"])
    capsys.readouterr()
    assert main(["edge-exclusions", str(root), "add", "a-x", "--reason", "r"]) == 1
    assert "two known scans" in capsys.readouterr().err
    assert main(["edge-exclusions", str(root), "add", "b-a", "--reason", "flat", "--date", "2026-11-28"]) == 0
    assert "recorded a–b as left out" in capsys.readouterr().out
    assert main(["edge-exclusions", str(root), "list"]) == 0
    assert "a–b  2026-11-28  flat" in capsys.readouterr().out
    assert main(["register", str(root), "--adjust-only", "--exclude-edge", "b-c"]) == 0
    out = capsys.readouterr().out
    assert "edge a -> b: not used (excluded 2026-11-28: flat)" in out
    assert "edge b -> c: not used (excluded: left out for this run only (--exclude-edge))" in out
    assert [e.pair for e in load_edge_exclusions(root)] == [frozenset("ab")]  # the run's own is not recorded
    assert main(["edge-exclusions", str(root), "list"]) == 0
    assert "b–c  left out by the adjustment in use" in capsys.readouterr().out
    assert main(["register", str(root), "--exclude-edge", "b-c"]) == 1  # not without an adjustment
    assert "--exclude-edge is for an adjustment" in capsys.readouterr().err
    assert main(["edge-exclusions", str(root), "remove", "a-b"]) == 0
    assert main(["register", str(root), "--adjust-only"]) == 0
    assert "edge a -> b: used" in capsys.readouterr().out
    assert load_registration(root)["excluded_edges"] == []


def test_a_run_record_sees_the_overlaps_left_out_as_an_input(project, tmp_path):
    from cloudet.objects.solutions import check_solution as check_run, input_versions, record_solution as record_run
    from cloudet.registration.edge_exclusions import add_edge_exclusion, remove_edge_exclusion

    root = _with_stickers(project, tmp_path)
    before = input_versions(root)
    assert before["edge_exclusions"] == {"path": None}
    run = record_run("r1", before)
    assert check_run(root, run)[0] is False
    add_edge_exclusion(root, "a", "b", "flat")
    stale, checks = check_run(root, run)
    assert stale and {c.input: c.status for c in checks}["edge_exclusions"] == "new"
    run2 = record_run("r2", input_versions(root))
    remove_edge_exclusion(root, "a", "b")
    add_edge_exclusion(root, "a", "b", "another reason")
    assert {c.input: c.status for c in check_run(root, run2)[1]}["edge_exclusions"] == "changed"



def test_the_record_keeps_keys_it_does_not_know_and_the_decisions_taken_back(tmp_path):
    from cloudet.registration.edge_exclusions import (
        add_edge_exclusion, exclusions_path, load_edge_exclusions, remove_edge_exclusion,
    )

    exclusions_path(tmp_path).parent.mkdir(parents=True)
    exclusions_path(tmp_path).write_text(json.dumps({"version": 1, "owner": "survey team", "excluded_edges": [
        {"scans": ["a", "b"], "reason": "flat", "date": "2026-11-28", "by": "T.Y."}]}))
    add_edge_exclusion(tmp_path, "b", "c", "also flat", date="2026-11-29")
    remove_edge_exclusion(tmp_path, "a", "b")
    doc = json.loads(exclusions_path(tmp_path).read_text())
    assert doc["owner"] == "survey team"
    assert [e.scans for e in load_edge_exclusions(tmp_path)] == [("b", "c")]
    gone = doc["removed"]
    assert len(gone) == 1 and gone[0]["by"] == "T.Y." and gone[0]["reason"] == "flat" and gone[0]["removed"]
    with pytest.raises(ValueError, match="not a date"):
        add_edge_exclusion(tmp_path, "a", "c", "why", date="28/11/2026")


def test_every_re_adjustment_leaves_out_what_the_adjustment_in_use_left_out(project, tmp_path, monkeypatch):
    """The faces' re-adjustment, the report's leave-one-sticker-out and compare-centres' cones + edges
    adjustment take the overlaps the adjustment in use left out (here one left out for that run only)."""
    import importlib

    from cloudet.registration.centres import _cones_edges
    from cloudet.registration.edge_exclusions import temporary_exclusions
    from cloudet.registration.faces import _pose_without
    from cloudet.registration.markers import load_markers
    from cloudet.registration.report import registration_report

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, exclude_edges=temporary_exclusions([("b", "c")]))
    pose = _pose_without(root, PARAMS, frozenset(("a", "b")))
    neither = adjust_project(root, PARAMS, save=False, exclude_edges=temporary_exclusions([("b", "c"), ("a", "b")]))
    np.testing.assert_allclose(pose.covariance, neither.adjustment.covariance, rtol=1e-6, atol=1e-15)

    adjust_mod = importlib.import_module("cloudet.registration.adjust")  # the package re-exports the function
    seen = []
    real = adjust_mod.adjust

    def spy(scans, markers, edges, **kw):
        seen.append({frozenset((e.source, e.target)) for e in edges})
        return real(scans, markers, edges, **kw)

    monkeypatch.setattr(adjust_mod, "adjust", spy)
    registration_report(root, PARAMS)
    _cones_edges(root, PARAMS, load_markers(root))
    assert seen and all(frozenset("bc") not in s and frozenset("ab") in s for s in seen)


def test_a_transforms_json_that_cannot_be_read_is_not_taken_as_no_adjustment(project, tmp_path):
    from cloudet.registration.run import edge_exclusions_in_use

    root = _unadjusted(_with_stickers(project, tmp_path))
    assert edge_exclusions_in_use(root) is None  # no adjustment: the record applies
    transforms_path(root).parent.mkdir(parents=True, exist_ok=True)
    transforms_path(root).write_text("{ not json")
    with pytest.raises(ValueError):
        edge_exclusions_in_use(root)


# ---------------------------------------------------------------- GUI

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMainWindow, QPlainTextEdit, QVBoxLayout, QWidget  # noqa: E402

from cloudet.project.store import CloudetSettings  # noqa: E402
from cloudet.ui.app_common import AppCommonMixin  # noqa: E402
from cloudet.ui.edit_state import EditStateMixin  # noqa: E402
from cloudet.ui.registration_panel import EC, SC, SCAN_COLUMNS, RegistrationPanel  # noqa: E402
from cloudet.ui.scans_panel import MultiScanPanel  # noqa: E402
from panel_stubs import (  # noqa: E402
    GroupsStandIn,
    ReductionStandIn,
    RenderStandIn,
    UvStandIn,
    ReviewStandIn,
    FacesStandIn,
    WorkspaceStandIn,
)


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


class _Groups(GroupsStandIn):
    def load_cloud(self, *, ensure_grid=None):
        from cloudet.core.plyio import read_ply_xyz
        from cloudet.registration.scans import resolve_cloud_path

        win = self.win
        win._set_cloud(read_ply_xyz(resolve_cloud_path(win.project_root, win.scans.get(win.open_scan))))


class _Harness(QMainWindow, EditStateMixin, AppCommonMixin):
    def __init__(self, root):
        super().__init__()
        self.scans_panel = MultiScanPanel(self)
        self.registration_panel = RegistrationPanel(self)
        self.groups_panel = _Groups(self)
        self.render_panel = RenderStandIn(self)
        self.uv_panel = UvStandIn(self)
        self.reduction_panel = ReductionStandIn(self)
        self.workspace_panel = WorkspaceStandIn(self)
        self.review_panel = ReviewStandIn(self)
        self.faces_panel = FacesStandIn(self)
        self.project_dir = root
        self.settings = load_settings(root)
        self.messages: list[str] = []
        w = QWidget()
        self.scans_panel.build_scan_row(QVBoxLayout(w))
        self.setCentralWidget(w)
        self.scans_panel._build_markers_dock()
        self.registration_panel._build_registration_dock()
        self.scans_panel.ms_setup(root)

    def status(self, msg):
        self.messages.append(msg)

    def guard(self, fn, *, busy=True):
        return fn()

    def _update_source_meta(self):
        pass


def test_registration_dock_computes_adjusts_and_places_overlays(qapp, project):
    from dataclasses import replace

    root, _ = project
    save_settings(root, CloudetSettings(registration=PARAMS))
    win = _Harness(root)
    assert not win.registration_dock.isHidden()
    assert win.registration_panel._rg_params() == PARAMS
    assert win.registration_panel.rg_edge_table.rowCount() == 3
    assert {win.registration_panel.rg_edge_table.item(i, EC["Used"]).text() for i in range(3)} == {"yes"}

    win.registration_panel.rg_inputs["min_inliers"].setValue(10**8 - 1)
    used = {win.registration_panel.rg_edge_table.item(i, EC["Used"]).text() for i in range(3)}
    # "*": an adjustment in use (an earlier test's, in the shared project) used them
    assert used == ({"no *"} if win.registration_doc else {"no"})
    assert "0 used" in win.registration_panel.rg_edge_summary.text()
    asked = []
    win.registration_panel._rg_ask_leave_out = lambda scans, params: asked.append(scans) or False
    win.registration_panel._rg_adjust()
    assert asked == [("b", "c")]
    assert "Not adjusted" in win.registration_panel.rg_summary.text() and "b, c" in win.registration_panel.rg_summary.text()
    assert load_settings(root).registration.min_inliers == 10**8 - 1

    win.registration_panel.rg_inputs["min_inliers"].setValue(PARAMS.min_inliers)
    win.registration_panel.rg_inputs["hold_sticker_tangent"].setChecked(True)
    win.registration_panel._rg_adjust()
    assert load_settings(root).registration == replace(PARAMS, hold_sticker_tangent=True)
    assert load_registration(root)["params"]["hold_sticker_tangent"] is True
    st = win.registration_panel.rg_scan_table
    texts = {st.item(i, 0).data(Qt.UserRole): (st.item(i, 0).text(), st.item(i, 2).text(), st.item(i, 3).text())
             for i in range(3)}
    assert texts["a"][0] == "a  ★" and texts["a"][2] == "0 (fixed)" and float(texts["b"][1]) > 0.1
    assert "Last adjustment" in win.registration_panel.rg_summary.text()
    assert win.scans_panel.sc_reg_cb.isEnabled()
    # the edges' leave-one-out test: quick at Adjust, saved, in the Judgement column and the summary
    doc_edges = [e for e in load_registration(root)["edges"] if e.get("used")]
    assert doc_edges and all(e["test"] is None or e["test"]["dof"] >= 1 for e in doc_edges)
    et = win.registration_panel.rg_edge_table
    tested = [e for e in doc_edges if e["test"]]
    assert tested, doc_edges  # the markers check the edges here
    judged = {et.item(i, EC["Judgement"]).text() for i in range(et.rowCount())}
    assert all(j.endswith("(quick)") or j in ("—", "") for j in judged) and (not tested or any(
        j.endswith("(quick)") for j in judged))
    if tested:
        assert "Leave-one-out (quick" in win.registration_panel.rg_edge_summary.text()
        from cloudet.registration.run import leave_one_out

        res = leave_one_out(root, load_settings(root).registration, kinds=("edges",))
        assert set(res["edges"]) == {f"{e['source']}/{e['target']}" for e in tested}
        win.registration_panel.reload_registration()
        judged = [et.item(i, EC["Judgement"]).text() for i in range(et.rowCount())]
        assert any(j in ("ok", "suspect", "strongly suspect") for j in judged)
        assert et.item(0, EC["Test χ²"]).toolTip().startswith("χ²")

    win.model.open_scan("b")
    assert win.scans_panel._ms_overlay_matrix("c") is None  # not checked: as exported
    win.scans_panel.sc_reg_cb.setChecked(True)
    T = load_transforms(root)
    np.testing.assert_allclose(win.scans_panel._ms_overlay_matrix("c"), np.linalg.inv(T["b"]) @ T["c"], atol=1e-12)

    win.registration_panel._rg_compute(wait=True)
    qapp.processEvents()
    assert win.registration_panel._rg_worker is None and win.registration_panel.rg_edges_btn.isEnabled()
    assert any("edges done" in m for m in win.messages)
    assert win.registration_panel.rg_edge_table.rowCount() == 3

    from cloudet.registration.multiscan import PHASE_MEASURE

    win.scans_panel.ms_set_phase(PHASE_MEASURE)
    assert win.scans_panel.sc_reg_cb.isChecked() and not win.scans_panel.sc_reg_cb.isEnabled()
    assert win.registration_dock.isHidden() and win.markers_dock.isHidden()
    np.testing.assert_allclose(win.scans_panel._ms_overlay_matrix("c"), np.linalg.inv(T["b"]) @ T["c"], atol=1e-12)


def test_registration_dock_uses_the_kinds_checked_leaves_out_and_restores(qapp, project, tmp_path):
    root = _unadjusted(_with_stickers(project, tmp_path))
    _stickers_of(root, lambda o: o.scan != "c")  # c: linked by its edges only
    save_settings(root, CloudetSettings(registration=PARAMS))
    win = _Harness(root)
    panel = win.registration_panel
    for name in ("use_cones", "use_stickers", "use_edges", "use_photogrammetry"):
        assert panel.rg_inputs[name].isChecked()
    assert not panel.rg_restore_btn.isEnabled()
    panel._rg_adjust()
    first = load_registration(root)["adjustment_id"]
    assert "with cones, stickers, ICP edges, photogrammetry:" in panel.rg_summary.text()
    assert panel.rg_restore_btn.isEnabled() is False  # nothing before it

    panel.rg_inputs["use_edges"].setChecked(False)
    assert load_settings(root).registration.use_edges is False  # a setting, saved
    panel._rg_ask_leave_out = lambda scans, params: scans == ("c",)
    panel._rg_adjust()
    doc = load_registration(root)
    assert doc["excluded_scans"] == ["c"] and "c" not in doc["transforms"]
    assert "with cones, stickers, photogrammetry; left out: c:" in panel.rg_summary.text()
    assert "edges" not in panel.rg_summary.text().split(":", 2)[-1]  # no variance factor for edges
    row = {panel.rg_scan_table.item(i, 0).text(): i for i in range(panel.rg_scan_table.rowCount())}["c"]
    assert panel.rg_scan_table.item(row, len(SCAN_COLUMNS) - 1).text() == "left out: not determined by the observations used"
    assert "c" not in win.scans_panel.ms_transforms
    tree = {win.scans_panel.sc_tree.topLevelItem(i).data(0, Qt.UserRole): win.scans_panel.sc_tree.topLevelItem(i)
            for i in range(win.scans_panel.sc_tree.topLevelItemCount())}
    assert tree["c"].text(0).endswith("(no position)") and not tree["b"].text(0).endswith("(no position)")
    assert panel.rg_restore_btn.isEnabled() and "ICP edges" in panel.rg_restore_btn.toolTip()

    panel._rg_restore()
    assert load_registration(root)["adjustment_id"] == first and "c" in win.scans_panel.ms_transforms
    assert "with cones, stickers, ICP edges, photogrammetry:" in panel.rg_summary.text()
    assert "left out: c" in panel.rg_restore_btn.toolTip()  # the one swapped out, kept
    panel._rg_restore()
    assert load_registration(root)["excluded_scans"] == ["c"]
    # a restore that fails is undone and the dock shows what is on the disk
    from cloudet.registration import results as r

    on_disk = load_registration(root)["adjustment_id"]
    real = r._copy_synced

    def cut(src, dst):  # the covariance files installed, transforms.json not
        if Path(dst).name == "transforms.json.tmp":
            raise OSError("disk full")
        return real(src, dst)

    r._copy_synced = cut
    try:
        with pytest.raises(OSError):
            panel._rg_restore()
    finally:
        r._copy_synced = real
    assert load_registration(root)["adjustment_id"] == on_disk == win.registration_doc["adjustment_id"]
    import numpy as _np
    with _np.load(root / "registration" / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == on_disk  # whole again
    # a damaged previous one: Restore is off and says why
    (root / "registration" / "previous" / "covariance.npz").write_bytes(b"PK")
    panel.reload_registration()
    assert not panel.rg_restore_btn.isEnabled() and "damaged" in panel.rg_restore_btn.toolTip()


def test_compute_edges_runs_one_at_a_time(qapp, project, monkeypatch):
    """Pressing Compute edges again while edges are computed starts nothing
    (the button is disabled and the action refuses); after the run ends, a
    press starts a new run."""
    import threading
    import time

    import cloudet.ui.registration_panel as registration_panel
    from cloudet.registration.run import EdgeSet

    release = threading.Event()
    calls = []

    def blocking_edges(root, params, *, force=False, progress=None, cancelled=None):
        calls.append(threading.get_ident())
        release.wait(10)
        return EdgeSet()

    monkeypatch.setattr(registration_panel, "compute_edges", blocking_edges)
    root, _ = project
    win = _Harness(root)
    panel = win.registration_panel
    btn = panel.rg_edges_btn
    assert btn.isEnabled()

    btn.click()
    first = panel._rg_worker
    assert first is not None and first.isRunning()
    assert not btn.isEnabled()
    btn.click()  # disabled: ignored
    panel._rg_compute()  # the action itself refuses too (e.g. a shortcut)
    panel._rg_compute(force=True)
    assert panel._rg_worker is first
    assert win.findChildren(registration_panel._EdgeWorker) == [first]

    release.set()
    assert first.wait(10000)
    deadline = time.monotonic() + 10
    while panel._rg_worker is not None and time.monotonic() < deadline:
        qapp.processEvents()
    assert panel._rg_worker is None and btn.isEnabled()
    assert len(calls) == 1

    btn.click()  # once finished, a new run starts
    assert panel._rg_worker is not None and panel._rg_worker is not first
    assert panel._rg_worker.wait(10000)
    while panel._rg_worker is not None:
        qapp.processEvents()
    assert len(calls) == 2


def test_sticker_sigmas_and_holds_are_adjustment_settings(qapp, project, tmp_path):
    """The sticker noise applies at Adjust (not at export): changing it, or
    holding a part, makes the last adjustment out of date."""
    import shutil
    from dataclasses import asdict

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    win = _Harness(root)
    panel = win.registration_panel
    panel.rg_inputs["sticker_sigma_normal_mm"].setValue(0.05)
    assert win.settings.registration.sticker_sigma_normal_mm == 0.05
    assert load_settings(root).registration.sticker_sigma_normal_mm == 0.05
    params = asdict(panel._rg_params())
    for key in ("sticker_sigma_normal_mm", "sticker_sigma_tangent_mm", "hold_sticker_normal", "hold_sticker_tangent"):
        other = (not params[key]) if isinstance(params[key], bool) else params[key] + 0.5
        win.registration_doc = {"params": {**params, key: other}, "classes": {}, "created": ""}
        panel._rg_fill_summary()
        assert "settings changed since" in panel.rg_summary.text(), key
    vc = panel.rg_inputs["variance_components"]
    vc.setChecked(True)
    assert panel.rg_inputs["hold_sticker_normal"].isEnabled()
    vc.setChecked(False)  # holding means nothing without variance components
    assert not panel.rg_inputs["hold_sticker_normal"].isEnabled()
    assert not panel.rg_inputs["hold_sticker_tangent"].isEnabled()
    vc.setChecked(True)
    old = {k: v for k, v in params.items() if not k.startswith(("sticker_", "hold_sticker"))}
    win.registration_doc = {"params": {**old, "hold_sticker_sigma": True, "a_removed_setting": 1}, "classes": {}, "created": ""}
    panel._rg_fill_summary()  # keys an older transforms.json has, or lacks, do not count
    assert "settings changed since" not in panel.rg_summary.text()


def _cones_project(project, tmp_path):
    import shutil

    from cloudet.registration import MarkerSet, Observation, save_markers

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    sticker = Observation("c", "S001", (5, 5, 5.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.3,
                          face_xyz=(5, 5, 5), offset_n=500, offset_sigma_mm=0.002)
    save_markers(root, MarkerSet([Observation("a", "OLD", (0, 0, 0)), sticker], sigma_mm=0.03))
    return root, sticker


def test_entered_markers_go_into_the_table_and_export_writes_them_with_the_stickers(qapp, project, tmp_path,
                                                                                       monkeypatch):
    """Enter markers… puts the rows in the table (not yet in markers.json);
    Export markers… writes stickers and cones together; an error at Enter
    keeps the dialog open and changes nothing."""
    from cloudet.registration import Observation, load_markers

    root, sticker = _cones_project(project, tmp_path)
    before = (root / "registration" / "markers.json").read_text()
    win = _Harness(root)
    panel = win.scans_panel
    asked = []
    monkeypatch.setattr(panel, "_markers_confirm_manual", lambda e, w: asked.append((e, w)) or not e)
    assert not panel._markers_save_manual([Observation("zz", "T1", (0, 0, 0))])  # unknown scan
    assert asked[-1][0] and panel._mk_manual_pending is None

    cones = [Observation("a", "T1", (1, 2, 3)), Observation("b", "T1", (1, 2, 3))]

    def run(dlg):  # the user replaces the rows and presses OK
        dlg.table.setRowCount(0)
        dlg.append_observations(cones)
        dlg.save()
        return dlg.result()

    monkeypatch.setattr(panel, "_markers_run_dialog", run)
    panel._markers_edit_manual()
    assert (root / "registration" / "markers.json").read_text() == before          # not written yet
    _t, rows = _marker_table(win)
    assert {(r["Class"], r["Scan"], r["Name"]) for r in rows if r["Class"] == "cone"} == {("cone", "a", "T1"),
                                                                                        ("cone", "b", "T1")}
    assert "not exported" in panel.mk_summary.text()
    assert [o.marker for o in panel._ms_cone_observations("a")] == ["T1"]         # the 3D view shows them too
    panel._markers_refresh(reload_disk=True)                                      # Refresh keeps them
    assert panel._mk_manual_pending == cones

    seen = {}

    def confirm(dlg):
        seen["summary"] = dlg.findChild(QLabel).text()
        return QDialog.Accepted

    monkeypatch.setattr(panel, "_markers_run_dialog", confirm)
    panel._markers_export()
    assert "2 added" in seen["summary"] and "1 removed" in seen["summary"]       # T1 ×2 in, OLD out
    ms = load_markers(root)
    assert [o for o in ms.observations if o.kind != "sticker"] == cones
    assert [o.marker for o in ms.observations if o.kind == "sticker"] == []      # no circle in this project
    assert panel._mk_manual_pending is None and "not exported" not in panel.mk_summary.text()


def test_unexported_markers_are_not_lost_and_adjust_says_they_are_not_used(qapp, project, tmp_path, monkeypatch):
    from cloudet.registration import Observation

    root, _ = _cones_project(project, tmp_path)
    win = _Harness(root)
    panel = win.scans_panel
    monkeypatch.setattr(panel, "_markers_confirm_manual", lambda e, w: not e)
    assert panel._markers_save_manual([Observation("a", "OLD", (0, 0, 0)), Observation("b", "T9", (1, 1, 1))])
    answers = iter(["cancel", "discard"])
    monkeypatch.setattr(panel, "_markers_ask_unexported", lambda action: next(answers))
    assert not panel.confirm_close() and panel._mk_manual_pending is not None   # cancel: kept
    assert panel.confirm_close() and panel._mk_manual_pending is None           # discard
    assert panel._markers_save_manual([Observation("b", "T9", (1, 1, 1))])
    win.registration_panel.rg_inputs["min_blocks"].setValue(PARAMS.min_blocks)
    win.registration_panel._rg_adjust()
    assert any("not exported" in m for m in win.messages), win.messages[-3:]


def _dock_with_markers(project, tmp_path):
    """A copy of ``project``: cones T1 (scans a, b) and T2 (a, b unused) in
    markers.json, a sticker circle M0 in scan a's group 'face', and a saved
    adjustment with residuals for both."""
    import shutil

    from cloudet.registration.markers import MarkerSet, Observation, save_markers

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    save_markers(root, MarkerSet([
        Observation("a", "T1", (1.0, 2.0, 3.0), note="probe"),
        Observation("b", "T1", (1.5, 2.0, 3.0)),
        Observation("a", "T2", (5.0, 5.0, 5.0)),
        Observation("b", "T2", (6.0, 5.0, 5.0), use=False, note="not seated"),
    ], sigma_mm=0.03))
    (root / "registration" / "transforms.json").write_text(json.dumps({
        "version": 1, "transforms": {}, "params": {}, "classes": {}, "created": "",
        "observations": [{"scan": "b", "marker": "T1", "kind": "cone", "residual_mm": [0.0, 0.03, 0.04]}],
    }))
    win = _Harness(root)
    win.model.open_scan("a")
    circle = {"circle_index": 3, "name": "M0", "center": [10.0, 0.0, 0.0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "diameter_fixed": True, "normal_offset_mm": 0.3,
              "reasons": ["circular_feature", "uv_selection"], "support_plane_index": 0}
    fit = {"planes": [{"plane_index": 0, "normal": [0, 0, 1], "d": 0.0}], "circles": [circle]}
    win.model.add_group(np.arange(10), name="face", fit=fit)
    win.scans_panel._markers_refresh(reload_disk=True)
    return root, win


def _marker_table(win):
    t = win.scans_panel.mk_table
    cols = [t.horizontalHeaderItem(j).text() for j in range(t.columnCount())]
    return t, [{c: (t.item(i, j).text() if t.item(i, j) else "") for j, c in enumerate(cols)}
               for i in range(t.rowCount())]


def test_markers_dock_lists_hand_entered_markers_with_the_stickers(qapp, project, tmp_path):
    root, win = _dock_with_markers(project, tmp_path)
    t, rows = _marker_table(win)
    by = {(r["Class"], r["Scan"], r["Name"].split(" ")[0]): r for r in rows}
    assert {k[0] for k in by} == {"sticker", "cone"}
    t1 = by[("cone", "b", "T1")]
    assert (t1["Use"], t1["Scans"], t1["Note"], t1["x"]) == ("yes", "2", "", "1.50")
    assert t1["|res| µm"] == "50" and t1["res n µm"] == ""       # isotropic: 3-D only
    t2 = by[("cone", "b", "T2")]
    assert (t2["Use"], t2["Scans"], t2["Note"]) == ("no", "1", "not seated")
    assert t2["dot h µm"] == "" and t2["σ µm"] == ""            # sticker columns blank
    m0 = by[("sticker", "a", "M0")]   # no silver-dot point measured: no position shown
    assert (m0["x"], m0["y"], m0["z"]) == ("", "", "") and "marker point not measured" in m0["Status"]
    for j in range(t.columnCount()):  # a table to look at
        assert not (t.item(0, j).flags() & Qt.ItemIsEditable)

    combo = win.scans_panel.mk_class_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["All", "cone", "sticker"]
    combo.setCurrentText("cone")
    _t, rows = _marker_table(win)
    assert {r["Class"] for r in rows} == {"cone"} and len(rows) == 4
    combo.setCurrentText("sticker")
    _t, rows = _marker_table(win)
    assert {r["Class"] for r in rows} == {"sticker"}
    combo.setCurrentText("All")


def test_markers_summary_is_counts_only_and_warnings_open_on_demand(qapp, project, tmp_path):
    """The line above the table is short (counts); the warnings, which can
    list hundreds of circles, open from their button."""
    root, win = _dock_with_markers(project, tmp_path)
    sp = win.scans_panel
    rows, merged = sp._mk_rows
    assert merged.warnings  # M0 has no marker point: not exported, said
    text = sp.mk_summary.text()
    assert len(text) < 200 and "not exported" not in text
    assert "1 circle" in text and "4 cones" in text and f"{len(merged.warnings)} warning" in text
    assert sp.mk_warn_btn.isEnabled() and sp.mk_warn_btn.text() == f"Warnings ({len(merged.warnings)})…"
    seen = {}

    def run(dlg):
        seen["text"] = dlg.findChild(QPlainTextEdit).toPlainText()
        seen["read_only"] = dlg.findChild(QPlainTextEdit).isReadOnly()
        return 0

    sp._markers_run_dialog = run
    sp.mk_warn_btn.click()
    assert all(w in seen["text"] for w in merged.warnings) and seen["read_only"]


def test_export_confirmation_fits_the_screen_and_lists_everything(qapp, project, tmp_path):
    """The export asks with a short summary; the warnings and the stickers
    scroll below it (a message box with them all did not fit the screen)."""
    from cloudet.ui.long_message import LongMessage

    root, win = _dock_with_markers(project, tmp_path)
    sp = win.scans_panel
    win.model.save()
    _rows, merged = sp._markers_table()
    seen = {}

    def run(dlg):
        assert isinstance(dlg, LongMessage)
        seen["summary"] = dlg.findChild(QLabel).text()
        seen["details"] = dlg.findChild(QPlainTextEdit).toPlainText()
        return QDialog.Rejected  # cancelled: nothing written

    sp._markers_run_dialog = run
    before = (root / "registration" / "markers.json").read_text()
    sp._markers_export()
    assert len(seen["summary"]) < 300 and f"{len(merged.warnings)} warning" in seen["summary"]
    assert all(w in seen["details"] for w in merged.warnings)  # what changes the export: in full
    assert "M0" in seen["details"] and "not exported" in seen["details"]
    assert "Stickers (" not in seen["details"]                  # the table lists them
    assert (root / "registration" / "markers.json").read_text() == before


def test_export_confirmation_counts_what_the_table_says(qapp, project, tmp_path):
    """Circles with quality warnings are counted in the
    summary, not listed; with nothing that changes the export there are no
    details at all."""
    root, win = _dock_with_markers(project, tmp_path)
    sp = win.scans_panel
    win.model.save()
    seen = {}

    def run(dlg):
        seen["summary"] = dlg.findChild(QLabel).text()
        seen["details_shown"] = not dlg.findChild(QPlainTextEdit).isHidden()
        return QDialog.Rejected

    sp._markers_run_dialog = run
    from cloudet.registration.multiscan import StickerMerge

    real = sp._markers_table

    def quiet():  # the same circles, with nothing that asks: two notes only
        rows, merged = real()
        return rows, StickerMerge(merged.markers, merged.rows, [], merged.names,
                                  ["2 notes …", "1 circle(s) exported with warnings: …"])

    sp._markers_table = quiet
    sp._markers_export()
    assert "warning" not in seen["summary"] and not seen["details_shown"]


def test_double_clicking_a_marker_row_opens_what_it_comes_from(qapp, project, tmp_path):
    """A sticker: its scan opens and its circle is selected. A cone: Enter
    markers… opens with that row selected."""
    root, win = _dock_with_markers(project, tmp_path)
    t, rows = _marker_table(win)
    win.model.open_scan("b")
    i = next(k for k, r in enumerate(rows) if r["Class"] == "sticker")
    t.cellDoubleClicked.emit(i, 2)
    gid = next(g["id"] for g in win.groups if g["name"] == "face")
    assert win.open_scan == "a"
    assert (win.active_group_id, win._tree_focus, win._active_circle_index) == (gid, "circle", 3)

    seen = {}

    def run(dlg):
        o = dlg.observations()[dlg.table.currentRow()]
        seen["row"] = (o.scan, o.marker)
        return 0

    win.scans_panel._markers_run_dialog = run
    t, rows = _marker_table(win)
    i = next(k for k, r in enumerate(rows) if (r["Class"], r["Scan"], r["Name"]) == ("cone", "b", "T2"))
    t.cellDoubleClicked.emit(i, 0)
    assert seen["row"] == ("b", "T2")


def test_markers_dock_measures_the_marker_points_of_the_open_scan(qapp, project, tmp_path):
    """Measure marker points: every circular feature of the open scan gets its
    silver-dot point (local face + h_dot) in one edit, saved with the scan;
    one that cannot be measured gets a record saying so (no marker point)."""
    import shutil

    from cloudet.registration.stickers import NO_DOT_WARNING, dot_warnings, marker_point

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    win = _Harness(root)
    win.model.open_scan("a")
    rng = np.random.default_rng(0)
    n0 = 8000  # not in the group: a lower face, denser than the group
    other = np.c_[rng.uniform(-30, 30, (n0, 2)), np.full(n0, -0.5)]
    face = np.c_[rng.uniform(-30, 30, (16000, 2)), np.full(16000, 0.25)]   # face 0.25 above the plane z=0
    face = face[np.hypot(face[:, 0], face[:, 1]) > 10.5]
    top = np.c_[rng.uniform(-7, 7, (800, 2)), np.full(800, 0.45)]        # silver dot 0.2 above the face
    th = rng.uniform(0, 2 * np.pi, 1500)                                   # the sticker's edge (Φ 20) on the face
    edge = np.c_[10.0 * np.cos(th), 10.0 * np.sin(th), np.full(1500, 0.25)]
    lone = np.array([[300.0, 0.0, 0.0]])
    win._set_cloud(np.vstack([other, face, top, edge, lone]))
    idx = np.arange(n0, len(win.full_points))

    def circ(i, x, **extra):
        return {"circle_index": i + 5, "name": f"M{i}", "center": [x, 0.0, 0.0], "normal": [0, 0, 1],
                "diameter_mm": 20.0, "diameter_fixed": True, "normal_offset_mm": 0.3,
                "reasons": ["circular_feature", "uv_selection"], "support_plane_index": 0, **extra}

    circles = [circ(0, 0.0), circ(1, 300.0),
               {**circ(2, 0.0), "reasons": ["circular_feature", "rim_detect"], "rim_refit": {"moved_mm": 0.1}},
               {**circ(3, 0.0), "reasons": []}]                          # not a marker: left alone
    fit = {"planes": [{"plane_index": 0, "normal": [0, 0, 1], "d": 0.0}], "circles": circles}
    gid = win.model.add_group(idx, name="face", fit=fit)
    before = win.model.doc("a")

    real_set, calls = win._set_entity, []

    def second_fails(*a, **k):  # all or nothing: a failure part way leaves every circle as it was
        calls.append(a)
        if len(calls) == 2:
            raise KeyError("boom")
        real_set(*a, **k)

    win._set_entity = second_fails
    with pytest.raises(KeyError):
        win.scans_panel._markers_measure_points()
    assert len(calls) == 2 and win.model.doc("a") is before
    win._set_entity = real_set

    win.scans_panel._markers_measure_points()
    got = {c["circle_index"] - 5: c for c in win.model.group(gid).entities("circle")}
    for k in (0, 2):  # a rim fit by hand and one started at Detect's centre alike
        assert got[k]["dot"]["face_xyz"][2] == pytest.approx(0.25, abs=0.01)
        assert got[k]["dot"]["height_mm"] == pytest.approx(0.2, abs=0.01)
        assert marker_point(dict(got[k]))[2] == pytest.approx(0.45, abs=0.01)
    # a rim fit made before gets the finish every rim fit ends with (narrow band), recorded
    # (recorded when it moved it; this synthetic one was already where the finish puts it)
    assert not (got[0].get("rim_finish") or {}).get("failed") and "uv_selection" in got[0]["reasons"]
    assert (got[0].get("rim_finish") or {"moved_mm": 0.0})["moved_mm"] < 1.0
    # Detect's rim fit gets the same finish; what its start moved stays recorded
    assert "rim_detect" in got[2]["reasons"] and got[2]["rim_refit"] == {"moved_mm": 0.1}
    assert got[2]["name"] == "M2" and got[2]["circle_index"] == circles[2]["circle_index"]
    assert got[1]["dot"]["face_xyz"] is None and marker_point(dict(got[1])) is None
    assert "rim_check" in got[0] and "rim_check" in got[2]               # rim fits, both
    assert got[0]["feature_quality"]["mismatch"] == got[0]["rim_check"]["detect"]["mismatch"]
    assert dot_warnings(dict(got[1])) and "dot" not in got[3]
    assert "measured 3" in win.messages[-1] and "face/M1" in win.messages[-1]
    assert win.model.is_dirty("a")

    calls.clear()
    win._set_entity = lambda *a, **k: calls.append(a) or real_set(*a, **k)
    win.scans_panel._markers_measure_points()               # the same points: no edit at all
    assert calls == [] and list(win.model.group(gid).entities("circle")) == list(got.values())
    assert "0 changed" in win.messages[-1]
    win._set_entity = real_set

    # a failure an earlier finish recorded is not this result's: cleared when the finish now holds
    from cloudet.project.model import thaw

    fit = thaw(win.model.group(gid).fit)
    k = next(i for i, c in enumerate(fit["circles"]) if c["circle_index"] == 5)
    fit["circles"][k]["rim_finish"] = {"failed": "the narrow-band rim fit moved 1.02 mm", "moved_mm": 1.02}
    win.model.update_group(gid, fit=fit)
    win.scans_panel._markers_measure_points()
    again = next(c for c in win.model.group(gid).entities("circle") if c["circle_index"] == 5)
    assert again.get("rim_finish") is None and again["center"] == got[0]["center"]


# ---------------------------------------------------------------- photogrammetry in the Registration dock


def _photo_dock(tmp_path):
    """The photogrammetry network project, its points as a CSV in metres
    (not yet imported), and the dock on it."""
    import test_registration_photogrammetry as tp

    from cloudet.registration.photogrammetry import load_photogrammetry, photogrammetry_path

    root, truth = tp._project(tmp_path / "photo")
    points = load_photogrammetry(root).points
    photogrammetry_path(root).unlink()
    csv = tmp_path / "photo.csv"
    csv.write_text("name,x,y,z\n" + "".join(f"{q.name},{q.xyz[0] / 1000},{q.xyz[1] / 1000},{q.xyz[2] / 1000}\n"
                                             for q in points))
    return root, truth, _Harness(root), csv


def test_registration_dock_imports_matches_and_adjusts_with_photogrammetry(qapp, tmp_path):
    from cloudet.registration.photogrammetry import load_matches, load_photogrammetry

    root, truth, win, csv = _photo_dock(tmp_path)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel.rg_inputs["variance_components"].setChecked(False)
    panel._rg_photo_import(csv)
    pts = load_photogrammetry(root)
    assert pts.sigma_mm is None  # the settings' Photo σ applies to points without one
    assert len(pts.points) == 30 and pts.points[0].xyz[0] == pytest.approx(
        float(csv.read_text().splitlines()[1].split(",")[1]) * 1000)
    panel._rg_adjust()                      # the stickers' registration first
    panel._rg_photo_match()
    assert {p.photo: p.marker for p in load_matches(root).pairs} == truth
    assert "30 matched" in panel.rg_photo_summary.text()
    t = panel.rg_photo_tree                 # one row per sticker, its photogrammetry point on it
    assert t.topLevelItemCount() == 30
    assert "30 matched" in panel.rg_tabs.tabText(2)
    panel._rg_adjust()
    assert win.registration_doc.get("photogrammetry") is not None
    assert all(t.headerItem().toolTip(j) for j in range(t.columnCount()))  # every header says what it holds
    assert t.headerItem().text(SC["Photogrammetry point"]) == "Photo point"  # short; its tooltip names it
    assert t.headerItem().toolTip(SC["Photogrammetry point"]).startswith("Photogrammetry point: ")
    top = t.topLevelItem(0)
    row = {c: top.text(j) for c, j in SC.items()}
    assert row["Photogrammetry residual normal µm"] != "" and row["State"] == "auto"
    n, tg = float(row["Photogrammetry residual normal µm"]), float(row["Photogrammetry residual in face µm"])
    assert float(row["|Residual| µm"]) == pytest.approx(np.hypot(n, tg), abs=1.0)
    assert float(top.child(0).text(SC["|Residual| µm"])) >= 0
    assert row["Judgement"] in ("ok (quick)", "suspect (quick)", "strongly suspect (quick)")  # Adjust's update formula
    panel._rg_check(wait=True)              # the exact test, in the background
    qapp.processEvents()
    assert panel._rg_worker is None and panel._rg_loo is not None and panel.rg_check_btn.text() == "Check ✓"
    assert any("checked (each observation left out" in m for m in win.messages)
    top = t.topLevelItem(0)
    assert top.text(SC["Judgement"]) in ("ok", "suspect", "strongly suspect") and "Adjusted again without it" in top.toolTip(SC["Judgement"])
    assert "Leave-one-out (exact" in panel.rg_photo_summary.text()
    assert top.childCount() == 1 and top.child(0).text(SC["Seen by"]) in ("a", "b", "c")  # its scan's observation
    assert "scale" in panel.rg_photo_summary.text() and "Leave-one-out" in panel.rg_photo_summary.text()

    photo = top.text(SC["Photogrammetry point"])
    t.itemDoubleClicked.emit(top, 0)        # exclude it
    assert next(p for p in load_matches(root).pairs if p.photo == photo).excluded
    panel._rg_adjust()
    assert photo not in {d["name"] for d in win.registration_doc["photogrammetry"]["points"]}
    # the Check was the earlier adjustment's: shown, but marked old (v2.3 E), in the column and the summaries
    assert panel._rg_loo["stale"] and panel.rg_check_btn.text() == "Check (old)"
    assert "Check: OLD" in panel.rg_summary.text() and "OLD Check" in panel.rg_photo_summary.text()
    other = next(t.topLevelItem(k) for k in range(t.topLevelItemCount())
                 if t.topLevelItem(k).text(SC["State"]) == "auto")
    assert other.text(SC["Judgement"]).endswith(" (old)") and other.toolTip(SC["Judgement"]).startswith("OLD")
    assert other.font(SC["Judgement"]).italic()
    panel._rg_restore()                     # the checked adjustment back: its own Check again
    assert panel._rg_check_state() == "exact" and panel.rg_check_btn.text() == "Check ✓"
    assert "Check: done for this adjustment" in panel.rg_summary.text()
    panel._rg_restore()
    assert panel._rg_check_state() == "old"
    item = next(t.topLevelItem(k) for k in range(t.topLevelItemCount()) if t.topLevelItem(k).text(SC["Photogrammetry point"]) == photo)
    assert item.text(SC["State"]) == "excluded" and item.text(SC["Judgement"]) == ""
    t.itemDoubleClicked.emit(item, 0)       # and back
    assert not next(p for p in load_matches(root).pairs if p.photo == photo).excluded


def test_registration_dock_import_shows_what_the_cli_prints(qapp, tmp_path, capsys):
    """Import CSV… and `cloudet photogrammetry import` read through the same function and
    describe the points alike: count, own sigmas, and two names on one point."""
    from cloudet.cli import main
    from cloudet.registration.photogrammetry import load_photogrammetry

    root, _truth, win, csv = _photo_dock(tmp_path)
    rows = csv.read_text().splitlines()[1:]
    q = rows[0].split(",")
    dup = ["DUP", q[1], q[2], str(float(q[3]) + 0.0003)]     # 0.3 mm from the first point (m)
    text = "Point Label,X (m),Y (m),Z (m),Sigma X,Sigma Y,Sigma Z\n"
    text += "".join(r + (",0.1,0.1,0.2" if k % 2 else "") + "\n" for k, r in enumerate(rows)) + ",".join(dup) + "\n"
    real = tmp_path / "photo_points.csv"
    real.write_text(text)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel.rg_inputs["photogrammetry_sigma_mm"].setValue(0.2)
    panel._rg_photo_import(real)
    assert len(load_photogrammetry(root).points) == 31
    summary = panel.rg_photo_summary.text()
    assert "31 points, 15 with their own sigma; 16 take the default sigma (0.2 mm)." in summary
    assert f"⚠ {q[0]} and DUP are 0.30 mm apart" in summary
    assert "1 warning(s)" in win.messages[-1] and "31 points (m)" in win.messages[-1]

    capsys.readouterr()
    assert main(["photogrammetry", str(root), "import", str(real), "--units", "m"]) == 0
    out = capsys.readouterr().out
    assert "read 31 points (m), 15 with their own sigma; 16 take the default sigma" in out
    assert f"  warning: {q[0]} and DUP are 0.30 mm apart" in out


def test_registration_dock_matches_from_three_pairs_given_by_hand(qapp, tmp_path):
    from cloudet.registration.photogrammetry import load_matches

    root, truth, win, csv = _photo_dock(tmp_path)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel.rg_inputs["variance_components"].setChecked(False)
    panel._rg_photo_import(csv)
    panel._rg_adjust()
    hand = [(m, p) for p, m in list(truth.items())[:3]]

    def run(dlg):
        for r, (m, p) in enumerate(hand):
            dlg.table.item(r, 0).setText(m)
            dlg.table.item(r, 1).setText(p)
        return QDialog.Accepted

    panel._rg_run_dialog = run
    panel._rg_photo_match_by_hand()
    res = load_matches(root)
    assert {p.photo: p.marker for p in res.pairs} == truth
    assert {(p.marker, p.photo) for p in res.pairs if p.fixed} == set(hand)
    t = panel.rg_photo_tree

    def row():
        return next(t.topLevelItem(k) for k in range(t.topLevelItemCount()) if t.topLevelItem(k).text(SC["Photogrammetry point"]) == hand[0][1])

    assert row().text(SC["State"]) == "by hand"
    t.itemDoubleClicked.emit(row(), 0)   # exclude a fixed pair ...
    t.itemDoubleClicked.emit(row(), 0)   # ... and use it again: still fixed
    p = next(q for q in load_matches(root).pairs if q.photo == hand[0][1])
    assert p.fixed and not p.excluded


def test_registration_dock_chooses_the_reference_sorts_and_shows_rows_in_3d(qapp, tmp_path):
    from cloudet.registration.photogrammetry import load_matches

    root, truth, win, csv = _photo_dock(tmp_path)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel.rg_inputs["variance_components"].setChecked(False)
    combo = panel.rg_inputs["reference"]
    assert [combo.itemData(i) for i in range(combo.count())] == ["", "a", "b", "c", "photogrammetry"]
    photo_i = combo.findData("photogrammetry")
    assert not combo.model().item(photo_i).isEnabled()           # no photogrammetry yet: not offered
    assert "Import CSV" in combo.model().item(photo_i).toolTip()
    panel._rg_photo_import(csv)
    panel._rg_adjust()
    panel._rg_photo_match()
    assert not combo.model().item(photo_i).isEnabled() and "scale" in combo.model().item(photo_i).toolTip()
    panel.rg_inputs["photogrammetry_fixed_scale"].setChecked(True)
    assert combo.model().item(photo_i).isEnabled()
    combo.setCurrentIndex(photo_i)
    assert load_settings(root).registration.reference == "photogrammetry"   # a setting, saved
    panel._rg_adjust()
    doc = load_registration(root)
    assert doc["reference"] == {"kind": "photogrammetry"}
    assert "(the photogrammetry frame)" in panel.rg_summary.text() and "√VF" in panel.rg_summary.text()
    st = panel.rg_scan_table
    assert not any("★" in st.item(i, 0).text() for i in range(st.rowCount()))
    assert "Reference: the photogrammetry frame" in panel.rg_scan_note.text()
    combo.setCurrentIndex(combo.findData("b"))
    panel._rg_adjust()
    assert {st.item(i, 0).data(Qt.UserRole): st.item(i, 0).text() for i in range(3)}["b"] == "b  ★"
    assert "Previous: " in panel.rg_restore_btn.toolTip() and "photogrammetry frame" in panel.rg_restore_btn.toolTip()

    # the tab names count; every column's header says what it holds; numbers sort as numbers
    assert panel.rg_tabs.tabText(0) == "Scans (3)" and panel.rg_tabs.tabText(1).startswith("Cones (")
    for w in (st, panel.rg_edge_table):
        assert all(w.horizontalHeaderItem(j).toolTip() for j in range(w.columnCount()))
    st.sortItems(4, Qt.DescendingOrder)  # rotation 1σ
    vals = [st.item(i, 4).data(Qt.UserRole + 1) for i in range(3)]
    assert vals == sorted(vals, key=lambda v: -1 if v is None else v, reverse=True)

    # rows → where they are: a scan, a sticker with its photogrammetry point joined, a cone; nothing → back
    panel.rg_tabs.setCurrentIndex(0)
    st.selectRow(0)
    assert win.review_panel.focus["fit"] == "scans" and win.review_panel.focus["scans"] == [st.item(0, 0).data(Qt.UserRole)]
    st.clearSelection()
    assert win.review_panel.focus is None
    panel.rg_tabs.setCurrentIndex(2)
    t = panel.rg_photo_tree
    top = t.topLevelItem(0)
    t.setCurrentItem(top)
    f = win.review_panel.focus
    assert [c for _p, c, _l in f["points"]] == ["#ea580c", "#c026d3"] and len(f["lines"]) == 1
    assert f["scans"] == [top.child(0).text(SC["Seen by"])]
    gap = np.linalg.norm(f["lines"][0][0] - f["lines"][0][1])
    assert gap < 1.0  # the sticker and its point, a fraction of a mm apart
    t.setCurrentItem(top.child(0))
    assert win.review_panel.focus["scans"] == [top.child(0).text(SC["Seen by"])]
    panel.rg_tabs.setCurrentIndex(1)  # another tab: the view given back
    assert win.review_panel.focus is None
    ct = panel.rg_cone_tree
    ct.setCurrentItem(ct.topLevelItem(0))
    f = win.review_panel.focus
    assert len(f["points"]) == 1 and set(f["scans"]) == {"a", "b", "c"} and f["fit"] == "points"


def test_the_dock_tables_choose_their_columns_and_fit_the_names_of_opened_rows(qapp, tmp_path):
    """v2.3 (1240 px): a header's context menu hides or shows each column but the first; a tree's first
    column fits the scans' names under their markers, opened or not; edges by their (full) names."""
    from cloudet.ui.registration_panel import EC, column_menu

    root, _truth, win, csv = _photo_dock(tmp_path)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel._rg_photo_import(csv)
    panel._rg_adjust()
    panel._rg_photo_match()
    panel._rg_adjust()
    t = panel.rg_photo_tree
    assert t.header().contextMenuPolicy() == Qt.CustomContextMenu
    menu = column_menu(t)
    acts = {a.text(): a for a in menu.actions()}
    assert "Sticker" not in acts and acts["Seen by"].isChecked() and len(acts) == t.columnCount() - 1
    acts["Seen by"].setChecked(False)
    assert t.header().isSectionHidden(SC["Seen by"])
    assert not column_menu(t).actions()[SC["Seen by"] - 1].isChecked()
    acts["Seen by"].setChecked(True)
    assert not t.header().isSectionHidden(SC["Seen by"])
    fm = t.fontMetrics()
    child = max((t.topLevelItem(k).child(j).text(0) for k in range(t.topLevelItemCount())
                 for j in range(t.topLevelItem(k).childCount())), key=fm.horizontalAdvance)
    assert t.header().sectionSize(0) >= fm.horizontalAdvance(child) + 2 * t.indentation()
    assert t.header().sectionSize(0) < 150
    et = panel.rg_edge_table
    assert [et.horizontalHeaderItem(i).text() for i in range(5)] == ["Source", "Target", "Judgement", "Test χ²", "Used"]
    assert EC["Source scan"] == 0 and et.horizontalHeader().contextMenuPolicy() == Qt.CustomContextMenu


def test_points_matched_to_no_sticker_stay_last_whatever_the_sorting(qapp, tmp_path):
    from cloudet.registration.photogrammetry import PhotoPoint, load_photogrammetry, save_photogrammetry

    root, truth, win, csv = _photo_dock(tmp_path)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel.rg_inputs["variance_components"].setChecked(False)
    panel._rg_photo_import(csv)
    panel._rg_adjust()
    panel._rg_photo_match()
    pts = load_photogrammetry(root)
    far = PhotoPoint("ZZ_FAR", tuple(np.asarray(pts.points[0].xyz) + [0, 0, 50.0]))
    from dataclasses import replace

    save_photogrammetry(root, replace(pts, points=[*pts.points, far]))
    panel.reload_registration()
    t = panel.rg_photo_tree
    for col in (SC["Sticker"], SC["Distance at match µm"], SC["Judgement"]):
        for order in (Qt.AscendingOrder, Qt.DescendingOrder):
            t.sortItems(col, order)
            last = t.topLevelItem(t.topLevelItemCount() - 1)
            assert last.text(0) == "Unmatched" and last.text(SC["Photogrammetry point"]) == "1 point", (col, order)
    ch = last.child(0)
    assert ch.text(SC["Photogrammetry point"]) == "ZZ_FAR" and ch.text(SC["Sticker"]) == truth[pts.points[0].name]
    assert 49_000 < float(ch.text(SC["Distance at match µm"])) < 51_000  # µm to the nearest sticker


def test_a_check_ending_inside_a_pump_waits_and_one_of_a_closed_project_is_dropped(qapp, tmp_path):
    import time

    root, _truth, win, csv = _photo_dock(tmp_path)
    panel = win.registration_panel
    panel.rg_inputs["photogrammetry_units"].setCurrentText("m")
    panel.rg_inputs["variance_components"].setChecked(False)
    panel._rg_photo_import(csv)
    panel._rg_adjust()
    # ends while another action pumps: handled once it is over
    panel._rg_check(wait=True)
    win.pumping += 1
    qapp.processEvents()
    assert panel._rg_worker is not None and panel._rg_loo is None
    win.pumping -= 1
    t_end = time.time() + 5
    while panel._rg_worker is not None and time.time() < t_end:
        qapp.processEvents()
        time.sleep(0.02)
    assert panel._rg_worker is None and panel._rg_loo is not None
    # ends after another project was opened: dropped there (saved in its own)
    other, _t, _w, _c = _photo_dock(tmp_path / "other")
    panel._rg_adjust()
    panel._rg_check(wait=True)
    win.scans_panel.ms_setup(other)
    qapp.processEvents()
    assert panel._rg_worker is None and panel._rg_loo is None
    assert any("closed meanwhile" in m for m in win.messages)


def test_the_window_says_when_the_registration_and_the_project_change(qapp, project):
    """Panels hear of a new adjustment and of another project through win.signals, not by calling each
    other: an Adjust re-reads the registration (registration_changed) and the scans' list follows it."""
    root, _ = project
    save_settings(root, CloudetSettings(registration=PARAMS))
    win = _Harness(root)
    heard = []
    win.signals.registration_changed.connect(lambda: heard.append("registration"))
    win.signals.project_changed.connect(lambda: heard.append("project"))
    followed = []
    real = win.scans_panel.ms_on_transforms_changed
    win.scans_panel.ms_on_transforms_changed = lambda: (followed.append(1), real())
    win.signals.registration_changed.disconnect()  # reconnect: the stand-in above, then the spy
    win.signals.registration_changed.connect(win.scans_panel.ms_on_transforms_changed)
    win.signals.registration_changed.connect(lambda: heard.append("registration"))
    win.registration_panel._rg_adjust()
    assert heard.count("registration") >= 1 and followed
    win.scans_panel.ms_setup(root)
    assert "project" in heard



def test_an_error_in_a_listener_reaches_the_action_that_changed_the_state(qapp, project):
    """A panel that fails while following a change (here: the registration re-read) must not let the
    action report success: every listener still runs, then the error is raised in the notifier, where
    guard reports it (the review of stage 3)."""
    root, _ = project
    save_settings(root, CloudetSettings(registration=PARAMS))
    win = _Harness(root)
    ran = []

    def failing():
        raise OSError("the volume went away")

    win.signals.listen(win.signals.registration_changed, failing)
    win.signals.listen(win.signals.registration_changed, lambda: ran.append("after"))
    with pytest.raises(OSError, match="volume went away"):
        win.registration_panel._rg_adjust()
    assert ran == ["after"]  # the listeners after it still ran


def test_the_dock_marks_an_overlap_left_out_with_its_reason_and_asks_why_before_leaving_one_out(qapp, project, tmp_path):
    from cloudet.registration.edge_exclusions import load_edge_exclusions
    from cloudet.ui.errors import UserError

    root = _unadjusted(_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=PARAMS))
    win = _Harness(root)
    panel = win.registration_panel
    et = panel.rg_edge_table

    def row_of(pair):
        return next(i for i in range(et.rowCount()) if frozenset(et.item(i, 0).data(Qt.UserRole)) == frozenset(pair))

    with pytest.raises(UserError, match="select an overlap"):
        panel._rg_edge_exclude_selected()
    et.selectRow(row_of("ab"))
    panel._rg_run_dialog = lambda dlg: QDialog.Rejected  # cancelled: nothing recorded
    panel._rg_edge_exclude_selected()
    assert load_edge_exclusions(root) == []

    def answer(text):
        def run(dlg):
            dlg.setTextValue(text)
            return QDialog.Accepted
        return run

    panel._rg_run_dialog = answer("   ")  # no reason: refused
    with pytest.raises(UserError, match="say why"):
        panel._rg_edge_exclude_selected()
    assert load_edge_exclusions(root) == []
    panel._rg_run_dialog = answer("flat targets only")
    panel._rg_edge_exclude_selected()
    assert [(e.scans, e.reason) for e in load_edge_exclusions(root)] == [(("a", "b"), "flat targets only")]
    i = row_of("ab")
    assert et.item(i, EC["Used"]).text() == "excluded" and et.item(i, EC["Used"]).font().italic()
    assert et.item(i, EC["Note"]).text().endswith(": flat targets only")
    assert "1 left out by a decision" in panel.rg_edge_summary.text() and "2 used" in panel.rg_edge_summary.text()
    panel._rg_adjust()
    assert load_registration(root)["excluded_edges"][0]["reason"] == "flat targets only"
    panel.reload_registration()  # read again from the project: still marked
    assert et.item(row_of("ab"), EC["Used"]).text() == "excluded"
    et.selectRow(row_of("ab"))
    panel._rg_edge_include_selected()
    # used again by the record; the adjustment in use still left it out: marked until Adjust
    assert load_edge_exclusions(root) == [] and et.item(row_of("ab"), EC["Used"]).text() == "yes *"



def test_the_dock_says_where_the_adjustment_in_use_left_an_overlap_out_or_used_one_the_record_leaves_out(
        qapp, project, tmp_path):
    from cloudet.registration.edge_exclusions import add_edge_exclusion, temporary_exclusions

    root = _unadjusted(_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=PARAMS))
    adjust_project(root, PARAMS, exclude_edges=temporary_exclusions([("b", "c")]))  # cloudet register --exclude-edge
    win = _Harness(root)
    panel = win.registration_panel
    et = panel.rg_edge_table

    def row(pair):
        i = next(i for i in range(et.rowCount()) if frozenset(et.item(i, 0).data(Qt.UserRole)) == frozenset(pair))
        return et.item(i, EC["Used"]).text(), et.item(i, EC["Note"]).text()

    used, note = row("bc")
    assert used == "yes *" and "the adjustment in use left it out (excluded: left out for this run only" in note
    assert row("ab") == ("yes", "")
    assert "1 not as the adjustment in use has them" in panel.rg_edge_summary.text()
    panel.rg_edge_exclude(("a", "b"), "flat")  # recorded, not adjusted yet
    used, note = row("ab")
    assert used == "excluded *" and "the adjustment in use used it (press Adjust)" in note
    panel._rg_adjust()
    assert row("ab")[0] == "excluded" and row("bc") == ("yes", "")
