from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.settings import RegistrationParams, load_settings, save_settings
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.register.overlaps import estimate_overlap, voxel_downsample
from cloudet.core.se3 import apply, make_transform, so3_exp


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
    assert read_project_json(tmp_path / "settings.json")["registration"]["icp_shared_sigma_mm"] == 0.02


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
    saved = read_project_json(path)["registration"]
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

from cloudet.register import overlaps as edges_mod  # noqa: E402
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.register.overlaps import compute_edges, load_edges
from cloudet.data.registration_files import load_transforms, transforms_path
from support import read_project_json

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

    res = adjust_project(root, PARAMS)
    assert all(ok for ok, _ in res.edge_status.values())
    probe = np.array([[2100.0, -400.0, 1100.0], [2450.0, -50.0, 1300.0]])
    for sid, T in res.adjustment.transforms.items():
        err = np.linalg.norm(apply(T, probe) - apply(TRUE[sid], probe), axis=1)
        assert err.max() < 0.02, sid

    saved = load_transforms(root)
    for sid in TRUE:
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
    doc = read_project_json(index)
    for sid, fp in doc["scans"].items():
        ply = (copy / "ply" / f"{sid}.ply").resolve()
        doc["scans"][sid] = {"cloud": str(ply), "size": ply.stat().st_size, "mtime_ns": ply.stat().st_mtime_ns}
    index.write_text(json.dumps(doc))
    from cloudet.register.overlap_cache import edge_freshness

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
        adjust_project(root, replace(PARAMS, min_blocks=10**6), save=False)

    no_delta = adjust_project(root, replace(PARAMS, icp_shared_sigma_mm=0.0, variance_components=False), save=False)
    with_delta = adjust_project(root, replace(PARAMS, icp_shared_sigma_mm=0.2, variance_components=False), save=False)
    assert with_delta.adjustment.scans["b"].rotation_std_max_rad > no_delta.adjustment.scans["b"].rotation_std_max_rad


def test_cli_adjusts_with_cached_edges(project, capsys):
    from dataclasses import replace

    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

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
    from cloudet.data.settings import CloudetSettings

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
    from cloudet.register.overlap_cache import edge_freshness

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
    from cloudet.data.settings import CloudetSettings

    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    save_settings(root, CloudetSettings(registration=PARAMS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    capsys.readouterr()
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    out = capsys.readouterr()
    assert "nothing was computed" in out.out and "transforms.json" in out.out
    exported = json.loads((tmp_path / "r.json").read_bytes())
    assert exported["format"] == "cloudet.export.registration_report"
    assert "transforms_created" in exported["body"]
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

    from cloudet.data.markers import MarkerSet, Observation, save_markers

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
    res = adjust_project(root, p, save=False)
    got = {(o.scan, o.marker): (o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations}
    assert set(got.values()) == {(0.12, 0.33)}


def test_sticker_sigmas_written_by_an_older_export_do_not_override_the_settings(project, tmp_path):
    """An earlier export wrote the then-settings (0.03 / 0.3) into every
    sticker; stickers come only from the export, so the settings are the one
    source of their noise: those values are dropped on reading."""
    from dataclasses import replace

    from cloudet.data.markers import load_markers

    root = _with_stickers(project, tmp_path)
    path = root / "registration" / "markers.json"
    doc = read_project_json(path)
    for o in doc["observations"]:
        o["sigma_n_mm"], o["sigma_t_mm"] = 0.03, 0.3
    path.write_text(json.dumps(doc))
    assert all(o.sigma_n_mm is None for o in load_markers(root).observations)
    p = replace(PARAMS, variance_components=False)
    res = adjust_project(root, p, save=False)
    assert {(o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations} == {(0.10, 0.21)}


@pytest.mark.parametrize("hold_n, hold_t", [(False, False), (True, False), (False, True), (True, True)])
def test_each_part_of_the_sticker_noise_is_held_or_estimated(project, tmp_path, hold_n, hold_t):
    from dataclasses import replace

    root = _with_stickers(project, tmp_path)
    p = replace(PARAMS, hold_sticker_normal=hold_n, hold_sticker_tangent=hold_t)
    cls = adjust_project(root, p, save=False).adjustment.classes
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
    from cloudet.data.settings import CloudetSettings

    root = _with_stickers(project, tmp_path)
    save_settings(root, CloudetSettings(registration=PARAMS))
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-normal"]) == 0
    doc = read_project_json(transforms_path(root))
    assert doc["params"]["hold_sticker_normal"] is True and doc["params"]["hold_sticker_tangent"] is False
    assert doc["classes"]["markers:sticker:normal"]["weight_scale"] == 1.0
    assert doc["classes"]["markers:sticker:tangent"]["weight_scale"] != 1.0
    assert load_settings(root).registration == PARAMS  # the flag is for this run, not saved
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-tangent", "--sticker-sigma-tangent", "0.4"]) == 0
    doc = read_project_json(transforms_path(root))
    assert doc["params"]["sticker_sigma_tangent_mm"] == 0.4
    assert doc["classes"]["markers:sticker:tangent"]["weight_scale"] == 1.0
    capsys.readouterr()
    from dataclasses import replace

    save_settings(root, CloudetSettings(registration=replace(PARAMS, variance_components=False)))
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-normal"]) == 0
    assert "variance components are off" in capsys.readouterr().err


def test_transforms_json_has_the_normal_and_tangent_residuals(project, tmp_path):
    root = _with_stickers(project, tmp_path)
    res = adjust_project(root, PARAMS)
    doc = read_project_json(transforms_path(root))
    o = next(o for o in res.adjustment.observations if (o.scan, o.marker) == ("b", "S003"))
    d = next(d for d in doc["observations"] if (d["scan"], d["marker"]) == ("b", "S003"))
    assert d["residual_normal_mm"] == pytest.approx(o.residual_normal_mm, abs=1e-5)
    assert d["residual_tangent_mm"] == pytest.approx(o.residual_tangent_mm, abs=1e-5)
    assert (d["sigma_normal_mm"], d["sigma_tangent_mm"]) == (0.10, 0.21)
    assert d["normalized"] == pytest.approx(o.normalized, abs=1e-3)


def test_a_comparison_adjustment_is_saved_under_its_own_name(project, tmp_path):
    from cloudet.data.registration_files import load_registration
    from cloudet.register.registration_serialization import save_registration

    root = _with_stickers(project, tmp_path)
    main_res = adjust_project(root, PARAMS)
    other = adjust_project(root, PARAMS, save=False)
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

    from cloudet.data.markers import load_markers, save_markers

    ms = load_markers(root)
    save_markers(root, replace(ms, observations=[o for o in ms.observations if keep(o)]))


def test_kinds_of_observation_left_out_are_not_used_nor_reported(project, tmp_path):
    from dataclasses import replace

    root = _with_stickers(project, tmp_path)
    no_edges = adjust_project(root, replace(PARAMS, use_edges=False), save=False)
    assert set(no_edges.adjustment.classes) == {"markers:sticker:normal", "markers:sticker:tangent"}
    assert no_edges.adjustment.edges == []
    assert {why for _, why in no_edges.edge_status.values()} == {"edges not used"}
    no_stickers = adjust_project(root, replace(PARAMS, use_stickers=False), save=False)
    assert set(no_stickers.adjustment.classes) == {"edges"} and no_stickers.adjustment.observations == []
    both = adjust_project(root, PARAMS)
    assert set(both.adjustment.classes) == {"markers:sticker:normal", "markers:sticker:tangent", "edges"}
    doc = load_registration(root)
    assert doc["used_observations"] == {"cones": True, "stickers": True, "edges": True, "photogrammetry": True}
    assert doc["excluded_scans"] == []


def test_scans_the_kinds_used_leave_undetermined_are_named_and_can_be_left_out(project, tmp_path):
    from dataclasses import replace

    from cloudet.register.adjustment_types import UndeterminedScans

    root = _unadjusted(_with_stickers(project, tmp_path))
    _stickers_of(root, lambda o: o.scan != "c")  # c is linked by its edges only
    p = replace(PARAMS, use_edges=False)
    with pytest.raises(UndeterminedScans) as e:
        adjust_project(root, p)
    assert e.value.scans == ("c",)
    assert not transforms_path(root).exists()  # nothing written
    res = adjust_project(root, p, exclude=["c"])
    assert res.excluded == ("c",) and set(res.adjustment.transforms) == {"a", "b"}
    doc = load_registration(root)
    assert doc["excluded_scans"] == ["c"] and set(doc["transforms"]) == {"a", "b"}
    assert doc["used_observations"]["edges"] is False
    with_edges = adjust_project(root, PARAMS, exclude=["c"], save=False)
    assert {p: why for p, (ok, why) in with_edges.edge_status.items() if "c" in p} == {
        ("a", "c"): "scan left out", ("b", "c"): "scan left out"}
    with pytest.raises(ValueError, match="fixed"):
        adjust_project(root, PARAMS, exclude=["a"], save=False)


def _unadjusted(root):
    """``root`` without the adjustment the module's earlier tests saved in the shared project."""
    import shutil

    reg = root / "registration"
    for f in list(reg.glob("transforms*.json")) + list(reg.glob("covariance*.npz")):
        f.unlink()
    shutil.rmtree(reg / "previous", ignore_errors=True)
    return root


def _ids(root):
    from cloudet.data.files import file_digest
    from cloudet.data.formats import COMPLETE, TRANSFORMS, load_payload

    current = load_registration(root) or {}
    previous = root / "registration" / "previous"
    if not (previous / "transforms.json").is_file():
        return current.get("adjustment_id"), None
    files = load_payload(previous / "complete.json", COMPLETE)["files"]
    assert files and all(file_digest(previous / name) == digest for name, digest in files.items())
    saved = load_payload(previous / "transforms.json", TRANSFORMS)
    return current.get("adjustment_id"), saved["adjustment_id"]


def test_adjust_keeps_the_one_before_and_restore_swaps_them(project, tmp_path):
    from dataclasses import replace

    from cloudet.register.results import previous_dir, restore_previous

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS)
    first, prev = _ids(root)
    assert prev is None
    adjust_project(root, replace(PARAMS, use_edges=False))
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

    from cloudet.register import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS)
    first, _ = _ids(root)
    reg = root / "registration"
    # 1. cut after the new covariance was written, before transforms.json: the one in use is put back whole
    other = adjust_project(root, replace(PARAMS, use_edges=False), save=False)
    assert r._stage_current(root)
    np.savez(reg / "covariance.npz", covariance=np.zeros((1, 1)), adjustment_id=np.array("mixed"))
    r.recover_previous(root)
    with np.load(reg / "covariance.npz") as z:
        assert str(z["adjustment_id"]) == first
    assert not (reg / "previous.new").exists() and _ids(root) == (first, None)
    # 2. cut after the new one was written, before previous.new/ replaced previous/: finished
    assert r._stage_current(root)
    r.save_registration(root, other)
    second, _ = _ids(root)
    r.recover_previous(root)
    assert _ids(root) == (second, first)
    # 3. cut between the two renames of the commit: previous.old/ is put back
    os.rename(reg / "previous", reg / "previous.old")
    r.recover_previous(root)
    assert _ids(root) == (second, first)
    # 4. staging cut short (no complete.json): dropped, nothing else touched
    (reg / "previous.new").mkdir()
    shutil.copyfile(reg / "transforms.json", reg / "previous.new" / "transforms.json")
    r.recover_previous(root)
    assert not (reg / "previous.new").exists() and _ids(root) == (second, first)


def _set_ids(reg):
    """(transforms id, {covariance file: id}) of the set in ``reg``."""
    import json as _json

    t = read_project_json(reg / "transforms.json").get("adjustment_id")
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

        from cloudet.register import results as r

        self.n, self.at = 0, at
        for mod_name, names in (("os", ("rename",)), ("shutil", ("rmtree",))):
            real = getattr(r, mod_name)
            proxy = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
            for k in names:
                setattr(proxy, k, self._wrap(getattr(real, k)))
            monkeypatch.setattr(r, mod_name, proxy)

    def before_publish(self, _source, _destination):
        self._count()

    def _count(self):
        self.n += 1
        if self.n == self.at:
            raise OSError(f"cut at operation {self.at}")

    def _wrap(self, fn):
        def run(*a, **k):
            self._count()
            return fn(*a, **k)
        return run


@pytest.mark.parametrize("undo", [True, False])
@pytest.mark.parametrize("what", ["adjust", "restore"])
def test_every_cut_point_of_adjust_and_restore_leaves_whole_sets(project, tmp_path, monkeypatch, what, undo):
    """A failure (undone at once) or a crash (recovered later) at each file operation: the set in use and
    the previous one are each whole (one id across their files) and are the ones before or after."""
    import shutil
    from dataclasses import replace

    from cloudet.data.files import track_publications
    from cloudet.register import results as r

    base = _unadjusted(_with_stickers(project, tmp_path / "base"))
    adjust_project(base, PARAMS)
    a, _ = _ids(base)
    adjust_project(base, replace(PARAMS, use_edges=False))
    b, _ = _ids(base)

    def step(root):
        if what == "adjust":
            adjust_project(root, replace(PARAMS, use_stickers=False))
        else:
            r.restore_previous(root)

    probe = tmp_path / "probe"
    shutil.copytree(base, probe)
    with monkeypatch.context() as m:
        faults = _Faults(m)
        with track_publications(faults.before_publish):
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
            faults = _Faults(m, at)
            with track_publications(faults.before_publish), pytest.raises(OSError):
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

    from cloudet.register import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS)
    reg = root / "registration"
    doc = read_project_json(reg / "transforms.json")
    doc.pop("adjustment_id")
    (reg / "transforms.json").write_text(_json.dumps(doc))
    cov_before = (reg / "covariance.npz").read_bytes()
    t_before = (reg / "transforms.json").read_bytes()
    from cloudet.data import records

    real = records.write_json_atomic
    monkeypatch.setattr(records, "write_json_atomic",
                        lambda path, *a, **k: (_ for _ in ()).throw(OSError("cut")) if Path(path).name == "transforms.json"
                        else real(path, *a, **k))
    monkeypatch.setattr(r, "_undo", lambda root: None)  # a crash: nothing undone now
    with pytest.raises(OSError):
        adjust_project(root, PARAMS)
    monkeypatch.undo()
    assert (reg / "covariance.npz").read_bytes() != cov_before  # the mix the crash left
    r.recover_previous(root)
    assert (reg / "covariance.npz").read_bytes() == cov_before and (reg / "transforms.json").read_bytes() == t_before


def test_a_damaged_copy_is_never_installed(project, tmp_path):
    """A staged copy whose files do not match its record (a power cut on exFAT) is dropped, the set in use
    untouched; a damaged previous one is not restored."""
    from cloudet.register import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS)
    reg = root / "registration"
    t_before, cov_before = (reg / "transforms.json").read_bytes(), (reg / "covariance.npz").read_bytes()
    assert r._stage_current(root)
    (reg / "previous.new" / "transforms.json").write_bytes(b"")  # complete.json says otherwise
    r.recover_previous(root)
    assert not (reg / "previous.new").exists()
    assert (reg / "transforms.json").read_bytes() == t_before and (reg / "covariance.npz").read_bytes() == cov_before
    adjust_project(root, PARAMS)
    (reg / "previous" / "covariance.npz").write_bytes(b"PK")
    t_now = (reg / "transforms.json").read_bytes()
    with pytest.raises(ValueError, match="damaged"):
        r.restore_previous(root)
    assert (reg / "transforms.json").read_bytes() == t_now


def test_a_restored_adjustment_keeps_its_time(project, tmp_path):
    """The stale check compares transforms.json's time with the inputs': a restored one keeps its own."""
    import os
    from dataclasses import replace

    from cloudet.register import results as r

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS)
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    os.utime(root / "registration" / "transforms.json", ns=(t_first, t_first - 1_000_000_000))
    t_first = (root / "registration" / "transforms.json").stat().st_mtime_ns
    adjust_project(root, replace(PARAMS, use_edges=False))
    r.restore_previous(root)
    assert (root / "registration" / "transforms.json").stat().st_mtime_ns == t_first


def test_adjusting_again_without_an_edge_follows_the_adjustment_in_use(project, tmp_path):
    """estimate-delta's re-adjustment (an edge left out) uses what the adjustment in use used, not the
    settings of now: with the edges off there, dropping one changes nothing."""
    from dataclasses import replace

    from cloudet.register.surface_error import accepted_overlap_pairs, pose_without_overlap

    root = _unadjusted(_with_stickers(project, tmp_path))
    used = adjust_project(root, replace(PARAMS, use_edges=False)).adjustment
    assert accepted_overlap_pairs(root, PARAMS) == set()  # none used, though the settings of now accept them
    pose = pose_without_overlap(root, PARAMS, frozenset(("a", "b")))
    np.testing.assert_allclose(pose.covariance, used.covariance, rtol=1e-6, atol=1e-15)
    with_edges = adjust_project(root, PARAMS).adjustment
    assert accepted_overlap_pairs(root, PARAMS) == {frozenset(p) for p in (("a", "b"), ("a", "c"), ("b", "c"))}
    pose = pose_without_overlap(root, PARAMS, frozenset(("a", "b")))
    assert not np.allclose(pose.covariance, with_edges.covariance)



# ---------------------------------------------------------------- overlaps left out by a decision


def test_the_record_of_overlaps_left_out_is_read_back_and_refuses_what_it_cannot_keep(tmp_path):
    from cloudet.data.overlap_exclusions import (
        add_edge_exclusion,
        exclusions_path,
        load_edge_exclusions,
        parse_pair,
        remove_edge_exclusion,
        save_edge_exclusions,
        temporary_exclusions,
    )

    assert load_edge_exclusions(tmp_path) == []
    e = add_edge_exclusion(tmp_path, "scan_13", "scan_12", "no surface fixes the pose", date="2026-11-28")
    assert e.scans == ("scan_12", "scan_13")  # a pair has no direction
    doc = read_project_json(exclusions_path(tmp_path))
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
    from cloudet.data.settings import CloudetSettings
    from cloudet.data.overlap_exclusions import add_edge_exclusion, exclusions_path
    from cloudet.data.registration_files import edges_dir
    from cloudet.register.loo import leave_one_out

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
    again = adjust_project(root, PARAMS)
    assert again.edge_status[("a", "b")][0] is False
    assert read_project_json(exclusions_path(root))["excluded_edges"][0]["reason"] == "flat targets only"


def test_check_follows_the_overlaps_the_adjustment_in_use_left_out_not_the_record_of_now(project, tmp_path):
    from cloudet.data.overlap_exclusions import add_edge_exclusion, temporary_exclusions
    from cloudet.register.adjustment_inputs import edge_exclusions_in_use
    from cloudet.register.loo import leave_one_out

    root = _unadjusted(_with_stickers(project, tmp_path))
    once = adjust_project(root, PARAMS, exclude_edges=temporary_exclusions([("b", "c")]))  # this run only
    assert once.edge_status[("b", "c")] == (False, "excluded: left out for this run only (--exclude-edge)")
    assert [e.pair for e in edge_exclusions_in_use(root)] == [frozenset("bc")]
    add_edge_exclusion(root, "a", "c", "decided after the adjustment")
    loo = leave_one_out(root, PARAMS, kinds=("edges",))  # raises if it adjusted otherwise than the one in use
    assert "b/c" not in loo["edges"] and "a/c" in loo["edges"]  # a–c was used by it: tested


def test_cli_records_lists_and_removes_overlaps_left_out_and_leaves_one_out_for_a_run(project, tmp_path, capsys):
    from dataclasses import replace
    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    root = _unadjusted(_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=replace(PARAMS, variance_components=False)))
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
    from cloudet.data.input_versions import input_versions
    from cloudet.data.solutions import check_solution as check_run, record_solution as record_run
    from cloudet.data.overlap_exclusions import add_edge_exclusion, remove_edge_exclusion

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
    from cloudet.data.overlap_exclusions import (
        add_edge_exclusion,
        exclusions_path,
        load_edge_exclusions,
        remove_edge_exclusion,
    )

    exclusions_path(tmp_path).parent.mkdir(parents=True)
    exclusions_path(tmp_path).write_text(json.dumps({"version": 1, "owner": "survey team", "excluded_edges": [
        {"scans": ["a", "b"], "reason": "flat", "date": "2026-11-28", "by": "T.Y."}]}))
    add_edge_exclusion(tmp_path, "b", "c", "also flat", date="2026-11-29")
    remove_edge_exclusion(tmp_path, "a", "b")
    doc = read_project_json(exclusions_path(tmp_path))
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

    from cloudet.register.centres import _cones_edges
    from cloudet.data.overlap_exclusions import temporary_exclusions
    from cloudet.register.surface_error import pose_without_overlap
    from cloudet.data.markers import load_markers
    from cloudet.register.report import registration_report

    root = _unadjusted(_with_stickers(project, tmp_path))
    adjust_project(root, PARAMS, exclude_edges=temporary_exclusions([("b", "c")]))
    pose = pose_without_overlap(root, PARAMS, frozenset(("a", "b")))
    neither = adjust_project(root, PARAMS, save=False, exclude_edges=temporary_exclusions([("b", "c"), ("a", "b")]))
    np.testing.assert_allclose(pose.covariance, neither.adjustment.covariance, rtol=1e-6, atol=1e-15)

    adjust_mod = importlib.import_module("cloudet.register.adjust")  # the package re-exports the function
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
    from cloudet.register.adjustment_inputs import edge_exclusions_in_use

    root = _unadjusted(_with_stickers(project, tmp_path))
    assert edge_exclusions_in_use(root) is None  # no adjustment: the record applies
    transforms_path(root).parent.mkdir(parents=True, exist_ok=True)
    transforms_path(root).write_text("{ not json")
    with pytest.raises(ValueError):
        edge_exclusions_in_use(root)


def _cones_project(project, tmp_path):
    import shutil

    from cloudet.data.markers import MarkerSet, Observation, save_markers

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    sticker = Observation("c", "S001", (5, 5, 5.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.3,
                          face_xyz=(5, 5, 5), offset_n=500, offset_sigma_mm=0.002)
    save_markers(root, MarkerSet([Observation("a", "OLD", (0, 0, 0)), sticker], sigma_mm=0.03))
    return root, sticker


def test_compute_replaces_a_damaged_overlap(project, tmp_path):
    import shutil

    root = tmp_path / "project"
    shutil.copytree(project[0], root)
    folder = root / "registration" / "edges"
    cached = folder / "a__b.npz"
    cached.write_bytes(b"invalid")
    result = compute_edges(root, PARAMS)
    assert result.records[("a", "b")].result is not None
    assert load_edges(root).records[("a", "b")].result is not None


def test_switching_preserves_checks_from_older_projects(tmp_path):
    from cloudet.data.formats import CHECK, TRANSFORMS, store_payload
    from cloudet.data.registration_files import covariance_path
    from cloudet.register.loo import load_leave_one_out
    from cloudet.register.results import restore_previous, use_kept

    for name, identity in (("", "earlier"), ("kept", "later")):
        store_payload(transforms_path(tmp_path, name), TRANSFORMS,
                      {"adjustment_id": identity, "transforms": {}}, root=tmp_path)
        np.savez(covariance_path(tmp_path, name), adjustment_id=identity)
        suffix = f"_{name}" if name else ""
        path = tmp_path / "registration" / f"leave_one_out{suffix}.json"
        store_payload(path, CHECK,
                      {"version": 1, "adjustment_id": identity}, root=tmp_path)
    selected = use_kept(tmp_path, "kept")
    assert load_leave_one_out(tmp_path, selected)["adjustment_id"] == "later"
    restored = restore_previous(tmp_path)
    assert load_leave_one_out(tmp_path, restored)["adjustment_id"] == "earlier"
    assert (tmp_path / "registration" / "leave_one_out.json").is_file()
    assert (tmp_path / "registration" / "leave_one_out_kept.json").is_file()



@pytest.mark.parametrize("points", [np.empty((0, 3)), np.array([[0.0, 0.0, np.nan]])])
def test_recomputes_an_invalid_thinned_cloud(project, tmp_path, points):
    import shutil

    from cloudet.data.cache_paths import registration_points_paths

    root = tmp_path / "project"
    shutil.copytree(project[0], root)
    cached, metadata = registration_points_paths(root, "a", PARAMS.voxel_mm)
    assert metadata.is_file()
    np.save(cached, points)
    overlaps = compute_edges(root, PARAMS, force=True)
    assert np.isfinite(overlaps.centers["a"]).all()
    assert len(np.load(cached, allow_pickle=False)) > 0
