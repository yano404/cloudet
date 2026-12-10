"""CLI dispatch: default app launch; reduce; migrate; version."""

from __future__ import annotations

import json

import numpy as np
import pytest

import cloudet
from cloudet.cli import build_app_parser, build_reduce_parser, main
from cloudet.core.picking import PickParams
from cloudet.core.plane import Plane
from cloudet.data.store import SourceInfo, save_manifest
from support import save_group


def test_version():
    assert main(["version"]) == 0


def test_app_parser_cloud_alias():
    args = build_app_parser().parse_args(["proj", "--cloud", "a.ply"])
    assert args.project_dir == "proj"
    assert args.cloud == "a.ply"
    args2 = build_app_parser().parse_args(["--pcd", "b.ply"])
    assert args2.cloud == "b.ply"
    assert args2.project_dir is None


def test_default_dispatches_to_app():
    import cloudet.cli as cli

    called = {}

    def fake_run(args):
        called["project_dir"] = args.project_dir
        called["cloud"] = args.cloud
        return 0

    orig = cli._run_app
    cli._run_app = fake_run
    try:
        assert main(["myproj", "--cloud", "c.ply"]) == 0
    finally:
        cli._run_app = orig
    assert called == {"project_dir": "myproj", "cloud": "c.ply"}


def test_package_version_matches():
    assert cloudet.__version__


def test_reduce_cli(tmp_path):
    params = PickParams()
    plane = Plane(np.array([0.0, 0.0, 1.0]), -10.0)
    save_group(
        tmp_path,
        0,
        "target",
        np.zeros((3, 3)),
        None,
        plane.as_array(),
        None,
        detection=params,
        fit_summary={
            "planes": [{
                "plane_index": 0,
                "abcd": plane.as_array().tolist(),
                "n_points": 3,
                "status": "ok",
                "reasons": [],
                "bimodal": False,
                "mad_sigma_mm": 0.04,
                "threshold_mm": 0.15,
            }]
        },
    )
    save_manifest(
        tmp_path, SourceInfo(path="s.ply", n_points=3), params, n_groups=1
    )
    recipe = {
        "version": 1,
        "units": "mm",
        "faces": {"target": {"from": "group", "name": "target"}},
        "construct": [],
        "export": ["target"],
    }
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))
    out = tmp_path / "out" / "geometry.json"
    assert main([
        "reduce",
        str(tmp_path),
        "--recipe",
        str(recipe_path),
        "-o",
        str(out),
    ]) == 0
    exported = json.loads(out.read_text())
    assert set(exported) == {"format", "version", "units", "created", "inputs", "body"}
    assert exported["format"] == "cloudet.export.geometry"
    assert exported["version"] == 1 and exported["units"] == "mm"
    assert isinstance(exported["inputs"], list)
    doc = exported["body"]
    assert "target" in doc["planes"]
    assert doc["planes"]["target"]["provenance"] == "scanned"
    summary_export = json.loads((tmp_path / "out" / "geometry_summary.json").read_text())
    assert summary_export["format"] == "cloudet.export.geometry_summary"
    summary = summary_export["body"]
    assert summary["frame"] == "survey"
    assert "export" not in summary
    assert "normal" in summary["planes"]["target"]
    assert "d" in summary["planes"]["target"]
    assert "provenance" not in summary["planes"]["target"]


def test_reduce_parser_requires_recipe():
    p = build_reduce_parser()
    args = p.parse_args(["proj", "--recipe", "r.json", "-o", "g.json"])
    assert args.project_dir == "proj"
    assert args.recipe == "r.json"
    assert args.output == "g.json"


def test_cache_prepares_what_the_app_loads(tmp_path, capsys):
    """cloudet cache writes display points and the pick index where a scan switch looks."""
    from cloudet.core.neighbors import VoxelHashGrid
    from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
    from cloudet.data.spatial_cache import load_display_xyz, load_voxel_grid
    from cloudet.data.store import load_settings
    from cloudet.data.scans import Scan, ScanSet
    from cloudet.data.scans import resolve_cloud_path
    from cloudet.data.layout import scan_dir
    from cloudet.data.scans import save_scans

    rng = np.random.default_rng(0)
    (tmp_path / "ply").mkdir()
    for sid in ("a", "b"):
        write_ply_xyz(tmp_path / "ply" / f"{sid}.ply", rng.uniform(0, 100, (20_000, 3)))
    save_scans(tmp_path, ScanSet([Scan("a", "ply/a.ply", fixed=True), Scan("b", "ply/b.ply")]))
    assert main(["cache", str(tmp_path)]) == 0
    assert "a: display built, pick index built" in capsys.readouterr().out
    settings = load_settings(tmp_path, warn=lambda *_: None)
    v = settings.view
    cell = VoxelHashGrid.cell_size_for_radius(settings.detection.local_radius_mm)
    for sid in ("a", "b"):
        cloud = resolve_cloud_path(tmp_path, Scan(sid, f"ply/{sid}.ply"))
        pts = read_ply_xyz(cloud)
        d = scan_dir(tmp_path, sid)
        assert load_display_xyz(d, len(pts), cloud, voxel_size=float(v.display_voxel_size_mm),
                                max_points=int(v.display_max_points),
                                backend=v.display_downsample_backend) is not None
        assert load_voxel_grid(d, pts, cloud, cell) is not None
    import cloudet.data.scan_projects as multiscan

    real_read = multiscan.read_ply_xyz
    multiscan.read_ply_xyz = lambda *a, **k: (_ for _ in ()).throw(AssertionError("read the PLY"))
    try:  # up-to-date caches: the cloud is not read
        assert main(["cache", str(tmp_path), "--scan", "b"]) == 0
    finally:
        multiscan.read_ply_xyz = real_read
    assert "b: display cached, pick index cached" in capsys.readouterr().out
    assert main(["cache", str(tmp_path), "--scan", "zz"]) == 1
    save_scans(tmp_path, ScanSet([Scan("a", "ply/a.ply", fixed=True), Scan("b", "ply/b.ply", enabled=False)]))
    assert main(["cache", str(tmp_path), "--scan", "b"]) == 1
    assert "disabled" in capsys.readouterr().err

    from cloudet.data import display_points

    real_save = display_points.save_display_xyz
    display_points.save_display_xyz = lambda *a, **k: None  # what a write failure returns
    try:
        assert main(["cache", str(tmp_path), "--scan", "a", "--force"]) == 1
    finally:
        display_points.save_display_xyz = real_save
    assert "could not write the display points" in capsys.readouterr().err


def test_a_removed_command_says_so_and_opens_nothing(tmp_path, monkeypatch, capsys):
    """'cloudet pair-diff' (removed) is refused, never read as a project folder for the GUI to open."""
    import cloudet.cli as cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_run_app", lambda args: pytest.fail("the GUI was started"))
    assert cli.main(["pair-diff"]) == 2
    assert "was removed" in capsys.readouterr().err and not (tmp_path / "pair-diff").exists()
