"""CLI dispatch: default app launch, caching and retired commands."""

from __future__ import annotations


import numpy as np
import pytest

import cloudet
from cloudet.cli import main
from cloudet.cli.commands import build_app_parser


def test_version_matches_package(capsys):
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == cloudet.__version__


def test_app_parser_cloud_alias():
    args = build_app_parser().parse_args(["proj", "--cloud", "a.ply"])
    assert args.project_dir == "proj"
    assert args.cloud == "a.ply"
    args2 = build_app_parser().parse_args(["--pcd", "b.ply"])
    assert args2.cloud == "b.ply"
    assert args2.project_dir is None


def test_default_dispatches_to_app():
    from cloudet.cli import commands as cli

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


def test_cache_prepares_what_the_app_loads(tmp_path, capsys):
    """cloudet cache writes display points and the pick index where a scan switch looks."""
    from cloudet.core.neighbors import VoxelHashGrid
    from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
    from cloudet.data.spatial_cache import load_display_xyz, load_voxel_grid
    from cloudet.data.settings import ViewSettings, load_settings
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
    v = ViewSettings()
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


@pytest.mark.parametrize("command", ["pair-diff", "reduce", "faces"])
def test_removed_command_refuses_project(tmp_path, monkeypatch, capsys, command):
    """Removed command refuses to open project."""
    from cloudet.cli import commands as cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_run_app", lambda args: pytest.fail("the GUI was started"))
    assert cli.main([command]) == 2
    assert "was removed" in capsys.readouterr().err and not (tmp_path / command).exists()
