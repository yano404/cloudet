"""CLI dispatch: default app launch, caching and retired commands."""

from __future__ import annotations

import json
import numpy as np
import pytest

import cloudet
from cloudet.cli import main
from cloudet.cli.commands import build_app_parser
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans


def test_version_matches_package(capsys):
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == cloudet.__version__


@pytest.fixture
def project_directory(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root


@pytest.fixture
def single_cone_solution(project_directory):
    cloud = project_directory / "sample.ply"
    write_ply_xyz(cloud, np.eye(3))
    save_scans(project_directory, ScanSet([Scan("scan", cloud.name, fixed=True)]))
    save_markers(project_directory, MarkerSet([Observation("scan", "P1", (1., 2., 3.))], sigma_mm=0.1))
    assert main(["register", str(project_directory), "--adjust-only"]) == 0
    return transforms_path(project_directory)


def _read_standard_json(file):
    def refuse_nonfinite(value):
        pytest.fail(f"non-finite JSON literal {value}")

    return json.loads(file.read_bytes(), parse_constant=refuse_nonfinite)


def test_saves_undefined_variance_as_null(single_cone_solution):
    result = _read_standard_json(single_cone_solution)["body"]

    assert result["sigma0_sq"] is None
    assert result["classes"]["markers"]["variance_factor"] is None


def test_report_handles_undefined_variance(single_cone_solution):
    previous = _read_standard_json(single_cone_solution)
    previous["body"]["classes"]["markers"]["variance_factor"] = float("nan")
    original = json.dumps(previous).encode()
    single_cone_solution.write_bytes(original)
    project = single_cone_solution.parent.parent
    report = project / "report.txt"

    assert main(["register", str(project), "--report", str(report)]) == 0

    stats = _read_standard_json(report.with_suffix(".json"))["body"]["classes"]["markers"]
    assert stats["variance_factor"] is None
    assert stats["sigma_factor"] is None
    assert single_cone_solution.read_bytes() == original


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


def test_cache_prepares_what_the_app_loads(project_directory, capsys):
    """cloudet cache writes display points and the pick index where a scan switch looks."""
    from cloudet.core.neighbors import VoxelHashGrid
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.data.spatial_cache import load_display_xyz, load_voxel_grid
    from cloudet.data.settings import ViewSettings, load_settings
    from cloudet.data.scans import resolve_cloud_path
    from cloudet.data.layout import scan_dir

    rng = np.random.default_rng(0)
    (project_directory / "ply").mkdir()
    for sid in ("a", "b"):
        write_ply_xyz(project_directory / "ply" / f"{sid}.ply", rng.uniform(0, 100, (20_000, 3)))
    save_scans(project_directory, ScanSet([Scan("a", "ply/a.ply", fixed=True), Scan("b", "ply/b.ply")]))
    assert main(["cache", str(project_directory)]) == 0
    assert "a: display built, pick index built" in capsys.readouterr().out
    settings = load_settings(project_directory, warn=lambda *_: None)
    v = ViewSettings()
    cell = VoxelHashGrid.cell_size_for_radius(settings.detection.local_radius_mm)
    for sid in ("a", "b"):
        cloud = resolve_cloud_path(project_directory, Scan(sid, f"ply/{sid}.ply"))
        pts = read_ply_xyz(cloud)
        d = scan_dir(project_directory, sid)
        assert load_display_xyz(d, len(pts), cloud, voxel_size=float(v.display_voxel_size_mm),
                                max_points=int(v.display_max_points),
                                backend=v.display_downsample_backend) is not None
        assert load_voxel_grid(d, pts, cloud, cell) is not None
    import cloudet.data.scan_projects as multiscan

    real_read = multiscan.read_ply_xyz
    multiscan.read_ply_xyz = lambda *a, **k: (_ for _ in ()).throw(AssertionError("read the PLY"))
    try:  # up-to-date caches: the cloud is not read
        assert main(["cache", str(project_directory), "--scan", "b"]) == 0
    finally:
        multiscan.read_ply_xyz = real_read
    assert "b: display cached, pick index cached" in capsys.readouterr().out
    assert main(["cache", str(project_directory), "--scan", "zz"]) == 1
    save_scans(project_directory, ScanSet([Scan("a", "ply/a.ply", fixed=True), Scan("b", "ply/b.ply", enabled=False)]))
    assert main(["cache", str(project_directory), "--scan", "b"]) == 1
    assert "disabled" in capsys.readouterr().err

    from cloudet.data import display_points

    real_save = display_points.save_display_xyz
    display_points.save_display_xyz = lambda *a, **k: None  # what a write failure returns
    try:
        assert main(["cache", str(project_directory), "--scan", "a", "--force"]) == 1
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
