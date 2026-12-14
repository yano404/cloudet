from __future__ import annotations

import pytest

pytest.importorskip("open3d")

import json
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.registration_files import load_registration
from cloudet.register.overlaps import compute_edges
from cloudet.data.registration_files import transforms_path
from tests.support.project_records import read_project_json
from tests.support.overlap_testbed import OVERLAP_SETTINGS, saved_adjustment_ids, keep_stickers, project_with_stickers, project


def test_cli_adjusts_with_cached_edges(project, capsys):
    from dataclasses import replace

    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

    root, _ = project
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    out = capsys.readouterr().out
    assert "edge a -> b: used" in out and "wrote" in out

    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, min_blocks=10**6)))
    assert main(["register", str(root), "--adjust-only"]) == 1
    err = capsys.readouterr().err
    assert "positions of b, c are not determined; nothing was written" in err and "--leave-out-undetermined" in err


@pytest.fixture
def cli_adjusted_project(project, tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

    root = project_with_stickers(project, tmp_path)
    keep_stickers(root, lambda observation: observation.scan != "c")
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    capsys.readouterr()
    return root


def test_failed_run_keeps_saved_adjustment(cli_adjusted_project, capsys):
    """Undetermined run keeps saved adjustment."""
    from cloudet.cli import main

    root = cli_adjusted_project
    before = saved_adjustment_ids(root)
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 1
    assert "positions of c are not determined" in capsys.readouterr().err
    assert saved_adjustment_ids(root) == before


@pytest.fixture
def cli_adjusted_without_edges(cli_adjusted_project, capsys):
    from cloudet.cli import main

    root = cli_adjusted_project
    first, _ = saved_adjustment_ids(root)
    assert main(["register", str(root), "--adjust-only", "--no-edges", "--leave-out-undetermined"]) == 0
    return root, first, capsys.readouterr().out


def test_disabled_edges_record_unheld_scan(cli_adjusted_without_edges):
    """Run with disabled edges records undetermined scan."""
    root, first, output = cli_adjusted_without_edges
    assert "leaving out c" in output
    assert "observations: cones, stickers, photogrammetry; left out (no transform): c" in output
    assert "edge a -> b: not used (edges not used)" in output
    _, previous = saved_adjustment_ids(root)
    assert previous == first
    assert load_registration(root)["excluded_scans"] == ["c"]


def test_override_keeps_settings(cli_adjusted_without_edges):
    """Run override leaves settings unchanged."""
    root, _, _ = cli_adjusted_without_edges
    assert load_settings(root).registration == OVERLAP_SETTINGS


def test_restore_refuses_overrides(cli_adjusted_without_edges, capsys):
    """Restore rejects observation overrides."""
    from cloudet.cli import main

    root, first, _ = cli_adjusted_without_edges
    second, _ = saved_adjustment_ids(root)
    assert main(["register", str(root), "--restore-previous", "--no-edges"]) == 1
    assert "does not take --no-edges" in capsys.readouterr().err
    assert saved_adjustment_ids(root) == (second, first)


def test_restore_swaps_saved_adjustments(cli_adjusted_without_edges, capsys):
    from cloudet.cli import main

    root, first, _ = cli_adjusted_without_edges
    second, _ = saved_adjustment_ids(root)
    assert main(["register", str(root), "--restore-previous"]) == 0
    assert "(cones, stickers, ICP edges, photogrammetry)" in capsys.readouterr().out
    assert saved_adjustment_ids(root) == (first, second)


@pytest.fixture
def cli_report_project(project, tmp_path, capsys):
    import shutil

    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    capsys.readouterr()
    return root, tmp_path / "r.txt"


def test_report_uses_saved_adjustment(cli_report_project, capsys):
    """Report exports saved adjustment without computing."""
    from cloudet.cli import main

    root, report = cli_report_project
    assert main(["register", str(root), "--report", str(report)]) == 0
    output = capsys.readouterr()
    assert "nothing was computed" in output.out
    assert "transforms.json" in output.out
    exported = json.loads(report.with_suffix(".json").read_bytes())
    assert exported["format"] == "cloudet.export.registration_report"
    assert "transforms_created" in exported["body"]
    assert "stale" not in output.err


@pytest.mark.parametrize("report_only", [True, False], ids=["report", "adjust"])
def test_changed_cloud_flags_stale_overlap(cli_report_project, capsys, report_only):
    """Changed cloud produces stale overlap warning."""
    from cloudet.cli import main
    from cloudet.core.plyio import read_ply_xyz

    root, report = cli_report_project
    cloud = root / "ply" / "b.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + 1e-9)
    arguments = ["--report", str(report)] if report_only else ["--adjust-only"]
    assert main(["register", str(root), *arguments]) == 0
    error = capsys.readouterr().err
    assert "ICP edges are stale" in error
    if report_only:
        assert "b" in error
        assert f"cloudet register {root}" in error


def test_report_flags_changed_icp_settings(cli_report_project, capsys):
    """Report warns when icp settings changed."""
    from dataclasses import replace

    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

    root, report = cli_report_project
    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, icp_block_mm=61.0)))
    assert main(["register", str(root), "--report", str(report)]) == 0
    assert "ICP settings changed" in capsys.readouterr().err


def test_report_warns_about_preserved_icp(cli_report_project, capsys):
    """Report names the changed input when cancellation leaves the previous overlaps in place."""
    from cloudet.cli import main
    from cloudet.core.plyio import read_ply_xyz

    root, report = cli_report_project
    cloud = root / "ply" / "b.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + 1e-9)
    compute_edges(root, OVERLAP_SETTINGS, cancelled=lambda: True)
    assert main(["register", str(root), "--report", str(report)]) == 0
    error = capsys.readouterr().err
    assert "ICP edges are stale" in error
    assert "clouds of b changed since" in error
    assert "never computed" not in error


def test_hold_partial_sticker_noise_for_run(project, tmp_path, capsys):
    """Cli holds a part of the sticker noise for one run."""
    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

    root = project_with_stickers(project, tmp_path)
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-normal"]) == 0
    doc = read_project_json(transforms_path(root))
    assert doc["params"]["hold_sticker_normal"] is True and doc["params"]["hold_sticker_tangent"] is False
    assert doc["classes"]["markers:sticker:normal"]["weight_scale"] == 1.0
    assert doc["classes"]["markers:sticker:tangent"]["weight_scale"] != 1.0
    assert load_settings(root).registration == OVERLAP_SETTINGS  # the flag is for this run, not saved
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-tangent", "--sticker-sigma-tangent", "0.4"]) == 0
    doc = read_project_json(transforms_path(root))
    assert doc["params"]["sticker_sigma_tangent_mm"] == 0.4
    assert doc["classes"]["markers:sticker:tangent"]["weight_scale"] == 1.0
    capsys.readouterr()
    from dataclasses import replace

    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, variance_components=False)))
    assert main(["register", str(root), "--adjust-only", "--hold-sticker-normal"]) == 0
    assert "variance components are off" in capsys.readouterr().err
