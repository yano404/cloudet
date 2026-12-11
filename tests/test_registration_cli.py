from __future__ import annotations

import pytest

pytest.importorskip("open3d")

import json
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.registration_files import load_registration
from cloudet.register.overlaps import compute_edges
from cloudet.data.registration_files import transforms_path
from support import read_project_json
from overlap_testbed import OVERLAP_SETTINGS, saved_adjustment_ids, keep_stickers, project_with_stickers, project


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


def test_cli_leaves_kinds_and_undetermined_scans_out_and_restores_the_previous(project, tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings

    root = project_with_stickers(project, tmp_path)
    keep_stickers(root, lambda o: o.scan != "c")
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    assert main(["register", str(root), "--adjust-only"]) == 0
    first, before = saved_adjustment_ids(root)
    capsys.readouterr()
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 1
    assert "positions of c are not determined" in capsys.readouterr().err
    assert saved_adjustment_ids(root) == (first, before)  # nothing moved
    assert main(["register", str(root), "--adjust-only", "--no-edges", "--leave-out-undetermined"]) == 0
    out = capsys.readouterr().out
    assert "leaving out c" in out and "observations: cones, stickers, photogrammetry; left out (no transform): c" in out
    assert "edge a -> b: not used (edges not used)" in out
    second, prev = saved_adjustment_ids(root)
    assert prev == first and load_registration(root)["excluded_scans"] == ["c"]
    assert load_settings(root).registration == OVERLAP_SETTINGS  # the run's choice is not saved
    assert main(["register", str(root), "--restore-previous", "--no-edges"]) == 1
    assert "does not take --no-edges" in capsys.readouterr().err and saved_adjustment_ids(root) == (second, first)
    assert main(["register", str(root), "--restore-previous"]) == 0
    assert "(cones, stickers, ICP edges, photogrammetry)" in capsys.readouterr().out
    assert saved_adjustment_ids(root) == (first, second)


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
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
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
    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, icp_block_mm=61.0)))
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    assert "ICP settings changed" in capsys.readouterr().err
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    compute_edges(root, OVERLAP_SETTINGS, cancelled=lambda: True)  # b's pairs left to compute
    assert main(["register", str(root), "--report", str(tmp_path / "r.txt")]) == 0
    err = capsys.readouterr().err
    assert "ICP edges are stale" in err and "changed since" not in err
    assert "2 pair(s) were never computed" in err


def test_cli_holds_a_part_of_the_sticker_noise_for_one_run(project, tmp_path, capsys):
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
