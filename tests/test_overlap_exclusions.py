from __future__ import annotations

import json
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.settings import save_settings
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.register.overlaps import compute_edges
from support import read_project_json
from overlap_testbed import OVERLAP_SETTINGS, unadjusted_copy, project_with_stickers, project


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

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    index = (edges_dir(root) / "index.json").read_bytes()
    add_edge_exclusion(root, "b", "a", "flat targets only", date="2026-11-28")
    assert (edges_dir(root) / "index.json").read_bytes() == index  # the edges' cache is not touched
    res = adjust_project(root, OVERLAP_SETTINGS)
    assert res.edge_status[("a", "b")] == (False, "excluded 2026-11-28: flat targets only")
    assert res.edge_status[("a", "c")][0] and res.edge_status[("b", "c")][0]
    assert {frozenset((e.source, e.target)) for e in res.adjustment.edges} == {frozenset("ac"), frozenset("bc")}
    doc = load_registration(root)
    assert doc["excluded_edges"] == [{"scans": ["a", "b"], "reason": "flat targets only", "date": "2026-11-28"}]
    assert next(e for e in doc["edges"] if (e["source"], e["target"]) == ("a", "b"))["used"] is False
    # Check adjusts the same again (it refuses an adjustment it does not reproduce) and tests the used edges only
    loo = leave_one_out(root, OVERLAP_SETTINGS, kinds=("edges",))
    assert set(loo["edges"]) <= {"a/c", "b/c"} and "a/b" not in loo["edges"]
    # the ICP computed again: the pair is back in the cache, still left out
    edges = compute_edges(root, OVERLAP_SETTINGS, force=True)
    assert edges.records[("a", "b")].status == "ok"
    again = adjust_project(root, OVERLAP_SETTINGS)
    assert again.edge_status[("a", "b")][0] is False
    assert read_project_json(exclusions_path(root))["excluded_edges"][0]["reason"] == "flat targets only"


def test_check_follows_the_overlaps_the_adjustment_in_use_left_out_not_the_record_of_now(project, tmp_path):
    from cloudet.data.overlap_exclusions import add_edge_exclusion, temporary_exclusions
    from cloudet.register.adjustment_inputs import edge_exclusions_in_use
    from cloudet.register.loo import leave_one_out

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    once = adjust_project(root, OVERLAP_SETTINGS, exclude_edges=temporary_exclusions([("b", "c")]))  # this run only
    assert once.edge_status[("b", "c")] == (False, "excluded: left out for this run only (--exclude-edge)")
    assert [e.pair for e in edge_exclusions_in_use(root)] == [frozenset("bc")]
    add_edge_exclusion(root, "a", "c", "decided after the adjustment")
    loo = leave_one_out(root, OVERLAP_SETTINGS, kinds=("edges",))  # raises if it adjusted otherwise than the one in use
    assert "b/c" not in loo["edges"] and "a/c" in loo["edges"]  # a–c was used by it: tested


def test_cli_records_lists_and_removes_overlaps_left_out_and_leaves_one_out_for_a_run(project, tmp_path, capsys):
    from dataclasses import replace
    from cloudet.cli import main
    from cloudet.data.settings import CloudetSettings
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, variance_components=False)))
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

    root = project_with_stickers(project, tmp_path)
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

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS, exclude_edges=temporary_exclusions([("b", "c")]))
    pose = pose_without_overlap(root, OVERLAP_SETTINGS, frozenset(("a", "b")))
    neither = adjust_project(root, OVERLAP_SETTINGS, save=False, exclude_edges=temporary_exclusions([("b", "c"), ("a", "b")]))
    np.testing.assert_allclose(pose.covariance, neither.adjustment.covariance, rtol=1e-6, atol=1e-15)

    adjust_mod = importlib.import_module("cloudet.register.adjust")  # the package re-exports the function
    seen = []
    real = adjust_mod.adjust

    def spy(scans, markers, edges, **kw):
        seen.append({frozenset((e.source, e.target)) for e in edges})
        return real(scans, markers, edges, **kw)

    monkeypatch.setattr(adjust_mod, "adjust", spy)
    registration_report(root, OVERLAP_SETTINGS)
    _cones_edges(root, OVERLAP_SETTINGS, load_markers(root))
    assert seen and all(frozenset("bc") not in s and frozenset("ab") in s for s in seen)
