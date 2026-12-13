from __future__ import annotations

import json
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.cli import main
from cloudet.data.overlap_exclusions import (
    add_edge_exclusion, exclusions_path, load_edge_exclusions, parse_pair, remove_edge_exclusion,
    save_edge_exclusions, temporary_exclusions,
)
from cloudet.data.settings import CloudetSettings, save_settings
from cloudet.data.registration_files import edges_dir, load_registration
from cloudet.register.loo import CheckOptions, leave_one_out
from cloudet.register.results import adjust_project
from cloudet.register.overlaps import compute_edges
from support import read_project_json
from overlap_testbed import OVERLAP_SETTINGS, unadjusted_copy, project_with_stickers, project


@pytest.fixture
def recorded_exclusion(tmp_path):
    assert load_edge_exclusions(tmp_path) == []
    return add_edge_exclusion(tmp_path, "scan_13", "scan_12", "no surface fixes the pose", date="2026-11-28")


def test_exclusion_record_orders_the_two_scans(tmp_path, recorded_exclusion):
    assert recorded_exclusion.scans == ("scan_12", "scan_13")
    doc = read_project_json(exclusions_path(tmp_path))
    assert doc == {"version": 1, "excluded_edges": [
        {"scans": ["scan_12", "scan_13"], "reason": "no surface fixes the pose", "date": "2026-11-28"}]}
    assert load_edge_exclusions(tmp_path) == [recorded_exclusion]


@pytest.mark.parametrize("scan_pair,reason,message", [
    (("scan_12", "scan_13"), "again", "already recorded"),
    (("a", "b"), "  ", "reason is required"),
    (("a", "a"), "why", "itself"),
])
def test_invalid_exclusion_leaves_the_saved_list_intact(tmp_path, recorded_exclusion, scan_pair, reason, message):
    with pytest.raises(ValueError, match=message):
        add_edge_exclusion(tmp_path, *scan_pair, reason)
    assert load_edge_exclusions(tmp_path) == [recorded_exclusion]


def test_saving_refuses_an_exclusion_for_one_run(tmp_path, recorded_exclusion):
    with pytest.raises(ValueError, match="temporary"):
        save_edge_exclusions(tmp_path, temporary_exclusions([("a", "b")]))
    assert load_edge_exclusions(tmp_path) == [recorded_exclusion]


def test_pair_text_preserves_the_explicit_scan_order():
    assert parse_pair("scan_13-scan_12") == ("scan_13", "scan_12")


def test_known_scan_ids_resolve_hyphens_inside_the_names():
    assert parse_pair("s-1-s-2", known={"s-1", "s-2"}) == ("s-1", "s-2")


@pytest.mark.parametrize("text,known", [
    ("s-1-s-2", None), ("scan_13-scan_99", {"scan_13", "scan_12"}),
])
def test_pair_text_refuses_an_ambiguous_or_unknown_scan(text, known):
    with pytest.raises(ValueError):
        parse_pair(text, known=known)


def test_removing_an_exclusion_clears_it_from_the_saved_list(tmp_path, recorded_exclusion):
    assert remove_edge_exclusion(tmp_path, "scan_12", "scan_13") == recorded_exclusion
    assert load_edge_exclusions(tmp_path) == []


def test_removing_a_missing_exclusion_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not recorded"):
        remove_edge_exclusion(tmp_path, "scan_12", "scan_13")


def test_loading_refuses_an_exclusion_without_its_reason(tmp_path, recorded_exclusion):
    exclusions_path(tmp_path).write_text('{"version": 1, "excluded_edges": [{"scans": ["a", "b"]}]}')
    with pytest.raises(ValueError, match="reason"):
        load_edge_exclusions(tmp_path)


@pytest.fixture
def root_with_excluded_overlap(project, tmp_path):
    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=OVERLAP_SETTINGS))
    index = edges_dir(root) / "index.json"
    before = index.read_bytes()
    add_edge_exclusion(root, "b", "a", "flat targets only", date="2026-11-28")
    return root, before


def test_excluding_an_overlap_leaves_the_icp_index_intact(root_with_excluded_overlap):
    root, before = root_with_excluded_overlap
    assert (edges_dir(root) / "index.json").read_bytes() == before


@pytest.fixture
def adjusted_with_excluded_overlap(root_with_excluded_overlap):
    root, _ = root_with_excluded_overlap
    return root, adjust_project(root, OVERLAP_SETTINGS)


def test_adjust_records_which_overlap_was_excluded(adjusted_with_excluded_overlap):
    root, result = adjusted_with_excluded_overlap
    assert result.edge_status[("a", "b")] == (False, "excluded 2026-11-28: flat targets only")
    assert result.edge_status[("a", "c")][0] and result.edge_status[("b", "c")][0]
    assert {frozenset((edge.source, edge.target)) for edge in result.adjustment.edges} == {frozenset("ac"), frozenset("bc")}
    doc = load_registration(root)
    assert doc["excluded_edges"] == [{"scans": ["a", "b"], "reason": "flat targets only", "date": "2026-11-28"}]
    assert next(edge for edge in doc["edges"] if (edge["source"], edge["target"]) == ("a", "b"))["used"] is False


def test_check_uses_only_the_overlaps_in_the_saved_adjustment(adjusted_with_excluded_overlap):
    root, _ = adjusted_with_excluded_overlap
    outcome = leave_one_out(root, OVERLAP_SETTINGS, options=CheckOptions(kinds=("edges",)))
    assert set(outcome["edges"]) <= {"a/c", "b/c"} and "a/b" not in outcome["edges"]


def test_recomputing_icp_keeps_the_exclusion(adjusted_with_excluded_overlap):
    root, _ = adjusted_with_excluded_overlap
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
    loo = leave_one_out(root, OVERLAP_SETTINGS, options=CheckOptions(kinds=("edges",)))  # raises if it adjusted otherwise than the one in use
    assert "b/c" not in loo["edges"] and "a/c" in loo["edges"]  # a–c was used by it: tested


@pytest.fixture
def cli_exclusion_project(project, tmp_path):
    from dataclasses import replace

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, variance_components=False)))
    return str(root)


def test_cli_requires_a_reason_to_exclude_an_overlap(cli_exclusion_project):
    with pytest.raises(SystemExit):
        main(["edge-exclusions", cli_exclusion_project, "add", "a-b"])


def test_cli_refuses_an_unknown_scan(cli_exclusion_project, capsys):
    assert main(["edge-exclusions", cli_exclusion_project, "add", "a-x", "--reason", "r"]) == 1
    assert "two known scans" in capsys.readouterr().err


@pytest.fixture
def cli_excluded_overlap(cli_exclusion_project, capsys):
    root = cli_exclusion_project
    assert main(["edge-exclusions", root, "add", "b-a", "--reason", "flat", "--date", "2026-11-28"]) == 0
    assert "recorded a–b as left out" in capsys.readouterr().out
    return root


def test_cli_lists_recorded_exclusions(cli_excluded_overlap, capsys):
    assert main(["edge-exclusions", cli_excluded_overlap, "list"]) == 0
    assert "a–b  2026-11-28  flat" in capsys.readouterr().out


def test_cli_can_exclude_an_overlap_for_just_one_adjustment(cli_excluded_overlap, capsys):
    root = cli_excluded_overlap
    assert main(["register", root, "--adjust-only", "--exclude-edge", "b-c"]) == 0
    out = capsys.readouterr().out
    assert "edge a -> b: not used (excluded 2026-11-28: flat)" in out
    assert "edge b -> c: not used (excluded: left out for this run only (--exclude-edge))" in out
    assert [e.pair for e in load_edge_exclusions(root)] == [frozenset("ab")]
    assert main(["edge-exclusions", root, "list"]) == 0
    assert "b–c  left out by the adjustment in use" in capsys.readouterr().out


def test_cli_refuses_a_temporary_exclusion_without_adjust(cli_exclusion_project, capsys):
    root = cli_exclusion_project
    assert main(["register", root, "--exclude-edge", "b-c"]) == 1
    assert "--exclude-edge is for an adjustment" in capsys.readouterr().err


def test_cli_reinstates_an_overlap_removed_from_the_exclusions(cli_excluded_overlap, capsys):
    root = cli_excluded_overlap
    assert main(["register", root, "--adjust-only", "--exclude-edge", "b-c"]) == 0
    capsys.readouterr()
    assert main(["edge-exclusions", root, "remove", "a-b"]) == 0
    assert main(["register", root, "--adjust-only"]) == 0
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


@pytest.fixture
def exclusions_after_undo(tmp_path):
    exclusions_path(tmp_path).parent.mkdir(parents=True)
    exclusions_path(tmp_path).write_text(json.dumps({"version": 1, "owner": "survey team", "excluded_edges": [
        {"scans": ["a", "b"], "reason": "flat", "date": "2026-11-28", "by": "T.Y."}]}))
    add_edge_exclusion(tmp_path, "b", "c", "also flat", date="2026-11-29")
    remove_edge_exclusion(tmp_path, "a", "b")
    return read_project_json(exclusions_path(tmp_path))


def test_editing_exclusions_keeps_unfamiliar_metadata(exclusions_after_undo):
    doc = exclusions_after_undo
    assert doc["owner"] == "survey team"


def test_removing_a_decision_records_its_history(tmp_path, exclusions_after_undo):
    assert [e.scans for e in load_edge_exclusions(tmp_path)] == [("b", "c")]
    gone = exclusions_after_undo["removed"]
    assert len(gone) == 1 and gone[0]["by"] == "T.Y." and gone[0]["reason"] == "flat" and gone[0]["removed"]


def test_exclusion_refuses_invalid_dates(tmp_path, exclusions_after_undo):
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
