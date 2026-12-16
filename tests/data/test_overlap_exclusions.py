from __future__ import annotations

from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.cli import main
from cloudet.data.formats import EXCLUSIONS, store_payload
from cloudet.data.input_versions import input_versions
from cloudet.data.markers import load_markers, save_markers
from cloudet.data.operations.operation_history import PROJECT_SEED, read_operation_history
from cloudet.data.overlap_exclusions import (
    add_edge_exclusion, exclusions_path, load_edge_exclusions, parse_pair, remove_edge_exclusion,
    save_edge_exclusions, temporary_exclusions,
)
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.records import UnsupportedRecord
from cloudet.data.registration_files import edges_dir, load_registration
from cloudet.data.settings import CloudetSettings, save_settings
from cloudet.data.solution_catalogue import solution_stale
from cloudet.data.solutions import check_solution, load_solution_entry, record_solution
from cloudet.register.adjustment_inputs import edge_exclusions_in_use
from cloudet.register.centres import compare_centres
from cloudet.register.loo import CheckOptions, leave_one_out
from cloudet.register.overlaps import compute_edges
from cloudet.register.photo_matching import llp_sticker_points, match_project
from cloudet.register.report import registration_report
from cloudet.register.results import adjust_project
from cloudet.register.solution_commands import keep_solution
from cloudet.register.surface_error import pose_without_overlap
from tests.support.overlap_testbed import OVERLAP_SETTINGS, unadjusted_copy, project_with_stickers, project
from tests.support.project_records import read_project_json, write_project_record


@pytest.fixture
def recorded_exclusion(tmp_path):
    assert load_edge_exclusions(tmp_path) == []
    return add_edge_exclusion(tmp_path, "scan_13", "scan_12", "no surface fixes the pose", date="2026-11-28")


def test_orders_scan_pair(tmp_path, recorded_exclusion):
    """Exclusion record orders the two scans."""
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
def test_invalid_exclusion_keeps_saved_list(tmp_path, recorded_exclusion, scan_pair, reason, message):
    """Invalid exclusion leaves the saved list intact."""
    with pytest.raises(ValueError, match=message):
        add_edge_exclusion(tmp_path, *scan_pair, reason)
    assert load_edge_exclusions(tmp_path) == [recorded_exclusion]


def test_one_run_exclusion_is_not_saved(tmp_path, recorded_exclusion):
    """Saving refuses an exclusion for one run."""
    with pytest.raises(ValueError, match="temporary"):
        save_edge_exclusions(tmp_path, temporary_exclusions([("a", "b")]))
    assert load_edge_exclusions(tmp_path) == [recorded_exclusion]


def test_pair_text_keeps_scan_order():
    """Pair text preserves the explicit scan order."""
    assert parse_pair("scan_13-scan_12") == ("scan_13", "scan_12")


def test_resolves_hyphens_in_scan_ids():
    """Known scan ids resolve hyphens inside the names."""
    assert parse_pair("s-1-s-2", known={"s-1", "s-2"}) == ("s-1", "s-2")


@pytest.mark.parametrize("text,known", [
    ("s-1-s-2", None), ("scan_13-scan_99", {"scan_13", "scan_12"}),
])
def test_pair_text_rejects_invalid_scan(text, known):
    """Pair text refuses an ambiguous or unknown scan."""
    with pytest.raises(ValueError):
        parse_pair(text, known=known)


def test_remove_updates_saved_list(tmp_path, recorded_exclusion):
    """Removing an exclusion clears it from the saved list."""
    assert remove_edge_exclusion(tmp_path, "scan_12", "scan_13") == recorded_exclusion
    assert load_edge_exclusions(tmp_path) == []


def test_refuses_to_remove_missing_exclusion(tmp_path):
    """Removing a missing exclusion is refused."""
    with pytest.raises(ValueError, match="not recorded"):
        remove_edge_exclusion(tmp_path, "scan_12", "scan_13")


def test_load_requires_exclusion_reason(tmp_path, recorded_exclusion):
    """Loading refuses an exclusion without its reason."""
    write_project_record(exclusions_path(tmp_path), EXCLUSIONS, {"excluded_edges": [{"scans": ["a", "b"]}]})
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


def test_excluding_keeps_icp_index(root_with_excluded_overlap):
    """Excluding an overlap leaves the icp index intact."""
    root, before = root_with_excluded_overlap
    assert (edges_dir(root) / "index.json").read_bytes() == before


@pytest.fixture
def adjusted_with_excluded_overlap(root_with_excluded_overlap):
    root, _ = root_with_excluded_overlap
    return root, adjust_project(root, OVERLAP_SETTINGS)


def test_adjust_records_excluded_overlap(adjusted_with_excluded_overlap):
    """Adjust records which overlap was excluded."""
    root, result = adjusted_with_excluded_overlap
    assert result.edge_status[("a", "b")] == (False, "excluded 2026-11-28: flat targets only")
    assert result.edge_status[("a", "c")][0] and result.edge_status[("b", "c")][0]
    assert {frozenset((edge.source, edge.target)) for edge in result.adjustment.edges} == {frozenset("ac"), frozenset("bc")}
    doc = load_registration(root)
    assert doc["excluded_edges"] == [{"scans": ["a", "b"], "reason": "flat targets only", "date": "2026-11-28"}]
    assert next(edge for edge in doc["edges"] if (edge["source"], edge["target"]) == ("a", "b"))["used"] is False


def test_check_uses_saved_overlaps_only(adjusted_with_excluded_overlap):
    """Check uses only the overlaps in the saved adjustment."""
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


def test_check_uses_saved_exclusions(project, tmp_path):
    """Check follows the overlaps the adjustment in use left out not the record of now."""
    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    once = adjust_project(root, OVERLAP_SETTINGS, exclude_edges=temporary_exclusions([("b", "c")]))  # this run only
    assert once.edge_status[("b", "c")] == (False, "excluded: left out for this run only (--exclude-edge)")
    assert [e.pair for e in edge_exclusions_in_use(root)] == [frozenset("bc")]
    add_edge_exclusion(root, "a", "c", "decided after the adjustment")
    loo = leave_one_out(root, OVERLAP_SETTINGS, options=CheckOptions(kinds=("edges",)))  # raises if it adjusted otherwise than the one in use
    assert "b/c" not in loo["edges"] and "a/c" in loo["edges"]  # a–c was used by it: tested


@pytest.fixture
def cli_exclusion_project(project, tmp_path):
    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    save_settings(root, CloudetSettings(registration=replace(OVERLAP_SETTINGS, variance_components=False)))
    return str(root)


def test_cli_requires_exclusion_reason(cli_exclusion_project):
    """Cli requires a reason to exclude an overlap."""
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


def test_cli_records_use(cli_excluded_overlap):
    seed = read_operation_history(cli_excluded_overlap).operations[0]
    action = read_operation_history(cli_excluded_overlap).operations[-1]
    assert seed.kind == PROJECT_SEED
    assert action.kind == "register.overlap.use"
    stored, = load_edge_exclusions(cli_excluded_overlap)
    assert action.values == {"date": stored.date, "note": stored.reason, "use": False}


def test_cli_supports_one_run_exclusion(cli_excluded_overlap, capsys):
    """Cli can exclude an overlap for just one adjustment."""
    root = cli_excluded_overlap
    assert main(["register", root, "--adjust-only", "--exclude-edge", "b-c"]) == 0
    out = capsys.readouterr().out
    assert "edge a -> b: not used (excluded 2026-11-28: flat)" in out
    assert "edge b -> c: not used (excluded: left out for this run only (--exclude-edge))" in out
    assert [e.pair for e in load_edge_exclusions(root)] == [frozenset("ab")]
    assert main(["edge-exclusions", root, "list"]) == 0
    assert "b–c  left out by the adjustment in use" in capsys.readouterr().out


def test_solution_records_one_run_exclusion(cli_excluded_overlap):
    root = cli_excluded_overlap
    assert main(["register", root, "--adjust-only", "--exclude-edge", "b-c"]) == 0

    saved_exclusions = load_registration(root)["excluded_edges"]
    assert [row["scans"] for row in saved_exclusions if row.get("temporary")] == [["b", "c"]]


def test_cli_needs_adjust_for_temporary(cli_exclusion_project, capsys):
    """Cli refuses a temporary exclusion without adjust."""
    root = cli_exclusion_project
    assert main(["register", root, "--exclude-edge", "b-c"]) == 1
    assert "--exclude-edge is for an adjustment" in capsys.readouterr().err


def test_cli_reinstates_removed_exclusion(cli_excluded_overlap, capsys):
    """Cli reinstates an overlap removed from the exclusions."""
    root = cli_excluded_overlap
    assert main(["register", root, "--adjust-only", "--exclude-edge", "b-c"]) == 0
    capsys.readouterr()
    assert main(["edge-exclusions", root, "remove", "a-b"]) == 0
    assert main(["register", root, "--adjust-only"]) == 0
    assert "edge a -> b: used" in capsys.readouterr().out
    assert load_registration(root)["excluded_edges"] == []


def test_next_adjustment_captures_current_exclusion_versions(project, tmp_path):
    root = project_with_stickers(project, tmp_path)
    params = replace(OVERLAP_SETTINGS, variance_components=False)

    def adjustment_input():
        result = adjust_project(root, params, save=False)
        return result.snapshot.versions()["edge_exclusions"], result.edge_status[("a", "b")]

    missing, used = adjustment_input()
    assert missing == {"path": None} and used[0]
    add_edge_exclusion(root, "a", "b", "flat")
    added, rejected = adjustment_input()
    assert added["path"] == "registration/excluded_edges.json" and rejected[0] is False and "flat" in rejected[1]
    remove_edge_exclusion(root, "a", "b")
    add_edge_exclusion(root, "a", "b", "another reason")
    revised, rejected = adjustment_input()
    assert revised["sha256"] != added["sha256"] and rejected[0] is False and "another reason" in rejected[1]
    remove_edge_exclusion(root, "a", "b")
    removed, used = adjustment_input()
    assert removed["sha256"] not in {added["sha256"], revised["sha256"]} and used[0]


def test_kept_solutions_retain_their_exclusions_when_the_next_adjustment_changes(project, tmp_path):
    root = project_with_stickers(project, tmp_path)
    params = replace(OVERLAP_SETTINGS, variance_components=False)

    def keep(name, *, exclusions=None):
        adjusted = adjust_project(root, params, exclude_edges=exclusions)
        solution, failure = keep_solution(root, adjusted, adjusted.snapshot.versions(), name=name)
        assert adjusted.adjustment.converged and not failure
        return solution.id

    baseline = keep("All overlaps")
    add_edge_exclusion(root, "a", "b", "flat")
    permanent = keep("Permanent exclusion")
    one_run = keep("One-run exclusion", exclusions=[*load_edge_exclusions(root), *temporary_exclusions([("b", "c")])])
    remove_edge_exclusion(root, "a", "b")
    add_edge_exclusion(root, "a", "c", "next adjustment only")

    for sid, pairs, excluded in (
        (baseline, {("a", "b"), ("a", "c"), ("b", "c")}, []),
        (permanent, {("a", "c"), ("b", "c")}, [(["a", "b"], "flat", False)]),
        (one_run, {("a", "c")}, [(["a", "b"], "flat", False),
                                 (["b", "c"], "left out for this run only (--exclude-edge)", True)]),
    ):
        solution = load_solution_entry(root, sid)
        registration = load_registration(root, sid)
        assert solution.extra["excluded_edges"] == registration["excluded_edges"]
        assert [(row["scans"], row["reason"], row.get("temporary", False))
                for row in solution.extra["excluded_edges"]] == excluded
        assert {(edge["source"], edge["target"]) for edge in registration["edges"] if edge["used"]} == pairs
        assert solution_stale(root, solution) == (False, [])
        assert not check_solution(root, solution)[0]

    markers = load_markers(root)
    reading, *others = markers.observations
    xyz = (reading.xyz[0] + 0.05, *reading.xyz[1:])
    face = (reading.face_xyz[0] + 0.05, *reading.face_xyz[1:])
    save_markers(root, replace(markers, observations=[replace(reading, xyz=xyz, face_xyz=face), *others]))
    for sid in (baseline, permanent, one_run):
        assert solution_stale(root, load_solution_entry(root, sid)) == (True, ["markers"])


def test_saved_solution_without_observation_versions_requires_conversion(project, tmp_path):
    root = project_with_stickers(project, tmp_path)
    obsolete = record_solution("r1", input_versions(root))
    with pytest.raises(UnsupportedRecord, match="convert the solution's input versions"):
        check_solution(root, obsolete)


@pytest.fixture
def exclusions_after_undo(tmp_path):
    exclusions_path(tmp_path).parent.mkdir(parents=True)
    store_payload(exclusions_path(tmp_path), EXCLUSIONS, {"owner": "survey team", "excluded_edges": [
        {"scans": ["a", "b"], "reason": "flat", "date": "2026-11-28", "by": "T.Y."}]})
    add_edge_exclusion(tmp_path, "b", "c", "also flat", date="2026-11-29")
    remove_edge_exclusion(tmp_path, "a", "b")
    return read_project_json(exclusions_path(tmp_path))


def test_edit_preserves_unknown_metadata(exclusions_after_undo):
    """Editing exclusions keeps unfamiliar metadata."""
    doc = exclusions_after_undo
    assert doc["owner"] == "survey team"


def test_remove_records_history(tmp_path, exclusions_after_undo):
    """Removing a decision records its history."""
    assert [e.scans for e in load_edge_exclusions(tmp_path)] == [("b", "c")]
    gone = exclusions_after_undo["removed"]
    assert len(gone) == 1 and gone[0]["by"] == "T.Y." and gone[0]["reason"] == "flat" and gone[0]["removed"]


def test_exclusion_refuses_invalid_dates(tmp_path, exclusions_after_undo):
    with pytest.raises(ValueError, match="not a date"):
        add_edge_exclusion(tmp_path, "a", "c", "why", date="28/11/2026")


def test_readjust_keeps_current_exclusions(project, tmp_path, monkeypatch):
    """The faces' re-adjustment, the report's leave-one-sticker-out and compare-centres' cones + edges
    adjustment take the overlaps the adjustment in use left out (here one left out for that run only).

    Every re adjustment leaves out what the adjustment in use left out.
    """
    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    adjust_project(root, OVERLAP_SETTINGS, exclude_edges=temporary_exclusions([("b", "c")]))
    pose = pose_without_overlap(root, OVERLAP_SETTINGS, frozenset(("a", "b")))
    neither = adjust_project(root, OVERLAP_SETTINGS, save=False, exclude_edges=temporary_exclusions([("b", "c"), ("a", "b")]))
    np.testing.assert_allclose(pose.covariance, neither.adjustment.covariance, rtol=1e-6, atol=1e-15)

    markers = load_markers(root)
    observations = [replace(item, xyz_detect=item.xyz) if item.kind == "sticker" else item
                    for item in markers.observations]
    markers = replace(markers, observations=observations)
    save_markers(root, markers)
    centres = llp_sticker_points(markers, load_registration(root)["transforms"])
    save_photogrammetry(root, PhotoSet([PhotoPoint(name, tuple(point)) for name, point in centres.items()]))
    match_project(root, OVERLAP_SETTINGS, pairs=[(name, name) for name in list(centres)[:3]])

    adjust_mod = import_module("cloudet.register.adjust")
    seen = []
    real = adjust_mod.adjust

    def spy(scans, markers, edges, **kw):
        seen.append({frozenset((e.source, e.target)) for e in edges})
        return real(scans, markers, edges, **kw)

    monkeypatch.setattr(adjust_mod, "adjust", spy)
    registration_report(root, OVERLAP_SETTINGS)
    compare_centres(root, OVERLAP_SETTINGS)
    assert seen and all(frozenset("bc") not in s and frozenset("ab") in s for s in seen)
