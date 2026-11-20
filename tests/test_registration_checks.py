"""Consistency checks for scans.json / markers.json."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.registration import (
    MarkerSet,
    Observation,
    Scan,
    ScanSet,
    check_markers,
    check_scans,
    has_errors,
    marker_links,
)


def codes(issues):
    return [i.code for i in issues]


def _scans(*ids, fixed_first=True):
    return ScanSet(
        [Scan(s, f"{s}.ply", fixed=(fixed_first and i == 0)) for i, s in enumerate(ids)]
    )


# Three well-spread (cone-like) points, ~150-300 mm apart.
TRI = {"A": (0.0, 0.0, 0.0), "B": (200.0, 0.0, 50.0), "C": (80.0, 250.0, -30.0)}
TRI2 = {"D": (1000.0, 0.0, 0.0), "E": (1200.0, 0.0, 50.0), "F": (1080.0, 250.0, -30.0)}


def _obs(scan, pts, jitter=0.01):
    return [Observation(scan, m, tuple(np.add(xyz, jitter))) for m, xyz in pts.items()]


def chain_markers():
    """scan_1 -A,B,C- scan_2 -D,E,F- scan_3 (a tree of 3-marker links)."""
    return MarkerSet(
        _obs("scan_1", TRI)
        + _obs("scan_2", TRI)
        + _obs("scan_2", TRI2)
        + _obs("scan_3", TRI2)
    )


# --- check_scans ---------------------------------------------------------------

def test_clean_scans_have_no_issues(tmp_path):
    ss = _scans("a", "b")
    for s in ss:
        (tmp_path / s.cloud).write_bytes(b"x")
    assert check_scans(ss, tmp_path) == []


def test_scans_empty_and_all_disabled():
    assert codes(check_scans(ScanSet([]))) == ["no_scans"]
    ss = ScanSet([Scan("a", "a.ply", enabled=False)])
    assert "no_enabled_scans" in codes(check_scans(ss))


def test_scans_fixed_rules():
    got = check_scans(_scans("a", "b", fixed_first=False))
    assert "no_fixed_scan" in codes(got) and has_errors(got)
    ss = ScanSet([Scan("a", "a.ply", fixed=True, enabled=False), Scan("b", "b.ply")])
    got = check_scans(ss)
    assert "fixed_disabled" in codes(got) and has_errors(got)


def test_scans_duplicate_cloud_and_missing_files(tmp_path):
    ss = ScanSet(
        [
            Scan("a", "x.ply", fixed=True),
            Scan("b", "x.ply"),
            Scan("c", "gone.ply"),
            Scan("d", "gone_too.ply", enabled=False),
        ]
    )
    (tmp_path / "x.ply").write_bytes(b"x")
    issues = check_scans(ss, tmp_path)
    assert "duplicate_cloud" in codes(issues)
    missing = {i.scan: i.severity for i in issues if i.code == "missing_cloud"}
    assert missing == {"c": "error", "d": "warning"}  # disabled: only a warning
    # without project_dir, files are not examined
    assert "missing_cloud" not in codes(check_scans(ss))


# --- marker_links ----------------------------------------------------------------

def test_marker_links_chain():
    links = marker_links(chain_markers())
    assert [(l.a, l.b, l.n_shared) for l in links] == [
        ("scan_1", "scan_2", 3), ("scan_2", "scan_3", 3)
    ]
    assert all(l.is_rigid() for l in links)
    assert all(l.transverse_spread_mm > 50 for l in links)


def test_marker_links_ignore_unused_and_disabled_scans():
    ms = chain_markers()
    ms.observations[0] = Observation("scan_1", "A", TRI["A"], use=False)
    (link,) = [l for l in marker_links(ms) if (l.a, l.b) == ("scan_1", "scan_2")]
    assert link.n_shared == 2 and not link.is_rigid()
    ss = ScanSet([Scan("scan_1", "1.ply", fixed=True), Scan("scan_2", "2.ply"),
                  Scan("scan_3", "3.ply", enabled=False)])
    assert [(l.a, l.b) for l in marker_links(chain_markers(), ss)] == [("scan_1", "scan_2")]


# --- check_markers -----------------------------------------------------------------

def test_clean_chain_has_no_warnings_or_errors():
    issues = check_markers(chain_markers(), _scans("scan_1", "scan_2", "scan_3"))
    assert [i for i in issues if i.severity != "info"] == []
    # D,E,F are measured by two scans, A,B,C by two; nothing is single-scan here
    assert "single_scan_markers" not in codes(issues)


def test_empty_markers_is_an_error():
    assert codes(check_markers(MarkerSet([]))) == ["no_observations"]


def test_unknown_scan_and_duplicate_observation():
    ms = chain_markers()
    ms.observations.append(Observation("ghost", "A", TRI["A"]))
    ms.observations.append(Observation("scan_1", "A", TRI["A"]))  # second used row
    issues = check_markers(ms, _scans("scan_1", "scan_2", "scan_3"))
    assert {"unknown_scan", "duplicate_observation"} <= set(codes(issues))
    assert has_errors(issues)
    # an unused duplicate row is fine
    ms2 = chain_markers()
    ms2.observations.append(Observation("scan_1", "A", TRI["A"], use=False))
    assert "duplicate_observation" not in codes(
        check_markers(ms2, _scans("scan_1", "scan_2", "scan_3"))
    )


def test_scan_without_markers_and_with_too_few():
    ms = MarkerSet(_obs("s1", TRI) + _obs("s2", TRI) + [Observation("s3", "A", TRI["A"])])
    issues = check_markers(ms, _scans("s1", "s2", "s3", "s4"))
    by = {(i.code, i.scan) for i in issues}
    assert ("scan_without_markers", "s4") in by
    assert ("few_markers", "s3") in by
    weak = [i.message for i in issues if i.code == "weak_link"]
    assert len(weak) == 2  # s1-s3 and s2-s3 share one marker each
    assert not any("'s1' and 's2'" in m for m in weak)  # s1-s2 share three


def test_single_scan_markers_are_reported_once_as_info():
    ms = chain_markers()
    ms.observations += [Observation("scan_3", "X1", (5, 5, 5)), Observation("scan_3", "X2", (6, 6, 6))]
    (issue,) = [i for i in check_markers(ms, _scans("scan_1", "scan_2", "scan_3"))
                if i.code == "single_scan_markers"]
    assert issue.severity == "info" and "X1" in issue.message and "2 marker" in issue.message


def test_marker_disagreement_catches_mislabel_or_wrong_frame():
    ms = chain_markers()
    ms.observations[3] = Observation("scan_2", "A", (TRI["A"][0] + 5.0, 0.0, 0.0))
    (issue,) = [i for i in check_markers(ms, _scans("scan_1", "scan_2", "scan_3"))
                if i.code == "marker_disagreement"]
    assert issue.marker == "A"
    assert "differ by 4.99" in issue.message  # 5 mm shift minus the 0.01 mm jitter
    # tolerance is adjustable
    assert "marker_disagreement" not in codes(
        check_markers(ms, _scans("scan_1", "scan_2", "scan_3"), max_disagreement_mm=10)
    )


def test_weak_and_collinear_links():
    line = {"A": (0.0, 0.0, 0.0), "B": (100.0, 0.0, 0.0), "C": (200.0, 0.0, 0.0)}
    ms = MarkerSet(_obs("s1", line) + _obs("s2", line))
    assert "collinear_link" in codes(check_markers(ms, _scans("s1", "s2")))
    two = {"A": TRI["A"], "B": TRI["B"]}
    ms = MarkerSet(_obs("s1", two) + _obs("s2", two))
    assert "weak_link" in codes(check_markers(ms, _scans("s1", "s2")))


def test_disconnected_groups_are_named():
    ms = MarkerSet(
        _obs("s1", TRI) + _obs("s2", TRI) + _obs("s3", TRI2) + _obs("s4", TRI2)
    )
    (issue,) = [i for i in check_markers(ms, _scans("s1", "s2", "s3", "s4"))
                if i.code == "disconnected"]
    assert "{s1, s2}" in issue.message and "{s3, s4}" in issue.message
    # a disabled scan does not count as a separate component
    ss = ScanSet([Scan("s1", "1", fixed=True), Scan("s2", "2"), Scan("s3", "3", enabled=False),
                  Scan("s4", "4", enabled=False)])
    assert "disconnected" not in codes(check_markers(ms, ss))


def test_markers_without_scans_skip_scan_dependent_checks():
    issues = check_markers(chain_markers())
    assert not [i for i in issues if i.code in ("unknown_scan", "scan_without_markers", "disconnected")]


def test_issue_str_and_has_errors():
    ms = MarkerSet([Observation("ghost", "A", (0, 0, 0))])
    issues = check_markers(ms, _scans("s1"))
    assert has_errors(issues)
    assert str(issues[0]).startswith("error: ")
    assert not has_errors([])
