"""Consistency checks for scans.json / markers.json."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.data.markers import MarkerSet, Observation
from cloudet.data.scans import Scan, ScanSet
from cloudet.data.marker_checks import check_markers, marker_links, marker_positions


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


# --- marker_links ----------------------------------------------------------------

def test_marker_links_chain():
    links = marker_links(marker_positions(chain_markers().used()))
    assert [(l.a, l.b, l.n_shared) for l in links] == [
        ("scan_1", "scan_2", 3), ("scan_2", "scan_3", 3)
    ]
    assert all(l.is_rigid() for l in links)
    assert all(l.transverse_spread_mm > 50 for l in links)


def test_unused_markers_do_not_hold_link():
    """Unused markers do not make a link rigid."""
    ms = chain_markers()
    ms.observations[0] = Observation("scan_1", "A", TRI["A"], use=False)
    (link,) = [l for l in marker_links(marker_positions(ms.used())) if (l.a, l.b) == ("scan_1", "scan_2")]
    assert link.n_shared == 2 and not link.is_rigid()



def test_links_ignore_disabled_scans():
    ss = ScanSet([Scan("scan_1", "1.ply", fixed=True), Scan("scan_2", "2.ply"),
                  Scan("scan_3", "3.ply", enabled=False)])
    assert [(l.a, l.b) for l in marker_links(marker_positions(chain_markers().used(), {scan.id for scan in ss.enabled()}))] == [("scan_1", "scan_2")]


# --- check_markers -----------------------------------------------------------------

def test_clean_chain_has_no_findings():
    """Clean chain has no warnings or errors."""
    issues = check_markers(chain_markers(), _scans("scan_1", "scan_2", "scan_3"))
    assert [i for i in issues if i.severity != "info"] == []
    # D,E,F are measured by two scans, A,B,C by two; nothing is single-scan here
    assert "single_scan_markers" not in codes(issues)


def test_empty_markers_is_an_error():
    assert codes(check_markers(MarkerSet([]))) == ["no_observations"]


@pytest.mark.parametrize("observation, diagnostic", [
    (Observation("ghost", "A", TRI["A"]), "unknown_scan"),
    (Observation("scan_1", "A", TRI["A"], kind="sticker"), "duplicate_observation"),
])
def test_inconsistent_marker_rows_are_errors(observation, diagnostic):
    markers = chain_markers()
    markers.observations.append(observation)
    issues = check_markers(markers, _scans("scan_1", "scan_2", "scan_3"))
    (issue,) = [issue for issue in issues if issue.code == diagnostic]
    assert issue.severity == "error"


def test_allows_unused_marker_duplicates():
    """Unused duplicate observations are allowed."""
    markers = chain_markers()
    markers.observations.append(Observation("scan_1", "A", TRI["A"], use=False))
    assert "duplicate_observation" not in codes(
        check_markers(markers, _scans("scan_1", "scan_2", "scan_3"))
    )


@pytest.fixture
def sparse_marker_network():
    markers = MarkerSet(_obs("s1", TRI) + _obs("s2", TRI) + [Observation("s3", "A", TRI["A"])])
    return check_markers(markers, _scans("s1", "s2", "s3", "s4"))


@pytest.mark.parametrize("diagnostic, scan", [("scan_without_markers", "s4"), ("few_markers", "s3")])
def test_sparse_scan_is_identified(sparse_marker_network, diagnostic, scan):
    assert (diagnostic, scan) in {(issue.code, issue.scan) for issue in sparse_marker_network}


def test_one_shared_marker_makes_weak_link(sparse_marker_network):
    """One shared marker creates a weak link."""
    weak = [issue.message for issue in sparse_marker_network if issue.code == "weak_link"]
    assert len(weak) == 2  # s1-s3 and s2-s3 share one marker each
    assert not any("'s1' and 's2'" in message for message in weak)  # s1-s2 share three


def test_single_scan_marker_reported_once():
    """Single scan markers are reported once as info."""
    ms = chain_markers()
    ms.observations += [Observation("scan_3", "X1", (5, 5, 5)), Observation("scan_3", "X2", (6, 6, 6))]
    (issue,) = [i for i in check_markers(ms, _scans("scan_1", "scan_2", "scan_3"))
                if i.code == "single_scan_markers"]
    assert issue.severity == "info" and "X1" in issue.message and "2 marker" in issue.message


def test_disagreement_flags_marker_identity():
    """Marker disagreement catches mislabel or wrong frame."""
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


@pytest.mark.parametrize("points, diagnostic", [
    ({"A": (0.0, 0.0, 0.0), "B": (100.0, 0.0, 0.0), "C": (200.0, 0.0, 0.0)}, "collinear_link"),
    ({"A": TRI["A"], "B": TRI["B"]}, "weak_link"),
])
def test_shared_markers_need_rigid_link(points, diagnostic):
    """Shared markers must determine a rigid link."""
    markers = MarkerSet(_obs("s1", points) + _obs("s2", points))
    assert diagnostic in codes(check_markers(markers, _scans("s1", "s2")))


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


def test_no_scan_inputs_skip_scan_checks():
    """Markers without scans skip scan dependent checks."""
    issues = check_markers(chain_markers())
    assert not [i for i in issues if i.code in ("unknown_scan", "scan_without_markers", "disconnected")]


def test_issue_str():
    ms = MarkerSet([Observation("ghost", "A", (0, 0, 0))])
    issues = check_markers(ms, _scans("s1"))
    assert str(issues[0]).startswith("error: ")
