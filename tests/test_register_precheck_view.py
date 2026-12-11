from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from window_actions import wait_for_result
from adjustment_window_testbed import adjusted, project, qapp, walls


def test_precheck_lists_the_scans_largest_first_with_their_ties_and_no_mark(project):
    from cloudet.data.settings import load_settings
    from cloudet.register.precheck import precheck

    pc = precheck(project, load_settings(project).registration, face_cache={})
    free = [r.t_std_um for r in pc.scans if r.t_std_um is not None]
    assert free == sorted(free, reverse=True) and pc.scans[-1].scan == "a"  # the fixed scan last
    assert "weak" not in pc.summary() and "largest 1σ" in pc.summary()
    rows = {r.scan: r for r in pc.scans}
    assert rows["b"].links_text().startswith("no cone · overlaps a–b, b–c")
    assert not hasattr(rows["b"], "weak")


def test_an_overlap_is_written_by_the_faces_it_rests_on(project):
    from cloudet.data.settings import load_settings
    from cloudet.register.precheck import precheck

    cache = {}
    pc = precheck(project, load_settings(project).registration, face_cache=cache)
    assert len(cache) == 3  # the faces kept for the next run
    for o in pc.overlaps:
        t = o.text()
        assert o.faces and (t.startswith("holds: normal of face A (1σ ") and "weakest: " in t
                            or t.startswith("1 face (n ≈ ") and "holds its normal (1σ " in t), t
        assert "not held" not in t and "×" not in t
    walls = {o.faces[0][1][:12] for o in pc.overlaps}  # each wall a plane, its normal named as an axis of the frame
    assert walls <= {f"plane n ≈ {s}{a}" for s in "+-" for a in "xyz"}


def test_cones_are_written_as_runs_of_ids_with_the_scans_they_tie():
    from cloudet.register.precheck import cone_text

    cones = [("T16", ["scan_3"]), ("T18", ["scan_3"]), ("T17", ["scan_3"]), ("T19", ["scan_5", "scan_6"]),
             ("T25", ["scan_8"])]
    assert cone_text(cones) == "T16–T18 (3), T19 (5, 6), T25 (8)"


def test_the_weakest_direction_is_named_by_the_faces():
    from cloudet.register.overlap_faces import OverlapFace, directions

    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6  # rotation well held
    H[3:, 3:] = np.diag([1e4, 1e2, 1e3])  # translation: x held best, y weakest
    wall = OverlapFace((1.0, 0.0, 0.0), 900, (0, 0, 0))
    floor = OverlapFace((0.0, 0.0, 1.0), 100, (0, 0, 0))
    d = directions(H, 1.0, [wall, floor])
    assert d["holds"][0][0] == "face A" and d["holds"][0][1] == pytest.approx(10.0, rel=1e-6)  # 1/√1e4 mm
    assert d["weakest"][0] == "along the line where face A and face B meet" and d["weakest"][1] == pytest.approx(100.0)
    one = directions(H, 1.0, [wall])
    assert one["weakest"][0] == "along face A"
    none = directions(H, 1.0, [])
    assert none["faces"] == [] and "registered frame" in none["weakest"][0]


def test_a_direction_no_face_holds_is_the_weakest_and_not_held():
    from cloudet.register.adjust import point_to_plane_information
    from cloudet.register.overlap_faces import OverlapFace, directions

    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(0, 500, 400), rng.uniform(0, 500, 400), np.zeros(400)]  # one plane z = 0
    H = point_to_plane_information(p, np.tile([0.0, 0.0, 1.0], (400, 1)), 0.02)
    d = directions(H, 1.0, [OverlapFace((0.0, 0.0, 1.0), 400, (250, 250, 0))])
    assert d["weakest"] == ("along face A", float("inf"))
    assert d["holds"][0][1] < 10.0  # the normal is held


def test_parallel_faces_hold_one_direction_and_shares_are_of_the_whole_overlap():
    from cloudet.register.overlap_faces import FacesFound, OverlapFace, directions

    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6
    H[3:, 3:] = np.diag([1e4, 1e2, 1e3])
    a = OverlapFace((1.0, 0.0, 0.0), 300, (0, 0, 0))
    b = OverlapFace((-1.0, 0.0, 0.0), 100, (50, 0, 0))  # parallel, 50 mm away
    tiny = OverlapFace((0.0, 0.0, 1.0), 10, (0, 0, 0))  # 1 % of the overlap: not named
    d = directions(H, 1.0, FacesFound([a, b, tiny], 1000))
    assert [round(f[2], 2) for f in d["faces"]] == [0.3, 0.1]
    assert [h[0] for h in d["holds"]] == ["faces A·B"]


def test_a_broken_cloud_cache_never_stops_the_precheck(project):
    from cloudet.data.settings import load_settings
    from cloudet.register.precheck import precheck

    for npy in (project / "scans").glob("*/cache/register_v*.npy"):
        npy.write_bytes(b"")  # a cache cut short
    pc = precheck(project, load_settings(project).registration, face_cache={})
    assert pc.ok and all(o.why_no_faces for o in pc.overlaps)


def test_one_face_is_written_short_and_the_change_since_the_last_precheck_is_given():
    from cloudet.register.precheck import OverlapHold, PreCheck, ScanTies, changes

    one = OverlapHold("scan_5", "scan_8", (74.0, 120.0, 222.0), [("face A", "plane n ≈ +x", 0.25),
                                                                  ("face B", "plane n ≈ +x", 0.06)],
                      [("faces A·B", 74.0, "plane")], ("along faces A·B", 222.0))
    assert one.text() == "1 face (n ≈ +x, 2 parallel planes, 31% of the ICP's points): holds its normal (1σ 74 µm)"
    two = OverlapHold("scan_6", "scan_7", (72.0, 118.0, 414.0), [("face A", "plane n ≈ +z", 0.5),
                                                                  ("face B", "plane n ≈ +x", 0.1)],
                      [("face A", 72.0, "plane"), ("face B", 118.0, "plane")], ("along the line …", 414.0))
    assert two.text().startswith("holds: normal of face A (1σ 72 µm), normal of face B")
    before = PreCheck(True, "", [ScanTies("scan_11", "", t_std_um=176.0), ScanTies("scan_4", "", t_std_um=214.0)])
    now = PreCheck(True, "", [ScanTies("scan_11", "", t_std_um=240.2), ScanTies("scan_4", "", t_std_um=214.3)])
    assert changes(before, now) == {"scan_11": "176 → 240"}  # scan_4 did not move (under 1 µm)


def test_the_icp_points_found_again_are_the_icp_s_own(project):
    from cloudet.data.settings import load_settings
    from cloudet.register.overlaps import load_edges
    from cloudet.register.overlap_faces import cached_thinned_cloud, icp_points, overlap_faces
    from cloudet.data.scans import load_scans

    params = load_settings(project).registration
    scans = load_scans(project)
    by = {s.id: s for s in scans.scans}
    for (a, b), rec in load_edges(project, scans).records.items():
        A, _ = cached_thinned_cloud(project, by[b], params.voxel_mm)
        B, _ = cached_thinned_cloud(project, by[a], params.voxel_mm)
        pts, _n, r, n_corr = icp_points(B, A, rec.result.transform, overlap_mm=params.overlap_mm)
        assert (n_corr, len(pts)) == (rec.result.n_correspondences, rec.result.n_inliers)  # as the ICP counted
        assert float(np.sqrt(np.mean(r ** 2))) == pytest.approx(rec.result.rmse_mm, rel=1e-6)
        found = overlap_faces(B, A, rec.result.transform, overlap_mm=params.overlap_mm)
        assert len(found.labels) == len(found.points) == found.n_overlap and found.faces
        assert (found.labels >= 0).sum() == sum(f.n_points for f in found.faces)


@pytest.mark.rendering
def test_with_icp_overlaps_off_the_tree_and_card_say_so_without_marks(qtbot, adjusted, qapp):
    w = adjusted
    w.register_panes.summary.boxes["use_edges"].setChecked(False)
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    flags = [it.text(1) for k, it in st.items.items() if k[1]]
    assert flags and all(f == "not used (setting)" for f in flags)  # no "*", no "Next Adjust: uses it"
    assert all(it.foreground(1).color().name() != "#b00020" for k, it in st.items.items() if k[1])  # no red
    st.tree.setCurrentItem(next(it for k, it in st.items.items() if k[1]))
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert "not used (setting)" in w.register_panes.card.text() and "Adjust now: not used (setting: ICP overlaps off)" in w.register_panes.card.toolTip()
    assert "*" not in w.register_panes.card.text() and "press Adjust" not in w.register_panes.card.text()


def test_leaving_an_overlap_out_never_makes_a_precheck_sigma_smaller(project):
    from cloudet.data.settings import load_settings
    from cloudet.data.overlap_exclusions import add_edge_exclusion
    from cloudet.register.precheck import precheck

    params = load_settings(project).registration
    pc = precheck(project, params, face_cache={})
    assert pc.weights and all(v == 1.0 for v in pc.weights.values()), pc.weights  # the prior σ: no VCE
    before = {r.scan: r.t_std_um for r in pc.scans}
    add_edge_exclusion(project, "a", "c", "", reason_required=False)
    after = {r.scan: r.t_std_um for r in precheck(project, params, face_cache={}).scans}
    moved = {s: (before[s], after[s]) for s in before if before[s] is not None}
    assert all(b2 >= b1 - 1e-9 for b1, b2 in moved.values()), moved  # the prior σ: never smaller
    assert any(b2 > b1 + 1e-6 for b1, b2 in moved.values())  # and some larger


@pytest.mark.rendering
def test_an_overlap_card_s_test_line_is_the_test_s_own_chi2(adjusted, qapp):
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    r = next(r for r in st.rows if r.test_p is not None)
    r.chi2_dof, r.test_chi2, r.test_dof = 0.9, 30.0, 6  # the fit's χ²/dof and the test's differ
    item = next(it for k, it in st.items.items() if k[1] == r.pair)
    st.tree.clearSelection()
    st.tree.setCurrentItem(item)
    st.selected(item)
    assert "test:" in w.register_panes.card.text() and "χ²/dof 5.00, p" in w.register_panes.card.text()
    assert "residuals in the solution's fit: χ²/dof 0.90" in w.register_panes.card.toolTip()
