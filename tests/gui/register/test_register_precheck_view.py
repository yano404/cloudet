from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from PySide6.QtCore import Qt

from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.gui.register.precheck_view import PrecheckView
from cloudet.register.overlap_cache import read_overlap_points
from cloudet.register.overlap_faces import OverlapFaceOptions, FacesFound, OverlapFace, directions, icp_points, overlap_faces
from cloudet.register.overlaps import load_edges
from cloudet.register.precheck import OverlapHold, PreCheck, ScanTies, changes, precheck
from tests.support.window_actions import wait_for_result
from tests.support.adjustment_window_testbed import adjusted, project, qapp, walls


@pytest.fixture
def results_with_overlap_faces(project):
    cache = {}
    result = precheck(project, load_settings(project).registration, face_cache=cache)
    return result, cache


def test_orders_by_sigma_with_fixed_last(results_with_overlap_faces):
    """Scan order is largest sigma first with the fixed scan last."""
    result, _ = results_with_overlap_faces
    free = [row.t_std_um for row in result.scans if row.t_std_um is not None]
    assert free == sorted(free, reverse=True)
    assert result.scans[-1].scan == "a"


def test_summary_reports_the_largest_sigma(results_with_overlap_faces):
    result, _ = results_with_overlap_faces
    assert "weak" not in result.summary()
    assert "largest 1σ" in result.summary()


def test_links_name_overlaps_without_flags(results_with_overlap_faces):
    """Scan links name the overlaps without a weak flag."""
    result, _ = results_with_overlap_faces
    rows = {row.scan: row for row in result.scans}
    assert rows["b"].links_text().startswith("no cone · overlaps a–b, b–c")
    assert not hasattr(rows["b"], "weak")


def test_overlap_face_cache_is_populated(results_with_overlap_faces):
    _, cache = results_with_overlap_faces
    assert len(cache) == 3


def test_overlap_names_supporting_faces(results_with_overlap_faces):
    """An overlap is written by the faces it rests on."""
    result, _ = results_with_overlap_faces
    for overlap in result.overlaps:
        description = overlap.text()
        assert overlap.faces and (
            description.startswith("holds: normal of face A (1σ ") and "weakest: " in description
            or description.startswith("1 face (n ≈ ") and "holds its normal (1σ " in description
        ), description
        assert "not held" not in description and "×" not in description
    normals = {overlap.faces[0][1][:12] for overlap in result.overlaps}
    assert normals <= {f"plane n ≈ {sign}{axis}" for sign in "+-" for axis in "xyz"}


def test_cones_group_ranges_by_linked_scans():
    """Cones are written as runs of ids with the scans they tie."""
    from cloudet.register.precheck import cone_text

    cones = [("T16", ["scan_3"]), ("T18", ["scan_3"]), ("T17", ["scan_3"]), ("T19", ["scan_5", "scan_6"]),
             ("T25", ["scan_8"])]
    assert cone_text(cones) == "T16–T18 (3), T19 (5, 6), T25 (8)"


def test_weakest_direction_names_faces():

    """The weakest direction is named by the faces."""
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


def test_free_direction_follows_face():
    """The unconstrained direction lies along the face."""
    from cloudet.register.adjust import point_to_plane_information

    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(0, 500, 400), rng.uniform(0, 500, 400), np.zeros(400)]  # one plane z = 0
    H = point_to_plane_information(p, np.tile([0.0, 0.0, 1.0], (400, 1)), 0.02)
    d = directions(H, 1.0, [OverlapFace((0.0, 0.0, 1.0), 400, (250, 250, 0))])
    assert d["weakest"] == ("along face A", float("inf"))
    assert d["holds"][0][1] < 10.0  # the normal is held


@pytest.fixture
def parallel_face_directions():
    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6
    H[3:, 3:] = np.diag([1e4, 1e2, 1e3])
    first = OverlapFace((1.0, 0.0, 0.0), 300, (0, 0, 0))
    second = OverlapFace((-1.0, 0.0, 0.0), 100, (50, 0, 0))  # parallel, 50 mm away
    tiny = OverlapFace((0.0, 0.0, 1.0), 10, (0, 0, 0))  # 1 % of the overlap
    return directions(H, 1.0, FacesFound([first, second, tiny], 1000))


def test_face_shares_use_the_whole_overlap(parallel_face_directions):
    assert [round(face[2], 2) for face in parallel_face_directions["faces"]] == [0.3, 0.1]


def test_parallel_faces_hold_one_direction(parallel_face_directions):
    """Parallel faces hold only one direction."""
    assert [held[0] for held in parallel_face_directions["holds"]] == ["faces A·B"]


def test_broken_cache_does_not_stop_check(project):

    """A broken cloud cache never stops the precheck."""
    for npy in (project / "scans").glob("*/cache/register_v*.npy"):
        npy.write_bytes(b"")  # a cache cut short
    pc = precheck(project, load_settings(project).registration, face_cache={})
    assert pc.ok and all(o.why_no_faces for o in pc.overlaps)


@pytest.mark.rendering
def test_shows_one_geometry_notice(qtbot, project):
    params = load_settings(project).registration
    for path in (project / "scans").glob("*/cache/register_v*.npy"):
        path.write_bytes(b"")
    result = precheck(project, params)
    view = PrecheckView()
    qtbot.addWidget(view)
    view.show_result(result, None, params)

    assert not view.overlap_notice.isHidden()
    for hold in result.overlaps:
        row = view.table.index_for_row(frozenset((hold.source, hold.target)))
        assert row.siblingAtColumn(4).data(Qt.DisplayRole) == "—"
        assert "1σ" in row.siblingAtColumn(4).data(Qt.ToolTipRole)


def test_one_face_is_written_in_one_line():
    one = OverlapHold("scan_5", "scan_8", (74.0, 120.0, 222.0), [("face A", "plane n ≈ +x", 0.25),
                                                                  ("face B", "plane n ≈ +x", 0.06)],
                      [("faces A·B", 74.0, "plane")], ("along faces A·B", 222.0))
    assert one.text() == "1 face (n ≈ +x, 2 parallel planes, 31% of the ICP's points): holds its normal (1σ 74 µm)"



def test_face_list_distinguishes_normals():
    """Multiple faces name their distinct normals."""
    two = OverlapHold("scan_6", "scan_7", (72.0, 118.0, 414.0), [("face A", "plane n ≈ +z", 0.5),
                                                                  ("face B", "plane n ≈ +x", 0.1)],
                      [("face A", 72.0, "plane"), ("face B", 118.0, "plane")], ("along the line …", 414.0))
    assert two.text().startswith("holds: normal of face A (1σ 72 µm), normal of face B")



def test_ignores_submicrometre_changes():
    """Changes since the last result exclude submicrometre differences."""
    before = PreCheck(True, "", [ScanTies("scan_11", "", t_std_um=176.0), ScanTies("scan_4", "", t_std_um=214.0)])
    now = PreCheck(True, "", [ScanTies("scan_11", "", t_std_um=240.2), ScanTies("scan_4", "", t_std_um=214.3)])
    assert changes(before, now) == {"scan_11": "176 → 240"}  # scan_4 did not move (under 1 µm)


def test_review_reuses_own_icp_points(project):
    """The icp points found again are the icp s own."""
    params = load_settings(project).registration
    scans = load_scans(project)
    by = {s.id: s for s in scans.scans}
    for (a, b), rec in load_edges(project, scans).records.items():
        A = read_overlap_points(project, by[b], params.voxel_mm).points
        B = read_overlap_points(project, by[a], params.voxel_mm).points
        pts, _n, r, n_corr = icp_points(B, A, rec.result.transform, overlap_mm=params.overlap_mm)
        assert (n_corr, len(pts)) == (rec.result.n_correspondences, rec.result.n_inliers)  # as the ICP counted
        assert float(np.sqrt(np.mean(r ** 2))) == pytest.approx(rec.result.rmse_mm, rel=1e-6)
        found = overlap_faces(
            B,
            A,
            rec.result.transform,
            options=OverlapFaceOptions(overlap_mm=params.overlap_mm),
        )
        assert len(found.labels) == len(found.points) == found.n_overlap and found.faces
        assert (found.labels >= 0).sum() == sum(f.n_points for f in found.faces)


@pytest.fixture
def with_overlaps_disabled(qtbot, adjusted, qapp):
    window = adjusted
    panes = window.register_panes
    panes.summary.boxes["use_edges"].setChecked(False)
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    panes.tabs.setCurrentWidget(panes.scans_tab.page)
    return window


@pytest.mark.rendering
def test_tree_flags_disabled_icp(with_overlaps_disabled):
    """Tree marks overlaps as disabled by settings."""
    tab = with_overlaps_disabled.register_panes.scans_tab
    flags = [item.siblingAtColumn(1).data() for key, item in tab.items.items() if key[1]]
    assert flags and all(flag == "not used (setting)" for flag in flags)
    assert all(item.siblingAtColumn(1).data(Qt.ForegroundRole).color().name() != "#b00020" for key, item in tab.items.items() if key[1])


@pytest.mark.rendering
def test_card_explains_disabled_icp(qtbot, with_overlaps_disabled):
    """Card explains that overlaps are disabled."""
    window = with_overlaps_disabled
    panes = window.register_panes
    tab = panes.scans_tab
    tab.tree.setCurrentIndex(next(item for key, item in tab.items.items() if key[1]))
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert "not used (setting)" in panes.scans_tab.overlap_card.details.summary.text()
    assert "Adjust now: not used (setting: ICP overlaps off)" in panes.scans_tab.overlap_card.details.summary.toolTip()
    assert "*" not in panes.scans_tab.overlap_card.details.summary.text() and "press Adjust" not in panes.scans_tab.overlap_card.details.summary.text()


def test_leaving_out_cannot_lower_sigma(project):
    """Leaving an overlap out never makes a precheck sigma smaller."""
    from cloudet.data.overlap_exclusions import add_edge_exclusion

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
def test_card_reports_actual_test_chi2(adjusted, qapp):
    """An overlap card s test line is the test s own chi2."""
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    r = next(r for r in st.rows if r.test_p is not None)
    r.chi2_dof, r.test_chi2, r.test_dof = 0.9, 30.0, 6  # the fit's χ²/dof and the test's differ
    item = next(it for k, it in st.items.items() if k[1] == r.pair)
    st.tree.clearSelection()
    st.tree.setCurrentIndex(item)
    st.selected(item)
    assert "test:" in w.register_panes.scans_tab.overlap_card.details.summary.text() and "χ²/dof 5.00, p" in w.register_panes.scans_tab.overlap_card.details.summary.text()
    assert "residuals in the solution's fit: χ²/dof 0.90" in w.register_panes.scans_tab.overlap_card.details.summary.toolTip()
