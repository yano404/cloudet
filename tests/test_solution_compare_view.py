from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from window_actions import wait_for_result
from adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls


@pytest.mark.rendering
@pytest.mark.parametrize("used_first", [True, False])
def test_compare_the_two_is_available_in_either_selection_order(qtbot, adjusted, used_first):
    from PySide6.QtCore import QPoint, Qt

    from cloudet.gui.register.solutions import NAME
    from cloudet.data.registration_files import ACTIVE_SOLUTION

    window = adjusted
    window.show()
    saved = adjust_and_save(window, qtbot, "Alternative")
    panes = window.register_panes
    solutions = panes.solutions_tab
    panes.tabs.setCurrentWidget(solutions.page)
    tree = solutions.tree
    first, second = (ACTIVE_SOLUTION, saved) if used_first else (saved, ACTIVE_SOLUTION)

    def click_row(solution, modifiers=Qt.NoModifier):
        rect = tree.visualItemRect(solutions.items[solution])
        x = tree.columnViewportPosition(NAME) + tree.columnWidth(NAME) // 2
        qtbot.mouseClick(tree.viewport(), Qt.LeftButton, modifiers, pos=QPoint(x, rect.center().y()))

    click_row(first)
    click_row(second, Qt.ControlModifier)

    assert set(solutions.chosen()) == {saved, ACTIVE_SOLUTION}
    assert [panes.card_buttons.itemAt(i).widget().text() for i in range(panes.card_buttons.count())] == ["Compare the two"]


@pytest.mark.rendering
def test_compare_still_predicts_after_the_next_adjusts_settings_changed(qtbot, adjusted, qapp):
    w = adjusted
    base = adjust_and_save(w, qtbot, "base")
    w.register_panes.scans_tab.exclude(("a", "c"), "trial")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    trial = adjust_and_save(w, qtbot, "no a–c")
    w.register_panes.summary.boxes["hold_sticker_normal"].setChecked(True)  # the next Adjust's settings: not the trial's
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    from cloudet.register.solution_comparison import compare_solutions

    res = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, base, trial)
    assert res["left_out"] and res["left_out"][0]["rows"][0][1] is not None, res["left_out"]


@pytest.mark.rendering
def test_compare_shows_a_cone_left_out_and_tests_what_each_leaves_out_both_ways(qtbot, adjusted, qapp):
    from cloudet.register.solution_comparison import compare_solutions
    from cloudet.register.use_switch import set_use
    from cloudet.data.markers import MarkerSet, Observation, save_markers

    w = adjusted
    save_markers(w.project_state.view.root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0)),
                                            Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                            Observation("c", "T1", (2100.0, -400.0, 1100.0))], sigma_mm=0.03))
    w.files.refresh_from_disk()
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    s1 = adjust_and_save(w, qtbot, "all")
    w.register_panes.scans_tab.exclude(("a", "b"), "")
    set_use(w.project_state.view.root, ("cone", "c", "T1"), False)
    w.files.refresh_from_disk()
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    s2 = adjust_and_save(w, qtbot, "no a–b, no T1@c")
    w.register_panes.scans_tab.include(("a", "b"))
    w.register_panes.scans_tab.exclude(("a", "c"), "")
    set_use(w.project_state.view.root, ("cone", "c", "T1"), True)
    w.files.refresh_from_disk()
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    s3 = adjust_and_save(w, qtbot, "no a–c")
    res = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, s1, s2)
    assert any(d[0] == "cones used" and "T1@c" in d[1] for d in res["differs"])  # the cone unticked
    rows = [r[0] for b in res["left_out"] for r in b["rows"]]
    assert "cone T1 in c" in rows and "overlap a ↔ b" in rows
    both = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, s2, s3)
    assert {b["leaver"] for b in both["left_out"]} == {s2, s3}  # each leaves out what the other uses


@pytest.mark.rendering
def test_a_second_compare_while_one_runs_is_refused(qtbot, adjusted, qapp, monkeypatch):
    from threading import Event

    from cloudet.register import solution_comparison
    from cloudet.gui.common.errors import UserError

    real = solution_comparison.compare_solutions
    release = Event()

    def compare_after_release(*args, **kwargs):
        assert release.wait(15), "the test did not release Compare"
        return real(*args, **kwargs)

    monkeypatch.setattr(solution_comparison, "compare_solutions", compare_after_release)
    w = adjusted
    adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    w.register_panes.solutions_tab.refresh()
    w.register_panes.solutions_tab.tree.setCurrentItem(w.register_panes.solutions_tab.items[w.project_state.view.solution])
    w.registration.compare()
    try:
        with pytest.raises(UserError, match="running already"):
            w.registration.compare()
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)


def test_compare_aligns_the_two_solutions_so_a_common_motion_is_no_difference():
    from scipy.spatial.transform import Rotation

    from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, aligned_moves

    rng = np.random.default_rng(2)
    Ta, pts, centres = {}, {}, {}
    for i, s in enumerate(["s1", "s2", "s3", "s4"]):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec(rng.normal(scale=0.3, size=3)).as_matrix()
        T[:3, 3] = rng.normal(scale=2000, size=3)
        Ta[s] = T
        lo = rng.normal(scale=500, size=3)
        hi = lo + rng.uniform(300, 1500, 3)
        pts[s] = np.vstack([[[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                            [(lo + hi) / 2]])
        centres[s] = (lo + hi) / 2
    M = np.eye(4)  # another frame: 3 m and 68° away
    M[:3, :3] = Rotation.from_euler("z", 68, degrees=True).as_matrix()
    M[:3, 3] = [3000.0, -1500.0, 800.0]
    Tb = {s: M @ T for s, T in Ta.items()}
    al = aligned_moves(Ta, Tb, pts, centres)
    assert al.mode == ALIGN_ALL
    assert all(np.linalg.norm(d) < 1e-6 and np.linalg.norm(r) < 1e-6 for _s, d, r in al.moves)  # no difference
    assert al.turn_urad == pytest.approx(np.radians(68) * 1e6, rel=1e-6)  # the motion is the common shift
    assert np.allclose(al.G, np.linalg.inv(M), atol=1e-9)
    fx = aligned_moves(Ta, Tb, pts, centres, mode=ALIGN_FIXED, fixed="s1")
    assert all(np.linalg.norm(d) < 1e-6 for _s, d, _r in fx.moves) and fx.mode == ALIGN_FIXED
    # one scan moved 300 µm along +x of a's frame: it alone differs (by all scans, a little spread over the rest)
    Tc = dict(Tb)
    Tc["s3"] = M @ (np.r_[np.c_[np.eye(3), [0.3, 0.0, 0.0]], [[0, 0, 0, 1]]] @ Ta["s3"])
    one = aligned_moves(Ta, Tc, pts, centres, mode=ALIGN_FIXED, fixed="s1")
    assert one.moves[0][0] == "s3" and np.allclose(one.moves[0][1], [300.0, 0.0, 0.0], atol=1e-6)
    assert all(np.linalg.norm(d) < 1e-6 for s, d, _r in one.moves if s != "s3")


@pytest.mark.rendering
def test_a_dock_is_never_brought_forward_outside_register_and_compare_judges_its_pair(qtbot, adjusted, qapp):
    w = adjusted
    base = adjust_and_save(w, qtbot, "base")
    other = adjust_and_save(w, qtbot, "other")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    st.tree.clearSelection()
    st.items[base].setSelected(True)
    st.items[other].setSelected(True)
    w.registration.compare()
    st.tree.clearSelection()
    st.items[base].setSelected(True)  # another pair (base against the one in use) chosen meanwhile
    w.set_workspace("mark")
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert not w.register_panes.compare_dock.isVisibleTo(w)  # Register's dock: not shown in Mark
    assert "From the previous selection." in w.register_panes.compare_dock.toolTip()
    w.set_workspace("register")


def test_the_common_shift_is_the_same_whichever_way_the_same_motion_is_found_and_never_a_mirror():
    from scipy.spatial.transform import Rotation

    from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, aligned_moves, kabsch

    rng = np.random.default_rng(4)
    Ta, pts, centres = {}, {}, {}
    for s in ("s1", "s2", "s3"):
        T = np.eye(4)
        T[:3, 3] = rng.normal(scale=1000, size=3)
        Ta[s] = T
        pts[s] = rng.normal(scale=300, size=(9, 3))
        centres[s] = pts[s][-1]
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("z", 5, degrees=True).as_matrix()
    M[:3, 3] = [100.0, 0.0, 0.0]
    Tb = {s: M @ T for s, T in Ta.items()}
    a = aligned_moves(Ta, Tb, pts, centres, mode=ALIGN_ALL)
    f = aligned_moves(Ta, Tb, pts, centres, mode=ALIGN_FIXED, fixed="s1")
    assert np.allclose(a.G, f.G) and a.shift_um == pytest.approx(f.shift_um, rel=1e-9)
    P = rng.normal(size=(20, 3))
    G = kabsch(P, P * np.array([1.0, 1.0, -1.0]))  # a mirror image: the best rotation, never a reflection
    assert np.linalg.det(G[:3, :3]) == pytest.approx(1.0)


@pytest.mark.rendering
def test_the_table_s_d_are_each_placement_s_own(qtbot, adjusted, qapp):
    from cloudet.register.overlap_residuals import FaceD
    from cloudet.register.overlap_faces import cached_thinned_cloud, named_faces

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentItem(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    by = {s.id: s for s in w.project_state.view.scans.scans}
    src = cached_thinned_cloud(w.project_state.view.root, by[lk.source], w.project_state.view.settings.registration.voxel_mm)[0]
    tgt = cached_thinned_cloud(w.project_state.view.root, by[lk.target], w.project_state.view.settings.registration.voxel_mm)[0]
    f = named_faces(lk.found)[0]
    fd = FaceD(src, tgt, lk.icp, lk.found, lk.found.faces.index(f))
    T = w.project_state.view.transforms
    joint = np.linalg.inv(T[lk.target]) @ T[lk.source]
    assert st.d2[0][0] == pytest.approx(fd.d_um(joint)) and st.d2[0][1] == pytest.approx(fd.d_um(lk.icp))


def test_compare_scales_are_1_2_5_times_a_power_of_ten():
    from cloudet.gui.register.comparison_marks import _scale, _scale_up

    for raw in (0.3, 3, 30, 48, 300, 1234):
        for k in (_scale(raw), _scale_up(raw)):
            m = k / 10 ** np.floor(np.log10(k) + 1e-9)
            assert round(m, 6) in (1, 2, 5), (raw, k)
        assert _scale(raw) <= raw <= _scale_up(raw) * (1 + 1e-9)
    assert _scale_up(48) == 50 and _scale_up(30) == 50 and _scale_up(3) == 5


def test_the_compare_scan_column_sorts_by_number():
    from cloudet.gui.register.comparison import _natural

    assert sorted(["scan_10", "scan_2", "scan_1a", "scan_1"], key=_natural) == ["scan_1", "scan_1a", "scan_2", "scan_10"]
