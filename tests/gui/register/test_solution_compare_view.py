from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("open3d")

from PySide6.QtCore import QItemSelectionModel, QPoint, Qt
from scipy.spatial.transform import Rotation

from cloudet.core.se3 import make_transform, so3_exp
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.record_items import KEY_ROLE
from cloudet.gui.register.comparison import CompareView
from cloudet.gui.register.comparison_marks import comparison_marks
from cloudet.gui.register.solutions import NAME
from cloudet.register import solution_comparison
from cloudet.register.overlap_cache import read_overlap_points
from cloudet.register.overlap_faces import named_faces
from cloudet.register.overlap_residuals import OverlapResidual
from cloudet.register.solution_align import (
    ALIGN_ALL,
    ALIGN_FIXED,
    AlignmentLimit,
    aligned_moves,
    kabsch,
)
from cloudet.register.solution_comparison import compare_solutions
from cloudet.register.use_switch import set_use
from tests.support.adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls
from tests.support.window_actions import wait_for_result


@pytest.mark.rendering
@pytest.mark.parametrize("used_first", [True, False])
def test_either_selection_order_can_compare(qtbot, adjusted, used_first):
    """Compare the two is available in either selection order."""

    window = adjusted
    window.show()
    saved = adjust_and_save(window, qtbot, "Alternative")
    panes = window.register_panes
    solutions = panes.solutions_tab
    panes.tabs.setCurrentWidget(solutions.page)
    tree = solutions.tree
    first, second = (ACTIVE_SOLUTION, saved) if used_first else (saved, ACTIVE_SOLUTION)

    def click_row(solution, modifiers=Qt.NoModifier):
        rect = tree.visualRect(solutions.solution_index(solution, NAME))
        x = tree.columnViewportPosition(NAME) + tree.columnWidth(NAME) // 2
        qtbot.mouseClick(tree.viewport(), Qt.LeftButton, modifiers, pos=QPoint(x, rect.center().y()))

    click_row(first)
    click_row(second, Qt.ControlModifier)

    assert set(solutions.chosen()) == {saved, ACTIVE_SOLUTION}
    assert [panes.card_buttons.itemAt(i).widget().text() for i in range(panes.card_buttons.count())] == ["Compare the two"]


@pytest.mark.rendering
def test_changed_settings_keep_prediction(qtbot, adjusted, qapp):
    """Compare still predicts after the next adjusts settings changed."""
    w = adjusted
    base = adjust_and_save(w, qtbot, "base")
    w.register_panes.scans_tab.exclude(("a", "c"), "trial")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    trial = adjust_and_save(w, qtbot, "no a–c")
    w.register_panes.summary.boxes["hold_sticker_normal"].setChecked(True)  # the next Adjust's settings: not the trial's
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)

    res = compare_solutions(w.project_state.view.root, w.project_state.view.settings.registration, base, trial)
    assert res["left_out"] and res["left_out"][0]["rows"][0][1] is not None, res["left_out"]


@pytest.fixture
def comparison_variants(qtbot, adjusted, qapp):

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
    return w.project_state.view.root, w.project_state.view.settings.registration, s1, s2, s3

@pytest.mark.rendering
def test_lists_one_sided_cone_exclusions(comparison_variants):
    """Comparison lists cone excluded from one solution."""

    root, config, full, without_cone, _ = comparison_variants
    comparison = compare_solutions(root, config, full, without_cone)
    assert any(kind == "cones used" and "T1@c" in details for kind, details, _ in comparison["differs"])
    rows = [row[0] for group in comparison["left_out"] for row in group["rows"]]
    assert "cone T1 in c" in rows and "overlap a ↔ b" in rows


@pytest.mark.rendering
def test_checks_exclusions_both_ways(comparison_variants):
    """Comparison tests exclusions in both directions."""

    root, config, _, first, second = comparison_variants
    comparison = compare_solutions(root, config, first, second)
    assert {group["leaver"] for group in comparison["left_out"]} == {first, second}


@pytest.mark.rendering
def test_refuses_overlapping_comparisons(qtbot, adjusted, qapp, monkeypatch):
    """A second compare while one runs is refused."""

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
    solutions = w.register_panes.solutions_tab
    solutions.tree.setCurrentIndex(solutions.solution_index(w.project_state.view.solution))
    w.registration.compare()
    try:
        with pytest.raises(UserError, match="running already"):
            w.registration.compare()
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)


def test_alignment_removes_shared_motion():
    """Compare aligns the two solutions so a common motion is no difference."""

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


@pytest.fixture
def comparison_in_flight(qtbot, adjusted, qapp, monkeypatch):

    window = adjusted
    base = adjust_and_save(window, qtbot, "base")
    other = adjust_and_save(window, qtbot, "other")
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    solutions.tree.clearSelection()
    solutions.tree.selectionModel().select(
        solutions.solution_index(base), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    solutions.tree.selectionModel().select(
        solutions.solution_index(other), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    started, release = Event(), Event()
    compare = solution_comparison.compare_solutions

    def held_comparison(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return compare(*args, **kwargs)

    monkeypatch.setattr(solution_comparison, "compare_solutions", held_comparison)
    window.registration.compare()
    try:
        wait_for_result(qtbot, started.is_set)
        yield window, (base, other), release
    finally:
        release.set()
        wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)


def change_comparison_selection(window, pair):
    solutions = window.register_panes.solutions_tab
    solutions.tree.clearSelection()
    solutions.tree.selectionModel().select(
        solutions.solution_index(pair[0]), QItemSelectionModel.Select | QItemSelectionModel.Rows)


@pytest.mark.rendering
def test_compare_draws_only_in_register(comparison_in_flight, qtbot):
    """Comparison does not render outside register."""
    window, _, release = comparison_in_flight
    window.set_workspace("mark")
    release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    assert window.register_panes.compare_view.pair is None
    assert not window.register_panes.compare_dock.isVisibleTo(window)


@pytest.mark.rendering
def test_reopened_pane_shows_the_latest_pair(comparison_in_flight, qtbot):
    window, pair, release = comparison_in_flight
    window.show()
    window.dockset.raise_("compare")
    panes = window.register_panes
    dock = panes.compare_dock

    dock.toggleViewAction().trigger()
    release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert dock.isHidden()
    assert panes.compare_view.pair is None

    dock.toggleViewAction().trigger()

    assert dock.isVisible()
    assert set(panes.compare_view.pair) == set(pair)


@pytest.mark.rendering
def test_return_shows_completed_comparison(comparison_in_flight, qtbot):
    """Returning to register shows completed comparison."""
    window, pair, release = comparison_in_flight
    window.set_workspace("mark")
    release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    window.set_workspace("register")

    assert set(window.register_panes.compare_view.pair) == set(pair)


@pytest.mark.rendering
def test_return_drops_old_pair_comparison(comparison_in_flight, qtbot):
    """Returning to register discards comparison of previous pair."""
    window, pair, release = comparison_in_flight
    change_comparison_selection(window, pair)
    window.set_workspace("mark")
    release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    window.set_workspace("register")

    assert window.register_panes.compare_view.pair is None


@pytest.mark.rendering
def test_old_pair_is_labelled_stale(comparison_in_flight, qtbot):
    """Comparison for previous pair is marked stale in register."""
    window, pair, release = comparison_in_flight
    change_comparison_selection(window, pair)
    release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    assert "From the previous selection." in window.register_panes.compare_dock.toolTip()


@pytest.fixture(scope="module")
def alignment_scene():

    rng = np.random.default_rng(4)
    first, points, centres = {}, {}, {}
    for scan in ("s1", "s2", "s3"):
        transform = np.eye(4)
        transform[:3, 3] = rng.normal(scale=1000, size=3)
        first[scan] = transform
        points[scan] = rng.normal(scale=300, size=(9, 3))
        centres[scan] = points[scan][-1]
    motion = np.eye(4)
    motion[:3, :3] = Rotation.from_euler("z", 5, degrees=True).as_matrix()
    motion[:3, 3] = [100.0, 0.0, 0.0]
    second = {scan: motion @ transform for scan, transform in first.items()}
    return first, second, points, centres, rng.normal(size=(20, 3))


def test_shared_motion_ignores_alignment(alignment_scene):
    """Common motion is independent of alignment method."""

    first, second, points, centres, _ = alignment_scene
    all_scans = aligned_moves(first, second, points, centres, mode=ALIGN_ALL)
    fixed_scan = aligned_moves(first, second, points, centres, mode=ALIGN_FIXED, fixed="s1")
    assert np.allclose(all_scans.G, fixed_scan.G)
    assert all_scans.shift_um == pytest.approx(fixed_scan.shift_um, rel=1e-9)


@pytest.mark.parametrize(("count", "limit"), [(2, AlignmentLimit.TOO_FEW_CENTRES), (3, AlignmentLimit.RANK_DEFICIENT)])
def test_insufficient_geometry_uses_anchor(count, limit):
    first = {f"s{i}": make_transform(np.eye(3), [100 * i, 0, 0]) for i in range(count)}
    motion = make_transform(so3_exp([np.pi / 6, 0, 0]), [10, 20, 30])
    second = {scan: motion @ transform for scan, transform in first.items()}
    box = np.array([[x, y, z] for x in (-10., 10.) for y in (-10., 10.) for z in (-10., 10.)])
    points = {scan: box for scan in first}
    result = aligned_moves(first, second, points, {}, fixed="s1")
    assert (result.mode, result.anchor, result.limit) == (ALIGN_FIXED, "s1", limit)
    assert all(np.linalg.norm(delta) < 1e-8 and np.linalg.norm(rotation) < 1e-8
               for _, delta, rotation in result.moves)


def test_mirrored_points_use_proper_rotation(alignment_scene):
    """Alignment of mirrored points uses proper rotation."""

    *_, points = alignment_scene
    alignment = kabsch(points, points * np.array([1.0, 1.0, -1.0]))
    assert np.linalg.det(alignment[:3, :3]) == pytest.approx(1.0)


@pytest.mark.rendering
def test_table_keeps_each_placements_degrees(qtbot, adjusted, qapp):
    """The table s d are each placement s own."""
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentIndex(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    by = {s.id: s for s in w.project_state.view.scans.scans}
    src = read_overlap_points(w.project_state.view.root, by[lk.source], w.project_state.view.settings.registration.voxel_mm).points
    tgt = read_overlap_points(w.project_state.view.root, by[lk.target], w.project_state.view.settings.registration.voxel_mm).points
    f = named_faces(lk.found)[0]
    fd = OverlapResidual(src, tgt, lk.icp, lk.found, lk.found.faces.index(f))
    T = w.project_state.view.transforms
    joint = np.linalg.inv(T[lk.target]) @ T[lk.source]
    assert st.overlap_card.d2[0][0] == pytest.approx(fd.median_um(joint)) and st.overlap_card.d2[0][1] == pytest.approx(fd.median_um(lk.icp))


@pytest.mark.parametrize(("raw", "upper"), ((0.3, 0.5), (3., 5.), (30., 50.), (48., 50.), (300., 500.), (1234., 2000.)))
def test_glyph_scales_use_125_steps(raw, upper):
    displacement = np.array([420000. / raw, 0., 0.])
    turning = np.array([0., raw / 0.3, 0.])
    poses = {"scan": np.eye(4)}
    result = {"moves": SimpleNamespace(moves=(("scan", displacement, turning),)),
              "align": {"Ta": poses, "centres": {}}}
    _, translation, rotation, _radius = comparison_marks(result)

    for scale in (translation, rotation):
        power = 10 ** np.floor(np.log10(scale) + 1e-9)
        assert round(scale / power, 6) in (1, 2, 5)
    assert translation <= raw and rotation == upper


@pytest.mark.parametrize(("cloud_extent", "extent", "scale"), [(150.0, 200.0, 500.0), (500.0, 500.0, 2000.0)])
def test_larger_extent_scales_marks(cloud_extent, extent, scale):
    displacement = np.array([100.0, 0., 0.])
    rotation = np.array([0., 100.0, 0.])
    poses = {name: np.eye(4) for name in ("first", "second")}
    moves = SimpleNamespace(moves=tuple((name, displacement, rotation) for name in poses))
    centres = {"first": (0., 0., 0.), "second": (200., 0., 0.)}
    result = {"moves": moves, "align": {"Ta": poses, "centres": centres}}

    _, arrow_scale, _, radius = comparison_marks(result, cloud_extent_mm=cloud_extent)

    assert (arrow_scale, radius) == (scale, 0.075 * extent)


def test_scan_column_sorts_numerically(qtbot):
    view = CompareView(SimpleNamespace(guard=lambda command: command()))
    qtbot.addWidget(view)
    poses = {name: np.eye(4) for name in ("scan_10", "scan_2", "scan_1a", "scan_1")}
    align = {"Ta": poses, "Tb": {}, "points": {}, "centres": {}, "fixed": None}
    result = {"moves": aligned_moves(**align), "align": align, "differs": (), "left_out": (), "sigmas": {}}
    view.show_result(result, "First", "Second", pair=("first", "second"))

    view.moved.sortByColumn(0, Qt.AscendingOrder)

    model = view.moved.model()
    assert [model.index(index, 0).data(KEY_ROLE) for index in range(model.rowCount())] == [
        "scan_1", "scan_1a", "scan_2", "scan_10",
    ]
