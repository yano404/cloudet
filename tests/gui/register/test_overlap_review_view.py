from __future__ import annotations

from dataclasses import replace
from threading import Event

import numpy as np
import pytest

pytest.importorskip("open3d")

from tests.support.window_actions import wait_for_result
from PySide6.QtCore import Qt

from cloudet.data.settings import load_settings, save_settings
from cloudet.gui.common.jobs import JobName
from cloudet.gui.common.scene_content import CameraFit
from cloudet.register import overlap_review
from tests.support.adjustment_window_testbed import adjusted, project, qapp, walls


@pytest.mark.rendering
def test_both_placements_show_faces(qtbot, adjusted, qapp, monkeypatch):
    """Overlap faces can be reviewed in both placements."""
    from cloudet.data.settings import load_settings
    from cloudet.register import face_gap
    from cloudet.register.overlap_faces import named_faces

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentIndex(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    assert lk is not None and lk.found.n_overlap > 0 and lk.found.faces
    scene = w.placed_view.content
    assert scene.clouds and scene.scan_opacity < 0.5  # the ICP's points over the faint scans
    assert sum(len(cloud.points) for cloud in scene.clouds) == lk.found.n_overlap  # every ICP point drawn
    shown = named_faces(lk.found)
    assert len({cloud.colour for cloud in scene.clouds}) == len(shown) + (1 if (st.overlap_card.look_labels < 0).any() else 0)  # distinct
    text = w.register_panes.card.text()
    assert "ICP: " in text and " pairs (" in text and "d over the ICP's points (2 mm)" in text
    t = w.register_panes.card_table
    assert t.isVisibleTo(w) and t.model().rowCount() == len(shown) and t.model().headerData(3, Qt.Horizontal) == "d · Solution"
    assert "d over the ICP's points (2 mm)" in w.register_panes.card.text()
    # every row's d filled before any Review (from the ICP's 2 mm points), both placements
    assert all(t.model().index(i, j).data().endswith("µm") or t.model().index(i, j).data() == "—" for i in range(t.model().rowCount())
               for j in (3, 4))
    n_cached = len(w.register_panes.scans_tab.overlap_card.face_residuals)
    st.overlap_card.show_look(lk)  # the same overlap again: nothing computed again
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert len(w.register_panes.scans_tab.overlap_card.face_residuals) == n_cached and t.model().index(0, 3).data().endswith("µm")
    assert not any(k.startswith("Review face") for k in w.register_panes.card_button)  # a table, not a button per face
    t.selectRow(0)  # a face chosen: its Review
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    fr = w.register_panes.face_review
    assert fr.matches_selection and fr.placement == "joint" and fr.rows  # the legend: each scan's d and 1σ
    assert "face A of" in w.register_panes.review_dock.toolTip() and "From the previous selection." not in w.register_panes.review_dock.toolTip()
    assert "Solution" in fr.head.toolTip() and "d over the whole face" in fr.head.toolTip()
    assert fr.review.face is not None and fr.review.zoom is not None
    assert len(w.placed_view.overlay_lines) == 2  # the two section lines in 3D
    assert w.register_panes.card_table.model().index(0, 3).data().endswith("µm")  # its d in the table (from the start)
    assert w.placed_view.content.fit is CameraFit.KEEP and "face A chosen" in w.placed_view.content.label  # the face strong
    big = [cloud for cloud in w.placed_view.content.clouds if cloud.size == 7]
    assert len(big) == 1 and len(big[0].points) == int((st.overlap_card.look_labels == 0).sum())
    fr.place["alone"].click()
    assert "Computing ICP only" in w.work_indicator.toolTip()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert fr.placement == "alone" and "ICP only = this overlap's ICP (all its points" in fr.head.toolTip() and fr.rows
    assert w.register_panes.card_table.model().index(0, 4).data().endswith("µm")
    st.overlap_card.picked_in_3d(0)  # a coloured face clicked in 3D: its Review
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert fr.face_index == 0 and fr.placement == "joint"

    before, reviewed_look = fr.review.face, fr.look
    reviewed_bands = []
    real = face_gap.face_gap_project

    def record_band(*args, options, **kwargs):
        reviewed_bands.append(options.regions.band_mm)
        return real(*args, options=options, **kwargs)

    monkeypatch.setattr(face_gap, "face_gap_project", record_band)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.register_settings.page)
    settings = w.register_panes.register_settings
    editor = settings.editors["v", "review_band_mm"]
    assert editor.value() == 3.0
    editor.setValue(2.0)
    assert load_settings(w.project_state.view.root).rules.review_band_mm == 3.0
    messages = []
    w.statusBar().messageChanged.connect(messages.append)
    settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert load_settings(w.project_state.view.root).rules.review_band_mm == 2.0
    assert reviewed_bands == [2.0]
    assert fr.review.face is not before and fr.look is reviewed_look and fr.face_index == 0
    assert w.register_panes.tabs.currentWidget() is settings.page
    assert any("Review updated with points within 2 mm" in message for message in messages)


@pytest.mark.rendering
def test_pair_uses_icp_placement(qtbot, adjusted, qapp, monkeypatch):
    """This overlap alone places the source by the icp."""
    import numpy as np

    from cloudet.register import overlap_review
    from cloudet.register import face_gap

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentIndex(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    lk = st.look_result
    seen = {}

    from cloudet.data.pose_files import read_pose_snapshot

    def spy(*args, placement, **kwargs):
        seen[len(seen)] = placement.transforms
        raise ValueError("stop here")
    monkeypatch.setattr(face_gap, "face_gap_project", spy)
    T = w.project_state.view.transforms
    for place in ("joint", "alone"):
        seen.clear()
        with pytest.raises(ValueError):
            overlap_review.face_review(w.project_state.view.root, lk, 0, place, read_pose_snapshot(w.project_state.view.root))
        tr = next(iter(seen.values()))
        assert tr is not None
        want = T[lk.target] @ lk.icp if place == "alone" else T[lk.source]
        np.testing.assert_allclose(tr[lk.source], want)
        np.testing.assert_allclose(tr[lk.target], T[lk.target])


@pytest.mark.rendering
def test_late_review_keeps_new_selection(qtbot, adjusted, qapp):
    """A review finishing after another overlap is chosen is not shown."""
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    keys = [k for k in st.items if k[1]]
    st.tree.setCurrentIndex(st.items[keys[0]])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    st.review_face(0, "joint")
    st.tree.setCurrentIndex(st.items[next(k for k in keys if set(k[1]) != set(keys[0][1]))])  # another, meanwhile
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.face_review.look is None or not w.register_panes.face_review.matches_selection  # not shown as the current one


@pytest.fixture(scope="module")
def cylinder_review_result(tmp_path_factory):
    from cloudet.register.cylinder_surface import cylinder_review
    from cloudet.register.overlap_review import OverlapLook
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.scans import Scan, ScanSet, save_scans
    from cloudet.register.overlap_faces import OverlapFaceOptions, overlap_faces

    rng = np.random.default_rng(5)
    angles = rng.uniform(0, np.pi, 60_000)
    axis_points = rng.uniform(0, 300, 60_000)

    def cylinder(radius):
        return np.c_[radius * np.cos(angles), axis_points, radius * np.sin(angles)] + [1000.0, 0.0, 0.0]

    root = tmp_path_factory.mktemp("cylinder")
    (root / "ply").mkdir()
    target, source = cylinder(120.0), cylinder(120.2)
    write_ply_xyz(root / "ply" / "t.ply", target)
    write_ply_xyz(root / "ply" / "s.ply", source)
    save_scans(root, ScanSet([Scan("t", "ply/t.ply", fixed=True), Scan("s", "ply/s.ply")]))
    found = overlap_faces(source, target, np.eye(4), options=OverlapFaceOptions(overlap_mm=3.0))
    surface = found.faces[0]
    assert surface.kind == "cylinder" and surface.radius_mm == pytest.approx(120.1, abs=0.2)
    look = OverlapLook("s", "t", np.eye(4), found)
    poses = {"s": np.eye(4), "t": np.eye(4)}
    return surface, *cylinder_review(root, look, surface, poses)


def test_cylinder_reports_radial_gap(cylinder_review_result):
    """Cylinder review reports radial differences."""
    _, _, gaps, _ = cylinder_review_result
    assert gaps["s"].summary["median_um"] == pytest.approx(200, abs=20)
    assert gaps["t"].summary["median_um"] == pytest.approx(-200, abs=20)
    assert not any(key.startswith("tilt_") for gap in gaps.values() for key in gap.summary)


def test_map_unrolls_circumference(cylinder_review_result):
    """Cylinder map unrolls the circumference."""
    surface, face, _, to_world = cylinder_review_result
    assert np.ptp(face.uvh[:, 0]) > 300
    point = to_world(0.0, 0.0)
    assert abs(np.hypot(point[0] - 1000.0, point[2]) - surface.radius_mm) < 0.5


def test_legend_names_radial_directions(cylinder_review_result):
    """Cylinder legend describes radial directions."""
    from cloudet.register.face_plot import legend_entries
    from cloudet.surfaces.face_sampling import datum_words

    _, face, gaps, _ = cylinder_review_result
    assert face.surface == "cylinder" and "the cylinder" in datum_words(face, short=True)
    rows, _ = legend_entries(face, list(gaps.values()))
    assert all("outside" in row.short or "inside" in row.short for row in rows)


@pytest.mark.rendering
def test_review_displays_cylinder_sections(adjusted, qapp, cylinder_review_result):
    from cloudet.register.review_presentation import overlap_presentation

    _, face, gaps, to_world = cylinder_review_result
    review = adjusted.register_panes.face_review.review
    transforms = {"s": np.eye(4), "t": np.eye(4)}
    review.show(overlap_presentation(face, gaps, ("t", "s"), transforms, to_world))
    assert "cylinder" in review.legend_list.item(0).text()
    assert review.current_section("u") is not None and len(review.section_lines()) == 2


@pytest.mark.rendering
def test_apply_refreshes_cylinder_band(qtbot, adjusted, qapp, monkeypatch):
    """Apply refreshes the displayed cylinder with the saved band."""
    from cloudet.register import overlap_review
    from cloudet.data.settings import load_settings
    from cloudet.register.overlap_faces import FacesFound, OverlapFace
    from cloudet.surfaces.face_sampling import OverlapFaceSamples

    w = adjusted
    view = w.register_panes.face_review
    cylinder = OverlapFace((0, 1, 0), 100, (0, 0, 0), kind="cylinder", radius_mm=120)
    look = overlap_review.OverlapLook("a", "b", np.eye(4), FacesFound([cylinder], 100))
    view.look = look
    view.placement = "alone"
    seen_bands, completed = [], []
    origin = np.zeros(3)
    normal, along_arc, along_axis = np.eye(3)
    bins = np.array([0])
    result = OverlapFaceSamples("b", origin, origin, normal, along_arc, along_axis, 5.0, 1, 0.0,
                  False, bins, bins, np.zeros(1), origin[None, :], bins,
                  surface="cylinder", radius_mm=120)

    def review_cylinder(_root, _look, face, _transforms, *, band_mm, **_kwargs):
        assert face is cylinder
        seen_bands.append(band_mm)
        return result, {}, None

    def show_review(look_now, index, placement, face, *_args, **_kwargs):
        completed.append((look_now is look, index, placement, face.surface, face.compute_backend))

    monkeypatch.setattr(overlap_review, "cylinder_review", review_cylinder)
    monkeypatch.setattr(view, "show_review", show_review)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.register_settings.page)
    w.register_panes.register_settings.editors["v", "review_band_mm"].setValue(1.0)
    w.register_panes.register_settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert load_settings(w.project_state.view.root).rules.review_band_mm == 1.0
    assert seen_bands == [1.0]
    assert completed == [(True, 0, "alone", "cylinder", "numpy")]


@pytest.fixture
def reviewed_overlap(qtbot, adjusted, qapp):
    from PySide6.QtCore import Qt

    window = adjusted
    panes = window.register_panes
    scans = panes.scans_tab
    panes.tabs.setCurrentWidget(scans.page)
    items = [item for item in scans.items.values()
             if (data := item.data(Qt.UserRole)) and data[0] == "overlap"]
    scans.tree.setCurrentIndex(items[0])
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    panes.card_table.selectRow(0)
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert panes.face_review.matches_selection and len(window.placed_view.overlay_lines) == 2
    return window, items[1]


@pytest.mark.rendering
def test_reopened_pane_shows_the_latest_face(reviewed_overlap, qtbot, monkeypatch):
    window, _ = reviewed_overlap
    window.show()
    window.dockset.raise_("review")
    panes = window.register_panes
    dock = panes.review_dock
    review = panes.face_review
    started, release = Event(), Event()
    calculate = overlap_review.face_review

    def held_face(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "face_review", held_face)
    try:
        review.place["alone"].click()
        wait_for_result(qtbot, started.is_set)
        assert dock.close()
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    assert dock.isHidden()
    assert review.placement == "joint"

    dock.toggleViewAction().trigger()

    assert dock.isVisible()
    assert review.placement == "alone"


@pytest.mark.rendering
def test_selecting_face_opens_closed_pane(reviewed_overlap, qtbot):
    window, _ = reviewed_overlap
    window.show()
    panes = window.register_panes
    panes.review_dock.close()

    panes.scans_tab.review_face(0, "alone")
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    assert panes.review_dock.isVisible()


@pytest.mark.rendering
def test_redraw_keeps_section_lines(reviewed_overlap):
    """Redrawing the current overlap keeps its section lines."""
    window, _ = reviewed_overlap
    window.placed_view.redraw()
    if window.view3d.plotter is not None:
        names = window.view3d.plotter.renderer.actors
        assert {name for name in names if name.startswith("scene:('section',")} == {
            "scene:('section', 0)", "scene:('section', 1)",
        }


@pytest.fixture
def window_with_previous_review(qtbot, reviewed_overlap):
    window, other = reviewed_overlap
    window.placed_view.redraw()
    window.register_panes.scans_tab.tree.setCurrentIndex(other)
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)
    return window


@pytest.mark.rendering
def test_overlap_switch_marks_review_stale(window_with_previous_review):
    """Switching overlaps marks the review as previous."""
    window = window_with_previous_review
    panes = window.register_panes
    assert window.placed_view.overlay_lines == [] and not panes.face_review.isEnabled()
    assert "From the previous selection." in panes.review_dock.toolTip()
    assert "face A of" in panes.review_dock.toolTip()


@pytest.mark.rendering
def test_stale_review_cannot_draw_elsewhere(window_with_previous_review):
    """Previous review cannot draw on another overlap."""
    window = window_with_previous_review
    window.register_panes.face_review.review.step("v", 1)
    assert window.placed_view.overlay_lines == []


@pytest.mark.rendering
def test_review_request_survives_use_switch(qtbot, adjusted, qapp):
    """A review asked for just before a use switch still comes."""
    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    key = next(k for k in st.items if k[1] and set(k[1]) == {"a", "b"})
    st.tree.setCurrentIndex(st.items[key])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    w.register_panes.card_table.selectRow(0)  # the Review asked for …
    w.register_panes.card_check.setChecked(not w.register_panes.card_check.isChecked())  # … and the use switched before it comes
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.face_review.matches_selection and w.register_panes.face_review.rows


@pytest.mark.rendering
def test_late_result_keeps_current_selection(qtbot, adjusted, qapp, monkeypatch):
    """Results finishing after another row is chosen never take the card or the review."""
    from threading import Event

    from PySide6.QtCore import Qt

    from cloudet.register import overlap_review

    w = adjusted
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    from cloudet.register import overlap_residuals

    real_d, real_look = overlap_residuals.faces_d, overlap_review.look_at_overlap
    release_faces = Event()

    def faces_after_release(*args, **kwargs):
        assert release_faces.wait(15), "the test did not release face residuals"
        return real_d(*args, **kwargs)

    monkeypatch.setattr(overlap_residuals, "faces_d", faces_after_release)
    keys = [k for k in st.items if (d := st.items[k].data(Qt.UserRole)) and d[0] == "overlap"]
    st.tree.setCurrentIndex(st.items[keys[0]])
    try:
        wait_for_result(qtbot, lambda: st.look_result is not None and JobName.OVERLAP_RESIDUALS in w.job_queue.active, timeout=60_000)
        scan_item = st.nodes["scan", keys[0][0]]
        st.tree.setCurrentIndex(scan_item)
        assert scan_item.data(Qt.UserRole)[0] == "scan"
    finally:
        release_faces.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert "SCAN " in w.register_panes.card.text() and not w.register_panes.card_table.isVisible()
    # a Review finishing after another overlap is chosen (its look slower than the Review)
    st.tree.setCurrentIndex(st.items[keys[0]])
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    release_look = Event()

    def look_after_release(*args, **kwargs):
        assert release_look.wait(60), "the test did not release the new overlap"
        return real_look(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "look_at_overlap", look_after_release)
    w.register_panes.overlap_faces.clear()
    try:
        st.review_face(0, "joint")
        st.tree.setCurrentIndex(st.items[keys[1]])
        wait_for_result(qtbot, lambda: JobName.REVIEW not in w.job_queue.active, timeout=60_000)
    finally:
        release_look.set()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert not w.register_panes.face_review.matches_selection and "From the previous selection." in w.register_panes.review_dock.toolTip() \
        or w.register_panes.face_review.look is None


@pytest.mark.rendering
def test_return_shows_completed_faces(qtbot, adjusted, qapp, monkeypatch):
    """Overlap faces are presented on return to register."""
    from threading import Event

    from cloudet.gui.common.jobs import JobName
    from cloudet.register import overlap_review

    window = adjusted
    panes = window.register_panes
    positions = panes.scans_tab
    started, release = Event(), Event()
    calculate = overlap_review.look_at_overlap

    def held_overlap(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "look_at_overlap", held_overlap)
    panes.tabs.setCurrentWidget(positions.page)
    window.register_panes.select_overlap(("a", "b"))
    try:
        qtbot.waitUntil(started.is_set)
        window.set_workspace("mark")
    finally:
        release.set()
    qtbot.waitUntil(lambda: JobName.OVERLAP_FACES not in window.job_queue.active, timeout=120_000)
    assert positions.look_result is None

    window.set_workspace("register")

    qtbot.waitUntil(lambda: positions.look_result is not None, timeout=120_000)
    assert panes.card_table.model().rowCount() > 0


@pytest.mark.rendering
@pytest.mark.parametrize("section,changes,count", [
    ("rules", {"suspect_p": 0.02}, 0),
    ("rules", {"review_band_mm": 2.0}, 1),
    ("registration", {"face_gap_surface_sigma_mm": 1.0}, 1),
    ("registration", {"face_gap_block_mm": 25.0}, 1),
    ("detection", {"final_refit_tolerance": 0.02}, 1),
])
def test_only_fit_settings_expire_result(reviewed_overlap, qtbot, monkeypatch, section, changes, count):
    window, _ = reviewed_overlap
    root = window.project_state.view.root
    settings = load_settings(root)
    called = []
    calculate = overlap_review.face_review

    def watched(*args, **kwargs):
        called.append(True)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(overlap_review, "face_review", watched)
    save_settings(root, replace(settings, **{section: replace(getattr(settings, section), **changes)}))
    window.files.refresh_from_disk()
    window.register_panes.scans_tab.review_face(0, "joint")
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=60_000)

    assert len(called) == count
