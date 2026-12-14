"""The shared viewport and its unavailable-renderer behavior."""

from functools import partial

from threading import Event

import pytest

from cloudet.gui.common.scene_content import SceneContent
from cloudet.gui.common.viewport_sessions import ViewPresentation
from tests.support.photo_testbed import make_photo_window, mark_window, qapp  # noqa: F401 - fixtures
from tests.support.register_testbed import register, root
from tests.support.window_actions import tab, visible_scans


def test_mark_saves_when_3d_is_unavailable(qtbot, make_photo_window, monkeypatch):
    from PySide6.QtWidgets import QLabel

    from tests.support.project_records import load_plane_doc
    from cloudet.gui.common import render_surface

    def unavailable(*args, **kwargs):
        raise OSError("render context unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    window = make_photo_window()
    review = window.register_panes.face_review.review
    assert review.zoom is None
    assert review.proj_plot is not None
    assert any("3D view not available: render context unavailable" in label.text()
               for label in review.widget.findChildren(QLabel))
    window.actions.raise_errors = True
    window.show()
    window.set_workspace("mark")
    window.set_workspace("register")
    window.set_workspace("mark")
    page = window.mark_page
    assert len(page.state.full_points)
    assert all(dock.isVisible() for dock in (page.browser.dock, page.face.dock, page.stickers.dock))
    assert any("3D view not available: render context unavailable" in label.text()
               for label in window.view3d.findChildren(QLabel))
    model = window.project_state.mark
    circle = {"circle_index": 0, "name": "Sticker", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    plane_id = model.add_plane([0, 1, 2], fit={"circles": [circle]})
    try:
        page.browser.save_all_btn.click()
        qtbot.waitUntil(lambda: not model.is_dirty(page.state.open_scan))
        saved = load_plane_doc(page.state.project_dir, plane_id)
        assert saved["fit"]["circles"][0]["name"] == "Sticker"
    finally:
        model.discard_all()
        window.close()


@pytest.mark.rendering
def test_workspace_switch_restores_camera(mark_window):
    """Switching workspaces restores each camera."""
    view = mark_window.view3d
    view.plotter.camera_position = [(200., 50., 130.), (10., 15., 5.), (0., 0., 1.)]
    mark_camera = view.camera_state().position
    mark_window.set_workspace("register")
    view.plotter.camera_position = [(100., 200., 250.), (40., 40., 30.), (0., 0., 1.)]
    register_camera = view.camera_state().position

    mark_window.set_workspace("mark")
    assert view.camera_state().position == mark_camera
    mark_window.set_workspace("register")
    assert view.camera_state().position == register_camera


@pytest.mark.rendering
def test_return_does_not_upload_old_scene(mark_window, monkeypatch):
    """Returning to register does not upload the previous scene."""
    window = mark_window
    view = window.view3d
    window.set_workspace("register")
    window.placed_view.show_focus(SceneContent(label="Previous selection"))
    window.set_workspace("mark")
    labels = []
    draw = view.scene.draw

    def record(data, overlay):
        labels.append(data.content.label)
        draw(data, overlay)

    monkeypatch.setattr(view.scene, "draw", record)
    window.set_workspace("register")

    assert labels
    assert "Previous selection" not in labels


@pytest.mark.rendering
def test_inactive_read_keeps_active_scene(make_photo_window, qtbot, monkeypatch):
    """Inactive display read cannot replace the active scene."""
    from cloudet.data import scan_projects

    window = make_photo_window()
    window.show()
    started, release = Event(), Event()
    read_points = scan_projects.scan_display_xyz

    def read(*args, **options):
        started.set()
        assert release.wait(10)
        return read_points(*args, **options)

    monkeypatch.setattr(scan_projects, "scan_display_xyz", read)
    register = window.placed_view
    register.show_focus(SceneContent(scans=("scan_1",), label="Register"))
    try:
        assert started.wait(10)
        sessions = window.view_sessions
        presentation = ViewPresentation(show_caption=True)
        other = sessions.bind_placed(
            presentation, window.project_state, window.job_queue, workspace="another",
            preferences=window.preferences, can_cache=lambda: False, status=partial(window.status, workspace="register"),
            status_now=partial(window.status_now, workspace="register"),
        )
        sessions.select(presentation)
        other.show_focus(SceneContent(label="Current scene"))
    finally:
        release.set()
    qtbot.waitUntil(lambda: register.reads.worker is None)
    assert window.view3d.caption.text().endswith("Current scene")


@pytest.fixture
def interrupted_measure_display(register, qtbot, monkeypatch):
    from cloudet.data import scan_projects

    entered, release = Event(), Event()
    attempts = []
    read = scan_projects.scan_display_xyz

    def hold_first_scan(root, scan, **options):
        if not options["cache"]:
            attempts.append(scan.id)
            if len(attempts) == 1:
                entered.set()
                assert release.wait(10)
        return read(root, scan, **options)

    # Register may still be filling the display cache shared with Measure.
    qtbot.waitUntil(lambda: visible_scans(register, "a", "b"))
    tab(register.register_panes.tabs, "Settings")
    register.placed_view.clear_project()
    monkeypatch.setattr(scan_projects, "scan_display_xyz", hold_first_scan)
    try:
        register.set_workspace("measure")
        qtbot.waitUntil(entered.is_set)
        register.set_workspace("register")
    finally:
        release.set()
    placed = register.measure_page.viewport.placed
    qtbot.waitUntil(lambda: "a" in placed.points)
    return register, attempts


@pytest.mark.rendering
def test_measure_exit_stops_at_next_scan(interrupted_measure_display):
    """Leaving measure stops reading at the next scan."""
    _, attempts = interrupted_measure_display
    assert attempts == ["a"]


@pytest.mark.rendering
def test_measure_return_reuses_loaded_scan(interrupted_measure_display, qtbot):
    """Returning to measure reuses the scan already read."""
    window, attempts = interrupted_measure_display
    scene = window.measure_page.viewport.placed
    first_scan = scene.points["a"]
    window.set_workspace("measure")
    qtbot.waitUntil(lambda: visible_scans(window, "a", "b"))

    assert attempts == ["a", "b"]
    assert scene.points["a"] is first_scan


@pytest.mark.rendering
def test_mark_return_restores_pick_callback(make_photo_window, qtbot, monkeypatch):
    """Returning to mark restores the pick callback."""
    from cloudet.gui.mark.plane_actions import PlaneActions

    hits = []
    monkeypatch.setattr(PlaneActions, "pick_point", lambda self, point, _picker: hits.append(point))
    window = make_photo_window()
    window.show()
    window.set_workspace("mark")
    qtbot.waitUntil(window.mark_page.isVisible)
    view = window.view3d
    window.set_workspace("register")
    window.set_workspace("mark")
    renderer = view.plotter.renderer
    data = view.plotter.actors["base"].GetMapper().GetInput()
    renderer.SetWorldPoint(*data.GetPoint(0), 1.)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()

    assert view.plotter.iren.picker.Pick(x, y, 0., renderer)
    assert len(hits) == 1
