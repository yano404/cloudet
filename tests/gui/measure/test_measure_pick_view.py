"""A Measure viewport Pick uses the shared work sequence and saves the fit."""

import numpy as np
import pytest

from cloudet.data.object_faces import Face
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.gui.common.viewport import PointerRay
from cloudet.measure.measure_records import load_active_survey
from cloudet.gui.project_selection import FaceKey
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import placed_scan_project


pytestmark = pytest.mark.rendering


def test_one_viewport_pick_publishes_a_fit(tmp_path, qtbot, monkeypatch):
    project = tmp_path / "survey"
    project.mkdir()
    placed_scan_project(project)
    save_objects(project, Objects(unassigned=[Face("u1", "Surface")]))
    with open_window(qtbot, project) as window:
        window.preferences.update(compute_backend="numpy")
        origin, direction, up = np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.])
        monkeypatch.setattr(window.view3d, "pointer_ray", lambda: PointerRay(origin, direction, up))
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.viewport.placed.points.keys() >= {"first", "second"}
                        and page.browser.catalogue_index(FaceKey("u1")).isValid())
        page.browser.choose_face("u1")

        page.picks.start()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

        result = load_active_survey(project)
        assert {source["scan"] for source in result.body["faces"]["u1"]["sources"]} == {"first", "second"}
        operation = read_operation_history(project).operations[-1]
        assert operation.kind == "catalogue.pick"
        assert operation.values["compute_backend"] == "numpy"



def test_a_repeat_pick_keeps_one_face(projected_window, qtbot, monkeypatch):
    window = projected_window
    page = window.measure_page
    ray = PointerRay(np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.]))
    monkeypatch.setattr(window.view3d, "pointer_ray", lambda: ray)
    page.picks.start()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    page.picks.start()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert len(load_objects(window.project_state.view.root).unassigned) == 1
    assert "no new points" in window.status_message(workspace="measure")


def test_new_display_points_update_ray(projected_window, qtbot, monkeypatch):
    """Replaced display points recompute the ray."""
    from cloudet.gui.measure import pick_operations

    window = projected_window
    page = window.measure_page
    shown = page.viewport.placed.points
    seen = []
    ray = PointerRay(np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.]))
    monkeypatch.setattr(window.view3d, "pointer_ray", lambda: ray)
    monkeypatch.setattr(type(page.viewport.placed), "points", property(lambda placed: shown))

    def candidates(display, *_):
        seen.append(display["first"])
        return ()

    monkeypatch.setattr(pick_operations, "find_ray_surfaces", candidates)
    page.picks.start()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    shown = {**shown, "first": shown["first"].copy()}
    page.picks.start()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert len(seen) == 2 and seen[-1] is shown["first"]


@pytest.fixture
def projected_window(tmp_path, qtbot):
    placed_scan_project(tmp_path)
    save_objects(tmp_path, Objects(unassigned=[Face("u1", "Surface")]))
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.viewport.placed.points.keys() >= {"first", "second"}
                        and page.browser.catalogue_index(FaceKey("u1")).isValid())
        page.browser.choose_face("u1")
        yield window


def test_depth_replaces_only_the_last_pick(projected_window, qtbot, monkeypatch):
    from cloudet.gui.measure import pick_operations
    from cloudet.measure.pick_surface import RaySurface

    window = projected_window
    page = window.measure_page
    root = window.project_state.view.root
    ray = PointerRay(np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.]))
    monkeypatch.setattr(window.view3d, "pointer_ray", lambda: ray)
    origin = load_objects(root)
    face = origin.face("u1")
    from cloudet.data.object_faces import Source

    face.sources = [Source("pick", "first", region=np.array([1, 2]))]
    save_objects(root, origin)
    page.catalogue.adopt_saved_objects(origin)
    page.browser.choose_face(face.id)
    real = pick_operations.collect_pick
    # The two fake ray hits use established, differently situated vertices.
    candidates = (RaySurface("first", np.array([0., 0., 0.])), RaySurface("first", np.array([5., 0., 0.])))
    monkeypatch.setattr(pick_operations, "find_ray_surfaces", lambda *_: candidates)

    def collect(root, selected, *args, **kwargs):
        from dataclasses import replace

        fit = real(root, candidates[0], *args, **kwargs)
        index = np.array([10, 11, 12]) if selected is candidates[0] else np.array([20, 21, 22])
        return replace(fit, face=replace(fit.face, index=index, regions={}))

    monkeypatch.setattr(pick_operations, "collect_pick", collect)
    page.picks.start()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    page.next_pick.forward.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    np.testing.assert_array_equal(load_objects(root).face("u1").picks("first")[0].region, [1, 2, 20, 21, 22])
