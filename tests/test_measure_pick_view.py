"""A Measure viewport Pick uses the shared work sequence and saves the fit."""

import numpy as np
import pytest

from cloudet.data.object_storage import load_objects
from cloudet.gui.common.viewport import PointerRay
from cloudet.measure.measure_records import load_active_survey
from register_testbed import open_window
from survey_testbed import placed_scan_project


pytestmark = pytest.mark.rendering


def test_one_viewport_pick_publishes_a_fit(tmp_path, qtbot, monkeypatch):
    project = tmp_path / "survey"
    project.mkdir()
    placed_scan_project(project)
    with open_window(qtbot, project) as window:
        window.preferences.update(compute_backend="numpy")
        origin, direction, up = np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.])
        monkeypatch.setattr(window.view3d, "pointer_ray", lambda: PointerRay(origin, direction, up))
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.placed.points.keys() >= {"first", "second"})

        page.picks.start()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

        result = load_active_survey(project)
        assert {source["scan"] for source in result.body["faces"]["u1"]["sources"]} == {"first", "second"}
        provenance = load_objects(project).edits[-1]
        assert provenance["op"] == "pick region"
        assert provenance["after"]["compute_backend"] == "numpy"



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


def test_replaced_display_points_recompute_the_ray(projected_window, qtbot, monkeypatch):
    from cloudet.gui.measure import pick_operations

    window = projected_window
    page = window.measure_page
    shown = page.placed.points
    seen = []
    ray = PointerRay(np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.]))
    monkeypatch.setattr(window.view3d, "pointer_ray", lambda: ray)
    monkeypatch.setattr(type(page.placed), "points", property(lambda placed: shown))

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
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        qtbot.waitUntil(lambda: window.measure_page.placed.points.keys() >= {"first", "second"})
        yield window
