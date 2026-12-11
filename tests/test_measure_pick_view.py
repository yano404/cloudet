"""A Measure viewport Pick uses the shared work sequence and saves the fit."""

import numpy as np
import pytest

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
        origin, direction, up = np.array([0., 0., 20.]), np.array([0., 0., -1.]), np.array([0., 1., 0.])
        monkeypatch.setattr(window.view3d, "pointer_ray", lambda: PointerRay(origin, direction, up))
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.placed.points.keys() >= {"first", "second"})

        page.picks.start()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

        result = load_active_survey(project)
        assert {source["scan"] for source in result.body["faces"]["u1"]["sources"]} == {"first", "second"}
