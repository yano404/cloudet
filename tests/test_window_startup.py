"""Keep startup from loading the same Register inputs twice."""

import pytest

from cloudet.gui.common.scene_content import LabelledPoint, SceneContent
from cloudet.gui.window import NewWindow
from register_testbed import open_window, root


pytestmark = pytest.mark.rendering


def test_startup_reuses_inputs_for_precheck(root, qtbot, monkeypatch):
    reads = []
    reload_registration = NewWindow.reload_registration

    def record_read(window, **values):
        reads.append(window.project_root)
        return reload_registration(window, **values)

    monkeypatch.setattr(NewWindow, "reload_registration", record_read)
    with open_window(qtbot, root) as window:
        qtbot.waitUntil(lambda: window.precheck_result is not None)
        assert reads == [root]


def test_view_renders_in_response_to_a_scene_change(root, qtbot):
    with open_window(qtbot, root) as window:
        view = window.view3d
        draws = []
        observer = view.plotter.ren_win.AddObserver("EndEvent", lambda *_: draws.append(True))
        try:
            point = LabelledPoint("point", (0., 0., 0.), "navy", "Point", front=True)
            window.placed_view.show_focus(SceneContent(points=(point,)))
            qtbot.waitUntil(lambda: bool(draws))
        finally:
            view.plotter.ren_win.RemoveObserver(observer)
