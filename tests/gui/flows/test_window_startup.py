"""Keep startup from loading the same Register inputs twice."""

import pytest

from cloudet.gui.common.scene_content import LabelledPoint, SceneContent
from cloudet.gui.project_files import ProjectFiles
from tests.support.register_testbed import open_window, root


pytestmark = pytest.mark.rendering


def test_startup_reuses_inputs_for_precheck(root, qtbot, monkeypatch):
    reads = []
    reload_registration = ProjectFiles.reload_registration

    def record_read(files, **values):
        reads.append(files.state.view.root)
        return reload_registration(files, **values)

    monkeypatch.setattr(ProjectFiles, "reload_registration", record_read)
    with open_window(qtbot, root) as window:
        qtbot.waitUntil(lambda: window.register_panes.precheck.result is not None)
        assert reads == [root]


def test_changed_scene_triggers_render(root, qtbot):
    """View renders in response to a scene change."""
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


def test_input_edit_publishes_once(root, qtbot):
    """An input edit publishes the saved view once."""
    with open_window(qtbot, root) as window:
        changes = []
        window.project_state.subscribe(changes.append)

        window.files.inputs_changed()

        assert [fields for fields in changes if "registration" in fields] == [
            frozenset({"registration", "transforms", "scans", "settings", "input_revision",
                       "adjustment_id", "previous_adjustment_id"})
        ]
