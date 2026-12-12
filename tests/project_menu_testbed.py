"""Open small projects through the same commands as the project menu."""

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.gui.project_windows import ProjectWindows
from cloudet.gui.window import ProjectWindow


@pytest.fixture
def windows(qtbot):
    projects = ProjectWindows(ProjectWindow)
    yield projects
    if (window := projects.current) is not None:
        if window.project_state.mark is not None:
            window.project_state.mark.discard_all()
        window.close()


def choose(windows, folder, monkeypatch, label):
    monkeypatch.setattr(windows, "choose_directory", lambda title: str(folder))
    menu = windows.current.project_menu
    next(action for action in menu.actions() if action.text() == label).trigger()


@pytest.fixture
def edited_mark(windows, tmp_path, qtbot):
    root = tmp_path / "working"
    root.mkdir()
    points = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    write_ply_xyz(root / "scan.ply", points)
    save_scans(root, ScanSet([Scan("one", "scan.ply", fixed=True)]))
    windows.start(root)
    window = windows.current
    window.set_workspace("mark")
    mark = window.mark_page
    qtbot.waitUntil(lambda: mark.state.open_scan == "one" and not mark.window().job_queue.sequence.busy)
    group = mark.window().project_state.mark.add_group(np.arange(len(points)))
    return window, group
