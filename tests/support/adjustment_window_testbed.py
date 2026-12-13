"""Window fixtures with real overlaps and pre-check results."""

from __future__ import annotations

import shutil
from dataclasses import replace
import pytest
from tests.support.overlap_testbed import OVERLAP_SETTINGS, write_overlap_project
from tests.support.photo_testbed import qapp
from tests.support.window_actions import wait_for_result


@pytest.fixture(scope="module")
def walls(tmp_path_factory):
    from cloudet.data.settings import CloudetSettings, save_settings
    from cloudet.register.overlaps import compute_edges

    root = write_overlap_project(tmp_path_factory.mktemp("walls"))
    params = replace(OVERLAP_SETTINGS, use_photogrammetry=False)
    save_settings(root, CloudetSettings(registration=params))
    compute_edges(root, params)
    return root


@pytest.fixture
def project(walls, tmp_path):
    root = tmp_path / "p"
    shutil.copytree(walls, root)
    return root


@pytest.fixture
def window(qtbot, qapp, project):
    from cloudet.gui.window import ProjectWindow

    w = ProjectWindow(project)
    w.actions.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.register_panes.precheck.result is not None, timeout=60_000)
    yield w
    w.close()


@pytest.fixture
def adjusted(qtbot, qapp, project):
    """The walls with a solution in use made before runs were recorded (transforms.json, no run record)."""
    from cloudet.gui.window import ProjectWindow
    from cloudet.data.settings import load_settings, save_settings
    from cloudet.register.results import adjust_project

    adjust_project(project, load_settings(project).registration)
    s = load_settings(project)  # Sparse walls need a wider pick radius.
    save_settings(project, replace(s, detection=replace(s.detection, local_radius_mm=30.0)))
    w = ProjectWindow(project)
    w.actions.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.register_panes.precheck.result is not None, timeout=60_000)
    yield w
    w.close()


def adjust_and_save(w, qtbot, name):
    from PySide6.QtWidgets import QDialog, QInputDialog

    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    assert w.register_panes.summary.buttons["Save solution…"].isVisibleTo(w)

    def answer(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue(name)
        return QDialog.Accepted
    w.dialogs.run = answer
    w.register_panes.summary.buttons["Save solution…"].click()
    return w.project_state.view.solution
