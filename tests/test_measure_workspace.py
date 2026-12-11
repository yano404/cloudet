"""Measure's Browser and its use of the shared window."""

import numpy as np
import pytest
from PySide6.QtCore import Qt

from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from register_testbed import basic_project, open_window


pytestmark = pytest.mark.rendering


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "survey"
    root.mkdir()
    basic_project(root)
    face = Face("top", "Top", photo=("P1", "P2", "P3"),
                sources=[Source("pick", "a", region=np.arange(6)), Source("mark", "b", group_id=1)])
    save_objects(root, Objects([Obj("fixture", "Fixture", faces=[face])]))
    return root


@pytest.fixture
def measuring(qtbot, project):
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        yield window


def test_browser_lists_the_recorded_face_sources(measuring):
    tree = measuring.measure_page.browser.tree
    face = tree.topLevelItem(0).child(0)

    assert face.text(0) == "Top"
    assert [face.child(index).text(0) for index in range(face.childCount())] == [
        "a: P (6 points)", "b: Mark group 1", "photogrammetry · 3 points",
    ]


def test_scan_source_has_the_catalogue_colour(measuring):
    browser = measuring.measure_page.browser
    source = browser.items["source", "top", 0]
    pixmap = source.icon(0).pixmap(11, 11).toImage()

    assert pixmap.pixelColor(5, 5).name() == measuring.placed_view.colour("a")


def test_opening_measure_leaves_project_files_untouched(qtbot, project):
    def versions():
        return {entry.relative_to(project): entry.stat().st_mtime_ns
                for entry in project.rglob("*") if entry.is_file()}

    before = versions()
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        scene = window.measure_page.placed
        qtbot.waitUntil(lambda: scene.reads.worker is None)
        assert scene.points.keys() >= {"a", "b"}

    assert versions() == before


def test_view_menu_follows_the_workspace(measuring):
    window = measuring

    def visible():
        return {name for name, action in window.menu_actions.items() if action.isVisible()}

    measure_panes = {"measure_browser", "measure_card", "measure_residuals", "measure_review",
                     "measure_build", "measure_dimensions"}
    assert visible() == measure_panes
    window.set_workspace("mark")
    assert visible() == {"mark_browser", "mark_face", "mark_markers"}
    window.set_workspace("register")
    assert "registration" in visible()
    window.set_workspace("measure")
    assert visible() == measure_panes
    assert window.menu_actions["measure_browser"].isChecked()


def test_visibility_is_shared_with_register(qtbot, project):
    with open_window(qtbot, project) as window:
        register = window.register_panes
        register.tabs.setCurrentWidget(register.scans_tab.page)
        side = register.scans_tab.index.nodes["position", "side"]
        side.setCheckState(1, Qt.Unchecked)

        window.set_workspace("measure")

        assert window.measure_page.placed.scans_shown == ("a",)
