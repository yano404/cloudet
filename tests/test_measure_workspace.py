"""Measure's Browser and its use of the shared window."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt

from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from register_testbed import basic_project, open_window


pytestmark = pytest.mark.rendering


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "survey"
    root.mkdir()
    basic_project(root)
    face = Face("top", "Top", photo=("P1", "P2", "P3"),
                sources=[Source("pick", "a", region=np.arange(6)), Source("mark", "b", group_id=1)])
    save_objects(root, Objects([Obj("fixture", "Fixture", faces=[face])],
                               unassigned=[Face("side", "Side"), Face("base", "Base")]))
    return root


@pytest.fixture
def measuring(qtbot, project):
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        qtbot.waitUntil(lambda: ("face", "top") in window.measure_page.browser.items)
        yield window


def test_browser_lists_the_recorded_face_sources(measuring):
    tree = measuring.measure_page.browser.tree
    face = tree.topLevelItem(0).child(0)

    assert face.text(0) == "Top"
    assert [face.child(index).text(0) for index in range(face.childCount())] == [
        "a: P (6 points)", "b: Mark group 1", "photogrammetry · 3 points",
    ]


def test_next_pick_lists_an_unassigned_face_with_its_owner(measuring):
    destination = measuring.measure_page.next_pick.destination
    destination.setCurrentIndex(destination.findData("base"))

    assert destination.currentText() == "Unassigned › Base"


def test_sources_keep_catalogue_order_after_moving_away_and_back(project, qtbot):
    from cloudet.register.object_source_edits import move_scan_sources

    move_scan_sources(project, "top", "side", source_index=0)
    move_scan_sources(project, "side", "top", source_index=0)
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        browser = window.measure_page.browser
        qtbot.waitUntil(lambda: ("face", "top") in browser.items)
        face = browser.items[("face", "top")]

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

    def enabled():
        return {name for name, action in window.menu_actions.items() if action.isEnabled()}

    measure_panes = {"measure_browser", "measure_card", "measure_residuals", "measure_review",
                     "measure_build", "measure_dimensions"}
    assert enabled() == measure_panes
    window.set_workspace("mark")
    assert enabled() == {"mark_browser", "mark_face", "mark_markers"}
    window.set_workspace("register")
    assert "registration" in enabled()
    window.set_workspace("measure")
    assert enabled() == measure_panes
    assert window.menu_actions["measure_browser"].isChecked()


def test_visibility_is_shared_with_register(qtbot, project):
    with open_window(qtbot, project) as window:
        register = window.register_panes
        register.tabs.setCurrentWidget(register.scans_tab.page)
        side = register.scans_tab.index.nodes["position", "side"]
        side.setCheckState(1, Qt.Unchecked)

        window.set_workspace("measure")

        assert window.measure_page.placed.scans_shown == ("a",)



def test_leaving_discards_an_object_listing(project, qtbot, monkeypatch):
    from cloudet.data.object_storage import load_object_listing
    from cloudet.gui.measure import page as measure_page

    started, release = Event(), Event()

    def paused_read(root):
        objects = load_object_listing(root)
        started.set()
        assert release.wait(timeout=10)
        return objects

    monkeypatch.setattr(measure_page, "load_object_listing", paused_read)
    with open_window(qtbot, project) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(started.is_set)
            window.set_workspace("register")
        finally:
            release.set()
        page = window.measure_page
        qtbot.waitUntil(lambda: page.object_reads.worker is None)

        assert ("face", "top") not in page.browser.items


def test_unreadable_pick_keeps_the_browser_notice(project, qtbot):
    from cloudet.data.object_storage import objects_path

    pick, = objects_path(project).parent.joinpath("picks").glob("*.npy")
    with open_window(qtbot, project) as window:
        # Corrupt the region after the Register Browser has finished reading it.
        np.save(pick, np.arange(10, 16, dtype=np.int64))
        window.set_workspace("measure")
        browser = window.measure_page.browser
        qtbot.waitUntil(browser.notice.isVisible)

        assert browser.notice.text() == (
            f"Could not read objects: face top: the pick's region picks/{pick.name}"
            " is not the one objects.json was written with")


def test_a_return_to_measure_checks_attachments_again(project, qtbot, monkeypatch):
    from cloudet.gui.measure import page as measure_page

    validate = measure_page.validate_object_attachments
    started, release = Event(), Event()
    calls = []

    def validate_after_switch(root, *, cancelled):
        calls.append(root)
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=10)
        validate(root, cancelled=cancelled)

    monkeypatch.setattr(measure_page, "validate_object_attachments", validate_after_switch)
    with open_window(qtbot, project) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(started.is_set)
            window.set_workspace("register")
            window.set_workspace("measure")
        finally:
            release.set()
        qtbot.waitUntil(lambda: len(calls) == 2)


def test_old_face_rows_cannot_move_points_during_refresh(measuring, project, qtbot, monkeypatch):
    from cloudet.gui.measure import object_operations, page as measure_page

    window = measuring
    page = window.measure_page
    page.browser.tree.setCurrentItem(page.browser.items["photogrammetry", "top"])
    window.set_workspace("register")
    window.register_panes.objects_tab.edit("move photo", "P1", "side")
    read_objects = measure_page.load_object_listing
    started, release = Event(), Event()

    def paused_read(root):
        started.set()
        assert release.wait(timeout=10)
        return read_objects(root)

    def select_base(*args):
        return "Unassigned › Base"

    monkeypatch.setattr(measure_page, "load_object_listing", paused_read)
    monkeypatch.setattr(object_operations, "ask_item", select_base)
    try:
        window.set_workspace("measure")
        qtbot.waitUntil(started.is_set)
        page.browser.move.click()
        assert "object list is being read again" in window.status_message(workspace="measure")
        assert load_objects(project).face("side").photo == ("P1",)
        assert load_objects(project).face("base").photo == ()
    finally:
        release.set()



def test_empty_measure_explains_what_to_add(tmp_path, qtbot):
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        button = window.measure_page.assembly.build.fit

        button.click()

        assert "Add scans and objects with assigned faces first" in window.status_message(workspace="measure")
