"""Measure's Browser and its use of the shared window."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt

from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.gui.common.object_dialogs import face_options
from cloudet.gui.measure.stages import MeasureStage

from tests.support.register_testbed import basic_project, open_window
from tests.support.window_actions import tree_command, visible_scans, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "survey"
    root.mkdir()
    basic_project(root)
    face = Face("top", "Top", photo=("P1", "P2", "P3"),
                sources=[Source("pick", "a", region=np.arange(6)), Source("mark", "b", plane_id=1)])
    save_objects(root, Objects([Obj("fixture", "Fixture", faces=[face])],
                               unassigned=[Face("side", "Side"), Face("base", "Base")]))
    return root


@pytest.fixture
def measuring(qtbot, project):
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        qtbot.waitUntil(lambda: ("face", "top") in window.measure_page.browser.items)
        yield window


def test_browser_lists_saved_sources(measuring):
    """Browser lists the recorded face sources."""
    tree = measuring.measure_page.browser.tree
    face = tree.topLevelItem(0).child(0)

    assert face.text(0) == "Top"
    assert [face.child(index).text(0) for index in range(face.childCount())] == [
        "a: P (6 points)", "b: Mark plane p1", "photogrammetry · 3 points",
    ]


def test_pick_destination_follows_selection(measuring):
    """Pick destination follows the tree selection."""
    page = measuring.measure_page
    page.browser.choose_face("base")

    assert page.next_pick.destination.text() == "Base · P adds to this face"


@pytest.fixture
def colliding_face_names(project):
    objects = load_objects(project)
    objects.objects.append(Obj("rail", "Unassigned › rail", faces=[Face("rail_end", "end")]))
    objects.unassigned.append(Face("loose_end", "rail › end"))
    save_objects(project, objects)
    return project


def test_pick_keeps_selected_identity(qtbot, colliding_face_names):
    """Pick remembers the selected identity."""
    with open_window(qtbot, colliding_face_names) as window:
        window.set_workspace("measure")
        page = window.measure_page
        wait_for_result(qtbot, lambda: ("face", "loose_end") in page.browser.items)

        page.browser.choose_face("rail_end")
        assert page.selected_face == "rail_end"


@pytest.mark.parametrize("face_id,other_id", [("rail_end", "loose_end"), ("loose_end", "rail_end")])
def test_move_uses_chosen_face_id(qtbot, colliding_face_names, monkeypatch, face_id, other_id):
    project = colliding_face_names
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        measure = window.measure_page
        wait_for_result(qtbot, lambda: ("face", "loose_end") in measure.browser.items
                        and measure.catalogue.objects.worker is None)
        measure.browser.tree.setCurrentItem(measure.browser.items["photogrammetry", "top"])

        def choose(dialog):
            options = face_options(pair for pair in measure.objects.faces() if pair[1].id != "top")
            label = next(option.label for option in options if option.identity == face_id)
            dialog.setTextValue(label)
            return dialog.DialogCode.Accepted

        monkeypatch.setattr(window.dialogs, "run", choose)
        tree_command(measure.browser.tree, measure.browser.items["photogrammetry", "top"], "Move points to…")
        wait_for_result(qtbot, lambda: load_objects(project).face(face_id).photo == ("P1", "P2", "P3"))
        assert load_objects(project).face(other_id).photo == ()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)


def test_round_trip_keeps_source_order(project, qtbot):
    """Sources keep catalogue order after a round trip."""
    from cloudet.data.object_source_edits import move_scan_sources

    move_scan_sources(project, "top", "side", source_index=0)
    move_scan_sources(project, "side", "top", source_index=0)
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        browser = window.measure_page.browser
        qtbot.waitUntil(lambda: ("face", "top") in browser.items)
        face = browser.items[("face", "top")]

        assert [face.child(index).text(0) for index in range(face.childCount())] == [
            "a: P (6 points)", "b: Mark plane p1", "photogrammetry · 3 points",
        ]


def test_source_uses_catalogue_colour(measuring):
    """Scan source has the catalogue colour."""
    from cloudet.measure.source_identity import SourceIdentity

    browser = measuring.measure_page.browser
    source = browser.items["source", "top", SourceIdentity("pick", "a")]
    pixmap = source.icon(0).pixmap(11, 11).toImage()

    assert pixmap.pixelColor(5, 5).name() == measuring.placed_view.colour("a")


def test_open_does_not_write_project(qtbot, project):
    """Opening measure leaves project files untouched."""
    def versions():
        return {entry.relative_to(project): entry.stat().st_mtime_ns
                for entry in project.rglob("*") if entry.is_file()}

    with open_window(qtbot, project) as window:
        wait_for_result(qtbot, lambda: visible_scans(window, "a", "b"))
        before = versions()
        window.set_workspace("measure")
        wait_for_result(qtbot, lambda: visible_scans(window, "a", "b"))

        assert versions() == before


def test_view_menu_follows_the_workspace(measuring):
    window = measuring

    def enabled():
        return {name for name, action in window.view_controls.actions.items() if action.isEnabled()}

    measure_panes = {"measure_browser"}
    assert enabled() == measure_panes
    window.set_workspace("mark")
    assert enabled() == {"mark_browser", "mark_face", "mark_markers"}
    window.set_workspace("register")
    assert "registration" in enabled()
    window.set_workspace("measure")
    assert enabled() == measure_panes
    assert window.view_controls.actions["measure_browser"].isChecked()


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
    from cloudet.gui.measure import catalogue_loading

    started, release = Event(), Event()

    def paused_read(root):
        objects = load_object_listing(root)
        started.set()
        assert release.wait(timeout=10)
        return objects

    monkeypatch.setattr(catalogue_loading, "load_object_listing", paused_read)
    with open_window(qtbot, project) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(started.is_set)
            window.set_workspace("register")
        finally:
            release.set()
        page = window.measure_page
        qtbot.waitUntil(lambda: page.catalogue.objects.worker is None)

        assert ("face", "top") not in page.browser.items


def test_unreadable_pick_keeps_notice(project, qtbot):
    """Unreadable pick keeps the browser notice."""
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


def test_return_rechecks_attachments(project, qtbot, monkeypatch):
    """A return to measure checks attachments again."""
    from cloudet.gui.measure import catalogue_loading

    validate = catalogue_loading.validate_object_attachments
    started, release = Event(), Event()
    calls = []

    def validate_after_switch(root, *, cancelled):
        calls.append(root)
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=10)
        validate(root, cancelled=cancelled)

    monkeypatch.setattr(catalogue_loading, "validate_object_attachments", validate_after_switch)
    with open_window(qtbot, project) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(started.is_set)
            window.set_workspace("register")
            window.set_workspace("measure")
        finally:
            release.set()
        qtbot.waitUntil(lambda: len(calls) == 2)


def test_refresh_blocks_moving_old_rows(measuring, project, qtbot, monkeypatch):
    """Old face rows cannot move points during refresh."""
    from cloudet.gui.measure import catalogue_loading

    window = measuring
    page = window.measure_page
    page.browser.tree.setCurrentItem(page.browser.items["photogrammetry", "top"])
    window.set_workspace("register")
    window.register_panes.objects_tab.actions.edit("move photo", "P1", "side")
    read_objects = catalogue_loading.load_object_listing
    started, release = Event(), Event()

    def paused_read(root):
        started.set()
        assert release.wait(timeout=10)
        return read_objects(root)

    monkeypatch.setattr(catalogue_loading, "load_object_listing", paused_read)
    try:
        window.set_workspace("measure")
        qtbot.waitUntil(started.is_set)
        tree_command(page.browser.tree, page.browser.items["photogrammetry", "top"], "Move points to…")
        assert "object list is being read again" in window.status_message(workspace="measure")
        assert load_objects(project).face("side").photo == ("P1",)
        assert load_objects(project).face("base").photo == ()
    finally:
        release.set()



def test_empty_measure_explains_what_to_add(tmp_path, qtbot):
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.BUILD)
        button = page.assembly.actions.fit

        button.click()

        assert "Add scans and objects with assigned faces first" in window.status_message(workspace="measure")


def test_new_face_name_sets_pick_target(measuring, qtbot):
    from PySide6.QtCore import Qt

    window = measuring
    page = window.measure_page
    page.browser.choose_face("top")
    owner = page.objects.owner("top")
    page.next_pick.new_face.click()
    editor = page.browser.face_name_editor
    assert editor.isVisible()

    qtbot.keyClicks(editor.name, "Extra")
    qtbot.keyClick(editor.name, Qt.Key_Return)
    wait_for_result(qtbot, lambda: page.selected_face is not None and page.selected_face != "top")

    face = page.objects.face(page.selected_face)
    assert face.name == "Extra"
    assert page.objects.owner(face.id).id == owner.id
    assert "Extra · P adds to this face" in page.next_pick.destination.text()
