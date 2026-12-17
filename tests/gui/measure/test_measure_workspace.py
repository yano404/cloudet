"""Measure's Browser and its use of the shared window."""


import numpy as np
import pytest
from PySide6.QtCore import Qt

from cloudet.data import object_storage
from cloudet.data.object_faces import Face, Obj, Source, SourceIdentity
from cloudet.data.object_source_edits import move_scan_sources
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.osfiles import glob_files
from cloudet.gui.common.object_dialogs import face_options
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import FaceInputKey, FaceKey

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
        qtbot.waitUntil(lambda: window.measure_page.browser.catalogue_index(FaceKey("top")).isValid())
        yield window


def test_browser_lists_saved_sources(measuring):
    """Browser lists the recorded face sources."""
    browser = measuring.measure_page.browser
    model = browser.tree.model()
    face = browser.catalogue_index(FaceKey("top"))

    assert face.data() == "Top"
    assert [model.index(row, 0, face).data() for row in range(model.rowCount(face))] == [
        "a: P (6 points)", "b: Mark plane p1", "photogrammetry · 3 points",
    ]


def test_pick_destination_follows_selection(measuring):
    """Pick destination follows the tree selection."""
    page = measuring.measure_page
    page.browser.choose_face("base")

    assert page.next_pick.destination.text() == "Base · P adds to this face"


def test_register_face_stays_selected(qtbot, project):
    """Measure opens on the face selected in Register."""
    with open_window(qtbot, project) as window:
        browser = window.register_panes.objects_tab
        wait_for_result(qtbot, lambda: browser.register_index(FaceKey("top")).isValid())
        browser.tree.setCurrentIndex(browser.register_index(FaceKey("top")))

        window.set_workspace("measure")

        assert window.measure_page.selected_face == "top"


def test_measured_face_is_shared(measuring, qtbot):
    """Register shows the face chosen after entering Measure."""
    window = measuring
    window.measure_page.browser.choose_face("side")
    window.set_workspace("register")
    browser = window.register_panes.objects_tab
    wait_for_result(qtbot, lambda: browser.register_index(FaceKey("side")).isValid())

    assert browser.tree.currentIndex() == browser.register_index(FaceKey("side"))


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
        wait_for_result(qtbot, lambda: page.browser.catalogue_index(FaceKey("loose_end")).isValid())

        page.browser.choose_face("rail_end")
        assert page.selected_face == "rail_end"


@pytest.mark.parametrize("face_id,other_id", [("rail_end", "loose_end"), ("loose_end", "rail_end")])
def test_move_uses_chosen_face_id(qtbot, colliding_face_names, monkeypatch, face_id, other_id):
    project = colliding_face_names
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        measure = window.measure_page
        wait_for_result(qtbot, lambda: measure.browser.catalogue_index(FaceKey("loose_end")).isValid())
        photo = measure.browser.catalogue_index(FaceInputKey("top"))
        measure.browser.tree.setCurrentIndex(photo)

        def choose(dialog):
            options = face_options(pair for pair in measure.objects.faces() if pair[1].id != "top")
            label = next(option.label for option in options if option.identity == face_id)
            dialog.setTextValue(label)
            return dialog.DialogCode.Accepted

        monkeypatch.setattr(window.dialogs, "run", choose)
        tree_command(measure.browser.tree, photo, "Move points to…")
        wait_for_result(qtbot, lambda: load_objects(project).face(face_id).photo == ("P1", "P2", "P3"))
        assert load_objects(project).face(other_id).photo == ()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)


def test_round_trip_keeps_source_order(project, qtbot):
    """Sources keep catalogue order after a round trip."""
    move_scan_sources(project, "top", "side", source_index=0)
    move_scan_sources(project, "side", "top", source_index=0)
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        browser = window.measure_page.browser
        qtbot.waitUntil(lambda: browser.catalogue_index(FaceKey("top")).isValid())
        face = browser.catalogue_index(FaceKey("top"))
        model = browser.tree.model()

        assert [model.index(row, 0, face).data() for row in range(model.rowCount(face))] == [
            "a: P (6 points)", "b: Mark plane p1", "photogrammetry · 3 points",
        ]


def test_source_uses_catalogue_colour(measuring):
    """Scan source has the catalogue colour."""
    browser = measuring.measure_page.browser
    source = browser.catalogue_index(FaceInputKey("top", SourceIdentity("pick", "a")))
    pixmap = source.data(Qt.DecorationRole).pixmap(11, 11).toImage()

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
        model = register.scans_tab.tree.model()
        side = model.index_for_branch(("position", "side")).siblingAtColumn(1)
        assert model.setData(side, Qt.Unchecked, Qt.CheckStateRole)

        window.set_workspace("measure")

        assert window.measure_page.viewport.placed.scans_shown == ("a",)



def test_pages_reuse_saved_assignments(project, qtbot, monkeypatch):
    decode = object_storage.objects_from_payload
    reads = []

    def count_read(payload, folder, **options):
        reads.append(folder)
        return decode(payload, folder, **options)

    monkeypatch.setattr(object_storage, "objects_from_payload", count_read)
    with open_window(qtbot, project) as window:
        browser = window.register_panes.objects_tab
        saved = window.project_state.view.catalogue.objects
        window.set_workspace("measure")
        page = window.measure_page
        assert page.objects is saved
        window.set_workspace("register")
        browser.actions.edit("rename face", "top", "Upper side")
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy
                        and window.project_state.view.catalogue.objects.face("top").name == "Upper side")
        window.set_workspace("measure")

        assert reads == [object_storage.objects_path(project).parent]
        assert page.objects is window.project_state.view.catalogue.objects
        assert page.objects.face("top").name == "Upper side"


def test_unreadable_pick_keeps_notice(project, qtbot):
    """Unreadable pick keeps the browser notice."""
    pick, = glob_files(objects_path(project).parent / "picks", "*.npy")
    np.save(pick, np.arange(10, 16, dtype=np.int64))
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        browser = window.measure_page.browser

        assert browser.notice.text() == (
            f"Could not read objects: face top: the pick's region picks/{pick.name}"
            " is not the one objects.json was written with")


def test_reopening_checks_saved_picks(project, qtbot):
    """Opening again validates the region files once for all workspaces."""
    pick, = glob_files(objects_path(project).parent / "picks", "*.npy")
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        assert not window.measure_page.browser.notice.isVisible()

    np.save(pick, np.arange(10, 16, dtype=np.int64))
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        assert window.measure_page.browser.notice.isVisible()


def test_old_display_cannot_save_assignment(measuring, project):
    """A version guard still protects assignments if the file changes."""
    page = measuring.measure_page
    current = load_objects(project)
    current.rename_face("top", "Elsewhere")
    save_objects(project, current)

    with pytest.raises(ValueError, match="changed"):
        page.catalogue.require_version()


def test_empty_measure_explains_what_to_add(tmp_path, qtbot):
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.BUILD)
        button = page.assembly.actions.fit

        button.click()

        assert "Add scans and objects with assigned faces first" in window.status_message(workspace="measure")


def test_new_face_name_sets_pick_target(measuring, qtbot):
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
