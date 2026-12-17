"""Choose object assignments by pointing at the registered geometry."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialogButtonBox, QLabel, QMessageBox

from cloudet.core.plyio import read_ply_xyz
from cloudet.gui.project_selection import FaceKey, PhotoPointKey
from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.object_faces import Face, Obj
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import PhotoPoint, load_photogrammetry, save_photogrammetry
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.mark.plane_model import ProjectModel
from cloudet.mark.plane_repository import DiskPlaneRepository
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.register_testbed import objects_root, open_window, root
from tests.support.project_records import save_plane
from tests.support.sticker_testbed import sticker_circle
from tests.support.window_actions import drag, screen_point, tab, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def catalogue_project(objects_root):
    project = objects_root
    registration = transforms_path(project)
    document = load_payload(registration, TRANSFORMS)
    identity = Similarity(np.eye(3), np.zeros(3))
    document["photogrammetry"] = {"similarity": {"rotation": identity.rotation.tolist(),
                                               "translation": identity.translation.tolist()}}
    store_payload(registration, TRANSFORMS, document, root=project)
    circles = [sticker_circle(0, (110., 120., 30.))]
    for plane_id, x in enumerate((90., 30.)):
        points = np.array([[x, 90., 30.], [x + 35., 90., 30.], [x + 35., 140., 30.], [x, 140., 30.]])
        fit = {"plane": {"normal": [0., 0., 1.], "d": -30.}, "circles": circles if plane_id == 0 else []}
        save_plane(scan_dir(project, "a"), plane_id, f"Panel {plane_id}", points, np.arange(4), None, None,
                   fit_summary=fit)
    markers = load_markers(project)
    sticker = Observation("a", "S1", (110., 120., 30.), kind="sticker", plane_id=0, circle_index=0,
                          normal=(0., 0., 1.), face_xyz=(110., 120., 30.), offset_mm=0.)
    save_markers(project, MarkerSet([*markers.observations, sticker], sigma_mm=markers.sigma_mm))
    save_matches(project, MatchResult(identity, [MatchPair("P1", "S1")], 2.))
    return project


@pytest.fixture
def catalogue(qtbot, catalogue_project):
    with open_window(qtbot, catalogue_project) as window:
        tab(window.register_panes.tabs, "Objects")
        objects = window.register_panes.objects_tab
        wait_for_result(qtbot, lambda: objects.reads.worker is None and objects.scene_actions.browser is not None
                        and window.placed_view.reads.worker is None and window.placed_view.content is not None)
        plotter = window.view3d.plotter
        plotter.camera_position = [(85., 114., 550.), (85., 114., 30.), (0., 1., 0.)]
        plotter.reset_camera_clipping_range()
        yield window, objects


def test_paired_link_needs_no_save(catalogue):
    """Paired stickers show a link without saving."""
    window, objects = catalogue

    assert "Mark planes in 1 scan" in objects.register_index(FaceKey("front")).siblingAtColumn(1).data(Qt.ToolTipRole)
    assert not load_objects(window.project_state.view.root).face("front").sources


def choose_menu(qtbot, window, point, mouse_button, text, *, before_command=None):
    viewport = window.view3d.plotter
    QTest.mouseClick(viewport, mouse_button, pos=screen_point(viewport, point))
    run_open_menu(qtbot, text, before_command)


def run_open_menu(qtbot, text, before_command):
    qtbot.waitUntil(lambda: QApplication.activePopupWidget() is not None)
    menu = QApplication.activePopupWidget()
    command = next(action for action in menu.actions() if action.text() == text)
    if before_command is not None:
        before_command()
    command.trigger()
    menu.close()


def open_face_menu(qtbot, objects, face):
    item = objects.register_index(FaceKey(face))
    objects.tree.expand(item.parent())
    objects.tree.customContextMenuRequested.emit(objects.tree.visualRect(item).center())
    qtbot.waitUntil(lambda: QApplication.activePopupWidget() is not None)
    return QApplication.activePopupWidget()


def wait_for_catalogue_edit(qtbot, window, objects):
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and objects.reads.wanted is None)


def test_click_assigns_unlinked_plane(qtbot, catalogue):
    """Clicking an unlinked plane assigns it."""
    window, objects = catalogue
    objects.tree.setCurrentIndex(objects.register_index(FaceKey("front")))

    choose_menu(qtbot, window, (47., 110., 30.), Qt.LeftButton, "Link Mark plane")
    wait_for_catalogue_edit(qtbot, window, objects)

    source, = load_objects(window.project_state.view.root).face("front").sources
    assert source.mark_key == ("a", 1)


def test_unlink_survives_reload(qtbot, catalogue):
    """Removing an automatic link survives a catalogue reload."""
    window, objects = catalogue

    choose_menu(qtbot, window, (105., 105., 30.), Qt.RightButton, "Unlink Mark plane")
    wait_for_catalogue_edit(qtbot, window, objects)

    assert ("a", 0) in load_objects(window.project_state.view.root).face("front").decisions.excluded_marks
    assert "No Mark plane · click one in 3D" in objects.register_index(FaceKey("front")).siblingAtColumn(1).data(Qt.ToolTipRole)


def test_undo_restores_an_automatic_link(qtbot, catalogue):
    window, objects = catalogue
    choose_menu(qtbot, window, (105., 105., 30.), Qt.RightButton, "Unlink Mark plane")
    wait_for_catalogue_edit(qtbot, window, objects)
    assert ("a", 0) in load_objects(window.project_state.view.root).face("front").decisions.excluded_marks
    assert window.edit_history.action.isEnabled()

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and objects.reads.wanted is None)

    assert ("a", 0) not in load_objects(window.project_state.view.root).face("front").decisions.excluded_marks
    assert "Mark planes in 1 scan" in objects.register_index(FaceKey("front")).siblingAtColumn(1).data(Qt.ToolTipRole)


@pytest.fixture
def photo_destination(objects_root):
    photo = load_photogrammetry(objects_root)
    photo.points.extend(PhotoPoint(name, position) for name, position in (
        ("Q1", (35., 45., 30.)), ("Q2", (70., 45., 30.)), ("Q3", (50., 75., 30.)),
    ))
    save_photogrammetry(objects_root, photo)


def select_unassigned_points(qtbot, window):
    plotter = window.view3d.plotter
    drag(plotter, screen_point(plotter, (30., 79., 30.)),
         screen_point(plotter, (75., 40., 30.)), Qt.ControlModifier)
    qtbot.waitUntil(lambda: "3 photogrammetry points selected" in window.statusBar().currentMessage())


@pytest.fixture
def photo_destination_including_a_point_left_out(photo_destination, objects_root):
    photo = load_photogrammetry(objects_root)
    photo.points = [replace(point, use=False) if point.name == "Q3" else point for point in photo.points]
    save_photogrammetry(objects_root, photo)


@pytest.mark.usefixtures("photo_destination_including_a_point_left_out")
def test_moves_points_to_chosen_face(qtbot, catalogue, monkeypatch):
    window, objects = catalogue
    select_unassigned_points(qtbot, window)

    def choose(dialog):
        dialog.setTextValue("Frame › Front")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose)
    open_face_menu(qtbot, objects, "front")
    run_open_menu(qtbot, "Move points to…", None)
    wait_for_catalogue_edit(qtbot, window, objects)

    root = window.project_state.view.root
    assert set(load_objects(root).face("front").photo) == {"P1", "Q1", "Q2", "Q3"}
    assert not load_photogrammetry(root).get("Q3").use


@pytest.mark.usefixtures("photo_destination")
def test_creates_face_from_selected_points(qtbot, catalogue, monkeypatch):
    """Create face from the selected points."""
    window, objects = catalogue
    select_unassigned_points(qtbot, window)

    def create(dialog):
        dialog.setTextValue("Panel")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(window.dialogs, "run", create)
    assert objects.scene_actions.photos == {"Q1", "Q2", "Q3"}
    choose_menu(qtbot, window, (35., 45., 30.), Qt.RightButton,
                "New face from 3 points…")
    wait_for_catalogue_edit(qtbot, window, objects)

    face, = load_objects(window.project_state.view.root).unassigned
    assert (face.name, face.photo) == ("Panel", ("Q1", "Q2", "Q3"))


def test_created_face_replays_mark_link(catalogue_project):
    project = catalogue_project
    edit_objects(project, "new face from photo", ("P1",), "Panel")

    face = load_objects(project).face_of_photo("P1")

    assert [source.mark_key for source in face.sources] == [("a", 0)]


@pytest.mark.usefixtures("photo_destination")
def test_exclude_keeps_point_coordinates(qtbot, catalogue):
    """Excluding selected points keeps their coordinates."""
    window, objects = catalogue
    select_unassigned_points(qtbot, window)

    assert objects.scene_actions.photos == {"Q1", "Q2", "Q3"}
    choose_menu(qtbot, window, (35., 45., 30.), Qt.RightButton, "Don't use these points")
    wait_for_catalogue_edit(qtbot, window, objects)

    saved = load_photogrammetry(window.project_state.view.root)
    assert [(point.name, point.xyz) for point in saved.points if not point.use] == [
        ("Q1", (35., 45., 30.)), ("Q2", (70., 45., 30.)), ("Q3", (50., 75., 30.)),
    ]


@pytest.fixture
def side_destination(photo_destination, objects_root):
    objects = load_objects(objects_root)
    objects.face("side").photo = ("Q1", "Q2", "Q3")
    save_objects(objects_root, objects)


@pytest.fixture
def empty_destination(objects_root):
    objects = load_objects(objects_root)
    objects.objects.append(Obj("empty", "Empty"))
    save_objects(objects_root, objects)


@pytest.mark.usefixtures("empty_destination")
def test_move_face_to_empty_object(qtbot, catalogue, monkeypatch):
    window, objects = catalogue

    def choose(dialog):
        dialog.setTextValue("Empty")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose)
    choose_menu(qtbot, window, (105., 105., 30.), Qt.RightButton, "Move face to another object…")
    wait_for_catalogue_edit(qtbot, window, objects)

    project = window.project_state.view.root
    assert load_objects(project).owner("front").id == "empty"


@pytest.fixture
def duplicate_face_name(side_destination, objects_root):
    objects = load_objects(objects_root)
    objects.rename_face("side", "Front")
    save_objects(objects_root, objects)


@pytest.mark.usefixtures("duplicate_face_name")
def test_duplicate_owner_cannot_be_chosen(qtbot, catalogue, monkeypatch):
    window, objects = catalogue
    conflicts = []

    def inspect(dialog):
        combo = dialog.findChild(QComboBox)
        row = combo.model().item(combo.findText("Rail"))
        conflicts.append((row.isEnabled(), row.toolTip()))
        return dialog.DialogCode.Rejected

    monkeypatch.setattr(window.dialogs, "run", inspect)
    open_face_menu(qtbot, objects, "front")
    run_open_menu(qtbot, "Move face to another object…", None)

    assert conflicts == [(False, "Rail already has a face named Front.")]


@pytest.mark.usefixtures("side_destination")
def test_face_menu_keeps_commands(qtbot, catalogue):
    """Face commands are available while photo points are selected."""
    window, objects = catalogue
    select_unassigned_points(qtbot, window)
    menu = open_face_menu(qtbot, objects, "front")

    assert {"Move face to another object…", "Move points to…", "Delete face"} <= {
        action.text() for action in menu.actions() if action.isEnabled()
    }
    menu.close()


@pytest.mark.usefixtures("photo_destination")
def test_shift_click_toggles_point(qtbot, catalogue):
    window, objects = catalogue
    select_unassigned_points(qtbot, window)
    plotter = window.view3d.plotter
    QTest.mouseClick(plotter, Qt.LeftButton, Qt.ShiftModifier, pos=screen_point(plotter, (35., 45., 30.)))

    qtbot.waitUntil(lambda: objects.scene_actions.photos == {"Q2", "Q3"})


@pytest.mark.usefixtures("photo_destination")
def test_shift_click_selects_browser_row(qtbot, catalogue):
    window, objects = catalogue
    plotter = window.view3d.plotter
    for name, point in (("Q1", (35., 45., 30.)), ("Q2", (70., 45., 30.))):
        QTest.mouseClick(plotter, Qt.LeftButton, Qt.ShiftModifier, pos=screen_point(plotter, point))
        qtbot.waitUntil(lambda: objects.tree.selectionModel().isSelected(objects.register_index(PhotoPointKey(name))))
    assert set(objects.tree.selectionModel().selectedRows()) == {objects.register_index(PhotoPointKey(name)) for name in ("Q1", "Q2")}


@pytest.fixture
def selected_photo_rows(objects_root, qtbot, request):
    names = tuple(f"Q{index}" for index in range(1, 8))
    photo = load_photogrammetry(objects_root)
    photo.points.extend(PhotoPoint(name, (20. + 10 * index, 45., 30.)) for index, name in enumerate(names))
    save_photogrammetry(objects_root, photo)
    objects = load_objects(objects_root)
    objects.unassigned.append(Face("loose", "Loose", photo=names))
    save_objects(objects_root, objects)
    window, tab = request.getfixturevalue("catalogue")
    rows = [tab.register_index(PhotoPointKey(name)) for name in names]
    tab.tree.expand(rows[0].parent().parent())
    tab.tree.expand(rows[0].parent())
    for row, modifiers in ((rows[0], Qt.NoModifier), (rows[-1], Qt.ShiftModifier)):
        tab.tree.scrollTo(row)
        QTest.mouseClick(tab.tree.viewport(), Qt.LeftButton, modifiers, pos=tab.tree.visualRect(row).center())
    assert set(rows) == set(tab.tree.selectionModel().selectedRows())
    qtbot.waitUntil(lambda: {point.label for point in window.placed_view.content.points
                            if point.key[0] == "photo" and point.label} == set(names))
    return window, tab, rows, names


def test_moves_seven_selected_rows(qtbot, selected_photo_rows, monkeypatch):
    window, tab, rows, names = selected_photo_rows

    def choose(dialog):
        dialog.setTextValue("Frame › Front")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose)
    tab.tree.scrollTo(rows[0])
    tab.tree.customContextMenuRequested.emit(tab.tree.visualRect(rows[0]).center())
    menu = QApplication.activePopupWidget()
    assert {"New face from 7 points…", "Don't use these points"} <= {action.text() for action in menu.actions()}
    run_open_menu(qtbot, "Move points to…", None)
    wait_for_catalogue_edit(qtbot, window, tab)
    root = window.project_state.view.root
    assert set(load_objects(root).face("front").photo) == {"P1", *names}
    assert window.edit_history.action.isEnabled()
    window.edit_history.action.trigger()
    wait_for_catalogue_edit(qtbot, window, tab)
    assert set(load_objects(root).face("loose").photo) == set(names)
    assert load_objects(root).face("front").photo == ("P1",)


@pytest.mark.usefixtures("photo_destination")
def test_shift_rectangle_adds_points(qtbot, catalogue):
    window, objects = catalogue
    plotter = window.view3d.plotter
    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, (35., 45., 30.)))
    qtbot.waitUntil(lambda: objects.scene_actions.photos == {"Q1"})

    drag(plotter, screen_point(plotter, (44., 81., 30.)),
         screen_point(plotter, (75., 39., 30.)), Qt.ControlModifier | Qt.ShiftModifier)

    qtbot.waitUntil(lambda: objects.scene_actions.photos == {"Q1", "Q2", "Q3"})


def test_delete_face_is_reversible(qtbot, catalogue, monkeypatch):
    """Undo restores the assignments while sticker observations remain intact."""
    window, objects = catalogue
    root = window.project_state.view.root
    objects.tree.setCurrentIndex(objects.register_index(FaceKey("front")))
    choose_menu(qtbot, window, (47., 110., 30.), Qt.LeftButton, "Link Mark plane")
    wait_for_catalogue_edit(qtbot, window, objects)
    before = load_objects(root).face("front")
    assert any(source.mark_key == ("a", 1) for source in before.sources)
    saved_stickers = markers_path(root).read_bytes()

    monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QMessageBox.Yes)
    open_face_menu(qtbot, objects, "front")
    run_open_menu(qtbot, "Delete face", None)
    wait_for_catalogue_edit(qtbot, window, objects)
    assert load_objects(root).face_of_photo("P1") is None
    assert objects.register_index(PhotoPointKey(None)).isValid()
    assert markers_path(root).read_bytes() == saved_stickers

    assert window.edit_history.action.isEnabled()
    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: objects.reads.wanted is None and not window.job_queue.sequence.busy)
    assert load_objects(root).face("front") == before


@pytest.mark.usefixtures("photo_destination")
def test_blank_face_name_disables_create(qtbot, catalogue, monkeypatch):
    """Blank face name leaves create disabled."""
    window, objects = catalogue
    select_unassigned_points(qtbot, window)
    messages = []

    def inspect(dialog):
        buttons = dialog.findChild(QDialogButtonBox)
        assert not buttons.button(QDialogButtonBox.Ok).isEnabled()
        messages.extend(label.text() for label in dialog.findChildren(QLabel))
        return dialog.DialogCode.Rejected

    monkeypatch.setattr(window.dialogs, "run", inspect)
    assert objects.scene_actions.photos == {"Q1", "Q2", "Q3"}
    choose_menu(qtbot, window, (35., 45., 30.), Qt.RightButton,
                "New face from 3 points…")

    assert "Enter a name" in messages


@pytest.fixture
def measure_mark(qtbot, catalogue_project):
    project = catalogue_project
    path = transforms_path(project)
    document = load_payload(path, TRANSFORMS)
    document["adjustment_id"] = "placed"
    document["scans"] = {"a": {"fixed": True}, "b": {"fixed": False}}
    store_payload(path, TRANSFORMS, document, root=project)
    np.savez(covariance_path(project), covariance=np.eye(6) * .01, origin=np.zeros(3),
             scan_ids=np.array(["b"]), scan_columns=np.array([0]), adjustment_id="placed")
    with open_window(qtbot, project) as window:
        window.set_workspace("measure")
        page = window.measure_page
        wait_for_result(qtbot, lambda: page.browser.catalogue_index(FaceKey("front")).isValid()
                        and any(guide.key == ("a", 1) for guide in page.face_search.guides.marks), timeout=5_000)
        page.browser.choose_face("front")
        key = SceneItem(SceneItemKind.MARK_PLANE, "a", 1)
        wait_for_result(qtbot, lambda: page.viewport.placed.content is not None
                        and any(target.key == key for target in page.viewport.placed.content.targets)
                        and page.viewport.placed.reads.wanted is None, timeout=5_000)
        plotter = window.view3d.plotter
        plotter.camera_position = [(85., 114., 550.), (85., 114., 30.), (0., 1., 0.)]
        plotter.reset_camera_clipping_range()
        yield window, project, (47., 90., 30.)


@pytest.fixture
def assigned_measure_mark(qtbot, measure_mark):
    window, project, point = measure_mark
    choose_menu(qtbot, window, point, Qt.RightButton, "Link Mark plane")
    page = window.measure_page
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy
                    and page.face_search.reads.wanted is None and page.faces.record_reads.wanted is None
                    and page.faces.map_reads.wanted is None and page.viewport.placed.reads.wanted is None)
    target = next(mark for mark in page.viewport.placed.content.targets if mark.key == SceneItem(SceneItemKind.MARK_PLANE, "a", 1))
    viewport = window.view3d.plotter
    point = min(target.points, key=lambda xyz: (screen_point(viewport, xyz) - viewport.rect().center()).manhattanLength())
    return window, project, point


def test_measure_menu_links_mark_plane(assigned_measure_mark):
    """Measure adds a mark plane through the same menu."""
    _, project, _ = assigned_measure_mark

    assert any(source.mark_key == ("a", 1) for source in load_objects(project).face("front").sources)


def test_measure_menu_unlinks_mark_plane(qtbot, assigned_measure_mark):
    """Measure removes a mark plane through the same menu."""
    window, project, point = assigned_measure_mark
    choose_menu(qtbot, window, point, Qt.RightButton, "Unlink Mark plane")
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    face = load_objects(project).face("front")
    assert ("a", 1) in face.decisions.excluded_marks
    assert not any(source.mark_key == ("a", 1) for source in face.sources)


@pytest.mark.parametrize("workspace", ["register", "measure"])
def test_stale_menu_refuses_changed_plane(qtbot, request, workspace):
    """An open assignment menu rejects a changed mark plane."""
    if workspace == "register":
        window, objects = request.getfixturevalue("catalogue")
        project = window.project_state.view.root
        point = (47., 110., 30.)
        objects.tree.setCurrentIndex(objects.register_index(FaceKey("front")))
        window.view3d.plotter.camera_position = [(85., 114., 550.), (85., 114., 30.), (0., 1., 0.)]
        window.view3d.plotter.reset_camera_clipping_range()
    else:
        window, project, point = request.getfixturevalue("measure_mark")

    def rename_in_mark():
        model = ProjectModel(DiskPlaneRepository(project, points_for=lambda scan: read_ply_xyz(project / f"{scan}.ply")))
        model.open_scan("a")
        model.update_plane(1, name="Revised panel")
        model.save()

    messages = []
    window.statusBar().messageChanged.connect(messages.append)
    command = "Link Mark plane"
    if workspace == "register":
        choose_menu(qtbot, window, point, Qt.RightButton, command, before_command=rename_in_mark)
    else:
        viewport = window.view3d.plotter
        scene = window.measure_page.viewport.placed.content
        mark = SceneItem(SceneItemKind.MARK_PLANE, "a", 1)
        scene.on_context(mark, viewport.mapToGlobal(screen_point(viewport, point)))
        run_open_menu(qtbot, command, rename_in_mark)
    refusal = "The object scene changed" if workspace == "register" else "The Mark plane has changed"
    wait_for_result(qtbot, lambda: any(refusal in message for message in messages))

    assert not any(source.mark_key == ("a", 1) for source in load_objects(project).face("front").sources)
