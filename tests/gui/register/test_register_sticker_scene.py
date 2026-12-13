"""Review and correct the correspondence between indicated measurements."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QMessageBox

from cloudet.gui.project_selection import FaceKey, PhotoPointKey
from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.markers import Observation, load_markers, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, load_matches, save_matches
from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry
from cloudet.data.registration_files import transforms_path
from cloudet.gui.register.object_scene import ObjectTarget, ObjectTargetKind
from cloudet.gui.register.sticker_pair_scene import LINK_COLOUR, LONG_LINK_COLOUR
from cloudet.register.matching import change_project_match
from tests.support.register_testbed import objects_root, open_window, root
from tests.support.window_actions import button, drag, screen_point, tab, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def pairing_project(objects_root):
    project = objects_root
    photo_points = load_photogrammetry(project)
    photo = photo_points.get("P1")
    photo_points.points = [replace(point, use=False) if point.name == "P2" else point for point in photo_points.points]
    save_photogrammetry(project, photo_points)
    first, second, distant = photo.xyz + np.array([(2.84, 0., 0.), (0.12, 0., 0.), (0., 3.46, 0.)])
    original = load_markers(project)
    measures = [Observation("a", name, tuple(dot), kind="sticker", normal=(0., 0., 1.), offset_mm=0., face_xyz=dot)
                for name, dot in (("S1", first), ("S2", second), ("S3", distant))]
    save_markers(project, replace(original, observations=[*original.observations, *measures]))

    registration = transforms_path(project)
    document = load_payload(registration, TRANSFORMS)
    document["photogrammetry"] = {"similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.]}}
    store_payload(registration, TRANSFORMS, document, root=project)
    preceding_frame = Similarity(np.eye(3), np.array([200., 0., 0.]))
    save_matches(project, MatchResult(preceding_frame, [MatchPair("P1", "S1", photo.xyz, 0.2)], 3.,
                                      unmatched_markers=["S2", "S3"]))
    return project


def show_front_pair_view(window, qtbot):
    tab(window.register_panes.tabs, "Objects")
    browser = window.register_panes.objects_tab
    wait_for_result(qtbot, lambda: browser.reads.wanted is None and browser.scene_actions.browser is not None)
    browser.tree.setCurrentIndex(browser.register_index(FaceKey("front")))
    wait_for_result(qtbot, lambda: window.placed_view.reads.wanted is None)
    plotter = window.view3d.plotter
    plotter.camera_position = [(110., 120., 44.), (110., 120., 30.), (0., 1., 0.)]
    plotter.reset_camera_clipping_range()
    return browser


@pytest.fixture
def face_view(qtbot, pairing_project):
    with open_window(qtbot, pairing_project) as window:
        yield window, show_front_pair_view(window, qtbot)


def link_stroke(window):
    return next(line for line in window.placed_view.content.strokes if line.key == ("pair", "P1"))


def test_pair_distance_matches_catalogue(face_view):
    """Pair distance agrees across the scene and catalogue."""
    window, browser = face_view
    stroke = link_stroke(window)
    distance = np.linalg.norm(stroke.points[1] - stroke.points[0])

    assert stroke.colour == LONG_LINK_COLOUR
    assert distance == pytest.approx(2.84)
    assert browser.register_index(FaceKey("front")).siblingAtColumn(1).data() == f"1 pair · max {distance:.2f} mm"
    photo = browser.register_index(PhotoPointKey("P1"))
    assert f"{distance:.2f} mm" in photo.data(Qt.ToolTipRole)

    browser.tree.setCurrentIndex(photo)

    assert f"{distance:.2f} mm" in window.register_panes.card.text()


def click(window, kind, name):
    key = ObjectTarget(kind, name)
    scene = window.placed_view.content
    target = next(target for target in scene.targets if target.key == key)
    plotter = window.view3d.plotter
    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, target.points[0]))


@pytest.fixture
def corrected_pair(qtbot, face_view):
    window, browser = face_view
    click(window, ObjectTargetKind.PHOTO, "P1")
    wait_for_result(qtbot, lambda: any(target.key == ObjectTarget(ObjectTargetKind.STICKER, "S2")
                                      for target in window.placed_view.content.targets))
    click(window, ObjectTargetKind.STICKER, "S2")
    wait_for_result(qtbot, lambda: browser.scene_actions.browser.pairing.segments["P1"].sticker == "S2")
    wait_for_result(qtbot, lambda: not window.job_queue.active)
    return window, browser


def test_hollow_sticker_creates_manual_pair(corrected_pair, pairing_project):
    """Clicking the hollow sticker records a manual pair."""
    matches = load_matches(pairing_project)

    pair, = matches.used_pairs()
    assert (pair.marker, pair.fixed, pair.distance_mm) == ("S2", True, pytest.approx(0.12))
    assert matches.unmatched_markers == ["S1", "S3"]


def test_new_pair_reports_distance_change(corrected_pair):
    """The repaired line reports the distance change."""
    window, _ = corrected_pair

    assert link_stroke(window).colour == LINK_COLOUR
    assert "0.12 mm away (was 2.84 mm) · Undo" in window.statusBar().currentMessage()


def test_undo_restores_the_automatic_pair(qtbot, corrected_pair, pairing_project):
    window, browser = corrected_pair

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: browser.scene_actions.browser.pairing.segments["P1"].sticker == "S1")

    restored, = load_matches(pairing_project).used_pairs()
    assert (restored.marker, restored.fixed) == ("S1", False)
    assert link_stroke(window).colour == LONG_LINK_COLOUR


def test_photo_row_focuses_without_pairing(face_view):
    """Selecting the photo row only focuses its pair."""
    window, browser = face_view

    browser.tree.setCurrentIndex(browser.register_index(PhotoPointKey("P1")))

    assert not any(target.key.kind is ObjectTargetKind.STICKER for target in window.placed_view.content.targets)


def test_escape_cancels_pair_first(qtbot, face_view):
    window, browser = face_view
    plotter = window.view3d.plotter
    click(window, ObjectTargetKind.PHOTO, "P1")
    wait_for_result(qtbot, lambda: browser.scene_actions.pair_photo == "P1")

    QTest.keyClick(plotter, Qt.Key_Escape)
    wait_for_result(qtbot, lambda: browser.scene_actions.pair_photo is None)
    assert browser.scene_actions.photos == {"P1"}

    QTest.keyClick(plotter, Qt.Key_Escape)
    wait_for_result(qtbot, lambda: not browser.scene_actions.photos)


def test_cancel_distant_pair_keeps_matches(qtbot, face_view, pairing_project, monkeypatch):
    """Cancelling a distant pair keeps the matches."""
    window, _ = face_view
    original = load_matches(pairing_project)
    prompts = []

    def cancel(dialog):
        prompts.append(dialog.text())
        return QMessageBox.Cancel

    monkeypatch.setattr(window.dialogs, "run", cancel)
    click(window, ObjectTargetKind.PHOTO, "P1")
    key = ObjectTarget(ObjectTargetKind.STICKER, "S3")
    wait_for_result(qtbot, lambda: any(target.key == key for target in window.placed_view.content.targets))
    click(window, ObjectTargetKind.STICKER, "S3")
    wait_for_result(qtbot, lambda: prompts, timeout=5_000)

    assert prompts == ["This sticker is 3.5 mm away. Pair anyway?"]
    assert load_matches(pairing_project) == original


def test_excluding_a_pair_asks_for_a_reason(face_view, monkeypatch):
    window, browser = face_view
    labels = []

    def cancel(dialog):
        labels.extend((dialog.windowTitle(), dialog.labelText()))
        labels.extend(label.text() for label in dialog.findChildren(QLabel))
        return 0

    monkeypatch.setattr(window.dialogs, "run", cancel)
    _, command, _ = browser.scene_actions.pair_edits.commands(browser.scene_actions.browser, "P1")[0]
    command()

    assert "Don't use this pair" in labels
    assert "Why?" in labels
    assert "Enter a reason" in labels



def test_excluded_photo_remains_selectable(qtbot, face_view):
    """A photo point left out of adjust can still be selected."""
    window, _ = face_view
    plotter = window.view3d.plotter
    plotter.camera_position = [(200., 80., 90.), (200., 80., 30.), (0., 1., 0.)]
    plotter.reset_camera_clipping_range()
    at = screen_point(plotter, (200., 80., 30.))

    corner = QPoint(12, 12)
    drag(plotter, at - corner, at + corner, Qt.ControlModifier)

    wait_for_result(qtbot, lambda: "1 photogrammetry point selected" in window.status_message(workspace="register"))
    assert "right-click to move" in window.status_message(workspace="register")


def test_excluded_point_explains_reinclusion(pairing_project):
    """Linking a point left out explains how to use it again."""
    previous = load_matches(pairing_project)
    with pytest.raises(ValueError, match="The point is left out; use it again or Undo"):
        change_project_match(pairing_project, "link", "P2", marker="S2", reason="checked")
    assert load_matches(pairing_project) == previous


def test_stale_objects_read_keeps_feedback(qtbot, face_view):
    """Check feedback survives a replaced objects read."""
    window, browser = face_view
    browser.after_stickers_saved("2 points left out", include_precheck=True)
    browser.refresh()

    wait_for_result(qtbot, lambda: window.statusBar().currentMessage().startswith("2 points left out ·"),
                    timeout=5_000)

    assert not window.register_panes.precheck.stale()


def test_matching_runs_off_the_window_thread(qtbot, face_view, monkeypatch):
    from threading import Event, get_ident

    from cloudet.gui.register import object_actions

    window, browser = face_view
    main_thread = get_ident()
    began, release = Event(), Event()
    calls = []

    def match(root, _registration, *, near_mm):
        calls.append(get_ident())
        began.set()
        assert release.wait(10)
        matches = load_matches(root)
        return matches, lambda _root: None

    monkeypatch.setattr(object_actions, "rematch_project", match)
    try:
        button(browser.page, "Match to stickers").click()
        wait_for_result(qtbot, began.is_set)
        assert "Matching photogrammetry points to stickers" in window.statusBar().currentMessage()
        assert calls[0] != main_thread
    finally:
        release.set()
    wait_for_result(qtbot, lambda: "points matched" in window.statusBar().currentMessage())


def test_moved_photo_blocks_pairing(qtbot, face_view, pairing_project, monkeypatch):
    """Pair confirmation cannot save after the photo moves."""
    window, _ = face_view
    before = load_matches(pairing_project)
    prompts = []

    def move_point_before_reply(dialog):
        prompts.append(dialog.text())
        photo = load_photogrammetry(pairing_project)
        photo.points = [replace(point, xyz=tuple(np.asarray(point.xyz) + (0., .5, 0.)))
                        if point.name == "P1" else point for point in photo.points]
        save_photogrammetry(pairing_project, photo)
        return QMessageBox.Yes

    monkeypatch.setattr(window.dialogs, "run", move_point_before_reply)
    click(window, ObjectTargetKind.PHOTO, "P1")
    distant = ObjectTarget(ObjectTargetKind.STICKER, "S3")
    wait_for_result(qtbot, lambda: any(target.key == distant for target in window.placed_view.content.targets))
    click(window, ObjectTargetKind.STICKER, "S3")
    wait_for_result(qtbot, lambda: "The object scene changed" in window.status_message(workspace="register"))

    assert prompts == ["This sticker is 3.5 mm away. Pair anyway?"]
    assert load_matches(pairing_project) == before

    assert window.close()
    with open_window(qtbot, pairing_project) as current_window:
        show_front_pair_view(current_window, qtbot)
        monkeypatch.setattr(current_window.dialogs, "run", lambda _dialog: QMessageBox.Yes)
        click(current_window, ObjectTargetKind.PHOTO, "P1")
        wait_for_result(qtbot, lambda: any(target.key == distant for target in current_window.placed_view.content.targets))
        click(current_window, ObjectTargetKind.STICKER, "S3")
        wait_for_result(qtbot, lambda: any(pair.marker == "S3" for pair in load_matches(pairing_project).used_pairs()))

    pair, = load_matches(pairing_project).used_pairs()
    assert (pair.marker, pair.fixed, pair.distance_mm) == ("S3", True, pytest.approx(2.96))
