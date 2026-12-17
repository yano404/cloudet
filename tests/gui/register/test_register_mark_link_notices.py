"""Report the photo points and Mark planes actually added by a saved edit."""

import numpy as np
import pytest

from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.gui.common import render_surface
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces import mark_guides
from cloudet.surfaces.mark_guides import MarkGuideChange
from tests.support.project_records import save_plane
from tests.support.register_testbed import basic_project, open_window
from tests.support.sticker_testbed import sticker_circle
from tests.support.window_actions import wait_for_result


@pytest.fixture
def catalogue(tmp_path):
    basic_project(tmp_path)
    save_objects(tmp_path, Objects([Obj("frame", "Frame", faces=[
        Face("front", "Front"), Face("rail", "Rail", photo=("P3",)),
    ])]))
    transforms = transforms_path(tmp_path)
    placed = load_payload(transforms, TRANSFORMS)
    similarity = Similarity(np.eye(3), np.zeros(3))
    placed["photogrammetry"] = {"similarity": {"rotation": similarity.rotation.tolist(),
                                              "translation": similarity.translation.tolist()}}
    store_payload(transforms, TRANSFORMS, placed, root=tmp_path)
    np.savez(covariance_path(tmp_path), covariance=np.eye(6) * 0.0001, origin=np.zeros(3),
             scan_ids=np.array(["b"]), scan_columns=np.array([0]), adjustment_id=placed["adjustment_id"])
    observations = []
    for scan, markers, offset in (("a", ("S1", "S2"), np.zeros(3)),
                                  ("b", ("S2",), np.array([.5, -.3, .25]))):
        corners = np.array([[85., 85., 30.], [140., 85., 30.], [140., 140., 30.], [85., 140., 30.]]) + offset
        circles = []
        for index, marker in enumerate(markers):
            xyz = tuple(np.array([110. if marker == "S1" else 125., 120., 30.]) + offset)
            circles.append(sticker_circle(index, xyz))
            observations.append(Observation(scan, marker, xyz, kind="sticker", plane_id=0,
                                            circle_index=index, normal=(0., 0., 1.), face_xyz=xyz, offset_mm=0.))
        fit = {"plane": {"normal": [0., 0., 1.], "d": -30. - offset[2]}, "circles": circles}
        save_plane(scan_dir(tmp_path, scan), 0, f"{scan.upper()} Panel", corners, np.arange(4), None, None,
                   fit_summary=fit)
    prior = load_markers(tmp_path)
    save_markers(tmp_path, MarkerSet([*prior.observations, *observations], sigma_mm=0.03))
    save_matches(tmp_path, MatchResult(similarity, [MatchPair("P1", "S1"), MatchPair("P2", "S2")], 2.))
    return tmp_path


@pytest.fixture
def without_rendering(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)


def mark_change(window):
    state = window.project_state
    view = state.view
    guides = state.mark_guides.place_guides(view.catalogue.mark_planes, view.transforms)
    guide = next(guide for guide in guides if guide.key == ("a", 0))
    return MarkGuideChange(guide, "front", assign=True)


def register_objects(window, qtbot):
    panes = window.register_panes
    tab = panes.objects_tab
    panes.tabs.setCurrentWidget(tab.page)
    wait_for_result(qtbot, lambda: tab._loaded is not None and tab.reads.wanted is None)
    return tab.scene_actions


@pytest.mark.usefixtures("without_rendering")
@pytest.mark.parametrize(("workspace", "selected", "saved_keys", "added", "extra"), [
    ("register", (), [("a", 0)], ("P1", "P2"), "Added 2 photogrammetry points (P1, P2)."),
    ("register", ("P1",), [("a", 0)], ("P2",),
     "Also linked 1 Mark plane (a › A Panel). Added 1 photogrammetry point (P2)."),
    ("register", ("P1", "P2"), [("a", 0), ("b", 0)], (),
     "Also linked 2 Mark planes (a › A Panel, b › B Panel)."),
    ("measure", (), [("a", 0)], ("P1", "P2"), "Added 2 photogrammetry points (P1, P2)."),
], ids=["register-mark", "new-one-photo", "new-both-photos", "measure-mark"])
def test_success_reports_saved_links_only(catalogue, qtbot, monkeypatch, workspace, selected, saved_keys, added, extra):

    def create(dialog):
        dialog.setTextValue("New Panel")
        return dialog.DialogCode.Accepted

    root = catalogue
    if workspace == "measure":
        run_survey(root)
    with open_window(qtbot, root) as window:
        monkeypatch.setattr(window.dialogs, "run", create)
        if workspace == "measure":
            window.set_workspace("measure")
            page = window.measure_page
            qtbot.waitUntil(lambda: page.faces.record is not None)
            window.guard(lambda: page.edits._save_mark_plane(mark_change(window)), workspace=workspace)
            prefix = "Added the Mark plane to Frame › Front."
        else:
            actions = register_objects(window, qtbot)
            assert not actions.browser.mark_links
            if selected:
                window.guard(lambda: actions.edits.new_face(actions.browser, selected, "Unassigned"), workspace=workspace)
                prefix = "New face saved."
            else:
                window.guard(lambda: actions.edits._edit_mark(actions.browser, mark_change(window)), workspace=workspace)
                prefix = "Mark plane assignment saved."
        qtbot.waitUntil(lambda: window.statusBar().currentMessage().startswith(prefix), timeout=15_000)
        assert window.statusBar().currentMessage() == f"{prefix} {extra}"
        objects = load_objects(root)
        face = objects.face_of_photo("P1")
        assert face.photo == ("P1", "P2") and objects.face("rail").photo == ("P3",)
        assert [source.mark_key for source in face.sources] == saved_keys
        if workspace == "register":
            assert actions.browser.mark_links == {("a", 0): face.id, ("b", 0): face.id}
        values = read_operation_history(root).operations[-1].values
        saved_added = (tuple(photo for link in values["mark_links"] for photo in link["photos"]) if selected
                       else tuple(values["photos"]))
        assert saved_added == added


@pytest.mark.usefixtures("without_rendering")
def test_refused_mark_save_does_not_report_an_addition(catalogue, qtbot, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("Catalogue write refused")

    monkeypatch.setattr(mark_guides, "save_objects", refuse)
    before = objects_path(catalogue).read_bytes()
    with open_window(qtbot, catalogue) as window:
        actions = register_objects(window, qtbot)
        window.guard(lambda: actions.edits._edit_mark(actions.browser, mark_change(window)), workspace="register")
        prefix = "Mark plane assignment could not be saved."
        qtbot.waitUntil(lambda: window.statusBar().currentMessage().startswith(prefix), timeout=15_000)
        assert window.statusBar().currentMessage() == f"{prefix} Catalogue write refused"
    assert objects_path(catalogue).read_bytes() == before
    assert not operation_history_path(catalogue).exists()


@pytest.mark.usefixtures("without_rendering")
def test_conflict_warning_survives_and_repeated_link_reports_no_addition(catalogue, qtbot):
    objects = load_objects(catalogue)
    objects.place_photo("P2", "rail", allow_unassigned=True)
    save_objects(catalogue, objects)
    notices = []
    with open_window(qtbot, catalogue) as window:
        change = mark_change(window)
        changed = change.save(catalogue, objects.saved_version, notices=notices)
        assert notices == ["S2 kept on Frame › Rail.", "Added 1 photogrammetry point (P1)."]
        assert changed.face("front").photo == ("P1",)
        assert set(changed.face("rail").photo) == {"P2", "P3"}
        assert changed.face("front").sources[0].excluded_stickers == ("S2",)
        paths = (objects_path(catalogue), operation_history_path(catalogue))
        before = tuple(path.read_bytes() for path in paths)
        repeated = []
        change.save(catalogue, changed.saved_version, notices=repeated)
        assert repeated == ["S2 kept on Frame › Rail."]
        assert tuple(path.read_bytes() for path in paths) == before
