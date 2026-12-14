"""Find scan regions from the Measure workspace."""

from dataclasses import replace
from threading import Event

import pytest
from PySide6.QtCore import QPoint

from tests.support.window_actions import choose_measure_stage, stage_caption
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.project_selection import FaceKey, PhotoPointKey
from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition, save_face_acquisition
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.gui.measure import face_search, inspection_view, object_operations
from cloudet.gui.measure.scene import SceneItemKind
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind
from cloudet.measure.find_faces import find_faces
from cloudet.measure.survey_workflow import run_survey
from tests.support.register_testbed import open_window
from tests.support.scan_project_testbed import write_scan_project
from tests.support.survey_testbed import photogrammetry_search_project


pytestmark = pytest.mark.rendering


@pytest.fixture
def search_project(tmp_path):
    """Create a fitted coordinate frame and a face with photo points."""
    photogrammetry_search_project(tmp_path)
    return tmp_path


@pytest.mark.parametrize("button_name", ("find", "prompt_find"))
def test_finding_faces_shows_acquired_scans(search_project, qtbot, button_name):
    with open_window(qtbot, search_project) as window:
        window.set_workspace("measure")
        page = window.measure_page
        button = getattr(page.stages, button_name)
        qtbot.waitUntil(lambda: button.isVisible() and button.isEnabled())
        button.click()
        qtbot.waitUntil(lambda: not page.face_search.running)
        assert page.browser.catalogue_index(FaceKey("top")).siblingAtColumn(1).data() == "✓ 2 scans"
        assert load_face_acquisition(search_project, "placed").faces["top"].scans == ("first", "second")
        assert not load_objects(search_project).face("top").sources


def test_find_count_matches_stage(search_project, qtbot):
    """Find counts agree with the faces stage."""
    with open_window(qtbot, search_project) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(page.stages.find.isEnabled)
        page.stages.find.click()
        qtbot.waitUntil(lambda: "Found 1 of 1 faces (1 new)." in window.statusBar().currentMessage())
        assert stage_caption(page, MeasureStage.FACES) == "1 Faces · 1 / 1"


def test_initial_count_waits_for_guides(search_project, qtbot, monkeypatch):
    find_faces(search_project, cancelled=lambda: False, progress=lambda *_: None)
    read_started, release = Event(), Event()
    read = face_search.read_face_guides

    def hold_guides(*args, **kwargs):
        read_started.set()
        assert release.wait(10)
        return read(*args, **kwargs)

    monkeypatch.setattr(face_search, "read_face_guides", hold_guides)
    with open_window(qtbot, search_project) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(read_started.is_set)
            page = window.measure_page
            assert stage_caption(page, MeasureStage.FACES) == "1 Faces · checking…"
        finally:
            release.set()
        qtbot.waitUntil(lambda: stage_caption(page, MeasureStage.FACES) == "1 Faces · 1 / 1")


def test_stale_find_is_labelled(search_project, qtbot):
    previous = find_faces(search_project, cancelled=lambda: False, progress=lambda *_: None)
    save_face_acquisition(search_project, replace(previous, scan_input_version=None))
    with open_window(qtbot, search_project) as window:
        window.set_workspace("measure")
        browser = window.measure_page.browser
        qtbot.waitUntil(lambda: browser.catalogue_index(FaceKey("top")).siblingAtColumn(1).data()
                       == "stale · run Find again")


def test_move_keeps_hidden_points(qtbot, search_project, monkeypatch):
    """Moving a visible selection leaves points hidden by the face filter in place."""
    objects = load_objects(search_project)
    objects.face("top").photo = ("P1", "P2", "P3")
    objects.unassigned.extend((Face("other", "Other", photo=("P4",)), Face("destination", "Destination")))
    save_objects(search_project, objects)
    monkeypatch.setattr(object_operations, "choose_face_destination", lambda *_: "destination")
    monkeypatch.setattr(object_operations, "action_menu", lambda _widget, _position, commands: commands[0][1]())

    with open_window(qtbot, search_project) as window:
        register = window.register_panes.objects_tab
        qtbot.waitUntil(lambda: register.register_index(PhotoPointKey("P4")).isValid())
        select_rows(register.tree.selectionModel(), [register.register_index(PhotoPointKey(name)) for name in ("P1", "P4")])
        window.set_workspace("measure")
        page = window.measure_page
        page.browser.choose_face("top")
        qtbot.waitUntil(lambda: bool(page.face_search.guides.photos))
        page.edits.show_only("top")
        target = next(mark.key for mark in page.viewport.placed.content.targets
                      if mark.key.kind is SceneItemKind.PHOTO and mark.key.identity == "P1")

        page.edits.scene_menu(target, QPoint())
        qtbot.waitUntil(lambda: window.status_message(workspace="measure").startswith("Photogrammetry points moved."))

        assert load_objects(search_project).face("destination").photo == ("P1",)
        assert load_objects(search_project).face("other").photo == ("P4",)


def test_first_inspection_reports_update(search_project, qtbot, monkeypatch):
    """First inspection shows the list is updating."""
    examining, release = Event(), Event()
    run_survey(search_project)

    def inspect(*_args, **_kwargs):
        examining.set()
        assert release.wait(10)
        return InspectionResult()

    monkeypatch.setattr(inspection_view, "inspect_faces", inspect)
    with open_window(qtbot, search_project) as window:
        try:
            window.set_workspace("measure")
            page = window.measure_page
            page.choose_stage(MeasureStage.INSPECT)
            qtbot.waitUntil(examining.is_set)
            assert page.inspection.panel.details.text() == "Updating the list…"
            assert stage_caption(page, MeasureStage.INSPECT) == "2 Inspect…"
        finally:
            release.set()


def test_find_waits_for_the_inspection(search_project, qtbot, monkeypatch):
    examining, release, acquiring = Event(), Event(), Event()
    run_survey(search_project)
    original_find = face_search.find_faces

    def inspect(*_args, **_kwargs):
        examining.set()
        assert release.wait(10)
        return InspectionResult()

    def find(*args, **kwargs):
        acquiring.set()
        return original_find(*args, **kwargs)

    monkeypatch.setattr(inspection_view, "inspect_faces", inspect)
    monkeypatch.setattr(face_search, "find_faces", find)
    with open_window(qtbot, search_project) as window:
        try:
            window.set_workspace("measure")
            page = window.measure_page
            qtbot.waitUntil(lambda: examining.is_set() and page.stages.find.isEnabled())
            page.stages.find.click()
            assert window.statusBar().currentMessage() == "Waiting for the inspection…"
            assert not acquiring.is_set()
        finally:
            release.set()
        qtbot.waitUntil(lambda: acquiring.is_set() and not page.face_search.running)


def test_finding_retains_the_inspection_rows(search_project, qtbot, monkeypatch):
    finding, release = Event(), Event()
    run_survey(search_project)
    issue = InspectionIssue(IssueKind.SCAN, ("top",), "first", .2, .001)
    original_find = face_search.find_faces

    def find(*args, **kwargs):
        finding.set()
        assert release.wait(10)
        return original_find(*args, **kwargs)

    monkeypatch.setattr(inspection_view, "inspect_faces", lambda *_args, **_kw: InspectionResult((issue,)))
    monkeypatch.setattr(face_search, "find_faces", find)
    with open_window(qtbot, search_project) as window:
        try:
            window.set_workspace("measure")
            page = window.measure_page
            qtbot.waitUntil(lambda: page.inspection.ready and page.stages.find.isEnabled())
            page.stages.find.click()
            qtbot.waitUntil(finding.is_set)
            page.choose_stage(MeasureStage.INSPECT)
            assert page.inspection.panel.issues.count() == 1
            assert not page.inspection.panel.issues.isEnabled()
            assert not page.inspection.commands()
        finally:
            release.set()


def test_missing_objects_links_to_register(tmp_path, qtbot):
    """Missing objects opens register objects."""
    with open_window(qtbot, write_scan_project(tmp_path)) as window:
        window.set_workspace("measure")
        window.measure_page.stages.destinations["objects"].click()
        assert window.workspace == "register"
        assert window.register_panes.tabs.currentWidget() is window.register_panes.objects_tab.page


def test_return_reopens_last_stage(search_project, qtbot):
    """A return opens the last measure stage."""
    from cloudet.gui.measure.stages import MeasureStage

    with open_window(qtbot, search_project) as window:
        window.set_workspace("measure")
        page = window.measure_page
        choose_measure_stage(page, MeasureStage.INSPECT)
        window.set_workspace("register")
        window.set_workspace("measure")

        assert page.stages.selector.selected_key is MeasureStage.INSPECT


def test_inspection_keeps_count_when_busy(search_project, qtbot, monkeypatch):
    """Inspection keeps the previous count while checking found faces."""
    checking, release = Event(), Event()
    run_survey(search_project)
    issue = InspectionIssue(IssueKind.SCAN, ("top",), "first", .2, .001)
    first = True

    def inspect(*_args, **_kwargs):
        nonlocal first
        if first:
            first = False
            return InspectionResult((issue,))
        checking.set()
        assert release.wait(10)
        return InspectionResult()

    monkeypatch.setattr(inspection_view, "inspect_faces", inspect)
    with open_window(qtbot, search_project) as window:
        window.set_workspace("measure")
        page = window.measure_page
        try:
            qtbot.waitUntil(lambda: page.inspection.ready and page.stages.find.isEnabled())
            page.stages.find.click()
            qtbot.waitUntil(checking.is_set, timeout=10_000)
            page.choose_stage(MeasureStage.INSPECT)

            assert stage_caption(page, MeasureStage.INSPECT) == "2 Inspect · 1 to look at…"
            assert page.inspection.panel.details.text() == "Checking the found faces…"
        finally:
            release.set()
        qtbot.waitUntil(lambda: stage_caption(page, MeasureStage.INSPECT) == "2 Inspect · done")


@pytest.fixture
def cancelled_search(search_project, qtbot, monkeypatch):
    acquire = face_search.find_faces
    acquire(search_project, cancelled=lambda: False, progress=lambda *_: None)
    saved = face_acquisition_path(search_project, "placed")
    before = saved.read_bytes()
    objects = load_objects(search_project)
    objects.add_face(Face("other", "Other"), "fixture")
    save_objects(search_project, objects)
    run_survey(search_project)
    first, release = Event(), Event()

    def pause_after_one(root, *, progress, **options):
        def report(count, total):
            progress(count, total)
            if count == 1:
                first.set()
                assert release.wait(10)
        return acquire(root, progress=report, **options)

    monkeypatch.setattr(face_search, "find_faces", pause_after_one)
    with open_window(qtbot, search_project) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(page.stages.find.isEnabled)
        try:
            assert page.stages.find.isVisible()
            page.stages.find.click()
            qtbot.waitUntil(first.is_set)
            choose_measure_stage(page, MeasureStage.INSPECT)
            assert not page.inspection.commands()
            assert page.stages.cancel.isEnabled()
            page.stages.cancel.click()
        finally:
            release.set()
        choose_measure_stage(page, MeasureStage.FACES)
        qtbot.waitUntil(lambda: not page.stages.cancel.isVisible() and page.stages.find.isEnabled())
        qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.is_current
                        and not window.job_queue.sequence.busy)
        yield window, saved, before


def test_cancel_preview_keeps_saved_faces(cancelled_search):
    _, saved, before = cancelled_search

    assert saved.read_bytes() == before


def test_cancel_clears_progress(cancelled_search):
    window, _, _ = cancelled_search

    assert not window.status_message(workspace="measure").startswith("Stopping")
