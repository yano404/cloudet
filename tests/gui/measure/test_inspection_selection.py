"""Apply inspection operations only to the face and fit shown in the issue."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMenu

from cloudet.core.plane_opening import PlaneOpening
from cloudet.data.object_storage import load_objects
from cloudet.data.settings import load_settings, save_settings
from cloudet.gui.common.selection import nearest_mark
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.measure import inspection_edits, inspection_view
from cloudet.gui.measure.inspection_geometry import patch_scene
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.face_selection_frame import FaceSelectionFrame
from cloudet.measure.inspection import FacePatch, InspectionIssue, InspectionResult, IssueKind, group_scan_issues
from cloudet.measure.survey_workflow import run_survey
from cloudet.register.results import use_in_measure
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import opposing_faces_project, opposing_scans_project
from tests.support.window_actions import choose_measure_stage, stage_caption, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def measured_housing(tmp_path):
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    return tmp_path


@pytest.fixture
def findings(measured_housing, qtbot, monkeypatch, request):
    patch = FacePatch(np.ones((1, 1), dtype=bool), np.array([-200., 0.]), np.array([-200., 200.]),
                      .2, .5, opening=PlaneOpening(.2, .03))
    issues = (
        InspectionIssue(IssueKind.SCAN, ("left",), "scan", .25, .001),
        InspectionIssue(IssueKind.SPLIT, ("left",), patch=patch),
        InspectionIssue(IssueKind.PATCH, ("right",), patch=patch),
    )
    variant = getattr(request, "param", None)
    if variant == "scan":
        individual = (issues[0], InspectionIssue(IssueKind.SCAN, ("right",), "scan", -.42, .0001))
        grouped = InspectionIssue(IssueKind.REPEATED, ("left", "right"), "scan", -.42)
        result = InspectionResult((grouped, *issues[1:]), individual=individual)
    elif variant == "single finding":
        result = InspectionResult(issues[:1])
    else:
        result = InspectionResult(issues)
    monkeypatch.setattr(inspection_view, "inspect_faces", lambda *_, **__: result)
    with open_window(qtbot, measured_housing) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.INSPECT)
        qtbot.waitUntil(lambda: page.inspection.ready and _findings(page.inspection.panel) == len(result.issues))
        yield page, measured_housing


def _findings(panel):
    return sum(panel.issue(panel.issues.item(index)) is not None for index in range(panel.issues.count()))


def _issue_menu(panel):
    row = panel.issues.currentItem()
    panel.issues.customContextMenuRequested.emit(panel.issues.visualItemRect(row).center())
    return next(menu for menu in panel.issues.findChildren(QMenu) if menu.isVisible())


def _scene_menu(page, face, kind):
    plotter = page.window.view3d.plotter
    target = SceneItem(kind, face)
    x, y = plotter.rect().center().toTuple()
    page.edits.scene_menu(target, plotter.mapToGlobal(QPoint(x, y)))
    return next(menu for menu in plotter.findChildren(QMenu) if menu.isVisible())


def _action(menu, label):
    return next(action for action in menu.actions() if action.text() == label)


def _choose(menu, label):
    _action(menu, label).trigger()
    menu.close()


@pytest.mark.parametrize(("index", "text"), (
    (0, "Housing › Left · scan differs from the other scans"),
    (1, "Housing › Left · the face has a step"),
    (2, "Housing › Right · part of the face is not flat"),
))
def test_finding_names_observation(findings, index, text):
    page, _ = findings
    assert page.inspection.panel.issues.item(index).text() == text


def test_status_names_the_disagreement(findings):
    page, _ = findings
    page.inspection.panel.issues.setCurrentRow(0)

    assert page.window.status_message(workspace="measure").endswith(" · scan differs by 250 µm")


@pytest.mark.parametrize("findings", ["single finding"], indirect=True)
def test_unflagged_face_clears_message(findings):
    page, _ = findings
    page.inspection.panel.issues.setCurrentRow(0)
    assert page.window.status_message(workspace="measure")

    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "right"))

    assert page.window.status_message(workspace="measure") == ""


@pytest.mark.parametrize("findings", ["scan"], indirect=True)
def test_scan_group_has_no_default_face(findings):
    page, _ = findings
    page.browser.choose_face("left")
    page.inspection.panel.issues.setCurrentRow(0)

    assert page.selected_face is None
    assert not page.faces.card.isVisible()
    assert page.faces.review.legend is None
    assert page.faces.map is None


@pytest.mark.parametrize("findings", ["scan"], indirect=True)
def test_footprint_opens_its_face_plots(findings, qtbot):
    page, _ = findings
    panel = page.inspection.panel
    panel.issues.setCurrentRow(0)
    right = SceneItem(SceneItemKind.FACE, "right")
    scene = page.inspection.scene(lambda points: points, ("scan",))
    assert right in {target.key for target in scene.targets}
    page.viewport.choose_scene_item(right)
    qtbot.waitUntil(lambda: page.faces.map_target is not None)

    assert page.faces.map_target.face == "right"
    assert page.faces.review.highlighted()[0].scan == "scan"
    assert panel.details.text().startswith("scan differs from the other scans by -420 µm")


@pytest.mark.parametrize(("cells", "outside", "tilt", "depth"), (
    ([[1, 1], [1, 0]], (80., 20.), 0., 0.),
    ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], (50., 50.), 0., 0.),
    ([[1, 1], [1, 0]], (80., 20.), 2., .8),
    ([[1, 1], [1, 0]], (80., 80.), 2., .8),
))
def test_patch_click_respects_visible_cells(cells, outside, tilt, depth):
    mask = np.asarray(cells, dtype=bool)
    edges = np.linspace(-.9, .9, len(mask) + 1)
    patch = FacePatch(mask, edges, edges, .2, .5)
    zero = np.zeros(3)
    frame = FaceSelectionFrame(zero, np.array([1., 0., 0.]), np.array([0., 1., 0.]), zero)
    target = SceneItem(SceneItemKind.INSPECTION_PART, "panel")
    scene = patch_scene(target, patch, frame, lambda points: points)

    projection = np.eye(4)
    projection[2, 0], projection[2, 3] = tilt, depth
    assert nearest_mark(scene.targets, projection, (100, 100), (20., 80.)) == target
    assert nearest_mark(scene.targets, projection, (100, 100), outside) is None


def test_face_menu_omits_part_commands(findings):
    page, _ = findings
    page.inspection.panel.issues.setCurrentRow(1)
    menu = _scene_menu(page, "left", SceneItemKind.INSPECTION_PART)
    assert _action(menu, "Exclude this part").isEnabled()
    menu.close()

    menu = _scene_menu(page, "left", SceneItemKind.FACE)
    assert {"Exclude this part", "Make a separate face"}.isdisjoint(action.text() for action in menu.actions())
    menu.close()


def test_inspection_can_retry_a_failed_read(measured_housing, qtbot, monkeypatch):
    original = inspection_view.inspect_faces
    unread = [True]

    def inspect(*args, **kwargs):
        if unread:
            unread.pop()
            raise OSError("face record could not be read")
        return original(*args, **kwargs)

    monkeypatch.setattr(inspection_view, "inspect_faces", inspect)
    with open_window(qtbot, measured_housing) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.INSPECT)
        panel = page.inspection.panel
        qtbot.waitUntil(panel.retry.isVisible)

        assert "face record could not be read" in panel.details.text()
        assert not page.inspection.updating
        panel.retry.click()
        qtbot.waitUntil(lambda: page.inspection.ready)
        assert not panel.retry.isVisible()


def test_click_changes_exclusion_target(findings):
    """Clicking another face changes the exclusion target."""
    page, root = findings
    operations = page.inspection
    operations.panel.issues.setCurrentRow(0)
    menu = _issue_menu(operations.panel)
    assert _action(menu, "Exclude from this face").isEnabled()

    stale = next(command for label, command, *_ in operations.commands() if label == "Exclude from this face")
    menu.close()
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "right"))
    stale()

    assert "has changed" in page.window.status_message(workspace="measure")

    assert operations.panel.issues.currentItem().data(Qt.UserRole).faces == ("right",)
    assert not load_objects(root).face("right").decisions.excluded_scans


def test_face_change_clears_part(findings):
    """A part does not remain selected when the face changes."""
    page, root = findings
    operations = page.inspection
    operations.panel.issues.setCurrentRow(1)
    menu = _scene_menu(page, "left", SceneItemKind.INSPECTION_PART)
    assert _action(menu, "Make a separate face").isEnabled()

    stale = next(command for label, command, *_ in operations.commands() if label == "Make a separate face")
    menu.close()
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "right"))
    stale()

    assert "has changed" in page.window.status_message(workspace="measure")

    assert "Make a separate face" not in {entry[0] for entry in operations.commands()}
    assert len(load_objects(root).faces()) == 2


def test_undo_on_the_new_part_joins_the_face(findings, qtbot):
    page, root = findings
    panel = page.inspection.panel
    panel.issues.setCurrentRow(1)
    _choose(_scene_menu(page, "left", SceneItemKind.INSPECTION_PART), "Make a separate face")
    undo = page.window.edit_history.action
    qtbot.waitUntil(lambda: page.selected_face not in (None, "left", "right")
                    and not page.window.job_queue.sequence.busy and undo.isEnabled())

    undo.trigger()
    qtbot.waitUntil(lambda: not page.window.job_queue.sequence.busy)

    assert [face.id for _, face in load_objects(root).faces()] == ["left", "right"]
    qtbot.waitUntil(lambda: page.inspection.ready and not page.window.job_queue.active
                    and not page.window.job_queue.sequence.busy)


@pytest.mark.parametrize("other_finding", (False, True))
def test_undo_discards_the_refit_finding(tmp_path, qtbot, monkeypatch, other_finding):
    opposing_scans_project(tmp_path)
    use_in_measure(tmp_path, "s0001")
    run_survey(tmp_path)
    if other_finding:
        original = inspection_view.inspect_faces

        def inspect(*args, **kwargs):
            result = original(*args, **kwargs)
            other = InspectionIssue(IssueKind.SCAN, ("left",), "scan", .25, .001)
            return replace(result, issues=(other, *result.issues))

        monkeypatch.setattr(inspection_view, "inspect_faces", inspect)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.choose_stage(MeasureStage.INSPECT)
        qtbot.waitUntil(lambda: page.faces.record is not None)
        page.browser.choose_face("right")
        view = page.inspection
        qtbot.waitUntil(lambda: page.faces.map_target is not None and view.ready)
        original_record = view.record
        assert view.target.issue is None
        field = page.faces.map
        low, high = field.u_edges_mm[[0, -1]]
        bottom, top = field.v_edges_mm[[0, -1]]
        page.faces.residuals.select_region(low - .1, (low + high) / 2, bottom - .1, top + .1)
        page.faces.residuals.fit_region.click()
        approval = view.panel.buttons["Looks right"]
        undo = window.edit_history.action
        qtbot.waitUntil(lambda: undo.isEnabled() and approval.isEnabled() and view.ready)
        assert view.target.issue.kind is IssueKind.PATCH

        undo.trigger()
        qtbot.waitUntil(lambda: view.ready and view.record == original_record
                        and not window.job_queue.sequence.busy)

        assert view.target.issue is None
        assert not approval.isEnabled()
        assert "from the fit" not in view.panel.details.text()
        assert page.selected_face == "right"


def test_approval_keeps_other_findings(findings, qtbot, monkeypatch):
    """Approval keeps other findings visible."""
    saving, release = Event(), Event()
    page, root = findings
    original = inspection_edits._save_approval

    def save(*args):
        saving.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(inspection_edits, "_save_approval", save)
    panel = page.inspection.panel
    panel.issues.setCurrentRow(1)
    try:
        _choose(_issue_menu(panel), "Looks right")
        qtbot.waitUntil(saving.is_set)
        assert _findings(panel) == 2
        assert not panel.issues.isEnabled()
        assert panel.details.text() == "Updating the list…"
        assert stage_caption(page, MeasureStage.INSPECT) == "2 Inspect · 3 to look at…"
    finally:
        release.set()
    qtbot.waitUntil(lambda: not page.window.job_queue.sequence.busy)
    assert _findings(panel) == 1
    assert panel.issues.isEnabled()
    assert load_objects(root).face("left").decisions.approved is not None


@pytest.fixture
def approved_left(findings, qtbot):
    page, root = findings
    initial = page.inspection.issues
    panel = page.inspection.panel
    panel.issues.setCurrentRow(1)
    _choose(_issue_menu(panel), "Looks right")
    qtbot.waitUntil(lambda: page.inspection.ready and "left" in page.inspection.approved)
    return page, root, initial


def test_undo_rechecks_only_approved_face(approved_left, qtbot, monkeypatch):
    page, _, initial = approved_left
    window = page.window
    reads = []

    def read_subset(*_, only=None, **_options):
        reads.append(only)
        return InspectionResult(tuple(issue for issue in initial if only in issue.faces))

    monkeypatch.setattr(inspection_view, "inspect_faces", read_subset)
    window.edit_history.action.trigger()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy and "left" not in page.inspection.approved)

    assert reads == ["left"]
    assert set(issue.key for issue in page.inspection.issues) == set(issue.key for issue in initial)
    assert window.status_message(workspace="measure") == "Undid Looks right on Housing › Left."


def test_undo_read_error_offers_retry(approved_left, qtbot, monkeypatch):
    page, root, _ = approved_left
    window = page.window

    def unreadable(*_, **_options):
        raise OSError("The required sample is unavailable.")

    monkeypatch.setattr(inspection_view, "inspect_faces", unreadable)
    window.edit_history.action.trigger()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("left").decisions.approved is None
    assert page.inspection.panel.retry.isVisible()
    assert not page.inspection.panel.build.isVisible()


def test_undo_follows_cross_workspace_order(findings, qtbot):
    """Menu undo uses the order of register and measure edits."""
    page, root = findings
    window = page.window
    window.set_workspace("register")
    rename = window.register_panes.objects_tab.actions
    window.guard(lambda: rename.edit("rename face", "right", "Right side"), workspace="register")
    window.set_workspace("measure")
    panel = page.inspection.panel
    wait_for_result(qtbot, lambda: page.inspection.ready and _findings(panel) == 3)
    panel.issues.setCurrentRow(0)
    _choose(_issue_menu(panel), "Exclude from this face")
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert load_objects(root).face("left").decisions.excluded_scans

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert not load_objects(root).face("left").decisions.excluded_scans
    assert load_objects(root).face("right").name == "Right side"
    assert window.edit_history.action.text().startswith("Undo Rename")

    window.edit_history.action.trigger()
    wait_for_result(qtbot, lambda: page.objects.face("right").name == "Right"
                    and page.faces.record is not None and page.faces.record.is_current
                    and page.inspection.ready and panel.issues.isEnabled()
                    and not window.job_queue.active and not window.job_queue.sequence.busy)
    assert load_objects(root).face("right").name == "Right"


def test_approval_restores_remaining_finding(tmp_path, qtbot, monkeypatch):
    """Approving a face restores the remaining individual finding."""
    opposing_faces_project(tmp_path)
    settings = load_settings(tmp_path)
    save_settings(tmp_path, replace(settings, rules=replace(settings.rules, inspect_scan_faces=2)))
    run_survey(tmp_path)
    patch = FacePatch(np.ones((1, 1), dtype=bool), np.array([-200., 0.]), np.array([-200., 200.]), .2, .5)
    issues = (InspectionIssue(IssueKind.SCAN, ("left",), "scan", .25, .001),
              InspectionIssue(IssueKind.SCAN, ("right",), "scan", .25, .001),
              InspectionIssue(IssueKind.PATCH, ("left",), patch=patch))
    initial = InspectionResult(group_scan_issues(issues, 2), individual=issues)
    monkeypatch.setattr(inspection_view, "inspect_faces", lambda *_, **__: initial)

    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        choose_measure_stage(page, MeasureStage.INSPECT)
        panel = page.inspection.panel
        qtbot.waitUntil(lambda: _findings(panel) == 2)
        assert panel.issues.item(0).data(Qt.UserRole).kind is IssueKind.REPEATED
        panel.issues.setCurrentRow(1)
        assert page.selected_face == "left"

        _choose(_issue_menu(panel), "Looks right")
        qtbot.waitUntil(lambda: _findings(panel) == 1 and panel.issues.isEnabled()
                        and panel.issues.item(0).data(Qt.UserRole).kind is IssueKind.SCAN)
        assert panel.issues.item(0).data(Qt.UserRole).faces == ("right",)
        assert load_objects(tmp_path).face("left").decisions.approved is not None
        assert load_objects(tmp_path).face("right").decisions.approved is None
