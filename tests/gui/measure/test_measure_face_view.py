"""The Measure workspace presents the CLI fit and its original point residuals."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QWidget
from PySide6.QtCore import QPoint, Qt

from tests.support.window_actions import choose_measure_stage, stage_caption
from cloudet.cli import main
from cloudet.data.object_faces import Face, Source, SourceIdentity
from cloudet.data.object_storage import load_objects, objects_path, objects_version, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.measure import face_details, inspection_edits
from cloudet.data.survey.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.measure.measure_records import load_active_survey, read_active_survey
from cloudet.data.survey.paths import result_path
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.gui.project_selection import FaceInputKey, FaceKey
from tests.support.survey_testbed import attach_coincident_mark, fixed_adjustment, picked_project, placed_scan_project
from cloudet.gui.measure.stages import MeasureStage
from tests.support.register_testbed import open_window


pytestmark = pytest.mark.rendering


@pytest.fixture
def fitted(tmp_path, qtbot, capsys, request):
    root = tmp_path / "survey"
    root.mkdir()
    variant = getattr(request, "param", "scan")
    picked_project(root, with_photo=variant == "photo")
    if variant in {"overlapping sources", "with construction"}:
        attach_coincident_mark(root)
    assert main(["measure", "faces", str(root)]) == 0
    report = capsys.readouterr().out
    if variant == "with construction":
        record = load_active_survey(root)
        plane = next(choice for choice in available_geometry(record, {}) if choice.identity == "front")
        recipe = add_operation(recipe_from_result(record), action="offset", name="Clearance",
                               choices={"plane": plane}, values={"distance_mm": 5.0})
        save_survey_recipe(root, record, recipe)
        run_survey(root)
    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.browser.catalogue_index(FaceKey("front")).isValid())
        page.browser.tree.setCurrentIndex(page.browser.catalogue_index(FaceKey("front")))
        qtbot.waitUntil(lambda: page.faces.record is not None)
        yield window, root, report


def test_card_shows_the_cli_uncertainty(fitted):
    window, _, report = fitted
    line = next(line for line in report.splitlines() if " | face | combined | " in line)
    expected = tuple(part.strip() for part in line.split("|")[-2:])
    labels = window.measure_page.faces.card.values["combined"]

    assert tuple(label.text() for label in labels) == expected


@pytest.mark.parametrize("fitted", ["overlapping sources"], indirect=True)
def test_shared_fit_marks_both_sources(fitted):
    window, _, _ = fitted
    page = window.measure_page
    for member in (SourceIdentity("mark", "scan", 1), SourceIdentity("pick", "scan")):
        index = page.browser.catalogue_index(FaceInputKey("front", member))
        assert index.isValid()
        assert index.siblingAtColumn(1).data(Qt.DisplayRole) == ""


@pytest.mark.parametrize("fitted", ["overlapping sources"], indirect=True)
def test_can_exclude_one_member_of_a_fit(fitted, qtbot):
    window, project, _ = fitted
    page = window.measure_page
    review = show_review(page.faces, qtbot)
    dict(review.commands("source 0"))["Exclude scan: Mark plane p1 from this face"]()
    qtbot.waitUntil(lambda: not page.window.job_queue.sequence.busy)

    decisions = load_objects(project).face("front").decisions
    assert decisions.excluded_marks == (("scan", 1),)
    assert not decisions.excluded_scans


@pytest.mark.parametrize("fitted", ["with construction"], indirect=True)
def test_refit_keeps_construction_count(fitted, qtbot, monkeypatch):
    window, _, _ = fitted
    page = window.measure_page
    ready, release = Event(), Event()
    calculate = inspection_edits.refit_after_edit

    def pause(root):
        ready.set()
        assert release.wait(10)
        return calculate(root)

    monkeypatch.setattr(inspection_edits, "refit_after_edit", pause)
    assert stage_caption(page, MeasureStage.BUILD) == "3 Build · 1 built"
    review = show_review(page.faces, qtbot)
    try:
        dict(review.commands("source 0"))["Exclude scan: Mark plane p1 from this face"]()
        qtbot.waitUntil(ready.is_set)
        assert stage_caption(page, MeasureStage.BUILD) == "3 Build · 1 built…"
    finally:
        release.set()
    qtbot.waitUntil(lambda: stage_caption(page, MeasureStage.BUILD) == "3 Build · 1 built")


def test_card_shows_tilt_in_microradians(fitted):
    """Card shows saved tilts in microradians."""
    window, root, _ = fitted
    face = load_active_survey(root).face("front")
    tilt = np.sqrt(np.diag(face.covariance["combined"])[1:])
    label = window.measure_page.faces.card.values["combined"][1]

    assert label.text() == f"{tilt[0] * 1e6:.3f} / {tilt[1] * 1e6:.3f}"


def test_residual_map_shows_the_saved_fit(fitted, qtbot):
    window, _, _ = fitted
    page = window.measure_page
    choose_measure_stage(page, MeasureStage.INSPECT)
    view = page.faces.residuals
    qtbot.waitUntil(lambda: view.plot.isVisible() and page.faces.map is not None)

    assert "distance from the fitted plane" in view.plot.toolTip()


def test_click_selects_measured_face(fitted, qtbot):
    """Short click on a measured face selects its row."""
    window, _, _ = fitted
    page = window.measure_page
    page.browser.clear_catalogue_choice()
    qtbot.waitUntil(lambda: page.inspection.ready and page.face_search.reads.worker is None
                    and page.viewport.placed.reads.worker is None and any(
                        target.key == SceneItem(SceneItemKind.FACE, "front") for target in page.viewport.placed.content.targets))
    target = next(target for target in page.viewport.placed.content.targets if target.key == SceneItem(SceneItemKind.FACE, "front"))
    canvas = window.view3d.plotter
    centre = np.asarray(target.points).mean(axis=0)
    canvas.camera_position = [tuple(centre + (0., 0., 400.)), tuple(centre), (0., 1., 0.)]
    canvas.reset_camera_clipping_range()
    canvas.renderer.SetWorldPoint(*centre, 1.)
    canvas.renderer.WorldToDisplay()
    x, y, _ = canvas.renderer.GetDisplayPoint()
    width, height = canvas.ren_win.GetSize()

    qtbot.mouseClick(canvas, Qt.LeftButton,
                     pos=QPoint(round(x * canvas.width() / width), round((1 - y / height) * canvas.height())))

    qtbot.waitUntil(lambda: page.browser.tree.currentIndex() == page.browser.catalogue_index(FaceKey("front")))


def show_review(details, qtbot):
    """Open the linked plots and wait for their legend."""
    details.open_review()
    review = details.review
    qtbot.waitUntil(lambda: review.legend is not None)
    return review


def test_review_keeps_selection_on_return(fitted, qtbot):
    """Review source stays selected when returning from register."""
    window, _, _ = fitted
    details = window.measure_page.faces
    review = show_review(details, qtbot)
    review.view.choose("source 0")
    source, _ = review.highlighted()

    dict(review.commands("source 0"))["Open in Register"]()
    assert window.workspace == "register"
    window.set_workspace("measure")
    qtbot.waitUntil(lambda: review.legend is not None)

    assert review.highlighted()[0].comparison.label == source.comparison.label


def test_excluding_source_clears_highlight(tmp_path, qtbot):
    """Excluding the highlighted source does not highlight its replacement."""
    clouds = placed_scan_project(tmp_path)
    sources = [Source("pick", name, region=np.arange(len(points))) for name, points in clouds.items()]
    save_objects(tmp_path, Objects(unassigned=[Face("panel", "Panel", sources=sources)]))
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.browser.catalogue_index(FaceKey("panel")).isValid() and page.faces.record is not None)
        page.browser.choose_face("panel")
        review = show_review(page.faces, qtbot)
        review.view.choose("source 0")
        dict(review.commands("source 0"))["Exclude from this face"]()
        qtbot.waitUntil(lambda: review.legend is not None and review.legend.item(0) is not None
                        and review.legend.item(0).text() == "second" and not window.job_queue.sequence.busy)

        assert review.highlighted() == (None, None)


def test_assumed_error_is_saved(fitted, qtbot, monkeypatch):
    """Assumed error is saved in the result."""
    window, root, _ = fitted

    def enter(dialog):
        dialog.setTextValue("0.125")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", enter)
    window.measure_page.faces.card.assume.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_active_survey(root).face("front").standard_errors("assumed_error") == (125., 0., 0.)


def test_assumption_is_saved_on_the_face(fitted, qtbot, monkeypatch):
    window, root, _ = fitted

    def enter(dialog):
        dialog.setTextValue("0.05")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", enter)
    window.measure_page.faces.card.assume.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("front").assumed_error_mm == 0.05


def test_zero_removes_a_position_assumption(fitted, qtbot, monkeypatch):
    window, root, _ = fitted
    entered = iter(("0.05", "0"))

    def reply(dialog):
        dialog.setTextValue(next(entered))
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", reply)
    button = window.measure_page.faces.card.assume
    for _ in range(2):
        button.click()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("front").assumed_error_mm is None


def test_refuses_excessive_assumption(fitted, monkeypatch):
    """A position assumption above the limit is refused."""
    window, root, _ = fitted

    def reply(dialog):
        dialog.setTextValue("1000")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", reply)
    window.measure_page.faces.card.assume.click()

    assert load_objects(root).face("front").assumed_error_mm is None
    assert "0 to 100 mm" in window.status_message(workspace="measure")


@pytest.mark.parametrize(("original", "entered", "accepted", "expected"), [
    (.1999999, None, True, .1999999),
    (.19999999999999998, None, True, .19999999999999998),
    (.19999999999999998, ".2", True, .2),
    (.1999999, "", True, None),
    (.1999999, "0", True, None),
    (.1999999, ".2", False, .1999999),
], ids=["unchanged-small", "unchanged-adjacent", "explicitly-round", "clear-empty", "clear-zero", "cancel"])
def test_assumption_editor_preserves_the_value_until_explicitly_changed(tmp_path, qapp, original, entered, accepted, expected):
    root = tmp_path
    picked_project(root)
    edit_objects(root, "assume face error", "front", original, workspace="measure")
    run_survey(root)
    before_record = load_active_survey(root)
    before_history = read_operation_history(root)
    paths = (objects_path(root), operation_history_path(root), result_path(root, before_record.solution.identity))
    before = tuple((path.read_bytes(), path.stat().st_mtime_ns) for path in paths)

    shown = []
    operations = []

    def answer(dialog):
        shown.append(dialog.textValue())
        if entered is not None:
            dialog.setTextValue(entered)
        return QDialog.Accepted if accepted else QDialog.Rejected

    def run_steps(_title, steps, **_options):
        operation = next(steps)
        while True:
            operations.append(operation.func.__name__)
            value = operation()
            try:
                operation = steps.send(value)
            except StopIteration:
                break

    window = QWidget()
    window.files = SimpleNamespace(require_editable=lambda: None)
    window.dialogs = SimpleNamespace(run=answer)
    window.edit_history = SimpleNamespace(start_edit_work=run_steps)
    window.status_now = window.status = lambda *_args, **_kwargs: None
    page = SimpleNamespace(catalogue_selection=SimpleNamespace(face=load_objects(root).face("front"), face_title="Front"),
                           catalogue=SimpleNamespace(require_version=lambda: objects_version(root),
                                                     adopt_saved_objects=lambda *_args, **_kwargs: None))
    details = SimpleNamespace(window=window, page=page, project=SimpleNamespace(view=SimpleNamespace(root=root)),
                              show_record=lambda _: None)
    details._assume_and_refit = lambda *args: face_details.FaceDetails._assume_and_refit(details, *args)
    try:
        face_details.FaceDetails.assume_error(details)
    finally:
        window.close()

    assert load_objects(root).face("front").assumed_error_mm == expected
    if entered is None:
        assert float(shown[0]) == original
    saved = load_active_survey(root)
    assert saved.is_current and saved.face("front").assumed_error_mm == expected
    if expected == original:
        assert not operations
        assert tuple((path.read_bytes(), path.stat().st_mtime_ns) for path in paths) == before
    else:
        assert operations == ["edit_objects", "refit_after_edit"]
        assert len(read_operation_history(root).operations) == len(before_history.operations) + 1


def test_stale_fit_is_labelled(fitted, qtbot, monkeypatch):
    """Stale fit is labelled while recalculating."""
    window, root, _ = fitted
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.05)
    refit = face_details.refit_stale_survey
    allow_refit = Event()

    def controlled_refit(*args, **kwargs):
        assert allow_refit.wait(timeout=10)
        return refit(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_stale_survey", controlled_refit)
    try:
        window.set_workspace("measure")
        details = window.measure_page.faces
        qtbot.waitUntil(lambda: details.record is not None)

        assert details.card.warning.text() == "Inputs changed since this face was measured: objects.json"
    finally:
        allow_refit.set()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)


def test_reopen_refits_changed_inputs(fitted, qtbot):
    """Reopening refits changed inputs of the same solution."""
    window, root, _ = fitted
    identity = load_active_survey(root).solution.identity
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.125)

    window.set_workspace("measure")
    details = window.measure_page.faces
    qtbot.waitUntil(lambda: details.record is not None and details.record.is_current)

    assert details.record.solution.identity == identity
    assert details.record.face("front").standard_errors("assumed_error") == (125., 0., 0.)
    assert load_active_survey(root).is_current


def test_early_exit_skips_refit(fitted, qtbot, monkeypatch):
    """Leaving measure before read finishes does not refit."""
    window, root, _ = fitted
    window.set_workspace("register")
    edit_objects(root, "assume face error", "front", 0.125)
    started, release = Event(), Event()

    def read_on_release(project):
        started.set()
        assert release.wait(timeout=10)
        return read_active_survey(project)

    monkeypatch.setattr(face_details, "read_active_survey", read_on_release)
    try:
        window.set_workspace("measure")
        qtbot.waitUntil(started.is_set)
        window.set_workspace("register")
    finally:
        release.set()
    qtbot.waitUntil(lambda: window.measure_page.faces.record_reads.worker is None)

    assert not window.job_queue.sequence.busy
    assert not load_active_survey(root).is_current


def test_late_fit_keeps_new_solution(tmp_path, qtbot, monkeypatch):
    """A delayed fit does not replace the new solution."""
    picked_project(tmp_path)
    fixed_adjustment(tmp_path, "first")
    fixed_adjustment(tmp_path, "second", name="s0001", height=2.)
    run_survey(tmp_path)
    run_survey(tmp_path, solution="s0001")
    started, release = Event(), Event()

    def paused_read(project):
        state = read_active_survey(project)
        if state.record.solution.identity == "first":
            started.set()
            assert release.wait(timeout=10)
        return state

    monkeypatch.setattr(face_details, "read_active_survey", paused_read)
    with open_window(qtbot, tmp_path) as window:
        try:
            window.set_workspace("measure")
            qtbot.waitUntil(started.is_set)
            window.set_workspace("register")
            solutions = window.register_panes.solutions_tab
            window.register_panes.tabs.setCurrentWidget(solutions.page)
            solutions.radios["s0001"].click()
            assert window.job_queue.sequence.busy
        finally:
            release.set()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
        window.set_workspace("measure")
        details = window.measure_page.faces
        qtbot.waitUntil(lambda: details.record is not None and not window.job_queue.sequence.busy)

        assert details.record.solution.identity == "second"


def test_review_marks_the_scan_support(fitted, qtbot):
    window, _, _ = fitted
    page = window.measure_page
    review = show_review(page.faces, qtbot)
    review.view.choose("source 0")
    qtbot.waitUntil(lambda: bool(page.viewport.placed.content.clouds))

    assert len(page.faces.residuals.highlight.points()) == len(page.viewport.placed.content.clouds[0].points)


def test_review_opens_positions(fitted, qtbot):
    """Review opens the source in positions."""
    window, _, _ = fitted
    review = show_review(window.measure_page.faces, qtbot)
    dict(review.commands("source 0"))["Open in Register"]()

    assert window.register_panes.scans_tab.tree.currentIndex().data(Qt.UserRole) == ("scan", "scan")


@pytest.mark.parametrize("fitted", ["photo"], indirect=True)
def test_photo_exclusion_keeps_assignment(fitted, qtbot):
    """Excluding a photo point preserves its assignment."""
    window, root, _ = fitted
    review = show_review(window.measure_page.faces, qtbot)
    record = load_active_survey(root)
    point = record.body["comparisons"]["front"][1]["points"][0]["name"]
    assigned = load_objects(root).face("front").photo
    dict(review.commands(f"photogrammetry {point}"))["Exclude from this face"]()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    face = load_objects(root).face("front")
    assert (face.photo, face.excluded_photo) == (assigned, (point,))


@pytest.mark.parametrize("fitted", ["photo"], indirect=True)
def test_review_shows_saved_photo_test(fitted, qtbot):
    """Review shows the saved photo point test."""
    window, root, _ = fitted
    review = show_review(window.measure_page.faces, qtbot)
    record = load_active_survey(root)
    point = record.body["comparisons"]["front"][1]["points"][0]
    row = next(review.legend.item(index) for index in range(review.legend.count())
               if review.legend.item(index).data(Qt.UserRole) == f"photogrammetry {point['name']}")

    assert f"p {point['p']:.3g}" in row.toolTip()


@pytest.fixture
def inspected_region(fitted, qtbot):
    window, root, _ = fitted
    page = window.measure_page
    page.choose_stage(MeasureStage.INSPECT)
    qtbot.waitUntil(lambda: page.faces.map is not None and page.inspection.ready)
    result = result_path(root, page.faces.record.solution.identity)
    saved = result.read_bytes()
    view = page.faces.residuals
    view.select_region(-200., 0., -200., 200.)
    view.fit_region.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    return root, page, result, saved


def test_region_fit_keeps_face_id(inspected_region, qtbot):
    """Fitting a marked region keeps the face id."""
    root, page, _, _ = inspected_region
    face = load_objects(root).face("front")
    region, = face.decisions.scope
    assert 0 < len(region.region) < len(face.sources[0].region)
    qtbot.waitUntil(lambda: page.faces.map_target is not None)
    assert page.selected_face == page.faces.map_target.face == "front"
    assert page.faces.map_target.record.is_current


def test_undo_restores_the_fit_scope(inspected_region, qtbot):
    root, page, result, saved = inspected_region
    undo = page.window.edit_history.action
    qtbot.waitUntil(undo.isEnabled)
    undo.trigger()
    qtbot.waitUntil(lambda: not page.window.job_queue.sequence.busy)

    assert load_objects(root).face("front").decisions.scope is None
    assert result.read_bytes() == saved
    qtbot.waitUntil(lambda: page.inspection.ready and not page.window.job_queue.active
                    and not page.window.job_queue.sequence.busy)


def test_saved_tabs_keep_inspection_visible(fitted, qtbot):
    """Saved build tabs do not hide the inspection plots."""
    window, _, _ = fitted
    page = window.measure_page
    docks = window.dockset.docks
    residuals, review = docks["measure_residuals"], docks["measure_review"]
    window.tabifyDockWidget(residuals, review)
    window.dockset.settings().setValue("layout/measure", window.saveState(4))
    window.dock_layout.restore()

    page.choose_stage(MeasureStage.INSPECT)
    qtbot.waitUntil(lambda: page.faces.map is not None)

    assert review not in window.tabifiedDockWidgets(residuals)
    assert residuals.isVisible() and review.isVisible()
