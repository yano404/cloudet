"""Connect saved fits and residual maps to the Measure face selection."""

from dataclasses import dataclass
from functools import partial

from PySide6.QtWidgets import QDialog, QInputDialog

from cloudet.data.constants import MAX_ASSUMED_FACE_ERROR_MM
from cloudet.data.objects import assumed_face_error
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.gui.measure.browser import displayed_scan_sources, face_sources_text
from cloudet.gui.measure.face_card import FaceCard
from cloudet.gui.measure.face_review import FaceReview
from cloudet.gui.measure.input_names import outdated_input_names
from cloudet.gui.measure.inspection_view import InspectionTarget
from cloudet.gui.measure.residual_view import ResidualView
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_state import SolutionNotice
from cloudet.data.solution_catalogue import adjustment_labels
from cloudet.data.survey.assembly_rows import assembly_rows
from cloudet.measure.compute_backend import with_measure_compute_backend
from cloudet.measure.face_inputs import FitCatalogue
from cloudet.measure.review_projection import read_face_plots
from cloudet.measure.measure_records import RecordedSurvey, read_active_survey
from cloudet.measure.review_sources import review_sources
from cloudet.measure.survey_workflow import refit_after_edit, refit_stale_survey, refit_switched_survey
from cloudet.surfaces.catalogue_edits import edit_objects


@dataclass(frozen=True, eq=False)
class DisplayedFit:
    """A displayed result paired with the acquisition that produced it."""

    record: RecordedSurvey
    catalogue: FitCatalogue | None = None


class FaceDetails:
    """Adopt only fits and maps requested for the selected Measure inputs."""

    def __init__(self, page):
        self.page = page
        self.window = window = page.window
        self.project = window.project_state
        self.card = FaceCard()
        self.residuals = ResidualView(window.preferences)
        self.review = FaceReview(window, lambda choice: self.page.inspection.edits.source_actions(self.map_target, choice))
        self.displayed_fit = None
        self.retained = None
        self.map = self.map_target = None
        self._requested_adjustment = None
        self._record_request = None
        self._switch_from = None
        self.card.review.clicked.connect(lambda: window.guard(self.open_review, workspace="measure"))
        self.card.assume.clicked.connect(lambda: window.guard(self.assume_error, workspace="measure"))
        self.review.selection_changed.connect(self._highlight_review)
        self.residuals.fit_requested.connect(
            lambda bounds: window.guard(lambda: self.page.inspection.edits.fit_region(self.map_target, bounds), workspace="measure"))
        queue = window.job_queue
        self.record_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _job: read_active_survey(request.selection[0]),
            self._record_done, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self._record_current,
                report_as="Measure results",
            ),
        )
        self.switch_reads = queue.latest(
            JobPurpose.REQUEST, self._recalculate, self._switched, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self._switch_current,
                label=lambda _request: "Measuring faces for the chosen solution",
                report_as="Measure selected solution",
            ),
        )
        self.map_reads = queue.latest(
            JobPurpose.FACE_MAP, self._map_work,
            self._map_done, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self.project.accepts,
                report_as="Measure residuals",
            ),
        )

    @property
    def record(self):
        return self.displayed_fit.record if self.displayed_fit is not None else None

    def prepare_reload(self, *, entering=False):
        """Keep the old values while the newly chosen adjustment is being read."""
        view = self.project.view
        identity = view.adjustment_id
        if identity != self._requested_adjustment:
            shown = self.record or self.retained
            previous = shown.solution.identity if shown is not None else view.previous_adjustment_id
            self._requested_adjustment = identity
            self._switch_from = previous if identity is not None and identity != previous else None
            self.retained = shown if self._switch_from is not None else None
            if self._switch_from is not None:
                self.page.inspection.watch_solution_change()
            else:
                self.page.show_previous_solution(None)
                self._note_solution_change("")
            self.show_record(None)
        elif entering:
            self.show_record(None)

    def _note_solution_change(self, message, *, can_retry=False):
        notice = SolutionNotice(message, can_retry) if message else None
        self.project.update(measure_solution_notice=notice)

    def retain_for_refit(self):
        """Keep the last result visible with its actions disabled during a refit."""
        self.retained = self.record or self.retained
        self.show_record(None)

    def finish_refit(self, record):
        """Release the previous result when recalculation finishes, even without a new fit."""
        self.retained = None
        self.show_record(record)

    def reload(self, *, after_find=False, measured_solution=None, refit_if_stale=True):
        """Read the selected result and optionally recalculate if its inputs changed."""
        self.prepare_reload()
        view = self.project.view
        notice = view.measure_solution_notice
        completed = (notice if measured_solution is not None and measured_solution == view.adjustment_id
                     and self._switch_from is None and notice is not None and not notice.can_retry else None)
        request = self.project.request("measure results", (view.root, view.adjustment_id, after_find, completed, refit_if_stale),
                                       (view.input_revision,))
        self._record_request = request
        self.record_reads.request(request)

    @property
    def pending_result_read(self):
        """Return the latest issued read if the request lane still accepts it."""
        request = self._record_request
        return request if request is not None and self.record_reads.accepts(request) else None

    def _record_current(self, request):
        return self.project.accepts(request) and request.selection[1] == self.project.view.adjustment_id

    def cancel_pending_reads(self):
        """Discard this selection's pending fits and residuals."""
        self.record_reads.cancel()
        self.map_reads.cancel()
        self.switch_reads.cancel(stop_running=True)

    def open_review(self):
        """Open the source plots and focus the fitted face once."""
        if self.page.stage is not MeasureStage.INSPECT:
            self.page.choose_stage(MeasureStage.INSPECT)
        self.window.dockset.raise_("measure_review")
        selected = self.page.selected_face
        if selected is not None and self.record is not None and self.record.is_current:
            face = self.record.face(selected)
            if face is not None and face.chart is not None:
                self.page.viewport.focus(face.chart.origin)

    def select(self, choice):
        """Show the selected face without fitting or editing project records."""
        displayed = self.displayed_fit
        record = displayed.record if displayed is not None else None
        face = choice.face if choice is not None else None
        self.map_reads.cancel()
        self.map = self.map_target = None
        sources = () if face is None else tuple(sorted(
            review_sources(record, face.id),
            key=lambda source: self.page.browser.model.source_order(source.scan, source.comparison.label),
        ))
        self.review.clear()
        if face is None:
            self.card.hide()
            self.residuals.clear()
            return
        stale = record is not None and not record.is_current
        saved = None if record is None or stale else record.face(face.id)
        acquired = self.page.face_search.result(face.id)
        note = ("Inputs changed since this face was measured: " + outdated_input_names(record)
                if stale else "No fit for this face in the solution shown.")
        if not stale and saved is None and acquired is not None and acquired.reason:
            note = acquired.reason
        disagreement = tuple(dict.fromkeys(source.scan or "photogrammetry" for source in sources
                                           if source.comparison.disagrees))
        retained = self.retained.face(face.id) if self.retained is not None and saved is None else None
        self.card.present(choice.face_title, saved or retained, can_edit=not self.window.files.read_only and retained is None,
                          sources=self._sources_text(choice, face),
                          excluded=tuple(sorted(face.decisions.excluded_scans)), disagreeing=disagreement,
                          unavailable=note, retained=retained is not None)
        self.card.setVisible(self.page.stage is not MeasureStage.BUILD)
        if saved is None or saved.plane is None or self.page.stage is MeasureStage.BUILD:
            self.residuals.clear("No residual map for this face.")
            return
        self.residuals.clear("Reading face residuals …")
        root = self.project.view.root
        if displayed is self.displayed_fit:
            self.map_reads.request(self.project.request("measure residuals", (root, displayed, face.id),
                                                        (choice.revision,)))

    def _sources_text(self, choice, face):
        acquired = self.page.face_search.result(face.id)
        sources = displayed_scan_sources(face, acquired)
        scans = {source.scan for source in sources}
        if not scans:
            return face_sources_text(face)
        parts = [f"{len(scans)} scan{'s' if len(scans) != 1 else ''}"]
        marks = {source.label() for source in sources if source.kind == "mark"}
        if len(marks) == 1:
            parts.append(next(iter(marks)))
        elif marks:
            parts.append(f"{len(marks)} Mark planes")
        photo_count = len(set(face.photo) - set(face.excluded_photo))
        if photo_count:
            parts.append(f"{photo_count} photogrammetry points")
        if choice.source is not None and (index := choice.source.index_in(face.sources)) is not None:
            parts.append(face.sources[index].label())
        return " · ".join(parts)

    def _record_done(self, request, worker):
        _, identity, after_find, completed, refit_if_stale = request.selection
        if worker.error is not None:
            message = f"Could not read Measure results: {worker.error}"
            if self._switch_from is not None:
                self.retained = None
                self.show_record(None)
                self._note_solution_change(message, can_retry=True)
            self.window.status(message, workspace="measure")
            return
        state = worker.result
        record = state.record
        if record is not None and record.solution.identity != identity:
            return
        if state.refit_block:
            self._show_refit_block(state)
            return
        if refit_if_stale and self._switch_from is not None and self.page.objects.faces():
            self._measure_switch(identity, record)
            return
        self.show_record(record, checking_found=after_find)
        if record is None:
            return
        if record.is_current:
            if completed is not None and completed is self.project.view.measure_solution_notice:
                self._note_solution_change("")
            return
        if not refit_if_stale or self.window.files.read_only:
            return
        root = self.project.view.root
        self.window.status("Measure inputs changed. Recalculating …", workspace="measure")
        self._refit_current_inputs(root, record.solution.identity)

    def _measure_switch(self, identity, existing):
        root = self.project.view.root
        previous = self._switch_from
        names = adjustment_labels(root)
        before, current = names.get(previous, previous), names.get(identity, identity)
        change = f'Measure now uses "{current}". "{before}" was kept.'
        self.page.show_previous_solution(before)
        if self.window.files.read_only:
            if existing is None or not existing.is_current:
                self.retained = None
                self.show_record(existing)
                self._note_solution_change(change + "\nNo current results for this read-only project.")
                return
            self._adopt_switch(existing, change, reused=True)
            return
        if existing is not None and existing.is_current:
            # The worker verifies that the saved recipe matches the one being switched from.
            self._note_solution_change(change)
        else:
            self._note_solution_change(change + "\nFinding and measuring faces for this solution …")
        self.page.inspection.refresh(retain=True)
        self.window.status_now(f"Measuring the faces and assembly with {current} …", workspace="measure")
        request = self.project.request("measure solution", (root, identity, previous, change, existing))
        self.switch_reads.request(request)

    def _recalculate(self, request):
        root, identity, previous, _, _ = request.selection
        return with_measure_compute_backend(self.window.preferences.compute_backend, lambda job: refit_switched_survey(
            root, identity, previous, cancelled=job.cancelled, progress=job.report_progress,
        ))

    def _switch_current(self, request):
        return self.project.accepts(request) and self.window.workspace == "measure" and (
            request.selection[1] == self.project.view.adjustment_id and request.selection[2] == self._switch_from)

    def _switched(self, request, worker):
        _, _, _, change, existing = request.selection
        if worker.error is not None:
            self.retained = None
            self.show_record(existing)
            message = f"Measure could not finish: {worker.error}"
            self._note_solution_change(f"{change}\n{message}", can_retry=True)
            self.window.status(message, workspace="measure")
        elif (state := worker.result) is not None:
            if state.refit_block:
                self._show_refit_block(state)
            elif state.record is not None:
                self._adopt_switch(state.record, change, reused=state.record == existing)

    def _show_refit_block(self, state):
        self._switch_from = None
        self.retained = None
        self.show_record(state.record)
        self._note_solution_change("")
        message = state.refit_block.rstrip(".") + "."
        self.window.status(message, workspace="measure")

    def _adopt_switch(self, record, change, *, reused):
        self._switch_from = None
        self.retained = None
        self.show_record(record)
        fitted = sum(face.get("plane") is not None for face in record.body["faces"].values())
        built = sum(bool(row.values) for row in assembly_rows(record))
        text = f"Read saved results for {fitted} faces and {built} quantities." if reused else (
            f"Measured {fitted} faces and built {built} quantities.")
        self._note_solution_change(f"{change}\n{text}")
        self.window.status(f"{change} {text}", workspace="measure")
        self.page.face_search.refresh()

    def _refit_current_inputs(self, root, identity):
        refitted = False

        def steps():
            nonlocal refitted
            refitted = yield from self._refit_stale_steps(root, identity)

        def close_after_refit():
            if refitted:
                self.window.close()

        self.window.run_steps("Measure changed inputs", steps(), workspace="measure", on_requested_close=close_after_refit)

    def _refit_stale_steps(self, root, identity):
        try:
            state = yield partial(refit_stale_survey, root, identity)
        except (OSError, ValueError) as error:
            self.window.status(f"Measure could not recalculate: {error}", workspace="measure")
            return
        if state is None or (state.record is not None and state.record.solution.identity != identity):
            return
        if state.refit_block:
            self._show_refit_block(state)
            return
        record = state.record
        self.show_record(record)
        if record is not None and record.is_current:
            self.window.status("Measure recalculated for the current inputs.", workspace="measure")
            return True

    def show_record(self, record, *, catalogue=None, checking_found=False):
        """Refresh the current selection after new results have been adopted."""
        self.record_reads.cancel()
        self.map_reads.cancel()
        self.map = self.map_target = None
        self.displayed_fit = DisplayedFit(record, catalogue) if record is not None else None
        if record is not None:
            self.retained = None
        self.page.show_fit_usage(record, retained=self.retained)
        self.page.inspection.refresh(retain=self.retained is not None, checking_found=checking_found)
        if self.page.catalogue_selection is not None:
            self.select(self.page.catalogue_selection)

    def _map_work(self, request):
        root, displayed, identity = request.selection
        return with_measure_compute_backend(self.window.preferences.compute_backend,
                                            lambda _job: read_face_plots(root, displayed.record, identity,
                                                                         catalogue=displayed.catalogue))

    def _map_done(self, request, worker):
        _, displayed, identity = request.selection
        choice = self.page.catalogue_selection
        if (displayed is not self.displayed_fit
                or choice is None or identity != choice.face_id or request.versions != (choice.revision,)):
            return
        if worker.error is not None:
            self.residuals.clear(str(worker.error))
        elif worker.result is None:
            self.residuals.clear("No scan residuals for this face.")
        else:
            self.map = worker.result.residuals
            self.map_target = InspectionTarget(identity, displayed.record)
            self.residuals.present(choice.face_title, self.map, can_edit=not self.window.files.read_only)
            self.review.present(choice.face_title, identity, worker.result.review)
            self.page.inspection.focus_found_source()

    def _highlight_review(self, *_):
        self.page.viewport.refresh_review_marks()

    def assume_error(self):
        """Ask for the positional 1σ assumption and refit through the survey entry point."""
        choice = self.page.catalogue_selection
        if choice is None or choice.face is None:
            return
        self.window.files.require_editable()
        objects_version = self.page.catalogue.require_version()
        face, title = choice.face, choice.face_title
        dialog = QInputDialog(self.window)
        dialog.setWindowTitle("Assume an error")
        dialog.setLabelText(f"{title}\nPosition 1σ (0–{MAX_ASSUMED_FACE_ERROR_MM:g} mm). Empty or 0 removes the assumption.")
        if face.assumed_error_mm is not None:
            dialog.setTextValue(str(face.assumed_error_mm))
        if self.window.dialogs.run(dialog) != QDialog.Accepted:
            return
        text = dialog.textValue().strip()
        try:
            sigma = float(text) if text else None
        except ValueError as error:
            raise UserError("Enter the position uncertainty in millimetres.") from error
        try:
            sigma_mm = assumed_face_error(sigma)
        except ValueError as error:
            raise UserError(str(error)) from error
        if sigma_mm == face.assumed_error_mm:
            return
        self.window.status_now(f"Measuring {title} with the new assumption …", workspace="measure")
        root = self.project.view.root
        self.window.edit_history.start_edit_work("Measure face assumption", self._assume_and_refit(root, face.id, sigma_mm, objects_version),
                              workspace="measure", label="Set face uncertainty")

    def _assume_and_refit(self, root, face_id, sigma_mm, objects_version):
        try:
            change = partial(edit_objects, root, "assume face error", face_id, sigma_mm,
                             expected_version=objects_version, workspace="measure")
            objects = yield change
        except (OSError, ValueError) as error:
            self.window.status(f"Could not save the assumption: {error}", workspace="measure")
            return
        self.page.catalogue.adopt_saved_objects(objects, refitting=True)
        try:
            record = yield partial(refit_after_edit, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Assumption saved. Measure could not finish: {error}", workspace="measure")
            return
        self.show_record(record)
        self.window.status("Assumption saved and face measured.", workspace="measure")
