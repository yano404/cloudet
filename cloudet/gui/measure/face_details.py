"""Connect saved fits and residual maps to the Measure face selection."""

from functools import partial

from PySide6.QtWidgets import QDialog, QInputDialog

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.measure.face_card import FaceCard
from cloudet.gui.measure.face_review import FaceReview
from cloudet.gui.measure.residual_view import ResidualView
from cloudet.measure.face_residuals import read_face_residuals
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.review_sources import review_sources
from cloudet.measure.survey_solution import displayed_adjustment_id
from cloudet.measure.survey_workflow import refit_active_survey
from cloudet.register.object_edits import edit_objects


class FaceDetails:
    """Adopt only fits and maps requested for the selected Measure inputs."""

    def __init__(self, window, apply_objects, record_changed, show_marks, focus):
        self.window = window
        self.project = window.project_state
        self.apply_objects = apply_objects
        self.record_changed = record_changed
        self.show_marks = show_marks
        self.focus = focus
        self.card = FaceCard()
        self.residuals = ResidualView()
        self.review = FaceReview()
        self.record = None
        self.selection = None
        self.map = None
        self.card.review.clicked.connect(lambda: window.guard(self.open_review, workspace="measure"))
        self.card.assume.clicked.connect(lambda: window.guard(self.assume_error, workspace="measure"))
        self.review.selection_changed.connect(self._highlight_review)
        queue = window.job_queue
        self.record_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _cancelled: load_active_survey(request.selection[0]),
            self._record_done, current=self._record_current, report_as="Measure results",
        )
        self.map_reads = queue.latest(
            JobPurpose.FACE_MAP, lambda request: lambda _cancelled: read_face_residuals(*request.selection),
            self._map_done, current=self.project.accepts, report_as="Measure residuals",
        )

    def reload(self):
        """Refresh the read-only result for the adjustment in use."""
        self.show_record(None)
        view = self.project.view
        request = self.project.request("measure results", (view.root, self._adjustment_id()), (view.input_revision,))
        self.record_reads.request(request)

    def _adjustment_id(self):
        view = self.project.view
        return displayed_adjustment_id(view.root, view.registration, view.scans)

    def _record_current(self, request):
        return self.project.accepts(request) and request.selection[1] == self._adjustment_id()

    def cancel_pending_reads(self):
        """Discard this selection's pending fits and residuals."""
        self.record_reads.cancel()
        self.map_reads.cancel()

    def open_review(self):
        """Open the source table and focus the fitted face once."""
        self.window.dockset.raise_("measure_review")
        if self.selection is not None and self.record is not None and self.record.is_current:
            face = self.record.face(self.selection[0].id)
            if face is not None and face.chart is not None:
                self.focus(face.chart.origin)

    def select(self, face, title=""):
        """Show the selected face without fitting or editing project records."""
        self.selection = (face, title) if face is not None else None
        self.map_reads.cancel()
        self.map = None
        rules = self.project.view.settings.rules
        sources = () if face is None else review_sources(self.record, face.id)
        self.review.present(title, sources,
                            () if face is None else face.excluded_photo, rules=rules,
                            can_edit=not self.window.files.read_only)
        if self.selection is None:
            self.card.hide()
            self.residuals.clear()
            return
        stale = self.record is not None and not self.record.is_current
        saved = None if self.record is None or stale else self.record.face(face.id)
        note = ("Inputs changed since this face was measured: " + ", ".join(self.record.outdated_inputs)
                if stale else "No fit for this face in the solution shown.")
        disagreement = tuple(dict.fromkeys(source.scan or "photogrammetry" for source in sources
                                           if source.comparison.disagrees))
        self.card.present(title, saved, can_edit=not self.window.files.read_only,
                          disagreeing=disagreement, unavailable=note)
        if saved is None or saved.plane is None:
            self.residuals.clear("No residual map for this face.")
            return
        self.residuals.clear("Reading face residuals …")
        root = self.project.view.root
        self.map_reads.request(self.project.request("measure residuals", (root, self.record, face.id)))

    def _record_done(self, request, worker):
        if worker.error is not None:
            self.window.status(f"Could not read Measure results: {worker.error}", workspace="measure")
            return
        record = worker.result
        if record is not None and record.solution.identity != request.selection[1]:
            return
        self.show_record(record)
        if record is None or record.is_current or self.window.files.read_only:
            return
        root = self.project.view.root
        self.window.status("Measure inputs changed. Recalculating …", workspace="measure")
        self.window.run_steps("Measure changed inputs", self._refit_stale_steps(root, record.solution.identity),
                              workspace="measure")

    def _refit_stale_steps(self, root, identity):
        try:
            record = yield partial(refit_active_survey, root, stale_solution=identity)
        except (OSError, ValueError) as error:
            self.window.status(f"Measure could not recalculate: {error}", workspace="measure")
            return
        self.show_record(record)
        if record is not None and record.is_current:
            self.window.status("Measure recalculated for the current inputs.", workspace="measure")

    def show_record(self, record):
        """Refresh the current selection after new results have been adopted."""
        self.record_reads.cancel()
        self.record = record
        self.record_changed(record)
        if self.selection is not None:
            self.select(*self.selection)

    def _map_done(self, _request, worker):
        if worker.error is not None:
            self.residuals.clear(str(worker.error))
        elif worker.result is None:
            self.residuals.clear("No scan residuals for this face.")
        else:
            self.map = worker.result
            self.residuals.present(self.selection[1], self.map)
            self.review.set_scan_counts({index: points.count for index, points in self.map.scan_points.items()})
            self._highlight_review(*self.review.highlighted())

    def _highlight_review(self, source, point):
        self.show_marks(self.map, source, point)

    def assume_error(self):
        """Ask for the positional 1σ assumption and refit through the survey entry point."""
        if self.selection is None:
            return
        self.window.files.require_editable()
        face, title = self.selection
        dialog = QInputDialog(self.window)
        dialog.setWindowTitle("Assume an error")
        dialog.setLabelText(f"{title}\nPosition 1σ (mm). Leave empty to remove the assumption.")
        if face.assumed_error_mm is not None:
            dialog.setTextValue(f"{face.assumed_error_mm:g}")
        if self.window.run_dialog(dialog) != QDialog.Accepted:
            return
        text = dialog.textValue().strip()
        try:
            sigma_mm = float(text) if text else None
        except ValueError as error:
            raise UserError("Enter the position uncertainty in millimetres.") from error
        if sigma_mm == face.assumed_error_mm:
            return
        self.window.status_now(f"Measuring {title} with the new assumption …", workspace="measure")
        root = self.project.view.root
        self.window.run_steps("Measure face assumption", self._assume_and_refit(root, face.id, sigma_mm),
                              workspace="measure")

    def _assume_and_refit(self, root, face_id, sigma_mm):
        try:
            objects = yield partial(edit_objects, root, "assume face error", face_id, sigma_mm)
        except (OSError, ValueError) as error:
            self.window.status(f"Could not save the assumption: {error}", workspace="measure")
            return
        self.record = None
        self.apply_objects(objects)
        try:
            record = yield partial(refit_active_survey, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Assumption saved. Measure could not finish: {error}", workspace="measure")
            return
        self.show_record(record)
        self.window.status("Assumption saved and face measured.", workspace="measure")
