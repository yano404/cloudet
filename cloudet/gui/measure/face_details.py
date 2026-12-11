"""Connect saved fits and residual maps to the Measure face selection."""

from functools import partial

from PySide6.QtWidgets import QDialog, QInputDialog

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.measure.face_card import FaceCard
from cloudet.gui.measure.residual_view import ResidualView
from cloudet.measure.face_residuals import read_face_residuals
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_active_survey
from cloudet.register.object_edits import edit_objects


class FaceDetails:
    """Adopt only fits and maps requested for the selected Measure inputs."""

    def __init__(self, window, apply_objects, record_changed):
        self.window = window
        self.project = window.project_state
        self.apply_objects = apply_objects
        self.record_changed = record_changed
        self.card = FaceCard()
        self.residuals = ResidualView()
        self.record = None
        self.selection = None
        self.card.review.clicked.connect(lambda: window.guard(lambda: window.dockset.raise_("measure_review")))
        self.card.assume.clicked.connect(lambda: window.guard(self.assume_error, workspace="measure"))
        queue = window.job_queue
        self.record_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _cancelled: load_active_survey(*request.selection),
            self._record_done, current=self.project.accepts, report_as="Measure results",
        )
        self.map_reads = queue.latest(
            JobPurpose.FACE_MAP, lambda request: lambda _cancelled: read_face_residuals(*request.selection),
            self._map_done, current=self.project.accepts, report_as="Measure residuals",
        )

    def reload(self):
        """Refresh the read-only result for the adjustment in use."""
        self.show_record(None)
        request = self.project.request("measure results", (self.project.view.root,),
                                       (self.project.view.input_revision,))
        self.record_reads.request(request)

    def cancel_pending_reads(self):
        """Discard this selection's pending fits and residuals."""
        self.record_reads.cancel()
        self.map_reads.cancel()

    def select(self, face, title=""):
        """Show the selected face without fitting or editing project records."""
        self.selection = (face, title) if face is not None else None
        self.map_reads.cancel()
        if self.selection is None:
            self.card.hide()
            self.residuals.clear()
            return
        stale = self.record is not None and not self.record.is_current
        saved = None if self.record is None or stale else self.record.face(face.id)
        note = ("Inputs changed since this face was measured: " + ", ".join(self.record.outdated_inputs)
                if stale else "No fit for this face in the solution shown.")
        self.card.present(title, saved, can_edit=not self.window.files.read_only, unavailable=note)
        if saved is None or saved.plane is None:
            self.residuals.clear("No residual map for this face.")
            return
        self.residuals.clear("Reading face residuals …")
        root = self.project.view.root
        self.map_reads.request(self.project.request("measure residuals", (root, self.record, face.id)))

    def _record_done(self, _request, worker):
        if worker.error is not None:
            self.window.status(f"Could not read Measure results: {worker.error}", workspace="measure")
            return
        record = worker.result
        self.show_record(record)
        if record is None or record.is_current or self.window.files.read_only:
            return
        root = self.project.view.root
        self.window.status("Measure inputs changed. Recalculating …", workspace="measure")
        self.window.job_queue.sequence.start(
            "Measure changed inputs", self._refit_stale_steps(root, record.solution.identity),
            snapshot=lambda: self.project.view.input_revision,
            apply=lambda deliver: self.window.guard(deliver, completing=True),
        )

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
            self.residuals.present(self.selection[1], worker.result)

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
        self.window.job_queue.sequence.start(
            "Measure face assumption", self._assume_and_refit(root, face.id, sigma_mm),
            snapshot=lambda: self.project.view.input_revision,
            apply=lambda deliver: self.window.guard(deliver, completing=True),
        )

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
