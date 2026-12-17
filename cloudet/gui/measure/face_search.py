"""Deliver acquisition progress and guides to the active Measure view."""

from dataclasses import dataclass
from functools import partial

from PySide6.QtCore import QObject, Qt, Signal

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.gui.common.work_activity import ProgressLabels
from cloudet.gui.project_state import WorkInputs
from cloudet.measure.compute_backend import with_measure_compute_backend
from cloudet.measure.face_guides import DisplayGuideInputs, FaceGuides, read_face_guides
from cloudet.measure.find_faces import find_faces
from cloudet.measure.survey_workflow import run_survey


_EMPTY_GUIDES = FaceGuides({}, (), None)


@dataclass(eq=False)
class _FindRequest:
    """Track the stop decision and the read already pending at that boundary."""

    stopped: bool = False
    measure_read_at_stop: WorkInputs | None = None


class _MeasureAfterFindFailed(RuntimeError):
    """Measure failed after the new acquisition was saved."""


class FaceSearch(QObject):
    """Use the window's work lanes to find faces and update their scene."""

    found = Signal(object, str, object, object)
    fitting = Signal(object, int, int)

    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.window = page.window
        self._guides = None
        self._measured_solution = None
        self.previews = {}
        self.adjustment = None
        self.found.connect(self._preview, Qt.QueuedConnection)
        self.fitting.connect(self._show_fitting, Qt.QueuedConnection)
        queue = self.window.job_queue
        self.reads = queue.latest(
            JobPurpose.REQUEST, self._prepare_guide_read, self._show_guides,
            options=RequestOptions(current=self.window.project_state.accepts),
        )
        self.work = queue.latest(
            JobPurpose.REQUEST, self._search, self._done, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=lambda inputs: self.window.project_state.accepts(inputs),
                finished=self._finished,
                label=lambda _inputs: "Finding faces",
                progress_labels=lambda _inputs: ProgressLabels("", "faces", "finishing…"),
            ),
        )

    @property
    def running(self):
        """Whether a face search is still finishing."""
        return self.work.worker is not None

    @property
    def guides(self):
        """Give the scene the last adopted guide data for its adjustment."""
        return self._guides if isinstance(self._guides, FaceGuides) else _EMPTY_GUIDES

    @property
    def guide_status(self):
        """Describe a pending or failed first read for the current adjustment."""
        if self.adjustment != self.window.project_state.view.adjustment_id or self._guides is None:
            return "checking…"
        return "" if isinstance(self._guides, FaceGuides) else "unavailable"

    def update_face_guides(self, fields):
        """Refresh guides after an input changes while Measure is open."""
        if self.window.workspace == "measure" and fields & {
                "catalogue_objects", "catalogue_photo", "catalogue_markers", "catalogue_matches",
                "catalogue_mark_planes", "settings", "scans"}:
            self.refresh()

    def refresh(self):
        """Read the current adjustment's guides off the window thread."""
        view = self.window.project_state.view
        if self.adjustment != view.adjustment_id:
            self.adjustment = view.adjustment_id
            self._guides = None
            self.previews.clear()
        transforms = self.page.viewport.survey_poses()
        if not transforms or view.adjustment_id is None:
            self._guides = None
            return
        display = DisplayGuideInputs(view.adjustment_id, view.settings, view.registration, transforms,
                                     view.catalogue, self.window.project_state.mark_guides, tuple(view.scans))
        self.reads.request(self.window.project_state.request("face guides", (view.root, display)))

    def _prepare_guide_read(self, request):
        root, display = request.selection
        return lambda job: read_face_guides(root, display=display, cancelled=job.cancelled)

    def start(self):
        """Find the current objects' faces without replacing their edits."""
        self.window.files.require_editable()
        self.page.catalogue.require_version()
        if self.running:
            raise UserError("Finding faces is already in progress.")
        self.previews = {}
        waiting = self.page.inspection.reads.worker is not None
        self.page.faces.retain_for_refit()
        view = self.window.project_state.view
        request = self.window.project_state.request("Find faces", (view.root, _FindRequest(), self.acquired_face_ids()))
        message = "Waiting for the inspection…" if waiting else "Finding faces from photogrammetry …"
        self.window.show_owned_status(request, message, workspace="measure", immediate=True)
        self.work.request(request)
        self.page.update_face_stage()

    def cancel(self):
        """Stop after the current read or face, keeping the saved acquisition."""
        if (request := self.work.wanted) is not None:
            _, attempt, _ = request.selection
            attempt.stopped = True
            attempt.measure_read_at_stop = self.page.faces.pending_result_read
            self.window.show_owned_status(request, "Stopping … any saved scan regions are kept.", workspace="measure")
        self.work.cancel(stop_running=True)
        self.previews.clear()
        self.page.refresh_face_guides()

    def _search(self, request):
        compute_backend = self.window.preferences.compute_backend

        def calculate(job):
            root = request.selection[0]
            acquisition = find_faces(root, cancelled=job.cancelled, progress=job.report_progress,
                                     found=partial(self.found.emit, request), compute_backend=compute_backend)
            measured_solution = None
            if acquisition is not None and not job.cancelled():
                try:
                    survey = run_survey(root, cancelled=job.cancelled, progress=partial(self.fitting.emit, request))
                except Exception as error:
                    raise _MeasureAfterFindFailed(str(error)) from error
                if survey is not None:
                    measured_solution = survey.measurement.solution.identity
            return acquisition, measured_solution
        return with_measure_compute_backend(compute_backend, lambda job: self.window.edit_history.run_job(
            request.selection[0], calculate, job,
        ))

    def _show_fitting(self, request, done, total):
        if self.work.accepts(request):
            message = f"Measuring faces: {done} / {total} …" if done < total else "Saving the measured faces …"
            self.window.show_owned_status(request, message, workspace="measure")

    def _finished(self, request):
        measured_solution, self._measured_solution = self._measured_solution, None
        if self.work.wanted is None and self.window.project_state.accepts(request):
            self.refresh()
            if self.window.workspace == "measure":
                _, attempt, _ = request.selection
                reading = self.page.faces.pending_result_read
                if not attempt.stopped or reading is None or reading is attempt.measure_read_at_stop:
                    self.page.faces.reload(after_find=True, measured_solution=measured_solution,
                                           refit_if_stale=not attempt.stopped)
                self.page.timeline.refresh_timeline()
            self.page.update_face_stage()

    def _preview(self, request, identity, result, outlines):
        if self.work.accepts(request):
            self.previews[identity] = result, outlines
            self.page.refresh_face_guides()

    def _done(self, request, worker):
        self.previews = {}
        if worker.error is not None:
            prefix = ("Find results saved. Measure could not finish"
                      if isinstance(worker.error, _MeasureAfterFindFailed) else "Could not find faces")
            self.window.status(f"{prefix}: {worker.error}", workspace="measure")
            self.refresh()
            return
        if worker.result is None:
            return
        acquisition, measured_solution = worker.result
        if acquisition is None:
            return
        self._guides = FaceGuides(self.guides.photos, self.guides.marks, acquisition)
        found = self.acquired_face_ids()
        before = request.selection[2]
        summary = f"Found {len(found)} of {len(self.page.objects.faces())} faces ({len(found - before)} new)."
        if acquisition.notices:
            summary += " " + " ".join(acquisition.notices)
        self.window.status(summary, workspace="measure")
        self.page.refresh_face_guides()
        self._measured_solution = measured_solution

    def _show_guides(self, _request, worker):
        if worker.error is None:
            self._guides = worker.result
        elif not isinstance(self._guides, FaceGuides):
            self._guides = worker.error
        if worker.error is not None:
            self.window.status(f"Could not read face guides: {worker.error}", workspace="measure")
        self.page.refresh_face_guides()

    def acquired_face_ids(self):
        """Return faces with a scan source in the state currently displayed."""
        return frozenset(face.id for _, face in self.page.objects.faces() if self._has_scan_source(face))

    def missing_face_count(self):
        """Count the displayed faces that still lack a measured scan."""
        return len(self.page.objects.faces()) - len(self.acquired_face_ids())

    def _has_scan_source(self, face):
        past = self.page.timeline.preview
        if past is not None:
            record = past.record
            value = record.body["faces"].get(face.id, {}) if record is not None else {}
            return any(source.get("scan") is not None for source in value.get("sources", ()))
        acquired = self.result(face.id)
        return bool(face.sources or (acquired is not None and acquired.sources))

    def result(self, identity):
        """Return the latest available found information for one object face."""
        if identity in self.previews:
            return self.previews[identity][0]
        return self.guides.acquired.faces.get(identity) if self.guides.acquired is not None else None

    def outlines(self, identity, shown):
        """Return the completed regions while the final fits are still running."""
        result, outlines = self.previews.get(identity, (None, {}))
        if result is None:
            return ()
        marks = {source.mark_key for source in result.sources if source.kind == "mark"}
        return (*[points for scan, points in outlines.items() if scan in shown],
                *[guide.outline for guide in self.guides.marks if guide.scan in shown and guide.key in marks])
