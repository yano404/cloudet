"""Load the saved Measure catalogue and validate its attachments in order."""

from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_object_listing, objects_version, validate_object_attachments
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions


class MeasureCatalogue:
    """Adopt records for the open project and guard edits against their version."""

    def __init__(self, window, show_objects, show_notice, reload_faces):
        self.window = window
        self.show_objects = show_objects
        self.show_notice = show_notice
        self.reload_faces = reload_faces
        self._object_listing = None
        queue = window.job_queue
        self.objects = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _job: load_object_listing(request.selection[0]),
            self._show_object_listing, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self._objects_current,
            ),
        )
        self.attachments = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda job: validate_object_attachments(
                request.selection[0], cancelled=job.cancelled),
            self._attachments_read, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self._objects_current,
            ),
        )

    def refresh(self):
        """Read the current catalogue and then validate its recorded Pick files."""
        project = self.window.project_state
        root = project.view.root
        self.show_notice("")
        # A return to the same project must not reuse a cancelled attachment check.
        self.objects.request(project.request("measure objects", (root, object()), self._objects_version()))

    def _objects_version(self):
        view = self.window.project_state.view
        return view.input_revision, objects_version(view.root)

    def require_version(self):
        """Return the adopted record version or let its replacement finish first."""
        listing = self._object_listing
        if listing is not None and self.window.job_queue.accepts(listing, self._objects_version):
            return listing.versions[1]
        if self.objects.wanted is None:
            self.refresh()
        raise UserError("The object list is being read again. Wait for it to update, then try again.")

    def _objects_current(self, request):
        return self.window.workspace == "measure" and self.window.project_state.accepts(request)

    def _show_object_listing(self, request, worker):
        if request.versions != self._objects_version():
            self.refresh()
            return
        if worker.error is not None:
            self._object_read_error(worker.error)
            self.reload_faces()
            return
        self._object_listing = request
        self.show_objects(worker.result or Objects())
        project = self.window.project_state
        self.attachments.request(project.request("measure Pick files", request.selection, request.versions))

    def _attachments_read(self, request, worker):
        if request.versions != self._objects_version():
            self.refresh()
            return
        if worker.error is not None:
            self._object_read_error(worker.error)
        self.reload_faces()

    def _object_read_error(self, error):
        if not isinstance(error, (OSError, ValueError, KeyError)):
            raise error
        self.cancel()
        self._object_listing = None
        self.show_objects(Objects())
        self.show_notice(f"Could not read objects: {error}")

    def cancel(self):
        """Retire the outstanding catalogue and attachment reads."""
        self.objects.cancel()
        self.attachments.cancel(stop_running=True)
