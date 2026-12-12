"""Own the results and requests for the network check before Adjust."""

from cloudet.gui.common.jobs import JobName
from cloudet.mark.sticker_export import pending_export_message
from cloudet.register.precheck import PreCheck, precheck


class PrecheckControl:
    """Keep the current Pre-check and the comparison with the previous inputs."""

    def __init__(self, window):
        self.window = window
        self.result: PreCheck | None = None
        self.previous: PreCheck | None = None
        self.versions: tuple | None = None
        self._submitted_versions: tuple | None = None

    def stale(self) -> bool:
        return JobName.PRECHECK in self.window.job_queue.active or self.result is None or self.versions != self.window.project_state.registration_versions()

    def run(self) -> None:
        """Read the current settings and inputs before a manual Pre-check."""
        if self.window.project_state.view.root is None:
            return
        self.window.status_now("Pre-check: running …", workspace="register")
        self.window.files.refresh_from_disk(precheck=False)
        self.after_reload()

    def after_reload(self, *, announce=True, following=None) -> None:
        """Check the shared inputs, optionally leaving another action's status visible."""
        root = self.window.project_state.view.root
        if root is None:
            return
        if message := self.window.files.read_problem() or pending_export_message(root):
            self.versions = None
            self._submitted_versions = None
            request = self.window.project_state.request(JobName.PRECHECK, versions=(message,))
            self._present_blocker(message, current=lambda: self.window.project_state.accepts(request))
            self.window.status(message, workspace="register")
            return
        params, key = self.window.project_state.view.settings.registration, self.window.project_state.registration_versions()
        if JobName.PRECHECK in self.window.job_queue.active and self._submitted_versions == key:
            return
        self._submitted_versions = key
        if announce:
            self.window.status_now("Pre-check: running …", workspace="register")
        if self.window.workspace == "register":
            self.window.register_panes.summary.set_blocker()
            if self.result is not None:
                self.window.dockset.mark("precheck", "of the settings or inputs before, computing again", current=False)
        cache = self.window.register_panes.overlap_faces
        self.window.job_queue.submit(JobName.PRECHECK, lambda job: precheck(root, params, face_cache=cache, cancelled=job.cancelled),
                       lambda result: self._publish(result, key, announce=announce, following=following),
                       inputs=self.window.project_state.request(JobName.PRECHECK, versions=key),
                       on_error=lambda error: self._show_failure(error, key),
                       versions=self.window.project_state.registration_versions, on_outdated=self.run)

    def _show_failure(self, error, key):
        self.versions = None
        self._present_blocker(f"Pre-check failed: {error}",
                              current=lambda: key == self.window.project_state.registration_versions())

    def _present_blocker(self, message, *, current):
        def show(_foreground):
            self.window.register_panes.summary.set_blocker(message)
            if self.result is not None:
                self.window.dockset.mark("precheck", "of the settings or inputs before: Pre-check stopped", current=False)

        self.window.register_panes.present_result(JobName.PRECHECK, show, current=current)

    def _publish(self, result, key, *, announce, following) -> None:
        if self.result is not None and key != self.versions:
            self.previous = self.result  # what the change column compares with
        self.result, self.versions = result, key
        self.window.register_panes.present_result(
            JobName.PRECHECK, lambda foreground: self._present(foreground and announce, following),
            current=lambda: self.result is result and key == self.window.project_state.registration_versions(),
        )

    def _present(self, foreground, following):
        result = self.result
        self.window.register_panes.scans_tab.update_pose()
        if foreground:
            self.window.status(result.summary(), 10_000, workspace="register")
        if following is not None:
            message, owner = following
            largest = result.largest(1)
            detail = f"largest 1σ now {largest[0].t_std_um:.0f} µm" if largest and result.ok else result.summary()
            self.window.status(f"{message} · {detail}", 10_000, workspace="register", after=owner)
        self.window.register_panes.summary.set_blocker("" if result.ok else result.reason)
        self.window.register_panes.precheck_view.show_result(result, self.previous, self.window.project_state.view.settings.registration)
        self.window.register_panes.show_connections(result)
        self.window.dockset.mark("precheck", "before adjusting")
        self.window.register_panes.summary.fill()

    def show(self) -> None:
        """Recalculate the network check and show its table."""
        self.window.register_panes.show_centre(self.window.register_panes.precheck_view)
        if self.result is not None:
            self.window.register_panes.precheck_view.show_result(self.result, self.previous, self.window.project_state.view.settings.registration)
        self.run()
