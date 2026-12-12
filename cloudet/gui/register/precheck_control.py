"""Own the results and requests for the network check before Adjust."""

from dataclasses import asdict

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

    def current_versions(self):
        """Identify the registration settings and input revisions a worker reads."""
        state = self.window.project_state
        return (repr(sorted(asdict(state.view.settings.registration).items())), state.registration_versions())

    def stale(self) -> bool:
        return JobName.PRECHECK in self.window.job_queue.active or self.result is None or self.versions != self.current_versions()

    def run(self) -> None:
        """Read the current settings and inputs before a manual Pre-check."""
        if self.window.project_state.view.root is None:
            return
        self.window.status_now("Pre-check: running …")
        self.window.files.refresh_from_disk(precheck=False)
        self.after_reload()

    def after_reload(self) -> None:
        """Prepare a check of the shared settings and input versions."""
        root = self.window.project_state.view.root
        if root is None:
            return
        if message := self.window.files.read_problem() or pending_export_message(root):
            self.versions = None
            self._submitted_versions = None
            self.window.project_state.request(JobName.PRECHECK, versions=(message,))
            self.window.register_panes.summary.set_blocker(message)
            self.window.status(message)
            return
        params, key = self.window.project_state.view.settings.registration, self.current_versions()
        if JobName.PRECHECK in self.window.job_queue.active and self._submitted_versions == key:
            return
        self._submitted_versions = key
        self.window.status_now("Pre-check: running …")
        self.window.register_panes.summary.set_blocker()
        if self.result is not None:
            self.window.dockset.mark("precheck", "of the settings or inputs before, computing again", current=False)
        cache = self.window.register_panes.overlap_faces
        self.window.job_queue.submit(JobName.PRECHECK, lambda cancelled: precheck(root, params, face_cache=cache, cancelled=cancelled),
                       lambda result: self._publish(result, key),
                       inputs=self.window.project_state.request(JobName.PRECHECK, versions=key), on_error=self._show_failure,
                       versions=self.current_versions, on_outdated=self.run)

    def _show_failure(self, error):
        self.window.register_panes.summary.set_blocker(f"Pre-check failed: {error}")
        if self.result is not None:
            self.window.dockset.mark("precheck", "of the settings or inputs before: Pre-check failed now", current=False)

    def _publish(self, result, key) -> None:
        if self.result is not None and key != self.versions:
            self.previous = self.result  # what the change column compares with
        self.result, self.versions = result, key
        self.window.register_panes.scans_tab.update_pose()
        self.window.status(result.summary(), 10000)
        self.window.register_panes.summary.set_blocker("" if result.ok else result.reason)
        self.window.register_panes.precheck_view.show_result(result, self.previous, self.window.project_state.view.settings.registration)
        self.window.dockset.mark("precheck", "before adjusting")
        self.window.register_panes.summary.fill()

    def show(self) -> None:
        """Recalculate the network check and show its table."""
        self.window.register_panes.show_centre(self.window.register_panes.precheck_view)
        if self.result is not None:
            self.window.register_panes.precheck_view.show_result(self.result, self.previous, self.window.project_state.view.settings.registration)
        self.run()
