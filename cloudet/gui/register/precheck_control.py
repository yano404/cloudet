"""Read adjustment inputs and publish the corresponding network check."""

from dataclasses import replace
from functools import partial

from cloudet.data.sticker_export_status import pending_export_message
from cloudet.gui.common.jobs import JobName, JobOptions
from cloudet.gui.project_state import NetworkCheck
from cloudet.register.network_recording import run_recorded_precheck
from cloudet.register.precheck import precheck


class PrecheckControl:
    """Run Pre-check on the project queue and adopt the result in the project model."""

    def __init__(self, window, face_cache):
        self.window = window
        self.state = window.project_state
        self.face_cache = face_cache
        self._submitted_versions = None

    @property
    def result(self):
        """The most recently calculated network, if known."""
        return self.state.view.network_check.result

    @property
    def previous(self):
        """The network used to compare the previous input versions."""
        return self.state.view.network_check.previous

    @property
    def versions(self):
        """The input versions that hold for the displayed result."""
        return self.state.view.network_check.versions

    def stale(self) -> bool:
        """Check whether the last result still covers the next adjustment."""
        return (JobName.PRECHECK in self.window.job_queue.active or self.result is None
                or self.versions != self.state.registration_versions())

    def run(self, *, explicit=False) -> None:
        """Read the current settings and inputs before a manual Pre-check."""
        if self.state.view.root is None or not self.state.view.scans:
            return
        if explicit:
            self.window.status_now("Pre-check: running …", workspace="register")
        self.window.files.refresh_from_disk(precheck=False)
        self.after_reload(explicit=explicit)

    def after_reload(self, *, announce=True, explicit=False) -> None:
        """Check the shared inputs, optionally leaving another action's status visible."""
        view = self.state.view
        if view.root is None:
            return
        if message := self.window.files.read_problem() or pending_export_message(view.root):
            self._submitted_versions = None
            self.state.request(JobName.PRECHECK, versions=(message,))
            self._block(message)
            self._announce(message, announce=announce, explicit=explicit)
            return
        if not view.scans:
            self._submitted_versions = None
            if view.network_check != NetworkCheck():
                self.state.update(network_check=NetworkCheck())
            return
        params, versions = view.settings.registration, self.state.registration_versions()
        if not explicit and JobName.PRECHECK in self.window.job_queue.active and self._submitted_versions == versions:
            return
        self._submitted_versions = versions
        finish = self._announce("Pre-check: running …", announce=announce, explicit=explicit)
        self.state.update(network_check=replace(view.network_check, checking=True, problem=""))
        calculate = run_recorded_precheck if explicit and not self.window.files.read_only else precheck
        self.window.job_queue.submit(
            JobName.PRECHECK,
            lambda job: calculate(view.root, params, face_cache=self.face_cache, cancelled=job.cancelled),
            lambda result: self._publish(result, versions, finish=finish),
            options=JobOptions(
                inputs=self.state.request(JobName.PRECHECK, versions=versions),
                on_error=lambda error: self._failed(error, versions),
                versions=self.state.registration_versions,
                on_outdated=self.run,
            ),
        )

    def _failed(self, error, versions):
        if versions == self.state.registration_versions():
            self._block(f"Pre-check failed: {error}")

    def _block(self, message):
        self.state.update(network_check=replace(self.state.view.network_check, versions=None,
                                                checking=False, problem=message))

    def _announce(self, message, *, announce, explicit):
        if explicit:
            self.window.status_now(message, workspace="register")
            return partial(self.window.status, workspace="register")
        if not announce:
            return None
        return self.window.status_line.start_background(
            message, active=lambda: not self.window.closed and self.window.workspace == "register",
        )

    def _publish(self, result, versions, *, finish):
        previous = self.result if self.result is not None and versions != self.versions else self.previous
        if finish is not None:
            finish(result.summary(), 10_000)
        self.state.update(network_check=NetworkCheck(result, previous, versions))
