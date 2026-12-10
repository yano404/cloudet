"""Deliver background results while the project and its views remain current."""

from contextlib import contextmanager

from .errors import UserError, report_exception
from .jobs import Job


class JobCommands:
    """Schedule window jobs and defer delivery during a Mark edit."""

    def start_job(self, name, calculate, done, *, inputs=None, on_finished=None):
        """Run the latest request for each kind of work."""
        if name in self.jobs:
            self._queued[name] = calculate, done, inputs, on_finished
            return
        options = {"inputs": inputs}
        if on_finished is not None:
            options["on_finished"] = on_finished
        self._start(name, calculate, done, **options)

    def _start(self, name, calculate, done, *, inputs=None, on_finished=None):
        """Compute without widgets and apply only a current result on the UI thread."""
        if name in self.jobs and self.jobs[name].isRunning():
            raise UserError(f"{name} is running already")
        inputs = inputs if inputs is not None else self.project_state.request(name)
        job = Job(calculate, self)
        self.jobs[name] = job

        def finished():
            if self.jobs.get(name) is not job:
                return
            del self.jobs[name]
            try:
                self._deliver_job(name, job, inputs, done)
            finally:
                if on_finished is not None:
                    on_finished()
                self.summary.sync_buttons()

        job.finished.connect(lambda: self.finish_job(job, finished))
        job.start()
        self.summary.sync_buttons()

    def _deliver_job(self, name, job, inputs, done):
        if job.error is not None and not isinstance(job.error, (OSError, ValueError, MemoryError)):
            report_exception(job.error, name)
        queued = self._queued.pop(name, None)
        if queued is not None and not self.closed:
            calculate, show, request, on_finished = queued
            self.start_job(name, calculate, show, inputs=request, on_finished=on_finished)
            return
        if self.closed or not self.project_state.accepts(inputs):
            return
        if job.error is None:
            done(job.result)
            return
        if name == "precheck":
            self.summary.set_blocker(f"Pre-check failed: {job.error}")
            if self.precheck_result is not None:
                self.dockset.mark("precheck", "of the settings or inputs before: Pre-check failed now", current=False)
        failure = "overlaps not computed" if name == "overlaps" else name
        raise UserError(f"{failure}: {job.error}") from job.error

    def _mark_action_in_progress(self):
        host = self.mark_host
        return host is not None and host.background_operation_pending()

    @contextmanager
    def mark_command(self):
        """Deliver results once the outermost Mark action has left its edit boundary."""
        self._mark_commands += 1
        try:
            yield
        finally:
            self._mark_commands -= 1
            self.flush_completed_jobs()

    def flush_completed_jobs(self) -> None:
        """Deliver queued results once Mark is between editing operations."""
        if self._mark_commands or self._mark_action_in_progress():
            return
        finishes, self._deferred_finishes = self._deferred_finishes, []
        for worker, done in finishes:
            self.finish_job(worker, done)

    def finish_job(self, worker, done) -> None:
        """Let Mark's edit complete before applying a queued Register result."""
        if not self.closed and (self._mark_commands or self._mark_action_in_progress()):
            self._deferred_finishes.append((worker, done))
            return
        try:
            if not self.closed:
                self.guard(done)
        finally:
            worker.deleteLater()
