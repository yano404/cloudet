"""Present the comparison to an earlier measured adjustment."""

from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.measure.assembly_history import compare_assembly, saved_assemblies


class BuildHistory:
    """Keep the historical choice and comparison requests with their pane."""

    def __init__(self, window, pane):
        self.window = window
        self.pane = pane
        self.record = None
        self.previous = None
        self.current_name = ""
        self.pane.history.chosen.connect(self._choose_comparison)
        queue = self.window.job_queue
        project = self.window.project_state
        self.history_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _job: saved_assemblies(request.selection[0]),
            self._history_done, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=project.accepts,
                report_as="Saved Measure results",
            ),
        )
        self.comparison_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _job: compare_assembly(*request.selection),
            self._comparison_done, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=project.accepts,
                report_as="Measure comparison",
            ),
        )

    def cancel(self):
        """Discard both history requests when the pane leaves."""
        self.history_reads.cancel()
        self.comparison_reads.cancel()

    def prefer(self, identity):
        """Remember the previous measurement when switching adjustments."""
        self.previous = identity

    def read(self, record):
        """Read combinations for the current result without altering it."""
        self.cancel()
        self.record = record
        if record is None or not record.is_current:
            self.pane.history.present((), None)
            self.pane.show_comparison(False)
            return
        project = self.window.project_state
        self.history_reads.request(project.request("assembly history", (project.view.root, record.solution.identity)))

    def _history_done(self, request, worker):
        if worker.error is not None:
            self.pane.history.present((), None)
            self.pane.show_comparison(False)
            self.window.status(f"Could not read earlier Measure results: {worker.error}", workspace="measure")
            return
        identity = request.selection[1]
        options = worker.result
        self.current_name = next((entry.label for entry in options if entry.identity == identity), identity)
        previous = self.pane.history.present(tuple(entry for entry in options if entry.identity != identity), self.previous)
        self._choose_comparison(previous)

    def _choose_comparison(self, previous):
        self.comparison_reads.cancel()
        self.pane.show_comparison(previous is not None)
        self.previous = None if previous is None else previous.identity
        if previous is not None:
            self.pane.comparison.status(f"Reading the results of {previous.label} …")
            project = self.window.project_state
            self.comparison_reads.request(project.request(
                "assembly comparison", (project.view.root, previous, self.record, self.current_name),
            ))

    def _comparison_done(self, _request, worker):
        if worker.error is not None:
            self.pane.comparison.status(f"Could not compare these results: {worker.error}")
        else:
            self.pane.comparison.present(worker.result)
