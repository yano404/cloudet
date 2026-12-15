"""Send registration calculations to the project's worker queue."""

from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobName, JobOptions
from cloudet.gui.common.work_activity import ProgressLabels
from cloudet.gui.project_state import PendingAdjustment
from cloudet.data.sticker_export_status import pending_export_message
from cloudet.register import loo, results, solution_comparison
from cloudet.register.adjustment_inputs import adjusted_kinds_text
from cloudet.register.check_refits import MAX_CHECK_WORKERS
from cloudet.data.solution_catalogue import measure_solution, solution_label, solution_names


class RegistrationCommands:
    """Run Adjust, Check and Compare for the displayed project."""

    def __init__(self, window):
        self.window = window

    def busy(self) -> bool:
        """Report whether a registration computation is active."""
        return any(name in self.window.job_queue.active for name in (JobName.ADJUST, JobName.CHECK, JobName.COMPARE))

    def adjust(self) -> None:
        """Compute an adjustment in the background and display the unsaved result."""
        self.window.files.require_editable()

        if message := pending_export_message(self.window.project_state.view.root):
            raise UserError(message)
        self.window.files.refresh_from_disk()
        self.window.status_now("Adjusting …", workspace="register")
        precheck = self.window.register_panes.precheck
        if precheck.stale() or not precheck.result.ok:
            raise UserError("Pre-check first: " + ("the settings or the inputs changed since" if precheck.stale()
                                                   else precheck.result.reason))
        root, params = self.window.project_state.view.root, self.window.project_state.view.settings.registration
        input_versions = precheck.versions

        def done(result):
            calculation, versions = result

            document = results.registration_doc(calculation)
            self.window.project_state.update(pending=PendingAdjustment(calculation, document, versions, input_versions[1]))
            kinds = adjusted_kinds_text(calculation.adjustment)
            self.window.status(f"Adjusted (not saved) · {len(calculation.adjustment.scans)} scans · {kinds}", workspace="register")

        def announce_outdated():
            self.window.status("Adjustment inputs changed. Run Pre-check before Adjusting again.", workspace="register")

        self.window.job_queue.submit(
            JobName.ADJUST, lambda _: results.adjustment_with_inputs(root, params), done,
            options=JobOptions(
                inputs=self.window.project_state.request(JobName.ADJUST, versions=input_versions),
                reject_if_running=True,
                versions=self.window.project_state.registration_versions,
                on_outdated=announce_outdated,
            ),
        )

    def check_target(self):
        """Return the displayed saved solution, or None if there is none to check."""
        if self.window.project_state.view.pending is not None:
            return None
        if self.window.project_state.view.solution:
            return self.window.project_state.view.solution
        return ACTIVE_SOLUTION if self.window.project_state.view.registration is not None else None

    def check(self) -> None:
        """Check the selected saved solution on a worker."""
        self.window.files.require_editable()

        name = self.check_target()
        if name is None:
            raise UserError("Check checks a saved solution: save the adjustment first (Save solution…)")
        self.window.files.refresh_from_disk()
        self.window.status_now("Checking the solution …", workspace="register")
        root, params = self.window.project_state.view.root, self.window.project_state.view.settings.registration
        input_versions = self.window.project_state.registration_versions()

        def done(diagnostics):
            if diagnostics is None:
                self.window.status("Check cancelled.", workspace="register")
                return
            threshold = diagnostics["thresholds"]["suspect_p"]
            tests = [test for section in ("photogrammetry", "observations", "edges") for test in diagnostics[section].values()]
            exact = sum(test.get("exact") is True for test in tests)
            screened = sum("p" in test and test.get("exact") is False for test in tests)
            flagged = sum("p" in test and test["p"] < threshold for test in tests)
            tested = exact + screened
            unchecked = len(tests) - tested
            detail = (f"{exact} checked by refitting. {screened} screened with fixed weights.\n"
                      f"{unchecked} could not be tested.")
            message = (f"Check: {flagged} of {tested} below p {threshold:g}." if tested else
                       "Check returned no test values.")
            self.window.files.reload_registration()
            self.window.status(message, workspace="register", details=detail)

        def calculate(job):
            return loo.leave_one_out(
                root, params, name=name, cancelled=job.cancelled, completed=job.report_progress,
                options=loo.CheckOptions(workers=MAX_CHECK_WORKERS, mode=loo.CheckMode.SCREEN),
            )

        self.window.job_queue.submit(
            JobName.CHECK, calculate, done,
            options=JobOptions(
                inputs=self.window.project_state.request(JobName.CHECK, (name,), input_versions),
                reject_if_running=True,
                progress_labels=ProgressLabels("fixed weights", "refits"),
            ),
        )

    def compare_pair(self):
        """Return two selected solutions or the selection paired with the active solution."""

        if self.window.project_state.view.pending is not None:
            return None
        chosen = self.window.register_panes.solutions_tab.chosen()
        if len(chosen) >= 2:
            return chosen[0], chosen[1]
        one = chosen[0] if chosen else self.window.project_state.view.solution
        if one is None:
            return None
        used = measure_solution(self.window.project_state.view.root, self.window.register_panes.solutions_tab.sols or None)
        if used is None or used == one:
            return None
        return used, one

    def can_compare(self) -> bool:
        """Report whether the current selection identifies two saved solutions."""
        return self.compare_pair() is not None

    def sync_compare(self) -> None:
        """Refresh the Compare pane or mark the earlier result as out of date."""
        view = self.window.register_panes.compare_view
        if view.pair is None or view.labels is None:
            return
        shown, labels = view.pair, view.labels
        now = self.compare_pair()
        stale_reason = "" if now is not None and set(now) == set(shown) else (
            "From the previous selection. Choose two solutions to update it.")
        self.window.project_state.show_diagnostic("compare", f"{labels[0]} and {labels[1]}", stale_reason=stale_reason)

    def compare(self) -> None:
        """Compare the selected saved solutions on a worker."""

        pair = self.compare_pair()
        if pair is None:
            raise UserError("choose two solutions in the Solutions tab (one: it is compared with the one in use)")
        names = solution_names(self.window.project_state.view.root)
        labels = tuple(solution_label(x, names) for x in pair)
        self.window.status_now(f"Comparing {labels[0]} and {labels[1]} …", workspace="register")
        self.window.files.refresh_from_disk(precheck=False)
        root, params = self.window.project_state.view.root, self.window.project_state.view.settings.registration
        input_versions = self.window.project_state.registration_versions()
        panes = self.window.register_panes
        queue = self.window.job_queue
        reveal = self.window.dockset.request_reveal("compare")
        inputs = self.window.project_state.request(JobName.COMPARE, pair, input_versions)

        def present(comparison, foreground):
            if foreground:
                self.window.status_now(f"Drawing the comparison of {labels[0]} and {labels[1]} …", workspace="register")
            panes.compare_view.show_result(comparison, *labels, pair=pair)
            self.sync_compare()  # current or not: the one judge
            if foreground:
                panes.show_centre(panes.compare_view)
            if foreground and self.window.placed_view.reads.worker is None:
                self.window.status(f"Compared {labels[0]} and {labels[1]}", workspace="register")

        def current():
            selected = self.compare_pair()
            return (panes.tabs.currentWidget() is panes.solutions_tab.page
                    and selected is not None and set(selected) == set(pair)
                    and queue.accepts(inputs, self.window.project_state.registration_versions))

        def done(comparison):
            if comparison is not None:
                panes.present_result(JobName.COMPARE, lambda foreground: present(comparison, foreground),
                                     current=current, reveal=reveal)

        def calculate(job):
            return solution_comparison.compare_solutions(root, params, *pair, cancelled=job.cancelled)

        queue.submit(
            JobName.COMPARE, calculate, done,
            options=JobOptions(
                inputs=inputs,
                reject_if_running=True,
                versions=self.window.project_state.registration_versions,
            ),
        )
