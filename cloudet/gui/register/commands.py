"""Send registration calculations to the project's worker queue."""

from cloudet.gui.common.jobs import JobName
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.gui.common.errors import UserError
from cloudet.gui.project_state import PendingAdjustment
from cloudet.mark.sticker_export import pending_export_message


class RegistrationCommands:
    """Run Adjust, Check and Compare for the displayed project."""

    def __init__(self, window):
        self.window = window

    def busy(self) -> bool:
        return any(k in self.window.job_queue.active for k in (JobName.ADJUST, JobName.CHECK, JobName.COMPARE))

    def adjust(self) -> None:
        """Compute an adjustment in the background and display the unsaved result."""
        self.window.files.require_editable()
        from cloudet.register.adjustment_inputs import adjusted_kinds_text
        from cloudet.register.results import adjustment_with_inputs

        if message := pending_export_message(self.window.project_state.view.root):
            raise UserError(message)
        self.window.status_now("Adjusting …")
        self.window.files.refresh_from_disk()
        precheck = self.window.register_panes.precheck
        if precheck.stale() or not precheck.result.ok:
            raise UserError("Pre-check first: " + ("the settings or the inputs changed since" if precheck.stale()
                                                   else precheck.result.reason))
        root, params = self.window.project_state.view.root, self.window.project_state.view.settings.registration
        key = precheck.versions
        def done(result):
            res, versions = result
            from cloudet.register.results import registration_doc

            doc = registration_doc(res)
            self.window.project_state.update(pending=PendingAdjustment(res, doc, versions))
            kinds = adjusted_kinds_text(res.adjustment)
            self.window.status(f"Adjusted (not saved) · {len(res.adjustment.scans)} scans · {kinds}")

        self.window.job_queue.submit(JobName.ADJUST, lambda _: adjustment_with_inputs(root, params), done,
                    inputs=self.window.project_state.request(JobName.ADJUST, versions=key), reject_if_running=True, versions=self.window.register_panes.precheck.current_versions,
                    on_outdated=lambda: self.window.status("Adjustment inputs changed. Run Pre-check before Adjusting again."))

    def check_target(self):
        """Return the displayed saved solution, or None if there is none to check."""
        if self.window.project_state.view.pending is not None:
            return None
        if self.window.project_state.view.solution:
            return self.window.project_state.view.solution
        return ACTIVE_SOLUTION if self.window.project_state.view.registration is not None else None

    def check(self) -> None:
        """The exact leave-one-out diagnosis (each observation left out, adjusted again, VCE again) of the solution
        shown; the solution is unchanged; saved with its ID. Cancelled by closing."""
        self.window.files.require_editable()
        from cloudet.register.loo import leave_one_out

        name = self.check_target()
        if name is None:
            raise UserError("Check checks a saved solution: save the adjustment first (Save solution…)")
        self.window.status_now("Checking the solution …")
        self.window.files.refresh_from_disk()
        root, params = self.window.project_state.view.root, self.window.project_state.view.settings.registration
        key = self.window.register_panes.precheck.current_versions()

        def done(res):
            if res is None:
                self.window.status("check cancelled: nothing saved")
                return
            threshold = self.window.project_state.view.settings.rules.suspect_p
            n = sum(1 for k in ("photogrammetry", "observations", "edges") for t in res[k].values()
                    if t["p"] < threshold)
            from cloudet.data.checks import leave_one_out_path

            self.window.status(f"checked (each observation left out, adjusted again, VCE again): {n} with p < {threshold:g} · saved "
                        f"in {leave_one_out_path(root, res['adjustment_id']).name} with the solution's id; the solution unchanged")
            self.window.files.reload_registration()

        self.window.job_queue.submit(JobName.CHECK, lambda cancelled: leave_one_out(root, params, cancelled=cancelled, name=name,
                                                             progress=lambda m, f: None), done,
                    inputs=self.window.project_state.request(JobName.CHECK, (name,), key), reject_if_running=True)

    def compare_pair(self):
        """Return two selected solutions or the selection paired with the active solution."""
        from cloudet.register.solution_store import measure_solution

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
        return self.compare_pair() is not None

    def sync_compare(self) -> None:
        """Compare's dock: of the solutions chosen now, or said not to be (greyed)."""
        view = self.window.register_panes.compare_view
        if view.pair is None or view.labels is None:
            return
        shown, labels = view.pair, view.labels
        now = self.compare_pair()
        self.window.dockset.mark("compare", f"{labels[0]} and {labels[1]}", current=now is not None and set(now) == set(shown))

    def compare(self) -> None:
        """Compare two solutions in the background (including any requested re-adjustments off the UI
        thread)."""
        from cloudet.register.solution_comparison import compare_solutions
        from cloudet.register.solution_store import solution_label, solution_names

        pair = self.compare_pair()
        if pair is None:
            raise UserError("choose two solutions in the Solutions tab (one: it is compared with the one in use)")
        names = solution_names(self.window.project_state.view.root)
        labels = tuple(solution_label(x, names) for x in pair)
        self.window.status_now(f"Comparing {labels[0]} and {labels[1]} …")
        self.window.files.refresh_from_disk(precheck=False)
        root, params = self.window.project_state.view.root, self.window.project_state.view.settings.registration
        key = self.window.register_panes.precheck.current_versions()

        def done(res):
            self.window.status_now(f"Drawing the comparison of {labels[0]} and {labels[1]} …")
            self.window.register_panes.compare_view.show_result(res, *labels, pair=pair)
            self.sync_compare()  # current or not: the one judge
            self.window.register_panes.show_centre(self.window.register_panes.compare_view)
            if self.window.placed_view.reads.worker is None:
                self.window.status(f"Compared {labels[0]} and {labels[1]}")

        self.window.job_queue.submit(JobName.COMPARE, lambda cancelled: compare_solutions(root, params, pair[0], pair[1],
                                                                   cancelled=cancelled), done,
                    inputs=self.window.project_state.request(JobName.COMPARE, pair, key), reject_if_running=True, versions=self.window.register_panes.precheck.current_versions)
