"""Send registration calculations to the project's worker queue."""

from cloudet.gui.common.errors import UserError
from cloudet.mark.sticker_export import pending_export_message


class RegistrationCommands:
    """Run Pre-check, Adjust, Check and Compare for the displayed project."""

    def initialize_registration(self):
        """Initialize Register's current and earlier Pre-check and face samples."""
        self.precheck_result = None
        self.precheck_key = None
        self.precheck_before = None
        self._precheck_submitted = None
        self.face_cache = {}
        self.face_d_cache = {}

    def busy(self) -> bool:
        return any(k in self.job_queue.active for k in ("adjust", "check", "compare"))

    def _precheck_key(self):
        from dataclasses import asdict

        return (repr(sorted(asdict(self.settings.registration).items())),
                self.project_state.registration_versions())

    def precheck_stale(self) -> bool:
        return "precheck" in self.job_queue.active or self.precheck_result is None or self.precheck_key != self._precheck_key()

    def run_precheck(self) -> None:
        """Read the current settings and inputs before a manual Pre-check."""
        if self.project_root is None:
            return
        self.status_now("Pre-check: running …")
        self.refresh_from_disk(precheck=False)
        self.precheck_after_reload()

    def precheck_after_reload(self) -> None:
        """Prepare a check of the shared settings and input versions."""
        from cloudet.register.precheck import precheck

        root = self.project_root
        if root is None:
            return
        if message := pending_export_message(root):
            self.precheck_key = None
            self._precheck_submitted = None
            self.project_state.request("precheck", versions=("pending sticker export",))
            self.summary.set_blocker(message)
            self.status(message)
            return
        params, key = self.settings.registration, self._precheck_key()
        if "precheck" in self.job_queue.active and self._precheck_submitted == key:
            return
        self._precheck_submitted = key
        self.status_now("Pre-check: running …")
        self.summary.set_blocker()
        if self.precheck_result is not None:
            self.dockset.mark("precheck", "of the settings or inputs before, computing again", current=False)
        cache = self.face_cache
        self.job_queue.submit("precheck", lambda cancelled: precheck(root, params, face_cache=cache, cancelled=cancelled),
                       lambda result: self._prechecked(result, key),
                       inputs=self.project_state.request("precheck", versions=key), on_error=self._precheck_failed)

    def _precheck_failed(self, error):
        self.summary.set_blocker(f"Pre-check failed: {error}")
        if self.precheck_result is not None:
            self.dockset.mark("precheck", "of the settings or inputs before: Pre-check failed now", current=False)

    def _prechecked(self, result, key) -> None:
        if key != self._precheck_key():
            self.run_precheck()
            return
        if self.precheck_result is not None and key != self.precheck_key:
            self.precheck_before = self.precheck_result  # what the change column compares with
        self.precheck_result, self.precheck_key = result, key
        self.scans_tab.update_pose()
        self.status(result.summary(), 10000)
        self.summary.set_blocker("" if result.ok else result.reason)
        self.precheck_view.show_result(result, self.settings.registration)
        self.dockset.mark("precheck", "before adjusting")
        self.summary.fill()

    def show_precheck(self) -> None:
        """Pre-check pressed: its table in the middle (R4), computed again."""
        self.show_centre(self.precheck_view)
        if self.precheck_result is not None:
            self.precheck_view.show_result(self.precheck_result, self.settings.registration)
        self.run_precheck()

    def adjust(self) -> None:
        """The joint adjustment with the settings row's settings: the current computation as it is
        (:func:`adjust_project`, nothing saved here); the window stays usable while it runs."""
        self.require_editable()
        from cloudet.register.adjustment_job import adjustment_with_inputs

        if message := pending_export_message(self.project_root):
            raise UserError(message)
        self.status_now("Adjusting …")
        self.refresh_from_disk()
        if self.precheck_stale() or not self.precheck_result.ok:
            raise UserError("Pre-check first: " + ("the settings or the inputs changed since" if self.precheck_stale()
                                                   else self.precheck_result.reason))
        root, params = self.project_root, self.settings.registration
        key = self.precheck_key
        def done(result):
            if key != self._precheck_key():
                self.status("Adjustment inputs changed. Run Pre-check before Adjusting again.")
                return
            res, versions = result
            from datetime import datetime, timezone

            from cloudet.register.results import registration_doc

            doc = registration_doc(res)
            self.project_state.update(pending=(res, doc, versions))
            self.status(f"adjusted (not saved) · {len(res.adjustment.scans)} scans · "
                        f"{doc['used_observations']}".replace("'", ""))
            self.pending_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.summary.fill()
            self.table.fill()

        self.job_queue.submit("adjust", lambda _: adjustment_with_inputs(root, params), done,
                    inputs=self.project_state.request("adjust", versions=key), queue=False)

    def check_target(self):
        """What Check checks: the run shown (its id), or the registration in use (""); None for an adjustment not
        saved or none."""
        if self.pending is not None:
            return None
        if self.selected_solution:
            return self.selected_solution
        return "" if self.registration_doc is not None else None

    def check(self) -> None:
        """The exact leave-one-out diagnosis (each observation left out, adjusted again, VCE again) of the solution
        shown; the solution is unchanged; saved with its id (leave_one_out.json). Cancelled by closing."""
        self.require_editable()
        from cloudet.register.loo import leave_one_out

        name = self.check_target()
        if name is None:
            raise UserError("Check checks a saved solution: save the adjustment first (Save solution…)")
        self.status_now("Checking the solution …")
        self.refresh_from_disk()
        root, params = self.project_root, self.settings.registration
        key = self._precheck_key()

        def done(res):
            if res is None:
                self.status("check cancelled: nothing saved")
                return
            threshold = self.settings.rules.suspect_p
            n = sum(1 for k in ("photogrammetry", "observations", "edges") for t in res[k].values()
                    if t["p"] < threshold)
            from cloudet.register.loo import leave_one_out_path

            self.status(f"checked (each observation left out, adjusted again, VCE again): {n} with p < {threshold:g} · saved "
                        f"in {leave_one_out_path(root, name).name} with the solution's id; the solution unchanged")
            self.reload_registration()

        self.job_queue.submit("check", lambda cancelled: leave_one_out(root, params, cancelled=cancelled, name=name,
                                                             progress=lambda m, f: None), done,
                    inputs=self.project_state.request("check", (name,), key), queue=False)

    def compare_pair(self):
        """The two solutions Compare solutions compares: the two chosen in the Solutions tab, or the one chosen and
        the one Measure uses; None when there are not two."""
        from cloudet.register.solution_store import measure_solution

        if self.pending is not None:
            return None
        chosen = self.solutions_tab.chosen()
        if len(chosen) >= 2:
            return chosen[0], chosen[1]
        one = chosen[0] if chosen else self.selected_solution
        if one is None:
            return None
        used = measure_solution(self.project_root, self.solutions_tab.sols or None)
        if used is None or used == one:
            return None
        return used, one

    def can_compare(self) -> bool:
        return self.compare_pair() is not None

    def sync_compare(self) -> None:
        """Compare's dock: of the solutions chosen now, or said not to be (greyed)."""
        shown = getattr(self.compare_view, "pair", None)
        if shown is None:
            return
        labels = getattr(self.compare_view, "labels", ("?", "?"))
        now = self.compare_pair()
        self.dockset.mark("compare", f"{labels[0]} and {labels[1]}", current=now is not None and set(now) == set(shown))

    def compare(self) -> None:
        """Compare solutions… (R8) in the middle (a re-adjustment of each solution leaving something out: off the UI
        thread)."""
        from cloudet.register.solution_store import compare_solutions, solution_label, solution_names

        pair = self.compare_pair()
        if pair is None:
            raise UserError("choose two solutions in the Solutions tab (one: it is compared with the one in use)")
        names = solution_names(self.project_root)
        labels = tuple(solution_label(x, names) for x in pair)
        self.status_now(f"Comparing {labels[0]} and {labels[1]} …")
        self.refresh_from_disk(precheck=False)
        root, params = self.project_root, self.settings.registration
        key = self._precheck_key()

        def done(res):
            if self._precheck_key() != key:
                return
            self.status_now(f"Drawing the comparison of {labels[0]} and {labels[1]} …")
            self.compare_view.show_result(res, *labels)
            self.compare_view.pair = tuple(pair)
            self.sync_compare()  # current or not: the one judge
            self.show_centre(self.compare_view)
            if self.view3d.worker is None:
                self.status(f"Compared {labels[0]} and {labels[1]}")

        self.job_queue.submit("compare", lambda cancelled: compare_solutions(root, params, pair[0], pair[1],
                                                                   cancelled=cancelled), done,
                    inputs=self.project_state.request("compare", pair, key), queue=False)
