"""Connect the open project's saved inputs and solutions to its views."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QInputDialog, QDialog

from cloudet.gui.common.errors import UserError


class ProjectFiles:
    """Load project data and coordinate explicitly requested saves."""

    @property
    def project_root(self):
        return self.project_state.view.root

    @property
    def scans(self):
        return self.project_state.view.scans

    @property
    def settings(self):
        return self.project_state.view.settings

    @settings.setter
    def settings(self, value):
        self.project_state.update(settings=value)

    @property
    def transforms(self):
        return self.project_state.view.transforms

    @property
    def registration_doc(self):
        return self.project_state.view.registration

    @property
    def selected_solution(self):
        return self.project_state.view.solution

    @property
    def pending(self):
        return self.project_state.view.pending

    def open_project(self, project_dir) -> None:
        if self.name_rules_dialog is not None:
            self.name_rules_dialog.reject()
        self.project_state.open(Path(project_dir))
        from cloudet.data.project_updates import InterruptedProjectUpdate
        from cloudet.register.results import recover_registration_on_open

        self._project_presence.open(self.project_root, self._warn_project_open)
        try:
            recover_registration_on_open(self.project_root, editable=not self.read_only)
        except InterruptedProjectUpdate as error:
            self.project_state.open(None)
            self._project_presence.read_only = True
            self.ws_buttons["mark"].setEnabled(False)
            self.rules_action.setEnabled(False)
            self.status(str(error))
            return
        self.ws_buttons["mark"].setEnabled(not self.read_only)
        self.rules_action.setEnabled(not self.read_only)
        if self.workspace == "mark" and self.read_only:
            self.workspace = "register"
        self.setWindowTitle(f"cloudet (new window) - {self.project_root.name}")
        self.view3d.clear_project()
        self.set_workspace(self.workspace)
        self.on_tab()

    @property
    def read_only(self) -> bool:
        return self._project_presence.read_only

    def require_editable(self) -> None:
        if self.read_only:
            raise UserError("This project is open read-only.")

    def _warn_project_open(self, text):
        box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    def refresh_from_disk(self, *, precheck: bool = True) -> None:
        """scans.json, the settings and the registration in use read again: the old window may have changed
        them (both windows open one project). Called when a tab is shown and before each action that uses them;
        nothing of them is kept between actions otherwise."""
        from cloudet.data.store import load_settings
        from cloudet.data.scans import ScanSet

        from cloudet.data.position_migration import load_position_catalog

        scans = load_position_catalog(self.project_root)
        current = scans if scans is not None else ScanSet()
        settings = load_settings(self.project_root, warn=self.status)
        self.reload_registration(scans=current, settings=settings)
        if precheck and self.precheck_stale():
            if self._prepare_precheck():
                self._start_precheck()

    def reload_registration(self, **values) -> None:
        """The registration in use read again (after Adjust in either window, a change of the overlaps)."""
        from cloudet.data.registration_files import load_registration
        from cloudet.register.adjustment_inputs import reference_text

        try:
            registration = load_registration(self.project_root)
        except (OSError, ValueError) as e:
            registration = None
            self.status(f"the registration cannot be read: {e}")
        doc = registration or {}
        import numpy as np

        transforms = {scan: np.asarray(matrix, float) for scan, matrix in (doc.get("transforms") or {}).items()}
        self.project_state.update(registration=registration, transforms=transforms, **values)
        self.run_label.setText(f"Solution: <b>{self.run_name()}</b>")
        frame = reference_text(doc) if doc else "—"
        self.run_label.setToolTip(f"Measure uses this solution. Frame: {frame}. Choose another in the Solutions tab.")
        self.frame_label.setText("frame: the scan's own (as exported)" if self.workspace == "mark" else
                                 f"  frame: {reference_text(doc) if doc else '—'}")
        self.summary.fill()
        self.table.fill()

    def shown_doc(self) -> tuple[dict | None, str]:
        """The solution the summary and the table show, and what to call it: an adjustment made here and not
        saved, else the solution chosen in the Solutions tab, else the one in use."""
        from cloudet.register.solution_store import solution_doc, solution_label, solution_names

        if self.pending is not None:
            return self.pending[1], "adjusted, not saved"
        if self.selected_solution:
            try:
                return (solution_doc(self.project_root, self.selected_solution),
                        f"solution {solution_label(self.selected_solution, solution_names(self.project_root))}")
            except (OSError, ValueError) as e:
                self.status(f"solution {self.selected_solution} cannot be shown ({e}): the one in use is shown")
                self.project_state.update(solution=None)
        return self.registration_doc, f"solution {self.run_name()}"

    def select_solution(self, sid: str | None) -> None:
        """A solution chosen in the Solutions tab: the summary and the table show it ("" or None: the one in use)."""
        if self.pending is not None and sid is not None:
            self.status("an adjustment not saved is shown: Save solution… first, or Adjust again")
        self.project_state.update(solution=sid or None)
        self.summary.fill()
        self.table.fill()

    def save_solution(self) -> None:
        """The adjustment made here saved as a solution: kept apart (not the one in use), its record with its
        inputs' versions; only its name is asked. Measure is unchanged."""
        self.require_editable()
        from cloudet.register.solution_store import keep_solution, solution_label, solution_names

        if self.pending is None:
            raise UserError("Adjust first: there is no adjustment to save")
        res, _doc, versions = self.pending
        dlg = QInputDialog(self)
        dlg.setWindowTitle("Save solution")
        dlg.setLabelText("Name of the solution (empty: its id):")
        if self.run_dialog(dlg) != QDialog.Accepted:
            return
        try:
            sol, name_failed = keep_solution(self.project_root, res, versions, name=dlg.textValue().strip())
        except (OSError, ValueError) as e:
            raise UserError(f"not saved: {e}") from e
        self.project_state.update(pending=None, solution=sol.id)
        self.solutions_tab.refresh(select=sol.id)
        self.summary.fill()
        self.table.fill()
        if name_failed:
            raise UserError(f"saved as solution {sol.id}, without a name: {name_failed} (double-click its name in the Solutions tab)")
        self.status(f"saved solution {solution_label(sol.id, solution_names(self.project_root))}; Measure unchanged "
                    "— the Measure column of the Solutions tab switches it")

    def set_registration_settings(self, changes: dict) -> None:
        """The settings row changed: only the fields it changed (``changes``) are put on settings.json as it is
        now (read again just before: the old window may have changed others, which are kept), then the
        Pre-check runs again."""
        self.require_editable()
        from dataclasses import replace

        from cloudet.data.store import save_settings_changes, with_registration_changes

        settings = self.settings
        params = with_registration_changes(settings.registration, changes)
        if params == settings.registration:
            return
        save_settings_changes(self.project_root, settings, replace(settings, registration=params), warn=self.status)
        self.refresh_from_disk()
        self.status("settings of the next Adjust saved (settings.json): "
                    + ", ".join(f"{k} {v}" for k, v in changes.items()) + "; Pre-check runs again")
        self.run_precheck()

    def run_name(self) -> str:
        """The name of the solution Measure uses (the top row)."""
        from cloudet.register.solution_store import IN_USE, measure_solution, solution_label, solution_names

        doc = self.registration_doc
        if doc is None:
            return "none (not adjusted)"
        try:
            sid = measure_solution(self.project_root)
            if sid not in (None, IN_USE):
                return solution_label(sid, solution_names(self.project_root))
        except (OSError, ValueError, KeyError):
            pass
        return f"adjustment of {str(doc.get('created', '?'))[:16]}"

    def inputs_changed(self) -> None:
        """An input saved (the cones, the photogrammetry, the objects, the matches): everything that shows it is
        read again."""
        self.refresh_from_disk()
        if self.tabs.currentWidget() is self.objects_tab.page:
            self.objects_tab.refresh()
        elif self.tabs.currentWidget() is self.scans_tab.page:
            self.scans_tab.refresh()
        if self.tabs.currentWidget() is not self.objects_tab.page:
            self.refresh_name_rules()
