"""Connect the open project's saved inputs and solutions to its views."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QInputDialog, QDialog

from cloudet.data.presence import ProjectPresence
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.settings_draft import SettingsPatch, SettingsRefresh


class ProjectFiles:
    """Load project data and coordinate explicitly requested saves."""

    def __init__(self, window):
        self.window = window
        self.state = window.project_state
        self.presence = ProjectPresence()

    def open_project(self, project_dir) -> bool:
        """Read or recover the project before publishing the open document."""
        from cloudet.data.project_updates import InterruptedProjectUpdate
        from cloudet.register.results import recover_registration_on_open

        root = Path(project_dir)
        self.presence.open(root, self._warn_project_open)
        try:
            recover_registration_on_open(root, editable=not self.read_only)
        except InterruptedProjectUpdate as error:
            self.presence.read_only = True
            self.state.open(None)
            self.window.status(str(error))
            return False
        self.state.open(root)
        return True

    @property
    def read_only(self) -> bool:
        return self.presence.read_only

    def require_editable(self) -> None:
        if self.read_only:
            raise UserError("This project is open read-only.")

    def _warn_project_open(self, text):
        box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self.window)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    def refresh_from_disk(self, *, precheck: bool = True, saved_settings=None, **changes) -> None:
        """Refresh the shared scan catalog, settings and registration from the project."""
        from cloudet.data.store import load_settings
        from cloudet.data.scans import ScanSet

        from cloudet.data.position_migration import load_position_catalog

        scans = load_position_catalog(self.state.view.root)
        current = scans if scans is not None else ScanSet()
        settings = saved_settings
        if settings is None:
            settings = load_settings(self.state.view.root, warn=self.window.status)
        self.reload_registration(scans=current, settings=settings, **changes)
        if precheck and self.window.registration.precheck_stale():
            self.window.registration.precheck_after_reload()

    def reload_registration(self, **values) -> None:
        """Publish the registration in use and any related project changes."""
        from cloudet.data.registration_files import load_registration

        try:
            registration = load_registration(self.state.view.root)
        except (OSError, ValueError) as e:
            registration = None
            self.window.status(f"the registration cannot be read: {e}")
        doc = registration or {}
        import numpy as np

        transforms = {scan: np.asarray(matrix, float) for scan, matrix in (doc.get("transforms") or {}).items()}
        self.state.update(registration=registration, transforms=transforms, **values)

    def shown_doc(self) -> tuple[dict | None, str]:
        """The solution the summary and the table show, and what to call it: an adjustment made here and not
        saved, else the solution chosen in the Solutions tab, else the one in use."""
        from cloudet.register.loo import load_leave_one_out
        from cloudet.register.solution_store import solution_doc, solution_label, solution_names
        from cloudet.register.tables import with_exact

        if self.state.view.pending is not None:
            return self.state.view.pending[1], "adjusted, not saved"
        root, selected = self.state.view.root, self.state.view.solution
        if selected:
            try:
                document = solution_doc(root, selected)
                name = solution_label(selected, solution_names(root))
                return with_exact(document, load_leave_one_out(root, document)), f"solution {name}"
            except (OSError, ValueError) as error:
                self.window.status(f"solution {selected} cannot be shown ({error}): the one in use is shown")
                self.state.update(solution=None)
        document = self.state.view.registration
        return with_exact(document, load_leave_one_out(root, document)), f"solution {self.run_name()}"

    def select_solution(self, sid: str | None) -> None:
        """A solution chosen in the Solutions tab: the summary and the table show it ("" or None: the one in use)."""
        if self.state.view.pending is not None and sid is not None:
            self.window.status("an adjustment not saved is shown: Save solution… first, or Adjust again")
        self.state.update(solution=sid or None)

    def save_solution(self) -> None:
        """The adjustment made here saved as a solution: kept apart (not the one in use), its record with its
        inputs' versions; only its name is asked. Measure is unchanged."""
        self.require_editable()
        from cloudet.register.solution_store import keep_solution, solution_label, solution_names

        if self.state.view.pending is None:
            raise UserError("Adjust first: there is no adjustment to save")
        res, _doc, versions = self.state.view.pending
        dlg = QInputDialog(self.window)
        dlg.setWindowTitle("Save solution")
        dlg.setLabelText("Name of the solution (empty: its id):")
        if self.window.run_dialog(dlg) != QDialog.Accepted:
            return
        try:
            sol, name_failed = keep_solution(self.state.view.root, res, versions, name=dlg.textValue().strip())
        except (OSError, ValueError) as e:
            raise UserError(f"not saved: {e}") from e
        self.state.update(pending=None, solution=sol.id)
        self.window.register_panes.solutions_tab.refresh(select=sol.id)
        if name_failed:
            raise UserError(f"saved as solution {sol.id}, without a name: {name_failed} (double-click its name in the Solutions tab)")
        self.window.status(f"saved solution {solution_label(sol.id, solution_names(self.state.view.root))}; Measure unchanged "
                    "— the Measure column of the Solutions tab switches it")

    def save_settings_patch(self, baseline, patch, *, validate=None, warn=None):
        """Save one set of field edits without overwriting other settings."""
        from cloudet.data.settings import save_settings_changes

        after = patch.apply(baseline)
        if validate is not None:
            validate(after)
        return save_settings_changes(self.state.view.root, baseline, after,
                                     warn=self.window.status if warn is None else warn, sections=patch.sections)

    def publish_settings(self, saved, refresh=SettingsRefresh.VALUES):
        """Publish the settings with whichever related records the edit requires."""
        if refresh is SettingsRefresh.VALUES:
            self.state.update(settings=saved)
        elif refresh is SettingsRefresh.INPUTS:
            self.inputs_changed(saved_settings=saved)
        else:
            self.refresh_from_disk(precheck=False, saved_settings=saved)

    def set_registration_settings(self, changes: dict) -> None:
        """Save the next Adjust's edited fields, then run Pre-check."""
        self.require_editable()
        settings = self.state.view.settings
        patch = SettingsPatch({"registration": changes})
        if patch.apply(settings).registration == settings.registration:
            return
        saved = self.save_settings_patch(settings, patch)
        self.publish_settings(saved, SettingsRefresh.REGISTRATION)
        self.window.status("settings of the next Adjust saved (settings.json): "
                           + ", ".join(f"{name} {value}" for name, value in changes.items()) + "; Pre-check runs again")
        self.window.registration.precheck_after_reload()

    def run_name(self) -> str:
        """The name of the solution Measure uses (the top row)."""
        from cloudet.register.solution_store import IN_USE, solution_for_registration, solution_label, solution_names

        doc = self.state.view.registration
        if doc is None:
            return "none (not adjusted)"
        try:
            sid = solution_for_registration(self.state.view.root, doc)
            if sid not in (None, IN_USE):
                return solution_label(sid, solution_names(self.state.view.root))
        except (OSError, ValueError, KeyError):
            pass
        return f"adjustment of {str(doc.get('created', '?'))[:16]}"

    def inputs_changed(self, *, saved_settings=None) -> None:
        """Refresh the project view and notify readers that an input was saved."""
        self.refresh_from_disk(saved_settings=saved_settings, input_revision=self.state.view.input_revision + 1)
