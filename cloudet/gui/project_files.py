"""Connect the open project's saved inputs and solutions to its views."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

from pathlib import Path
from zipfile import BadZipFile

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QMessageBox, QInputDialog, QDialog

from cloudet.data.mark_planes.availability import require_mark_planes
from cloudet.data.registration_files import ACTIVE_SOLUTION, covariance_path, transforms_path
from cloudet.data.files import InterruptedProjectUpdate, project_reader, project_writer, track_publications
from cloudet.data.mark_planes.catalogue import saved_mark_planes
from cloudet.data.pose_files import with_centre_sigmas
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.references import load_references
from cloudet.data.scans import ScanSet, load_scans, scans_path
from cloudet.data.settings import load_settings
from cloudet.data.solutions import load_solutions
from cloudet.register.loo import load_leave_one_out
from cloudet.register.overlaps import read_index
from cloudet.register.results import recover_registration_on_open
from cloudet.register.solution_commands import keep_solution
from cloudet.data.solution_catalogue import solution_doc, solution_for_registration, solution_label, solution_names
from cloudet.register.tables import with_exact
from cloudet.data.presence import ProjectPresence
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.settings_form import SettingsPatch, SettingsRefresh
from cloudet.gui.project_catalogue import catalogue_records_written, read_open_catalogue, read_project_catalogue
from cloudet.gui.project_state import ReadProblem
from cloudet.gui.registration_read import covariance_for_retry, read_registration_covariance, read_registration_view


@dataclass(frozen=True)
class DisplayedSolution:
    """The solution and uncertainty status read for one display update."""

    document: dict | None
    label: str
    centre_problem: Exception | None = None


def _displayed_saved_solution(root, document, label, covariance):
    if covariance is not None:
        document = with_centre_sigmas(document, covariance.sigmas or {})
    return DisplayedSolution(
        with_exact(document, load_leave_one_out(root, document)), label,
        covariance.error if covariance is not None else None,
    )


class ProjectFiles(QObject):
    """Load project data and coordinate explicitly requested saves."""

    precheck_requested = Signal(bool)
    solution_saved = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.state = window.project_state
        self.presence = ProjectPresence()
        self._display_records = {}
        self._covariance = None
        self._selected_covariance = None

    def open_project(self, project_dir) -> bool:
        """Read or recover the project before publishing the open document."""

        root = Path(project_dir)
        self._display_records.clear()
        self._covariance = self._selected_covariance = None
        self.presence.open(root, self._warn_project_open)
        try:
            recover_registration_on_open(root, editable=not self.read_only)
        except (InterruptedProjectUpdate, OSError, ValueError, KeyError, TypeError) as error:
            self.presence.close()
            self.state.open(None)
            self.window.status(f"Could not recover the project records: {error}", workspace="register")
            return False
        try:
            with project_reader(root):
                scans = load_scans(root)
                require_mark_planes(root)
                self.state.open(root)
                self.refresh_from_disk(precheck=False, opening_scans=ScanSet() if scans is None else scans)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
            self.presence.close()
            self.state.open(None)
            self.window.status(f"Could not open project: {error}", workspace="register", details=str(error))
            return False
        self._check_saved_solutions(root)
        if not self.read_only and not self.read_problem() and scans_path(root).is_file():
            self.read_and_track_problem("Operation history", partial(read_operation_history, root), keep_last=False)
        return True

    def read_and_track_problem(self, record, load, *, default=None, blocks_adjust=True, keep_last=True):
        """Register or clear the read problem, optionally retaining the last readable value."""
        try:
            value = load()
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
            self.note_read_problem(record, error, blocks_adjust=blocks_adjust)
            return self._display_records.get(record, default) if keep_last else default
        if keep_last:
            self._display_records[record] = value
        self.note_read_problem(record, None)
        return value

    def _check_saved_solutions(self, root):

        rows = self.read_and_track_problem("Solutions", lambda: load_solutions(root), default=(), keep_last=False)
        for solution in rows:
            self.read_solution(solution.id, solutions=rows)

    def read_solution(self, identity, *, solutions=None):
        """Read a saved solution without substituting older data for a broken record."""

        root = self.state.view.root
        name = transforms_path(root, identity).name
        return self.read_and_track_problem(name, lambda: solution_doc(root, identity, solutions=solutions),
                                  blocks_adjust=not identity, keep_last=False)

    def note_read_problem(self, record, error, *, blocks_adjust=True) -> None:
        """Keep each consumer's read failure until that consumer can read it again."""
        previous = self.state.view.read_problems
        problems = dict(previous)
        if error is None:
            problems.pop(record, None)
        else:
            name, reason = _record_problem(record, error)
            problems[record] = ReadProblem(name, reason, str(error), blocks_adjust)
        if problems != previous:
            self.state.update(read_problems=problems)

    def object_read_problem(self):
        """Explain why the saved object catalogue could not be adopted."""
        problem = self.state.view.read_problems.get("Objects")
        return problem.original if problem is not None else ""

    def marker_read_problem(self):
        """Explain why the saved marker table could not be adopted."""
        problem = self.state.view.read_problems.get("markers.json")
        return problem.original if problem is not None else None

    def read_problem(self) -> str:
        """Summarize unreadable inputs that must be repaired before Adjust."""
        return "; ".join(f"{name}: {reason}" for name, reason in {
            problem.record: problem.detail for problem in self.state.view.read_problems.values() if problem.blocks_adjust
        }.items())

    @property
    def read_only(self) -> bool:
        """Tell whether this window opened the project without write access."""
        return self.presence.read_only

    def require_writable(self) -> None:
        """Refuse changes when another window owns project writes."""
        if self.state.view.root is None:
            raise UserError("Open a project before editing.")
        if self.read_only:
            raise UserError("This project is open read-only.")

    def require_editable(self) -> None:
        """Require the current state for ordinary project changes."""
        self.require_writable()
        page = self.window.measure_page
        if self.window.workspace == "measure" and page is not None and page.timeline.historical:
            raise UserError("Select the latest Timeline row before editing the project.")

    def _warn_project_open(self, text):
        box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self.window)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    def refresh_from_disk(self, *, precheck: bool = True, saved_settings=None, opening_scans=None,
                          retry_covariance=False, **changes) -> None:
        """Refresh the shared scan catalog, settings and registration from the project."""

        root = self.state.view.root
        if opening_scans is not None:
            current = opening_scans
            self._display_records["scans.json"] = current
            changes["catalogue"] = read_open_catalogue(root, current, self.read_and_track_problem, self.note_read_problem)
        else:
            scans = self.read_and_track_problem("scans.json", lambda: load_scans(root))
            current = ScanSet() if scans is None else scans
            self.read_and_track_problem("references.json", lambda: load_references(root))
        settings = self.read_and_track_problem(
            "settings.json", lambda: saved_settings or load_settings(root, warn=partial(self.window.status, workspace="register")),
            default=self.state.view.settings,
        )
        self.read_and_track_problem("Overlaps index", lambda: read_index(Path(root), strict=True))
        self.reload_registration(scans=current, settings=settings, retry_covariance=retry_covariance, **changes)
        if precheck:
            self.precheck_requested.emit(False)

    def adopt_mark_planes(self, scans=None):
        """Replace only the saved plane references of scans written by Mark."""
        view = self.state.view
        with project_reader(view.root):
            planes = saved_mark_planes(view.root, view.scans, only=scans)
        if scans is not None:
            planes = (*[plane for plane in view.catalogue.mark_planes if plane.scan not in scans], *planes)
        catalogue = replace(view.catalogue, mark_planes=planes)
        self.state.publish_catalogue(catalogue)

    def prepare_registration_read(self, *, scans=None, retry_covariance=False):
        """Capture the inputs for reading the active pose on the record queue."""
        view = self.state.view
        previous = covariance_for_retry(self._covariance) if retry_covariance else self._covariance
        return partial(read_registration_view, view.root, view.scans if scans is None else scans, previous)

    def publish_registration(self, result, **values):
        """Adopt a validated registration, keeping the last pose on a failed read."""
        view = self.state.view
        self.note_read_problem("transforms.json", result.error)
        if result.error is not None:
            self.state.update(**values)
            return
        error = None if result.covariance is None else result.covariance.error
        self.note_read_problem(covariance_path(view.root).name, error, blocks_adjust=False)
        previous = view.adjustment_id if result.identity != view.adjustment_id else view.previous_adjustment_id
        self._covariance = result.covariance
        self.state.update(registration=result.document, transforms=result.transforms, adjustment_id=result.identity,
                          previous_adjustment_id=previous, **values)

    def reload_registration(self, *, retry_covariance=False, **values) -> None:
        """Publish the registration in use and any related project changes."""
        read = self.prepare_registration_read(scans=values.get("scans"), retry_covariance=retry_covariance)
        result = read()
        view = self.state.view
        if retry_covariance and view.solution and view.pending is None:
            self._selected_covariance = covariance_for_retry(self._selected_covariance)
            # Refresh the selected solution even when the active pose cannot be read.
            values["solution"] = view.solution
        self.publish_registration(result, **values)

    def read_displayed_solution(self) -> DisplayedSolution:
        """Read the pending, selected, or active solution, clearing an unreadable selection."""
        view = self.state.view
        if view.pending is not None:
            return DisplayedSolution(view.pending.document, "adjusted, not saved")
        root, selected = view.root, view.solution
        if selected:
            try:
                with project_reader(root):
                    document = solution_doc(root, selected)
                    covariance = read_registration_covariance(
                        root, document, self._selected_covariance, name=selected,
                    )
                    self._selected_covariance = covariance
                    name = solution_label(selected, solution_names(root))
                    return _displayed_saved_solution(root, document, f"solution {name}", covariance)
            except (OSError, ValueError) as error:
                self.window.status(f"solution {selected} cannot be shown ({error}): the one in use is shown", workspace="register")
                self.state.update(solution=None)
        return _displayed_saved_solution(
            root, self.state.view.registration, f"solution {self.active_solution_name()}", self._covariance,
        )

    def select_solution(self, sid: str | None, *, retry_covariance=False) -> None:
        """A solution chosen in the Solutions tab: the summary and the table show it ("" or None: the one in use)."""
        if self.state.view.pending is not None and sid is not None:
            self.window.status("an adjustment not saved is shown: Save solution… first, or Adjust again", workspace="register")
        elif sid and retry_covariance:
            self._selected_covariance = covariance_for_retry(self._selected_covariance)
        self.state.update(solution=sid or None)

    def save_solution(self) -> None:
        """Save the pending adjustment under a new solution name.

        Keep the solution Measure currently uses.
        """
        self.require_editable()

        pending = self.state.view.pending
        if pending is None:
            raise UserError("Adjust first: there is no adjustment to save")
        dlg = QInputDialog(self.window)
        dlg.setWindowTitle("Save solution")
        dlg.setLabelText("Name of the solution (empty: its id):")
        if self.window.dialogs.run(dlg) != QDialog.Accepted:
            return
        try:
            sol, name_failed = keep_solution(self.state.view.root, pending.result, pending.versions, name=dlg.textValue().strip())
        except (OSError, ValueError) as e:
            raise UserError(f"not saved: {e}") from e
        self.state.update(pending=None, solution=sol.id)
        self.solution_saved.emit(sol.id)
        if name_failed:
            raise UserError(f"saved as solution {sol.id}, without a name: {name_failed} (double-click its name in the Solutions tab)")
        self.window.status(f"saved solution {solution_label(sol.id, solution_names(self.state.view.root))}; Measure unchanged "
                    "— the Measure column of the Solutions tab switches it", workspace="register")

    def save_settings_patch(self, baseline, patch, *, validate=None, warn=None):
        """Save one set of field edits without overwriting other settings."""

        after = patch.apply(baseline)
        if validate is not None:
            validate(after)
        workspace = self.window.workspace
        return save_settings_changes(self.state.view.root, baseline, after,
                                     warn=partial(self.window.status, workspace=workspace) if warn is None else warn,
                                     sections=patch.sections, workspace=workspace)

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
        self.window.status("Settings for the next Adjust saved. Pre-check runs again.", workspace="register")
        self.precheck_requested.emit(True)

    def active_solution_name(self) -> str:
        """The name of the solution Measure uses (the top row)."""

        doc = self.state.view.registration
        if doc is None:
            return "none (not adjusted)"
        try:
            sid = solution_for_registration(self.state.view.root, doc)
            if sid not in (None, ACTIVE_SOLUTION):
                return solution_label(sid, solution_names(self.state.view.root))
        except (OSError, ValueError, KeyError):
            pass
        return f"adjustment of {str(doc.get('created', '?'))[:16]}"

    def inputs_changed(self, *, saved_settings=None, precheck=True, records=()) -> None:
        """Refresh the project view and notify readers that an input was saved."""
        view = self.state.view
        catalogue = read_project_catalogue(view.root, self.read_and_track_problem, view.catalogue, records) if records else view.catalogue
        self.refresh_from_disk(precheck=precheck, saved_settings=saved_settings, catalogue=catalogue,
                               input_revision=view.input_revision + 1)
        pending = self.state.view.pending
        if pending is not None:
            changed = self.state.registration_versions()[1] != pending.record_versions
            if changed != pending.inputs_changed:
                self.state.update(pending=replace(pending, inputs_changed=changed))

    def edit_inputs(self, edit):
        """Adopt the records and versions written by one registration input edit."""
        self.require_editable()
        view = self.state.view
        written = set()
        with project_writer(view.root):
            with track_publications(lambda _source, target: written.add(target.resolve())):
                result = edit()
            records = catalogue_records_written(view.root, written)
            catalogue = read_project_catalogue(view.root, self.read_and_track_problem, view.catalogue, records)
        if written:
            self.refresh_from_disk(catalogue=catalogue, input_revision=view.input_revision + 1)
        return result



def _record_problem(record, error):
    """Use a file's name once even when two panels read it."""
    reason = str(error)
    filename = getattr(error, "filename", None)
    name = Path(filename).name if filename else record
    while True:
        prefix, colon, message = reason.partition(":")
        if not colon or not prefix.strip().endswith((".json", ".npz", ".npy")):
            return name, reason
        name = Path(prefix.strip()).name
        reason = message.strip()
