"""Hold a project's Undo and Redo commands only while its window is open."""

from concurrent.futures import Future
from dataclasses import dataclass, replace
from functools import partial
from contextlib import nullcontext

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeySequence, QUndoCommand, QUndoStack

from cloudet.data.files import InterruptedProjectUpdate, project_writer
from cloudet.data.project_updates import ProjectEdit, capture_project_edit
from cloudet.gui.common.work_sequence import CancellableStep


class _EditCommand(QUndoCommand):
    """Ask the project to restore one side of a completed edit."""

    def __init__(self, label, reverse, revisions=()):
        super().__init__(label)
        self.reverse = reverse
        self.revisions = revisions
        self.recorded = False

    def undo(self):
        if self.reverse is not None:
            self.reverse(True)

    def redo(self):
        if self.recorded and self.reverse is not None:
            self.reverse(False)
        self.recorded = True


@dataclass(frozen=True)
class UndoProject:
    """Connect the window's commands to editable records and their views."""

    open_versions: object
    describe: object
    refresh: object
    exclusions: object
    mark: object


@dataclass(frozen=True)
class _EditingSteps:
    steps: object
    label: str | None


class WindowUndo(QObject):
    """Use Qt's command stack with the same guarded project edits as the window."""

    refused = Signal(str)
    published = Signal(object)

    def __init__(self, window, project):
        super().__init__(window)
        self.window = window
        self.project = project
        self.versions = None
        self.root = None
        self.stack = QUndoStack(window)
        self.restoring = False
        self.active_collection = None
        menu = window.menuBar().addMenu("Edit")
        self.action = self.stack.createUndoAction(menu, "Undo")
        self.redo_action = self.stack.createRedoAction(menu, "Redo")
        self.action.setShortcut(QKeySequence.Undo)
        self.redo_action.setShortcut(QKeySequence.Redo)
        menu.addActions((self.action, self.redo_action))
        window.project_state.subscribe(self._project_changed)
        self.refused.connect(self._discard_commands, Qt.QueuedConnection)
        self.published.connect(self._adopt_confirmed_edit, Qt.QueuedConnection)

    def release_commands(self):
        """Drop temporary commands before the project releases its writers."""
        self.root = None
        self._reset()

    def _project_changed(self, changed):
        if "project" in changed:
            root = self.window.project_state.view.root
            self.root = None if root is None else root.resolve()
            self._reset()

    def _reset(self):
        self.stack.clear()
        self.versions = None if self.root is None else self.project.open_versions(self.root)

    def _observe(self):
        return nullcontext() if self.versions is None else self.versions.observe()

    def _check_externals(self, *, include_related=False):
        if self.versions is not None:
            try:
                self.versions.require_unchanged_records(include_related=include_related)
            except InterruptedProjectUpdate as error:
                self._discard_commands(str(error))

    def perform(self, run):
        """Collect records committed by one synchronous window command."""
        root = self.root
        if root is None or self.restoring or self.active_collection is not None:
            return run()
        self._check_externals()
        before = self.project.mark.before() if self.window.workspace == "mark" else None
        with self._observe(), capture_project_edit(root, excluded=self.project.exclusions(root)) as edit:
            self.active_collection = edit
            try:
                result = run()
            finally:
                self.active_collection = None
                self._adopt_confirmed_edit(edit)
                self.project.mark.record_plane_edit(before)
        return result

    def run_job(self, root, calculate, job):
        """Register finished writes even when the requesting page has changed."""
        with self._observe(), capture_project_edit(root, excluded=self.project.exclusions(root)) as edit:
            try:
                return calculate(job)
            finally:
                if edit.changed_paths:
                    self.published.emit(edit)

    def start_edit_work(self, name, steps, *, workspace, label=None):
        """Run an editing job and collect its publications as one command."""
        self.window.run_steps(name, _EditingSteps(steps, label), workspace=workspace)

    def steps(self, request):
        """Observe the workflow's publications and record its explicit edit, if any."""
        editing = isinstance(request, _EditingSteps)
        edit = ProjectEdit(self.root) if editing and self.root is not None else None
        steps = request.steps if editing else request
        try:
            yield from self._collect_work(steps, edit)
        finally:
            steps.close()
            if edit is not None:
                self._adopt_confirmed_edit(edit, request.label)

    def mark_steps(self, steps, *, title=None):
        """Group all in-memory plane edits of a single Mark operation."""
        before = self.project.mark.before()
        try:
            yield from steps
        finally:
            self.project.mark.record_plane_edit(before, title=title)

    def record_memory(self, label, reverse, revisions):
        """Record one confirmed change of Mark's editable model."""
        if not self.restoring:
            self.stack.push(_EditCommand(label, partial(self._restore_memory, label, reverse), revisions))

    def discard_mark_edits(self):
        """Restore the saved planes without losing earlier independent commands."""
        with project_writer(self.root):
            self._check_externals(include_related=True)
            discarded = self.project.mark.discard_edits()
            commands = tuple(self.stack.command(index) for index in range(self.stack.count()))
            cursor = self.stack.index()
            applied = [command for command in reversed(commands[:cursor]) if discarded.keeps(command.revisions, applied=True)]
            future = [command for command in commands[cursor:] if discarded.keeps(command.revisions, applied=False)]
            if len(applied) + len(future) != len(commands):
                self._install_surviving_commands((*reversed(applied), *future), len(applied))

    def _install_surviving_commands(self, commands, cursor):
        # QUndoStack has no middle removal. Restore its cursor before reconnecting edit callbacks.
        entries = [(_EditCommand(command.text(), None, command.revisions), command.reverse) for command in commands]
        self.stack.clear()
        for command, _ in entries:
            self.stack.push(command)
        self.stack.setIndex(cursor)
        for command, reverse in entries:
            command.reverse = reverse

    def _restore_memory(self, title, reverse, undo):
        if self.window.closed or self.window.job_queue.sequence.busy:
            return
        workspace = self.window.workspace
        self.restoring = True
        try:
            self.window.files.require_writable()
            with project_writer(self.root), self._observe():
                self.versions.require_unchanged_records()
                reverse(undo=undo)
        except (OSError, ValueError) as error:
            self.refused.emit(f"Could not restore {title}: {error}")
        else:
            self.window.status(f"{'Undid' if undo else 'Redid'} {title}.", workspace=workspace)
        finally:
            self.restoring = False

    def _discard_commands(self, message):
        self._reset()
        self.window.status(message, workspace=self.window.workspace)

    def _collect_work(self, steps, edit):
        pending = self._run_edit_part(edit, next, steps, None)
        while pending is not None:
            if isinstance(pending, Future):
                task = pending
            elif isinstance(pending, CancellableStep):
                task = replace(pending, calculate=partial(self._run_edit_part, edit, pending.calculate))
            else:
                task = partial(self._run_edit_part, edit, pending)
            try:
                result = yield task
            except Exception as error:
                try:
                    pending = self._run_edit_part(edit, steps.throw, error)
                except StopIteration:
                    return
            else:
                pending = self._run_edit_part(edit, self._resume_with, steps, result)

    @staticmethod
    def _resume_with(steps, result):
        try:
            return steps.send(result)
        except StopIteration:
            return None

    def _run_edit_part(self, edit, run, *args):
        with self._observe():
            if edit is None:
                return run(*args)
            with capture_project_edit(edit.root, excluded=self.project.exclusions(edit.root)) as written:
                try:
                    return run(*args)
                finally:
                    edit.include_publication(written)

    def _adopt_confirmed_edit(self, edit, label=None):
        if not edit.changed_paths or self.root != edit.root or self.restoring:
            return
        title = label or self.project.describe(edit)
        if title is not None:
            self.stack.push(_EditCommand(title, partial(self._restore_disk_edit, title, edit)))

    def _restore_disk_edit(self, title, edit, undo):
        window = self.window
        if window.closed or window.files.read_only or window.job_queue.sequence.busy:
            return
        if self.root != edit.root:
            return
        workspace = window.workspace
        if workspace == "measure" and window.measure_page is not None:
            window.measure_page.timeline.show_current_state(reload=False)
        self.restoring = True
        message = f"{'Undoing' if undo else 'Redoing'} {title} …"
        window.status_now(message, workspace=workspace)
        window.run_steps(message, self._restore_steps(edit, undo, title, workspace), workspace=workspace)

    def _restore_steps(self, edit, undo, title, workspace):
        try:
            paths = yield partial(edit.restore_records, undo=undo, versions=self.versions)
            notice = yield from self.project.refresh(paths, edit, undo)
        except (OSError, ValueError) as error:
            self._discard_commands(f"Could not restore {title}: {error}")
        else:
            self.window.status(notice or f"{'Undid' if undo else 'Redid'} {title}.", workspace=workspace)
        finally:
            self.restoring = False
