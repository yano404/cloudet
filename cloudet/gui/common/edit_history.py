"""Expose project edits through one chronological Undo history."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from PySide6.QtGui import QKeySequence

from cloudet.data.files import project_reader
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.register_inputs import register_input_notice, register_input_undo_problem
from cloudet.gui.common.work_sequence import CancellableStep


class UndoMode(Enum):
    """Run an undo on the window thread or in background work."""

    IMMEDIATE = auto()
    BACKGROUND = auto()
    CANCELLABLE = auto()


@dataclass(frozen=True, eq=False)
class UndoRecord:
    """Reverse an edit within its project and update the view after restoration."""

    label: str
    root: Path
    apply: Callable
    after_restore: Callable | None = None
    mode: UndoMode = UndoMode.IMMEDIATE
    unavailable_reason: Callable[[], str | None] | None = None

    def problem(self) -> str | None:
        """Explain why the saved target can no longer be restored."""
        return self.unavailable_reason() if self.unavailable_reason is not None else None


@dataclass(frozen=True)
class SavedUndoAction:
    """The Undo entry and optional input check for one class of saved actions."""

    accepts: Callable
    entry: Callable
    check: Callable | None = None


class EditHistory:
    """Store undo commands for the project currently open in this window."""

    def __init__(self, window, saved_actions, before_restore):
        self.window = window
        self.saved_actions = saved_actions
        self.before_restore = before_restore
        self.entries: list[UndoRecord] = []
        self._entry_heads = {}
        menu = window.menuBar().addMenu("Edit")
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(self.refresh_undo)
        self.action = menu.addAction("Undo", lambda: window.guard(self.undo, workspace=window.workspace))
        self.action.setShortcut(QKeySequence.Undo)
        self.action.setEnabled(False)
        window.project_state.subscribe(self._project_changed)

    def record_mark(self, edit: UndoRecord) -> None:
        """Keep an in-memory Mark edit at its place among the saved actions."""
        self.entries.append(edit)
        operations = self._saved_history(edit.root)
        self._entry_heads[edit] = operations.operations[-1].identity if operations and operations.operations else None
        self.refresh_undo()

    def undo(self) -> None:
        """Reverse the most recent edit if it is available."""
        entry, _ = self._undo_choice()
        if entry is None:
            return
        window = self.window
        if entry.root != window.project_state.view.root:
            self._remove(entry)
            return
        window.files.require_editable()
        workspace = window.workspace
        problem = entry.problem()
        if problem is not None:
            self._remove(entry)
            label = entry.label[:1].upper() + entry.label[1:]
            window.status(f"{label} can no longer be undone ({problem})", workspace=workspace)
            return
        self.before_restore()
        if entry.mode is not UndoMode.IMMEDIATE:
            status = f"Undoing {entry.label.lower()} …"
            window.status_now(status, workspace=workspace)
            window.run_steps(status, self._restore_steps(entry, workspace), workspace=workspace)
        else:
            result = entry.apply(entry.root)
            self._remove(entry)
            if entry.after_restore is not None:
                entry.after_restore(result, workspace)
            else:
                window.status(f"{entry.label} restored", workspace=workspace)

    def _restore_steps(self, entry, workspace):
        try:
            if entry.mode is UndoMode.CANCELLABLE:
                result = yield CancellableStep(
                    f"Undoing {entry.label.lower()}",
                    lambda job: entry.apply(entry.root, cancelled=job.cancelled),
                    publishes_result=True,
                )
            else:
                result = yield lambda: entry.apply(entry.root)
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"Undo could not be saved: {error}", workspace=workspace)
            return
        if result is None and entry.mode is UndoMode.CANCELLABLE:
            return
        self._remove(entry)
        if entry.after_restore is not None:
            continuation = entry.after_restore(result, workspace)
            if continuation is not None:
                yield from continuation

    def _remove(self, entry):
        self.entries = [other for other in self.entries if other is not entry]
        self._entry_heads.pop(entry, None)
        self.refresh_undo()

    def _project_changed(self, fields):
        if "project" in fields:
            root = self.window.project_state.view.root
            self.entries = [entry for entry in self.entries if entry.root == root]
            self._entry_heads = {entry: point for entry, point in self._entry_heads.items() if entry.root == root}
        if fields.intersection(("project", "mark", "input_revision", "registration", "settings",
                                "catalogue_objects", "catalogue_matches", "catalogue_photo", "catalogue_markers",
                                "catalogue_references", "scans")):
            self.refresh_undo()

    def refresh_undo(self):
        """Keep the menu and keyboard action synchronized with the stored edits."""
        entry, tooltip = self._undo_choice()
        self.action.setEnabled(entry is not None and not self.window.files.read_only)
        name = f"Undo {entry.label}" if entry is not None and entry.problem() is None else "Undo"
        self.action.setText(name)
        self.action.setToolTip(tooltip or name)

    @staticmethod
    def _saved_history(root):
        if root is not None:
            try:
                return read_operation_history(root)
            except (OSError, ValueError):
                return None
        return None

    def _undo_choice(self):
        root = self.window.project_state.view.root
        history = self._saved_history(root)
        memory = self.entries[-1] if self.entries else None
        action = None if history is None else history.latest_undo_candidate()
        if action is None:
            return memory, None
        if memory is not None:
            head = self._entry_heads.get(memory)
            sequence = {operation.identity: number for number, operation in enumerate(history.operations)}
            if sequence.get(head, -1) >= sequence[action.identity]:
                return memory, None
        handler = next((item for item in self.saved_actions if item.accepts(action)), None)
        if handler is None:
            return None, "The latest saved action cannot be undone."
        if reason := register_input_undo_problem(history, action):
            return None, reason
        if handler.check is not None:
            try:
                with project_reader(root):
                    handler.check(root, history, action)
            except (OSError, ValueError, KeyError) as error:
                return None, str(error)
        entry = handler.entry(root, action)
        if entry is None:
            return None, "The latest saved action cannot be undone."
        return entry, register_input_notice(history, action)
