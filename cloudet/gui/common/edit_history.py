"""Expose project edits through one chronological Undo history."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QKeySequence

from cloudet.data.operations.operation_history import read_operation_history


@dataclass(frozen=True, eq=False)
class UndoRecord:
    """Reverse an edit within its project and update the view after restoration."""

    label: str
    root: Path
    apply: Callable
    after_restore: Callable | None = None
    scope: Hashable | None = None
    kind: object = None
    background: bool = False
    unavailable_reason: Callable[[], str | None] | None = None
    operation_id: str | None = None

    def problem(self) -> str | None:
        """Explain why the saved target can no longer be restored."""
        return self.unavailable_reason() if self.unavailable_reason is not None else None


class EditHistory:
    """Store undo commands for the project currently open in this window."""

    def __init__(self, window, saved_actions):
        self.window = window
        self.saved_actions = saved_actions
        self.entries: list[UndoRecord] = []
        self._entry_heads = {}
        menu = window.menuBar().addMenu("Edit")
        menu.aboutToShow.connect(self.refresh_undo)
        self.action = menu.addAction("Undo", lambda: window.guard(self.undo, workspace=window.workspace))
        self.action.setShortcut(QKeySequence.Undo)
        self.action.setEnabled(False)
        window.project_state.subscribe(self._project_changed)

    def record(self, edit: UndoRecord) -> None:
        """Register the inverse of an edit that succeeded."""
        self.entries.append(edit)
        if edit.operation_id is None:
            operations = self._saved_history(edit.root)
            self._entry_heads[edit] = operations.operations[-1].identity if operations and operations.operations else None
        self.refresh_undo()

    def latest(self, scope: Hashable) -> UndoRecord | None:
        """Find the most recent edit affecting one selected part of the project."""
        root = self.window.project_state.view.root
        return next((entry for entry in reversed(self.entries) if entry.root == root and entry.scope == scope), None)

    def undo(self, entry: UndoRecord | None = None) -> None:
        """Reverse the chosen edit and retire its command once restored."""
        if entry is None:
            entry = self._current_entry()
        if entry is None:
            return
        window = self.window
        if entry.root != window.project_state.view.root:
            self._remove(entry)
            return
        if window.workspace == "measure" and window.measure_page is not None:
            window.measure_page.timeline.show_current_state(reload=False)
        window.files.require_editable()
        workspace = window.workspace
        problem = entry.problem()
        if problem is not None:
            self._remove(entry)
            label = entry.label[:1].upper() + entry.label[1:]
            window.status(f"{label} can no longer be undone ({problem})", workspace=workspace)
            return
        if entry.background:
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
            result = yield lambda: entry.apply(entry.root)
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"Undo could not be saved: {error}", workspace=workspace)
            return
        self._remove(entry)
        if entry.after_restore is not None:
            continuation = entry.after_restore(result, workspace)
            if continuation is not None:
                yield from continuation

    def _remove(self, entry):
        self.entries = [other for other in self.entries if other is not entry
                        and (entry.operation_id is None or other.operation_id != entry.operation_id)]
        self._entry_heads.pop(entry, None)
        self.refresh_undo()

    def _project_changed(self, fields):
        if "project" in fields:
            root = self.window.project_state.view.root
            self.entries = [entry for entry in self.entries if entry.root == root]
            self._entry_heads = {entry: point for entry, point in self._entry_heads.items() if entry.root == root}
        if fields.intersection(("project", "mark", "catalogue")):
            self.refresh_undo()

    def refresh_undo(self):
        """Keep the menu and keyboard action synchronized with the stored edits."""
        entry = self._current_entry()
        self.action.setEnabled(entry is not None and not self.window.files.read_only)
        name = f"Undo {entry.label}" if entry is not None and entry.problem() is None else "Undo"
        self.action.setText(name)

    @staticmethod
    def _saved_history(root):
        if root is not None:
            try:
                return read_operation_history(root)
            except (OSError, ValueError):
                return None
        return None

    def _current_entry(self):
        root = self.window.project_state.view.root
        history = self._saved_history(root)
        memory = self.entries[-1] if self.entries else None
        action = None if history is None else history.latest_action(
            lambda operation: any(accepts(operation) for accepts, _ in self.saved_actions),
        )
        if action is None:
            return memory if memory is not None and memory.operation_id is None else None
        if memory is not None:
            if memory.operation_id == action.identity:
                return memory
            head = self._entry_heads.get(memory)
            sequence = {operation.identity: number for number, operation in enumerate(history.operations)}
            if sequence.get(head, -1) >= sequence[action.identity]:
                return memory
        return next(make_entry(root, action) for accepts, make_entry in self.saved_actions if accepts(action))
