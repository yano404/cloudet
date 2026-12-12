"""Expose project edits through one chronological Undo history."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QKeySequence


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

    def problem(self) -> str | None:
        """Explain why the saved target can no longer be restored."""
        return self.unavailable_reason() if self.unavailable_reason is not None else None


class EditHistory:
    """Store undo commands for the project currently open in this window."""

    def __init__(self, window):
        self.window = window
        self.entries: list[UndoRecord] = []
        menu = window.menuBar().addMenu("Edit")
        menu.aboutToShow.connect(self._update)
        self.action = menu.addAction("Undo", lambda: window.guard(self.undo, workspace=window.workspace))
        self.action.setShortcut(QKeySequence.Undo)
        self.action.setEnabled(False)
        window.project_state.subscribe(self._project_changed)

    def record(self, edit: UndoRecord) -> None:
        """Register the inverse of an edit that succeeded."""
        self.entries.append(edit)
        self._update()

    def latest(self, scope: Hashable) -> UndoRecord | None:
        """Find the most recent edit affecting one selected part of the project."""
        root = self.window.project_state.view.root
        return next((entry for entry in reversed(self.entries) if entry.root == root and entry.scope == scope), None)

    def undo(self, entry: UndoRecord | None = None) -> None:
        """Reverse the chosen edit and retire its command once restored."""
        if entry is None and self.entries:
            entry = self.entries[-1]
        if entry not in self.entries:
            return
        window = self.window
        if entry.root != window.project_state.view.root:
            self.entries.clear()
            self._update()
            return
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
            yield from entry.after_restore(result, workspace)

    def _remove(self, entry):
        self.entries.remove(entry)
        self._update()

    def _project_changed(self, fields):
        if "project" in fields or "mark" in fields:
            self._update()

    def _update(self):
        entry = self.entries[-1] if self.entries else None
        self.action.setEnabled(entry is not None)
        name = f"Undo {entry.label}" if entry is not None and entry.problem() is None else "Undo"
        self.action.setText(name)
