"""Expose project edits through one chronological Undo history."""

from dataclasses import dataclass
from functools import partial

from PySide6.QtGui import QKeySequence


@dataclass(frozen=True, eq=False)
class EditEntry:
    """One successful edit and the guarded command that can reverse it."""

    label: str
    root: object
    reverse: object
    face: str | None = None
    kind: object = None


class EditHistory:
    """Store undo commands for the project currently open in this window."""

    def __init__(self, window):
        self.window = window
        self.entries = []
        menu = window.menuBar().addMenu("Edit")
        self.action = menu.addAction("Undo", lambda: window.guard(self.undo, workspace=window.workspace))
        self.action.setShortcut(QKeySequence.Undo)
        self.action.setEnabled(False)

    def remember(self, label, root, undo):
        """Record the synchronous inverse of a successful edit."""
        def reverse(finished):
            undo()
            finished()

        self.remember_operation(label, root, reverse)

    def remember_operation(self, label, root, reverse, *, face=None, kind=None):
        """Record an inverse that reports when the reversal has been saved."""
        self.entries.append(EditEntry(label, root, reverse, face, kind))
        self._update()

    def for_face(self, identity):
        """Find this face's latest inspection edit in the same chronological history."""
        if identity is None:
            return None
        root = self.window.project_state.view.root
        return next((entry for entry in reversed(self.entries) if entry.root == root and entry.face == identity), None)

    def undo(self, entry=None):
        """Reverse a chosen edit, or the latest edit, until its save succeeds."""
        if not self.entries:
            return
        entry = self.entries[-1] if entry is None else entry
        if entry not in self.entries:
            return
        if entry.root == self.window.project_state.view.root:
            self.window.files.require_editable()
            entry.reverse(partial(self._finished, entry))
        else:
            self.entries.clear()
            self._update()

    def _finished(self, entry):
        self.entries.remove(entry)
        self._update()

    def _update(self):
        self.action.setEnabled(bool(self.entries))
        name = f"Undo {self.entries[-1].label}" if self.entries else "Undo"
        self.action.setText(name)
