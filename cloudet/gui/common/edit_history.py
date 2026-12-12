"""Expose the last reversible edit through the shared Edit menu."""

from PySide6.QtGui import QKeySequence


class EditHistory:
    """Store undo commands for the project currently open in this window."""

    def __init__(self, window):
        self.window = window
        self.entries = []
        menu = window.menuBar().addMenu("Edit")
        self.action = menu.addAction("Undo", lambda: window.guard(self.undo, workspace=window.workspace))
        self.action.setShortcut(QKeySequence.Undo)
        self.action.setEnabled(False)

    def remember(self, text, root, undo):
        """Record an inverse only once the original edit was saved."""
        self.entries.append((text, root, undo))
        self._update()

    def undo(self):
        """Apply the preceding inverse and keep it if saving fails."""
        if not self.entries:
            return
        _, root, undo = self.entries[-1]
        if root == self.window.project_state.view.root:
            self.window.files.require_editable()
            undo()
            self.entries.pop()
        else:
            self.entries.clear()
        self._update()

    def _update(self):
        self.action.setEnabled(bool(self.entries))
        name = f"Undo {self.entries[-1][0]}" if self.entries else "Undo"
        self.action.setText(name)
