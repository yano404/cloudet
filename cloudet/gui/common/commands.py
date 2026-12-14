"""Share native Qt commands between controls, menus and keyboard bindings."""

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QPushButton


def command(parent, title, run, *, tip="", shortcuts=()):
    """Create an action with one invocation path and optional platform keys."""
    action = QAction(title, parent)
    if run is None:
        action.setEnabled(False)
    else:
        action.triggered.connect(lambda: run())
    if shortcuts:
        action.setShortcuts(shortcuts)
    action.setToolTip(tip)
    return action


def shortcut_text(sequence):
    """Render a key combination using the platform's notation."""
    return sequence.toString(QKeySequence.NativeText)


class CommandButton(QPushButton):
    """Keep a regular push button in sync with its action."""

    def __init__(self, action, *, caption=None):
        super().__init__()
        self._action = action
        self._caption = caption
        self.clicked.connect(action.trigger)
        action.changed.connect(self._reflect_action)
        self._reflect_action()

    def _reflect_action(self):
        action = self._action
        self.setText(action.text() if self._caption is None else self._caption)
        self.setToolTip(action.toolTip())
        self.setEnabled(action.isEnabled())


# Keep the platform's separator or modifier symbol before a mouse gesture.
REGION_GESTURE = shortcut_text(QKeySequence("Ctrl+D")).removesuffix("D") + "drag"
