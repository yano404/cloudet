"""Limit application input to the owner of a pending operation."""

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QWidget


# Input that starts something. Releases pass, so a press made before a long
# step never leaves a widget (or the VTK interactor) stuck pressed.
_USER_INPUT = frozenset({
    QEvent.MouseButtonPress,
    QEvent.MouseButtonDblClick,
    QEvent.Wheel,
    QEvent.KeyPress,
    QEvent.Shortcut,
    QEvent.ShortcutOverride,
    QEvent.ContextMenu,
    QEvent.DragEnter,
    QEvent.DragMove,
    QEvent.Drop,
    QEvent.TouchBegin,
    QEvent.TouchUpdate,
    QEvent.Close,
})


class InputGate(QObject):
    """Drops user input to the app's own windows while a long step repaints.

    "Own" is the main window and every top-level window parented to it:
    floating docks and non-modal dialogs. A modal dialog that is open (shown by
    the step itself) still gets input; unrelated top-level windows do too.
    """

    def __init__(self, window, on_drop=None):
        super().__init__(window)
        self.window = window
        self.on_drop = on_drop
        self.on_window_close = None
        self.stop_control = None

    def hold(self):
        """Drop new input to this window while the operation owns it."""
        QApplication.instance().installEventFilter(self)

    def release(self):
        """Allow input to reach this window again."""
        QApplication.instance().removeEventFilter(self)

    def _owns(self, obj) -> bool:
        if isinstance(obj, QAction):
            obj = obj.parent()
        if not isinstance(obj, QWidget):
            return False  # QWindow-level events reach the widget next
        modal = QApplication.activeModalWidget()
        window = obj.window()
        while window is not None:  # up through popups and dialogs to a top-level
            if window is modal:
                return False  # a modal dialog (and its popups) opened by the step itself
            if window is self.window:
                return True
            window = window.parentWidget()
        return False

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        if event.type() in _USER_INPUT and self._owns(obj):
            if self.stop_control is not None and (
                obj is self.stop_control or (obj is self.window and event.type() == QEvent.Close)
            ):
                return False
            if event.type() == QEvent.Close:
                # Running steps and the View menu can close their own dialogs and docks.
                if obj is not self.window and not event.spontaneous():
                    return False
                # Qt hides the window if the consumed close event is still accepted.
                event.ignore()
                if obj is self.window and self.on_window_close is not None:
                    self.on_window_close()
            if self.on_drop is not None:
                self.on_drop()
            return True
        return False
