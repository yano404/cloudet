"""Arrange native buttons for a group of related operations."""

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QGridLayout, QSizePolicy

from .commands import CommandButton


class ActionRow(QGridLayout):
    """Keep ordinary actions together or fit equal columns across a pane."""

    def __init__(self, actions, *, alignment=None, equal=False):
        super().__init__()
        self.buttons = tuple(CommandButton(action) if isinstance(action, QAction) else action for action in actions)
        self._equal = equal
        for column, button in enumerate(self.buttons):
            self.addWidget(button, 0, column)
        if equal:
            self._fit_columns(set(self.buttons))
        if alignment is not None:
            self.setAlignment(alignment)

    def show_available_actions(self, buttons):
        """Use the row's width for just the buttons available in the current context."""
        shown = set(buttons)
        for button in self.buttons:
            button.setVisible(button in shown)
        if self._equal:
            self._fit_columns(shown)

    def _fit_columns(self, shown):
        minimum = max((button.minimumSizeHint().width() for button in shown
                       if button.sizePolicy().horizontalPolicy() != QSizePolicy.Ignored), default=0)
        for column, button in enumerate(self.buttons):
            self.setColumnMinimumWidth(column, minimum if button in shown else 0)
            self.setColumnStretch(column, int(button in shown))
