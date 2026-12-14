"""Arrange native buttons for a group of related operations."""

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QGridLayout, QSizePolicy

from .commands import CommandButton


class ActionRow(QGridLayout):
    """Keep ordinary actions together or fit equal columns across a pane."""

    def __init__(self, actions, *, alignment=None, equal=False):
        super().__init__()
        self.buttons = tuple(CommandButton(action) if isinstance(action, QAction) else action for action in actions)
        minimum = 0
        if equal:
            minimum = max((button.minimumSizeHint().width() for button in self.buttons
                           if button.sizePolicy().horizontalPolicy() != QSizePolicy.Ignored), default=0)
        for column, button in enumerate(self.buttons):
            self.addWidget(button, 0, column)
            if equal:
                self.setColumnMinimumWidth(column, minimum)
                self.setColumnStretch(column, 1)
        if alignment is not None:
            self.setAlignment(alignment)
