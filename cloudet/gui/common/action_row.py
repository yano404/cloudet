"""Arrange native buttons for a group of related operations."""

from PySide6.QtWidgets import QGridLayout, QSizePolicy


class ActionRow(QGridLayout):
    """Keep ordinary actions together or fit equal columns across a pane."""

    def __init__(self, buttons, *, alignment=None, equal=False):
        super().__init__()
        minimum = 0
        if equal:
            minimum = max((button.minimumSizeHint().width() for button in buttons
                           if button.sizePolicy().horizontalPolicy() != QSizePolicy.Ignored), default=0)
        for column, button in enumerate(buttons):
            self.addWidget(button, 0, column)
            if equal:
                self.setColumnMinimumWidth(column, minimum)
                self.setColumnStretch(column, 1)
        if alignment is not None:
            self.setAlignment(alignment)
