"""Show the three Measure stages and the next available action."""

from enum import Enum

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class MeasureStage(Enum):
    """The order in which the operator examines and uses object faces."""

    FACES = "Faces"
    INSPECT = "Inspect"
    BUILD = "Build"


class MeasureStages(QWidget):
    """Expose the page navigation and the acquisition controls over the main view."""

    def __init__(self, select, find, cancel, open_objects, open_solutions):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        navigation = QHBoxLayout()
        self.group = QButtonGroup(self)
        self.buttons = {}
        for number, stage in enumerate(MeasureStage, 1):
            button = QPushButton(f"{number} {stage.value}")
            button.setCheckable(True)
            self.group.addButton(button)
            button.clicked.connect(lambda _checked=False, item=stage: select(item))
            self.buttons[stage] = button
            navigation.addWidget(button)
        self.buttons[MeasureStage.FACES].setChecked(True)
        layout.addLayout(navigation)
        action_row = QWidget()
        actions = QHBoxLayout(action_row)
        actions.setContentsMargins(0, 0, 0, 0)
        self.build_hint = QLabel()
        self.build_hint.setTextFormat(Qt.PlainText)
        self.build_hint.setWordWrap(True)
        actions.addWidget(self.build_hint, 1)
        self.prompt = QFrame()
        self.prompt.setObjectName("card")
        self.prompt.setAutoFillBackground(True)
        prompt_layout = QVBoxLayout(self.prompt)
        self.notice = QLabel()
        self.notice.setAlignment(Qt.AlignCenter)
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        prompt_layout.addWidget(self.notice)
        self.open_objects = QPushButton("Open Objects")
        self.open_objects.clicked.connect(open_objects)
        self.open_solutions = QPushButton("Open Solutions")
        self.open_solutions.clicked.connect(open_solutions)
        self.find = QPushButton("Find faces from photogrammetry")
        self.find.clicked.connect(find)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(cancel)
        for action in (self.open_objects, self.open_solutions, self.find):
            prompt_layout.addWidget(action, 0, Qt.AlignHCenter)
        self.actions = actions
        actions.addWidget(self.cancel)
        action_row.setMinimumHeight(self.find.sizeHint().height())
        layout.addWidget(action_row)
        self.show_build_hint("")
        self.show_context(MeasureStage.FACES, "", None, False, False)

    def show_build_hint(self, text):
        """Describe the next operand above the viewport while building."""
        self.build_hint.setText(text)
        self.build_hint.setVisible(bool(text))

    def show_counts(self, found, total, issues=0, *, inspected=False, updating=False):
        """Show the number found and the number still requiring inspection."""
        self.buttons[MeasureStage.FACES].setText(f"1 Faces · {found} / {total}")
        inspection = f" · {issues} to look at" if issues else (" · done" if inspected else "")
        self.buttons[MeasureStage.INSPECT].setText("2 Inspect" + inspection + ("…" if updating else ""))

    def show_context(self, stage, message, destination, can_find, running):
        """Offer only the action that resolves the current prerequisite."""
        self.buttons[stage].setChecked(True)
        self.notice.setText(message)
        self.notice.setVisible(bool(message))
        self.open_objects.setVisible(destination == "objects")
        self.open_solutions.setVisible(destination == "solutions")
        finding = stage is MeasureStage.FACES and destination is None and can_find and not running
        if finding and bool(message) != (self.find.parentWidget() is self.prompt):
            # Keep the action next to the prerequisite or above the placed view.
            if message:
                self.prompt.layout().addWidget(self.find, 0, Qt.AlignHCenter)
            else:
                self.actions.insertWidget(1, self.find)
        self.find.setVisible(finding)
        self.find.setEnabled(finding)
        self.cancel.setVisible(running)
        self.prompt.setVisible(bool(message) and not running and stage is MeasureStage.FACES)
