"""Show the three Measure stages and the next available action."""

from enum import Enum

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from cloudet.gui.common.widgets import muted_label


class MeasureStage(Enum):
    """The order in which the operator examines and uses object faces."""

    FACES = "Faces"
    INSPECT = "Inspect"
    BUILD = "Build"


class MeasureStages(QWidget):
    """Show the left-aligned stage navigation and guidance over the main view."""

    def __init__(self, select, find, cancel, open_objects, open_solutions):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        navigation = QHBoxLayout()
        self.group = QButtonGroup(self)
        self.buttons = {}
        for number, stage in enumerate(MeasureStage, 1):
            if number > 1:
                navigation.addWidget(muted_label("→"))
            button = QPushButton(f"{number} {stage.value}")
            button.setObjectName("measureStage")
            button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            button.setAutoDefault(False)
            button.setCheckable(True)
            self.group.addButton(button)
            button.clicked.connect(lambda _checked=False, item=stage: select(item))
            self.buttons[stage] = button
            navigation.addWidget(button)
        self.buttons[MeasureStage.FACES].setChecked(True)
        navigation.addStretch(1)
        layout.addLayout(navigation)
        self.view_controls = QWidget()
        controls = QHBoxLayout(self.view_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        self.build_hint = QLabel()
        self.build_hint.setTextFormat(Qt.PlainText)
        self.build_hint.setWordWrap(True)
        controls.addWidget(self.build_hint, 1)
        self.prompt = QFrame()
        self.prompt.setObjectName("card")
        self.prompt.setAutoFillBackground(True)
        prompt_layout = QVBoxLayout(self.prompt)
        self.notice = QLabel()
        self.notice.setAlignment(Qt.AlignCenter)
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        prompt_layout.addWidget(self.notice)
        self.prompt_title = QLabel()
        self.prompt_title.setObjectName("sectionTitle")
        self.prompt_title.setTextFormat(Qt.PlainText)
        prompt_layout.insertWidget(0, self.prompt_title)
        self.open_objects = QPushButton("Open Objects")
        self.open_objects.clicked.connect(open_objects)
        self.open_solutions = QPushButton("Open Solutions")
        self.open_solutions.clicked.connect(open_solutions)
        self.find = QPushButton("Find faces from photogrammetry")
        self.find.clicked.connect(find)
        self.prompt_find = QPushButton(self.find.text())
        self.prompt_find.clicked.connect(find)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(cancel)
        for action in (self.open_objects, self.open_solutions, self.prompt_find):
            prompt_layout.addWidget(action, 0, Qt.AlignHCenter)
        self.show_build_hint("")
        self.show_context(MeasureStage.FACES, "", None, False, False)

    def show_build_hint(self, text):
        """Describe the next operand above the viewport while building."""
        self.build_hint.setText(text)
        self.build_hint.setVisible(bool(text))

    def show_counts(self, found, total, issues=0, *, inspected=False, updating=False, built=0, marked=0):
        """Show the number found and the number still requiring inspection."""
        self.buttons[MeasureStage.FACES].setText(f"1 Faces · {found} / {total}")
        inspection = f" · {issues} to look at" if issues else (" · done" if inspected else "")
        self.buttons[MeasureStage.INSPECT].setText("2 Inspect" + inspection + ("…" if updating else ""))
        assembly = f" · {built} built" if built else ""
        export = f" · {marked} to export" if marked else ""
        self.buttons[MeasureStage.BUILD].setText("3 Build" + assembly + export)

    def show_context(self, stage, message, destination, can_find, running):
        """Offer only the action that resolves the current prerequisite."""
        self.buttons[stage].setChecked(True)
        title, _, detail = message.partition("\n")
        self.prompt_title.setText(title)
        self.prompt_title.setVisible(bool(title))
        self.notice.setText(detail)
        self.notice.setVisible(bool(detail))
        self.open_objects.setVisible(destination == "objects")
        self.open_solutions.setVisible(destination == "solutions")
        faces_stage = stage is MeasureStage.FACES
        finding = faces_stage and destination is None and can_find and not running
        self.find.setVisible(faces_stage)
        self.find.setEnabled(finding)
        self.prompt_find.setVisible(finding and bool(message))
        self.cancel.setVisible(faces_stage and running)
        self.prompt.setVisible(bool(message) and not running and faces_stage)
