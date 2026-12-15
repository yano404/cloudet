"""Show the three Measure stages and the next available action."""

from enum import Enum

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from cloudet.gui.common.navigation import Segments
from cloudet.gui.common.notices import PrerequisiteNotice


class MeasureStage(Enum):
    """The order in which the operator examines and uses object faces."""

    FACES = "Faces"
    INSPECT = "Inspect"
    BUILD = "Build"


class MeasureStages:
    """Show the left-aligned stage navigation and guidance over the main view."""

    def __init__(self, select, find, cancel, destinations):
        self.selector = Segments({stage: f"{number} {stage.value}" for number, stage in enumerate(MeasureStage, 1)},
                                 title="Measure stages")
        self.selector.chosen.connect(select)
        self.view_controls = QWidget()
        controls = QHBoxLayout(self.view_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        self.build_hint = QLabel()
        self.build_hint.setTextFormat(Qt.PlainText)
        self.build_hint.setWordWrap(True)
        controls.addWidget(self.build_hint, 1)
        self.destinations = {}
        for name, navigate in destinations.items():
            button = QPushButton(f"Open {name.title()}")
            button.clicked.connect(navigate)
            self.destinations[name] = button
        self.find = QPushButton("Find faces from photogrammetry")
        self.find.clicked.connect(find)
        self.prompt_find = QPushButton(self.find.text())
        self.prompt_find.clicked.connect(find)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(cancel)
        self.prompt = PrerequisiteNotice((*self.destinations.values(), self.prompt_find))
        self.show_build_hint("")
        self.show_context(MeasureStage.FACES, "", None, False, False)

    def show_build_hint(self, text):
        """Describe the next operand above the viewport while building."""
        self.build_hint.setText(text)
        self.build_hint.setVisible(bool(text))

    def show_counts(self, found, total, issues=0, *, inspected=False, updating=False, built=0, marked=0, rebuilding=False):
        """Show the number found and the number still requiring inspection."""
        inspection = f" · {issues} to look at" if issues else (" · done" if inspected else "")
        assembly = f" · {built} built" if built else ""
        export = f" · {marked} to export" if marked else ""
        faces = found if isinstance(found, str) else f"{found} / {total}"
        self.selector.show_labels({
            MeasureStage.FACES: f"1 Faces · {faces}",
            MeasureStage.INSPECT: "2 Inspect" + inspection + ("…" if updating else ""),
            MeasureStage.BUILD: "3 Build" + assembly + export + ("…" if rebuilding else ""),
        })

    def show_context(self, stage, message, destination, can_find, running):
        """Offer only the action that resolves the current prerequisite."""
        self.selector.show_choice(stage)
        faces_stage = stage is MeasureStage.FACES
        finding = faces_stage and destination is None and can_find and not running
        self.find.setVisible(faces_stage)
        self.find.setEnabled(finding)
        self.cancel.setVisible(faces_stage and running)
        guidance = message if not running and (faces_stage or destination == "mark") else ""
        self.prompt.show_message(guidance, self.prompt_find if finding else self.destinations.get(destination),
                                 empty_scene=destination in ("mark", "objects"))
