"""Display Measure's saved steps and adopt only the requested historical view."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QBrush, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QBoxLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableView, QVBoxLayout, QWidget

from cloudet.data.solution_catalogue import solution_label, solution_names

from cloudet.data.operations.find_history import FIND_SELECTION_CHANGED
from cloudet.data.operations.operation_history import is_project_input
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.gui.common.jobs import JobAccess, RequestOptions
from cloudet.gui.common.object_dialogs import Destination, ask_text, choose_destination, choose_destinations
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.status_marks import test_colour
from cloudet.gui.common.work_sequence import CancellableStep
from cloudet.measure.build_step_edit import read_build_step_edit
from cloudet.measure.compute_backend import with_measure_compute_backend
from cloudet.data.survey.build_commands import BUILD_ACTION, read_build_command
from cloudet.data.survey.recipe_operations import build_added_steps, is_build_edit, is_suppressed_source
from cloudet.data.survey.editable_recipe import operation_identity
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.history.changes import TimelineCommand, change_measure_action, retarget_measure_action
from cloudet.measure.history.retarget import has_replaceable_targets, timeline_replacements
from cloudet.gui.measure.stages import MeasureStage


@dataclass(frozen=True)
class _TimelineRequest:
    root: Path
    version: str
    operation: str
    number: int


class TimelineView(QWidget):
    """Present timeline rows and keep historical display separate from active edits."""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.window = page.window
        self.history = None
        self.rows = ()
        self.preview = None
        self.model = QStandardItemModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setTextElideMode(Qt.ElideNone)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.selectionModel().currentRowChanged.connect(self._choose_row)
        self.table.clicked.connect(self._activate_selected_row)
        self.table.doubleClicked.connect(self._double_click)
        self.table.customContextMenuRequested.connect(self._open_row_menu)
        grid = QVBoxLayout(self)
        self.heading = QHBoxLayout()
        self.instructions = QLabel("Operations in order · select one to see the state after it")
        self.instructions.setWordWrap(True)
        self.heading.addWidget(self.instructions, 1)
        self.current = QPushButton("Current state")
        self.current.setEnabled(False)
        self.current.clicked.connect(self._return_to_current)
        self.recipe_controls = self.page.assembly.file_operations.recipe_controls
        self.heading.addWidget(self.recipe_controls)
        self.heading.addWidget(self.current)
        grid.addLayout(self.heading)
        grid.addWidget(self.table)
        self.reads = self.window.job_queue.latest(
            "Measure history", self._preview_work, self._present_preview,
            options=RequestOptions(access=JobAccess.PROJECT_RECORDS, current=self._accept_preview,
                                   label=lambda _request: "Reading the state after this operation"),
        )

    def use_compact_heading(self, compact):
        """Keep Timeline's commands reachable beside the Inspect plots."""
        direction = QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight
        if self.heading.direction() == direction:
            return
        self.heading.setDirection(direction)
        recipe = self.recipe_controls.layout()
        recipe.setDirection(direction)
        # The dock needs the folded minimum as soon as it is revealed.
        recipe.activate()
        width = max(self.recipe_controls.minimumSizeHint().width(), self.current.minimumSizeHint().width())
        self.instructions.setMinimumHeight(self.instructions.heightForWidth(width) if compact else 0)
        for button in (*self.recipe_controls.findChildren(QPushButton), self.current):
            button.setMinimumHeight(button.sizeHint().height() if compact else 0)
        if compact:
            self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        else:
            self.table.resetHorizontalScrollMode()
        self.layout().activate()

    @property
    def historical(self):
        """Whether the workspace is selecting or showing a past state."""
        return self.preview is not None or self.reads.wanted is not None

    def refresh_timeline(self):
        """Show the saved rows of the active project, preserving the chosen row by ID."""
        root = self.window.project_state.view.root
        if root is None:
            return
        current = self.table.currentIndex().row()
        selected = self.rows[current].operation.identity if 0 <= current < len(self.rows) else None
        try:
            view = self.window.project_state.view
            history, rows = measure_timeline(root, objects=view.catalogue.objects, adjustment=view.adjustment_id)
        except (OSError, ValueError) as error:
            self.window.status(f"Could not read Timeline: {error}", workspace="measure")
            return
        if self.history is not None and history.history_version == self.history.history_version and rows == self.rows:
            return
        self.history, self.rows = history, rows
        with QSignalBlocker(self.table.selectionModel()):
            self.model.clear()
            self.model.setHorizontalHeaderLabels(("#", "operation", "target", "value"))
            self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
            for row in rows:
                self.model.appendRow(_row_items(row))
            current = next((number for number, row in enumerate(rows) if row.operation.identity == selected), len(rows) - 1)
            if current >= 0:
                self.table.selectRow(current)
        self.page.show_stage_panes()

    def show_current_state(self, *, reload=True):
        """Leave the historical view and return to the live catalogue."""
        self.reads.cancel(stop_running=True)
        if self.page.assembly.editing_history:
            self.page.assembly.cancel(restore=False)
        self.current.setEnabled(False)
        if self.preview is not None:
            view = self.window.project_state.view
            changed_placement = not self.preview.transforms or self.preview.adjustment != view.adjustment_id
            self.page.faces.show_record(None)
            self.preview = None
            self.page.browser.model.show_catalogue_projection(None)
            self.page.catalogue.show_timeline_projection(None)
            if reload:
                self.page.catalogue.refresh()
                self.page.show_stage_panes(force=True)
            if changed_placement:
                self.page.viewport.show_scans(view)

    def _return_to_current(self):
        self.show_current_state()
        self.table.setCurrentIndex(self.model.index(-1, 0))

    def _choose_row(self, index, _previous):
        if index.isValid():
            self.window.guard(partial(self._read_row, index.row()), workspace="measure")

    def _activate_selected_row(self, index):
        if not index.isValid() or self.historical:
            return
        row = self.rows[index.row()]
        if index.row() == len(self.rows) - 1 and row.adjustment == self.window.project_state.view.adjustment_id:
            self._show_operation_result(row)
        else:
            self._choose_row(index, None)

    def _read_row(self, number):
        row = self.rows[number]
        if self.page.assembly.editing_history:
            self.show_current_state()
        self._show_operation_result(row)
        if number == len(self.rows) - 1 and row.adjustment == self.window.project_state.view.adjustment_id:
            self.show_current_state()
            return
        root = self.window.project_state.view.root
        self.current.setEnabled(True)
        request = _TimelineRequest(root, self.history.history_version, row.operation.identity, row.number)
        self.window.status_now(f"Reading state after operation {row.number} …", workspace="measure")
        self.reads.request(request)

    def show_result_selection(self, identity):
        """Reflect a live result selection without changing the historical view."""
        if self.historical:
            return
        row = self._result_step(identity) if identity is not None else None
        selection = self.table.selectionModel()
        with QSignalBlocker(selection):
            if row is None:
                selection.clear()
                return
            position = self.rows.index(row)
            self.table.selectRow(position)
        self.table.scrollTo(self.model.index(position, 0))

    def result_edit(self, identity):
        """Return the existing Edit command for a result in the current catalogue."""
        row = self._result_step(identity)
        if row is None or self.window.files.read_only or not has_replaceable_targets(row.operation):
            return None
        return partial(self.window.guard, partial(self._offer_edit, row), workspace="measure")

    def _result_step(self, identity):
        result = next((row for row in self.page.assembly.results.rows if row.identity == identity), None)
        if result is None:
            return None
        for row in reversed(self.rows):
            operation = row.operation
            if row.status is not OperationStatus.APPLIED or operation.kind != BUILD_ACTION:
                continue
            command = read_build_command(operation)
            if command.kind == "geometry.rename":
                renamed = operation_identity(command.arguments["name"], measurement=result.measurement)
                if renamed == identity:
                    identity = command.target
            elif any(step["id"] == identity for step in build_added_steps(operation)):
                return row
        return None

    def _show_operation_result(self, row):
        if self.page.stage is not MeasureStage.BUILD:
            return
        produced = {step["id"] for step in build_added_steps(row.operation)}
        choices = [result.identity for result in self.page.assembly.results.rows if result.identity in produced]
        if choices:
            current = self.page.assembly.results.selected_result
            self.page.browser.choose_construction(current if current in choices else choices[0])

    def _accept_preview(self, request):
        return (self.window.workspace == "measure" and self.window.project_state.view.root == request.root
                and self.history is not None and self.history.history_version == request.version)

    def _preview_work(self, request):
        return with_measure_compute_backend(self.window.preferences.compute_backend, lambda job: preview_measure_action(
            request.root, request.version, request.operation, cancelled=job.cancelled,
        ))

    def _present_preview(self, request, result):
        if result.error is not None:
            self.window.status(f"Could not show the saved state: {result.error}", workspace="measure")
            return
        if result.result is None:
            return
        self._show_preview_state(result.result)
        message = f"State after {request.number} of {self.rows[-1].number}"
        solution = self.preview.record.solution if self.preview.record is not None else None
        if solution is not None and solution.identity != self.window.project_state.view.adjustment_id:
            message += f" · Solution {solution_label(solution.suffix, solution_names(request.root))}"
        if self.preview.limitation:
            message += f" · {self.preview.limitation}"
        self.window.status(message, workspace="measure")

    def _show_preview_state(self, state):
        view = self.window.project_state.view
        previous = self.preview
        previous_adjustment = previous.adjustment if previous is not None else view.adjustment_id
        had_scans = previous is None or bool(previous.transforms)
        self.page.faces.cancel_pending_reads()
        self.page.faces.show_record(None)
        self.preview = state
        self.page.browser.model.show_catalogue_projection(state.objects)
        self.page.catalogue.show_timeline_projection(state.objects)
        self.page.faces.show_record(state.record, catalogue=state.catalogue)
        self.page.show_stage_panes(force=True)
        if previous_adjustment == state.adjustment and had_scans == bool(state.transforms):
            self.page.viewport.refresh_scene()
        else:
            self.page.viewport.show_scans(view)

    def _double_click(self, index):
        if index.isValid() and not self.window.files.read_only:
            row = self.rows[index.row()]
            if is_build_edit(row.operation) and has_replaceable_targets(row.operation):
                self.window.guard(partial(self._offer_edit, row), workspace="measure")

    def _open_row_menu(self, point):
        index = self.table.indexAt(point)
        if not index.isValid():
            return
        row = self.rows[index.row()]
        editable = not self.window.files.read_only and not is_project_input(row.operation)
        suppressed = row.status is OperationStatus.SUPPRESSED

        def command(kind, values=None):
            return partial(self.window.guard, partial(self._apply_change, row, kind, values), workspace="measure")

        entries = (
            ("Show the state after this", partial(self.window.guard, partial(self._read_row, index.row()), workspace="measure"), ""),
            ("Edit…", partial(self.window.guard, partial(self._offer_edit, row), workspace="measure")
             if editable and has_replaceable_targets(row.operation) else None,
             "Choose a replacement for an operand of this operation."),
            ("Unsuppress" if suppressed else "Suppress",
             command(TimelineCommand.SUPPRESS, {"suppressed": not suppressed}) if editable else None, ""),
            ("Delete", command(TimelineCommand.DELETE) if editable else None, ""),
        )
        action_menu(self.table, self.table.viewport().mapToGlobal(point), entries)

    def _offer_edit(self, row):
        view = self.window.project_state.view
        request = _TimelineRequest(view.root, self.history.history_version, row.operation.identity, row.number)
        steps = self._build_edit_steps(request) if is_build_edit(row.operation) else self._retarget_steps(request)
        self.window.edit_history.start_edit_work("Edit Measure operation", steps, workspace="measure", label="Edit operation")

    def _build_edit_steps(self, request):
        self.reads.cancel(stop_running=True)
        edit = yield CancellableStep("Reading geometry before this operation", lambda job: read_build_step_edit(
            request.root, request.version, request.operation, cancelled=job.cancelled))
        if edit is None:
            self.window.status("This operation has no single result to edit in place.", workspace="measure")
            return
        if not self._accept_preview(request):
            return
        if self.page.assembly.draft is not None:
            self.page.assembly.cancel(restore=False)
        self.page.choose_stage(MeasureStage.BUILD)
        self._show_preview_state(edit.state)
        number = next(index for index, row in enumerate(self.rows) if row.operation.identity == request.operation)
        with QSignalBlocker(self.table.selectionModel()):
            self.table.selectRow(number)
        self.current.setEnabled(True)
        self.page.assembly.begin_edit(edit, request.number)
        self.page.show_stage_panes(force=True)

    def apply_build_edit(self, edit, command):
        """Replay the edited worksheet as one history action."""
        self.window.files.require_writable()
        title = "Applying Build changes …"
        self.window.status_now(title, workspace="measure")
        self.window.edit_history.start_edit_work(title, self._edit_build_steps(edit, command), workspace="measure",
                                   label="Edit construction")

    def _edit_build_steps(self, edit, command):
        values = edit.edit_values(command)
        updated = yield CancellableStep(
            "Updating the Measure timeline",
            lambda job: change_measure_action(edit.root, edit.version, edit.operation.identity, TimelineCommand.EDIT,
                                              values, cancelled=job.cancelled),
            publishes_result=True,
        )
        if updated is not None:
            self.present_timeline_change(updated)

    def _retarget_steps(self, request):
        keys = (request.root, request.version, request.operation)
        operands = yield CancellableStep("Reading available targets", partial(_read_targets, keys))
        if not operands:
            self.window.status("No replacement is available at this point in the timeline.", workspace="measure")
            return
        title = "Edit Measure operation"
        selected = 0
        if len(operands) > 1:
            options = [Destination(index, item.label) for index, item in enumerate(operands)]
            choice = choose_destination(self.window, title, "Target to replace", options, confirm="Choose")
            if choice is None:
                return
            selected = choice.identity
        operand = operands[selected]
        accepted, value = self._replacement_dialog(title, operand)
        if not accepted:
            return
        self.show_current_state(reload=False)
        self.window.files.require_editable()
        updated = yield CancellableStep(
            "Updating the Measure timeline",
            lambda job: retarget_measure_action(*keys, operand.location, value, cancelled=job.cancelled),
            publishes_result=True,
        )
        if updated is not None:
            self.present_timeline_change(updated)

    def _replacement_dialog(self, title, operand):
        if operand.text is not None:
            value = ask_text(self.window, title, operand.label, operand.text, write_button="Apply")
            return value is not None, value
        options = [Destination(choice.identity, choice.label) for choice in operand.choices]
        if operand.selected is not None:
            value = choose_destinations(self.window, title, operand.label, options, operand.selected)
            return value is not None, value
        choice = choose_destination(self.window, title, f"Replacement for {operand.label}", options, confirm="Apply")
        return (False, None) if choice is None else (True, choice.identity)

    def _apply_change(self, row, kind, values):
        root = self.window.project_state.view.root
        version = self.history.history_version
        self.show_current_state(reload=False)
        labels = {TimelineCommand.DELETE: "Delete operation", TimelineCommand.SUPPRESS: "Change suppression"}
        self.page.run_edit("Updating the Measure timeline …", self._change_steps(root, version, row, kind, values),
                           label=labels.get(kind, "Edit operation"))

    def _change_steps(self, root, version, row, kind, values):
        updated = yield CancellableStep(
            "Updating the Measure timeline",
            lambda job: change_measure_action(root, version, row.operation.identity, kind, values, cancelled=job.cancelled),
            publishes_result=True,
        )
        if updated is not None:
            self.present_timeline_change(updated)

    def present_timeline_change(self, updated):
        """Replace the active catalogue and result after the saved update."""
        self.show_current_state(reload=False)
        self.window.project_state.publish_objects(updated.objects)
        self.page.faces.show_record(updated.record)
        self.page.face_search.refresh()
        self.refresh_timeline()
        if self.rows:
            self.table.selectRow(len(self.rows) - 1)
        message = (f"Timeline updated · {updated.skipped} not applied" if updated.skipped else "Timeline updated.")
        if updated.record is not None and FIND_SELECTION_CHANGED in updated.record.outdated_inputs:
            message += " Reopen Measure to recalculate the faces for this solution."
        self.window.status(message, workspace="measure")


def _read_targets(keys, job):
    if job.cancelled():
        return None
    targets = timeline_replacements(*keys)
    return None if job.cancelled() else targets


def _row_items(row):
    skipped = row.status is OperationStatus.UNAVAILABLE
    operation = row.label
    if skipped:
        if is_suppressed_source(row.reason):
            explanation = row.reason.removesuffix(".")
        elif row.geometry_unavailable:
            explanation = "geometry unavailable"
        else:
            explanation = "target no longer exists"
        operation += f" · ⚠ {explanation} · not applied"
    if row.status is OperationStatus.SUPPRESSED:
        operation += " · Suppressed"
    items = [QStandardItem(text) for text in (str(row.number), operation, row.target, row.value)]
    for item in items:
        if row.reason:
            item.setToolTip(row.reason)
        if skipped:
            font = item.font()
            font.setStrikeOut(True)
            item.setFont(font)
            item.setForeground(QBrush(test_colour("suspect")))
    return items
