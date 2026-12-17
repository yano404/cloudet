"""The table below the 3D view (every observation of the inputs, with which solution and which test its residual
and test are of) and the solution's state and weights lines the right-hand summary shows."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.project_selection import ObservationKey, OverlapKey
from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, RecordTable, RecordTableModel, RowFilter, numbered_records
from cloudet.gui.common.status_marks import test_colour
from cloudet.gui.register.observation_rows import TEST_NOTE, load_observation_rows
from cloudet.register.use_switch import set_note, set_use

__all__ = ["CLASS_WORDS", "ObservationsTable", "summary_lines"]

CLASS_WORDS = {"markers": "cones", "markers:sticker": "stickers", "markers:sticker:normal": "sticker normal",
               "markers:sticker:tangent": "sticker in-plane", "edges": "ICP overlaps",
               "photogrammetry": "photogrammetry"}
GREY = QColor(140, 140, 140)


def summary_lines(doc: dict | None) -> tuple[list[str], list[str]]:
    """Convergence and weight details for the Registration tooltips."""
    if not doc:
        return ["not adjusted yet"], []
    vce = (doc.get("params") or {}).get("variance_components")
    out = [f"converged: {'yes' if doc.get('converged') else 'NO'} · weights: {'estimated (VCE)' if vce else 'as given'}",
           f"{doc.get('iterations', '?')} iterations"]
    w = [f"{CLASS_WORDS.get(k, k)} {c['weight_scale']:.3f}" for k, c in (doc.get("classes") or {}).items()]
    return out, w


class ObservationsTable:
    """Display one row per observation, including before an adjustment
    (the residual and test columns empty then); choosing a kind shows that kind's input buttons above the table
    (Cones: Edit table… · Import…; Photogrammetry: Edit table… · Read file…; Stickers: none, Mark makes them)."""

    HEADERS = ("use", "type", "scans", "target · component", "residual", "σ obs", "p", "status", "note", "position", "photogrammetry")
    USE, P, STATUS, NOTE, POSITION, PHOTO = 0, 6, 7, 8, 9, 10
    FILTERS = (("All", None), ("Cones", "cone"), ("Stickers", "sticker"), ("ICP overlaps", "ICP overlap"),
               ("Photogrammetry", "photogrammetry"))

    def __init__(self, window):
        self.window = window
        self.kind = None
        self.position_filter = None
        self._detail = ""
        self._records_pending = True
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.group = QButtonGroup(self.widget)
        self.filter_buttons = {}
        for text, kind in self.FILTERS:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(kind is None)
            b.clicked.connect(lambda _=False, k=kind: self.window.guard(lambda: self.set_kind(k)))
            self.group.addButton(b)
            self.filter_buttons[kind] = b
        lay.addLayout(ActionRow(self.filter_buttons.values(), equal=True))
        self.position_caption = QLabel("")
        self.position_caption.setObjectName("muted")
        self.position_caption.hide()
        self.input_buttons = {}
        for label, kinds, fn, tip in (
                ("Edit table…", ("cone", "photogrammetry"), self.edit_table,
                 "Type, paste or read rows; each row checked before saving"),
                ("Import…", ("cone",), lambda: self.window.register_panes.inputs.import_cones(),
                 "Import cone coordinates from a file. Include a scan column for probe values per scan. "
                 "Reference coordinates use ID, X, Y, Z and σ."),
                ("Read file…", ("photogrammetry",), lambda: self.window.register_panes.inputs.read_photogrammetry(),
                 "Read a photogrammetry CSV, review its points and save them to this project.")):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.window.guard(f))
            self.input_buttons[label] = (b, kinds)
        self.actions = ActionRow((button for button, _ in self.input_buttons.values()), equal=True)
        row.addLayout(self.actions, 1)
        row.addWidget(self.position_caption)
        lay.addLayout(row)
        header_help = {
            self.PHOTO: "Paired photo point and the distance recorded when the pair was made.",
            self.P: (
                "Baarda's test compares this observation against all the others. Degrees of freedom: "
                "cone 3, ICP overlap 6, sticker normal 1, sticker in face 2. "
                "For an overlap between fixed scans, their poses are treated as exact. "
                "Check can show approximate p values from the fixed-weight test. "
                "Hover a value to see how it was calculated."
            ),
        }
        records = RecordTableModel(self.HEADERS, header_help=header_help)
        self.table = RecordTable(records, sortable=True, proxy=RowFilter(self._includes_observation))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        self.notes: dict = {}  # Overlaps and pairs keep the note until their use changes.
        records.edited.connect(lambda *edit: self.window.guard(lambda: self._changed(*edit)))
        self.table.selectionModel().selectionChanged.connect(self._remember_selection)
        self.table.clicked.connect(self._choose_overlap)
        self.table.activated.connect(self._choose_overlap)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        available = []
        for button, kinds in self.input_buttons.values():
            button.setEnabled(not self.window.files.read_only)
            if self.kind in kinds:
                available.append(button)
        self.actions.show_available_actions(available)

    def edit_table(self) -> None:
        """Open the input editor for the current observation kind."""
        self.window.register_panes.inputs.edit_table("photogrammetry" if self.kind == "photogrammetry" else "cones")

    def set_kind(self, kind) -> None:
        """Filter the table by observation kind and show its input actions."""
        self.kind = kind
        self.filter_buttons[kind].setChecked(True)
        self._sync_buttons()
        self._apply_filter()

    def set_position(self, pid):
        """Filter observations by position ID, or clear the position filter."""
        if pid != self.position_filter:
            self.position_filter = pid
            self._apply_filter()

    def records_changed(self):
        """Present modified inputs now or when the workspace is next shown."""
        self._records_pending = True
        if self.window.workspace == "register":
            self.show_pending_rows()

    def show_pending_rows(self):
        """Publish records changed while the workspace was hidden."""
        if not self._records_pending:
            return False
        self.fill()
        return True

    def fill(self) -> None:
        """Read the inputs and show diagnostics from the displayed solution."""
        window = self.window
        view = window.project_state.view
        if view.root is None or view.settings is None:
            return
        displayed = window.files.read_displayed_solution()
        registration = displayed.document
        try:
            rows = load_observation_rows(view.root, view.settings.registration, registration, scans=view.scans,
                                         read=window.files.read_and_track_problem, catalogue=view.catalogue)
        except (OSError, ValueError) as error:
            rows = []
            window.files.note_read_problem("Observations", error)
        else:
            window.files.note_read_problem("Observations", None)
        self._detail = f"{displayed.label} · residuals of the fit" if registration else "not adjusted: the inputs only"
        records = (self._table_row(identity, row) for identity, row in numbered_records(rows, lambda row: row.key))
        self.table.records.present_records(records)
        self._records_pending = False
        self._sync_buttons()
        self._apply_filter()

    @property
    def visible_observations(self):
        """Read only the observations that pass the current filter."""
        model = self.table.model()
        return [self.table.record_at(model.index(row, 0)) for row in range(model.rowCount())]

    def _includes_observation(self, index):
        observation = index.model().payload_for_record(index.data(KEY_ROLE))
        if self.kind is not None and observation.kind != self.kind:
            return False
        position = self.position_filter
        return position is None or position in observation.position_ids or not position and not observation.position_ids

    def _apply_filter(self):
        self.table.proxy.refresh_filter()
        scans = self.window.project_state.view.scans
        position = self.position_filter
        label = (scans.position_name(position) or "Not in a position") if position is not None else ""
        self.position_caption.setText(f"filtered: {label}" if label else "")
        self.position_caption.setVisible(bool(label))
        self.table.setColumnHidden(self.POSITION, self.kind not in (None, "cone", "sticker", "photogrammetry"))
        self.table.setColumnHidden(self.PHOTO, self.kind not in (None, "sticker"))
        header = self.table.horizontalHeader()
        rows = self.visible_observations
        used = sum(observation.status == "use" for observation in rows)
        header.setToolTip(f"{self._detail} · {len(rows)} rows · {used} used\n{TEST_NOTE}")
        header.moveSection(header.visualIndex(self.POSITION), 2 if self.kind == "sticker" else self.POSITION)
        header.moveSection(header.visualIndex(self.PHOTO), 5 if self.kind == "sticker" else self.PHOTO)
        self.table.resizeColumnsToContents()
        self.reflect_selection()

    def _table_row(self, identity, observation):
        view = self.window.project_state.view
        switchable = observation.switchable and not self.window.files.read_only
        use_tip = ("used by the next Adjust" if observation.use else
                   "left out of the next Adjust" if observation.switchable else
                   f"not switched here: {observation.status}")
        use = RecordCell(tooltip=use_tip, checked=observation.use, sort_value=int(observation.use),
                         enabled=switchable, checkable=switchable)
        status = ("* " if observation.differs else "") + observation.status
        if observation.kind == "sticker" and observation.photogrammetry == "—":
            status += " · no photogrammetry point"
        position = " · ".join(view.scans.position_name(key) or "—" for key in observation.position_ids)
        values = (observation.kind, observation.scans, observation.target, observation.residual,
                  observation.sigma, "", status, self.notes.get(observation.key, observation.note),
                  position, observation.photogrammetry)
        colour = None if observation.status == "use" else GREY
        cells = [use, *(RecordCell(value, value, colour=colour) for value in values)]
        if observation.source:
            cells[3] = replace(cells[3], tooltip=f"{observation.target}\nSource: {observation.source}")
        if observation.differs:
            cells[self.STATUS] = replace(
                cells[self.STATUS], tooltip=f"{status} — * the solution shown and the next Adjust treat it differently")
        if switchable:
            cells[self.NOTE] = replace(cells[self.NOTE], editable=True, tooltip="note (optional): why it is left out")
        cells[self.P] = self._probability_cell(observation)
        return RecordRow(identity, tuple(cells), observation)

    def _probability_cell(self, observation):
        probability = observation.p
        if probability is None:
            return RecordCell(tooltip=observation.test)
        level = self.window.project_state.view.settings.rules.test_level(probability)
        colour = test_colour(level) if level != "ok" and not observation.approximate_check else None
        return RecordCell(f"{probability:.2g}", f"p = {probability:g} · {observation.test}",
                          sort_value=probability, colour=colour)

    def _changed(self, identity, column, value, _role) -> None:
        if self.window.files.read_only:
            return
        observation = self.table.records.payload_for_record(identity)
        if observation is None:
            return
        key = observation.key
        window = self.window
        records = {"cone": ("markers",), "sticker": ("markers",), "photogrammetry": ("matches",)}.get(observation.kind, ())
        if column == self.USE:
            use = value in (Qt.Checked, Qt.Checked.value)
            if use == observation.use:
                return
            note = self.notes.pop(key, "" if use else observation.note)
            try:
                message = set_use(window.project_state.view.root, key, use, note)
            except (OSError, ValueError) as error:
                window.files.inputs_changed(records=records)  # the table as the files say
                raise UserError(f"not changed: {error}") from error
            window.status(message + " — applies at the next Adjust; Pre-check runs again", workspace="register")
            window.files.inputs_changed(records=records)
        elif column == self.NOTE:
            text = str(value).strip()
            if observation.note_editable:
                try:
                    window.status(set_note(window.project_state.view.root, key, text), workspace="register")
                except (OSError, ValueError) as error:
                    window.files.inputs_changed(records=records)
                    raise UserError(f"note not saved: {error}") from error
                window.files.inputs_changed(records=records)
            else:  # saved with the use change (an overlap or a pair left out takes it as its reason)
                self.notes[key] = text
                self.table.records.update_record(self._table_row(identity, observation))
                window.status("note kept: it is saved as the reason when the use is unticked", workspace="register")

    def select_keys(self, keys) -> int:
        """The rows of ``keys`` selected (the tree's choice shown in the table); returns how many."""
        keys = set(keys)
        readings = {key[3] for key in keys if key[0] == "cone" and len(key) == 4}
        table = self.table
        model = table.model()
        indexes = []
        for row in range(model.rowCount()):
            index = model.index(row, 0)
            observation = table.record_at(index)
            if observation.key in keys or observation.key[:3] in keys or observation.reading_id in readings:
                indexes.append(index)
        select_rows(table.selectionModel(), indexes)
        if indexes:
            table.scrollTo(indexes[0])
        return len(indexes)

    def selected_keys(self) -> list:
        """Return the observation keys selected in the table."""
        return [self.table.record_at(index).key for index in self.table.selectionModel().selectedRows()]

    def _remember_selection(self) -> None:
        if self.table.records.presenting or self.table.proxy.updating:
            return
        selected = self.selected_keys()
        if set(selected) == self._projected_keys() or any(key[0] == "overlap" for key in selected):
            return
        state = self.window.project_state
        visible = {row.key for row in self.visible_observations}
        hidden = tuple(key for key in state.selection.of_type(ObservationKey) if key.record not in visible)
        chosen = tuple(ObservationKey(key) for key in selected)
        state.update_selection((ObservationKey, OverlapKey), chosen + hidden, current=next(iter(chosen), None))

    def _choose_overlap(self, index):
        observation = self.table.record_at(index)
        if observation is not None and observation.key[0] == "overlap":
            self.window.guard(lambda: self.window.register_panes.select_overlap(observation.key[1:], switch_filter=False))

    def reflect_selection(self, *, reveal_overlap=False):
        """Show the shared observation or overlap wherever it passes the filter."""
        overlap = self.window.project_state.selection.first(OverlapKey)
        if reveal_overlap and overlap is not None:
            self.set_position(None)
            if self.kind not in (None, "ICP overlap"):
                self.set_kind("ICP overlap")
        keys = self._projected_keys()
        if keys != set(self.selected_keys()):
            self.select_keys(keys)

    def _projected_keys(self):
        selection = self.window.project_state.selection
        overlap = selection.first(OverlapKey)
        records = {key.record for key in selection.of_type(ObservationKey)}
        return {row.key for row in self.visible_observations if row.key in records
                or (overlap is not None and row.key[0] == "overlap" and overlap.matches(row.key[1:]))}
