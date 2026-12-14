"""Install and switch the Register workspace's panes."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QPushButton,
    QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from cloudet.gui.project_selection import OverlapKey, ScanKey
from cloudet.gui.common.commands import CommandButton
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, report_table
from cloudet.gui.common.docks import Pane, PaneLayout
from cloudet.gui.common.notices import ADD_SCANS_PROMPT, PrerequisiteNotice
from cloudet.gui.register.overlap_connections import PRECHECK_STALE
from cloudet.gui.register.comparison import CompareView
from cloudet.gui.register.face_review import FaceReviewView
from cloudet.gui.register.inputs import Inputs
from cloudet.gui.register.objects import ObjectsTab
from cloudet.gui.register.observations import ObservationsTable
from cloudet.gui.register.positions import Positions
from cloudet.gui.register.precheck_view import PrecheckView
from cloudet.gui.register.settings import RegisterSettings
from cloudet.gui.register.solutions import SolutionsTab
from cloudet.gui.register.summary import SummaryPanel

from .precheck_control import PrecheckControl


REGISTER_LAYOUT = PaneLayout("register", (
    Pane("browser", "Browser", Qt.LeftDockWidgetArea, width=300),
    Pane("observations", "Observations", Qt.BottomDockWidgetArea, height=300),
    Pane("review", "Review", Qt.BottomDockWidgetArea, scroll=False,
         help="Choose a face of an overlap in the Positions tab."),
    Pane("precheck", "Pre-check", Qt.BottomDockWidgetArea, help="Run Pre-check to see how the scans are linked."),
    Pane("compare", "Compare", Qt.BottomDockWidgetArea, help="Choose two solutions in the Solutions tab."),
    Pane("registration", "Registration", Qt.RightDockWidgetArea, width=300, scroll=False),
))


def register_file_actions(window):
    """Declare the file commands available while editing Register."""
    return (("rules_action", "Name rules…", window.name_rules.edit),)


class RegisterPanes:
    """Connect register panes to the window and their current selection."""

    def __init__(self, window):
        self.window = window
        self.overlap_faces = {}
        self.precheck = PrecheckControl(window, self.overlap_faces)
        self._visible_precheck = None
        self._waiting_to_present = {}
        window.lifetime.detach.callback(self._waiting_to_present.clear)

    def build(self) -> None:
        """Build the browser, diagnostic docks and registration summary."""

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.inputs = Inputs(self.window)
        self.objects_tab = ObjectsTab(self.window)
        self.scans_tab = Positions(self.window)
        self.solutions_tab = SolutionsTab(self.window)
        self.register_settings = RegisterSettings(self.window)
        self.tabs.addTab(self.objects_tab.page, "Objects")
        self.tabs.addTab(self.scans_tab.page, "Positions")
        self.tabs.addTab(self.solutions_tab.page, "Solutions")
        self.tabs.addTab(self.register_settings.page, "Settings")
        self.tabs.currentChanged.connect(lambda _i: self.window.guard(self.on_tab))
        ll.addWidget(self.tabs, 1)
        self._build_browser_card(ll)

        self.face_review = FaceReviewView(self.window)
        self.table = ObservationsTable(self.window)
        self.summary = SummaryPanel(self.window, self._show_precheck)
        self.open_mark = QPushButton("Open Mark")
        self.open_mark.clicked.connect(lambda: self.window.set_workspace("mark"))
        self.scan_prompt = PrerequisiteNotice((self.open_mark,))
        self.precheck_view = PrecheckView()
        for chooser in (self.precheck_view, self.summary.connections):
            chooser.overlap_chosen.connect(lambda pair: self.window.guard(lambda: self.select_overlap(pair)))
        self.compare_view = CompareView(self.window)
        ds = self.window.dockset
        ds.after_pane_reveal(lambda name: self.window.guard(lambda: self._pane_revealed(name)))
        ds.add("browser", left)
        ds.add("observations", self.table.widget)
        self.review_dock = ds.add("review", self.face_review)
        self.face_review.attach_dock(self.review_dock)
        ds.add("precheck", self.precheck_view)
        ds.add("compare", self.compare_view)
        self.register_right = QStackedWidget()
        self.register_right.addWidget(self.summary.widget)
        self.register_right.addWidget(self.scans_tab.position_card)
        ds.add("registration", self.register_right)
        self.precheck_dock = ds.docks["precheck"]
        self.compare_dock = ds.docks["compare"]
        self.window.project_state.subscribe(self._project_changed)
        self.window.files.precheck_requested.connect(self._request_precheck)
        self.window.files.solution_saved.connect(self._select_saved_solution)

    def reveal(self, pane, selection):
        """Show the browser page and the record requested by another workspace."""
        if pane == "review" and isinstance(selection, ScanKey):
            self.tabs.setCurrentWidget(self.scans_tab.page)
            self.scans_tab.open_scan_review(selection.identity)
        elif pane == "objects":
            self.tabs.setCurrentWidget(self.objects_tab.page)
        elif pane == "solutions":
            self.tabs.setCurrentWidget(self.solutions_tab.page)

    def _request_precheck(self, force):
        if force or self.precheck.stale():
            self.precheck.after_reload()

    def _select_saved_solution(self, identity):
        self.solutions_tab.refresh(select=identity)

    def _project_changed(self, fields):
        if fields & {"registration", "solution", "pending", "input_revision", "catalogue_objects",
                     "catalogue_photo", "catalogue_markers", "catalogue_matches"}:
            self.table.records_changed()
        if self.window.workspace != "register":
            return
        if fields & {"project", "scans"}:
            self._present_scan_prompt()
            self.sync_buttons()
        if "overlap" in fields:
            self._reflect_overlap()
        if fields & {"network_check", "scans"}:
            self._reflect_precheck()
        if fields & {"registration", "solution", "pending"}:
            self.summary.fill()
        page = self.tabs.currentWidget()
        if page is self.objects_tab.page and fields & {
                "catalogue_objects", "catalogue_photo", "catalogue_markers", "catalogue_matches",
                "catalogue_mark_planes", "catalogue_references", "settings", "scans", "registration"}:
            self.objects_tab.refresh()
        if page is self.scans_tab.page and "input_revision" in fields:
            self.scans_tab.refresh()

    def select_overlap(self, pair, *, switch_filter=True):
        """Reveal the overlap chosen in a diagnostic pane or the 3D view."""
        self.tabs.setCurrentWidget(self.scans_tab.page)
        row = self.scans_tab.row(pair)
        if row is None:
            self.window.status("This overlap is no longer available in Positions.", workspace="register")
            return
        if switch_filter:
            self.table.set_kind("ICP overlap")
        self.window.project_state.select_overlap(row.pair)

    def show_connections(self, result):
        """Refresh the diagram and selected Pre-check row from the shared selection."""
        selection = self.window.project_state.selection.first(OverlapKey)
        self.summary.connections.show_result(result)
        self.summary.connections.choose(selection)
        self.precheck_view.choose_overlap(selection)

    def _reflect_overlap(self):
        selection = self.window.project_state.selection.first(OverlapKey)
        self.summary.connections.choose(selection)
        self.table.reflect_selection(reveal_overlap=True)
        self.precheck_view.choose_overlap(selection)
        self.scans_tab.reflect_overlap(selection)
        review = self.face_review
        if review.look is not None and (selection is None or not selection.matches((review.look.source, review.look.target))
                                        or (selection.face, selection.placement) != (review.face_index, review.placement)):
            self.review_left_behind()

    def enter(self) -> None:
        """Refresh the active tab before showing results received while away."""
        self._present_scan_prompt()
        if self.table.show_pending_rows():
            self.summary.fill()
        self.on_tab()
        self._reflect_precheck()
        if self.precheck.result is None:
            self.precheck.after_reload()
        for command in tuple(self._waiting_to_present):
            self.present_waiting_result(command)
        self.sync_buttons()

    def _present_scan_prompt(self):
        view = self.window.project_state.view
        empty = view.root is not None and not view.scans
        self.open_mark.setEnabled(not self.window.files.read_only)
        self.scan_prompt.show_message(ADD_SCANS_PROMPT if empty else "", self.open_mark)

    def _show_precheck(self):
        self.show_centre(self.precheck_view)
        self._reflect_precheck()
        self.precheck.run(explicit=True)

    def _reflect_precheck(self):
        view = self.window.project_state.view
        check = view.network_check
        if not view.scans:
            self._visible_precheck = None
            self.summary.set_blocker()
            self.precheck_view.show_empty()
            return
        if check is self._visible_precheck:
            return
        self._visible_precheck = check
        result = check.result
        if check.problem or check.checking:
            self.summary.set_blocker(check.problem)
            if result is not None:
                note = "of the settings or inputs before: Pre-check stopped" if check.problem else (
                    "of the settings or inputs before, computing again")
                self._mark_precheck(note, current=False)
            return
        if result is None or check.versions != self.window.project_state.registration_versions():
            return
        self.scans_tab.card.update_pose()
        self.objects_tab.show_precheck_feedback(result)
        self.summary.set_blocker("" if result.ok else result.reason)
        self.precheck_view.show_result(result, check.previous, view.settings.registration)
        self._mark_precheck("before adjusting", current=True)
        self.show_connections(result)
        self.summary.fill()

    def _mark_precheck(self, note, *, current):
        self.window.project_state.show_diagnostic("precheck", note, stale_reason="" if current else PRECHECK_STALE)
        self.summary.connections.set_current(current)

    def present_result(self, command, show, *, current, reveal=None):
        """Show an active result or keep its data until the workspace can display it."""
        self.discard_presentation(command)
        if self.window.workspace == "register" and (reveal is None or self.window.dockset.accepts_reveal(reveal)):
            show(True)
        else:
            self._waiting_to_present[command] = show, current, reveal

    def present_waiting_result(self, command):
        """Use a deferred result that still applies and is ready for display."""
        if self.window.workspace != "register":
            return False
        waiting = self._waiting_to_present.get(command)
        if waiting is None:
            return False
        show, current, reveal = waiting
        if reveal is not None and not self.window.dockset.accepts_reveal(reveal):
            return False
        self.discard_presentation(command)
        if not current():
            return False
        show(False)
        return True

    def _pane_revealed(self, name):
        for command, (_, _, reveal) in tuple(self._waiting_to_present.items()):
            if reveal is not None and reveal.name == name:
                self.present_waiting_result(command)

    def discard_presentation(self, command):
        """Forget a result superseded by a new display of the same command."""
        self._waiting_to_present.pop(command, None)

    def sync_buttons(self):
        """Refresh controls only for the active Register workspace."""
        if self.window.workspace == "register":
            self.summary.sync_buttons()
            if self.tabs.currentWidget() is self.solutions_tab.page:
                self.solutions_tab.refresh_compare_command()

    def _build_browser_card(self, layout):
        self.card = QLabel("")
        self.card.setObjectName("card")
        self.card.setWordWrap(True)
        self.card.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.card_box = QWidget()
        self.card_box.hide()
        cb = QVBoxLayout(self.card_box)
        cb.setContentsMargins(0, 0, 0, 0)
        cb.addWidget(self.card)
        self.card_table = report_table(("",) * 5, stretch_last=True)
        self.card_table.setMaximumHeight(150)
        self.card_table.setVisible(False)
        self.card_table.selectionModel().selectionChanged.connect(lambda: self.window.guard(self._card_row_chosen))
        self._card_table_fn = None
        cb.addWidget(self.card_table)
        self.card_buttons = QHBoxLayout()
        cb.addLayout(self.card_buttons)
        layout.addWidget(self.card_box)

    def on_tab(self) -> None:
        if self.window.workspace != "register" or self.window.project_state.view.root is None:
            return
        with self.window.view3d.rendering_held(), self.window.placed_view.replacing_focus():
            self._prepare_tab()
            page = self.tabs.currentWidget()
            for tab in (self.objects_tab, self.scans_tab, self.solutions_tab, self.register_settings):
                if tab.page is page:
                    tab.shown()
                    return

    def _prepare_tab(self):
        self.review_left_behind()
        self.set_card("")
        self.register_right.setCurrentWidget(self.summary.widget)
        self.table.set_position(None)

    def show_centre(self, widget) -> None:
        """A pane brought forward: the Pre-check's or Compare's dock (None: nothing to bring)."""
        if widget is self.precheck_view:
            self.window.dockset.raise_("precheck")
        elif widget is self.compare_view:
            self.window.dockset.raise_("compare")

    def review_left_behind(self) -> None:
        """The face's Review no longer of the current selection (another row or tab chosen): its dock says what it
        shows is not the current selection, greyed; its section lines leave the 3D view."""
        fr = self.face_review
        fr.abandon_calculation()
        if fr.look is not None and fr.matches_selection:
            fr.mark_current(False)
            self.window.placed_view.set_overlay_lines([])

    def set_card(self, text: str, buttons=(), *, check=None, table=None, tip: str = "") -> None:
        """The card below the tabs: ``text`` (rich text allowed), its buttons [(label, fn, tip)], for an
        observation its use check box ``check`` = (checked, fn(on)) — the same switch as the table's — and a table
        ``table`` = (headers, rows of texts, fn(row index) when a row is chosen, colours per row or None)."""
        self.card.setText(text)
        self.card.setToolTip(tip)  # settings and reasons: on hovering (the card says the conclusions)
        self._present_card_rows(table)
        while self.card_buttons.count():
            w = self.card_buttons.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.card_button = {}
        self.card_check = None
        if check is not None:
            cb = QCheckBox("use")
            cb.setChecked(bool(check[0]))
            cb.setEnabled(not self.window.files.read_only)
            cb.setToolTip("The use check of the OBSERVATIONS table: applies at the next Adjust (a note, the optional "
                          "reason, is written in the table's note column)")
            cb.toggled.connect(lambda on, f=check[1]: self.window.guard(lambda: f(on)))
            self.card_buttons.addWidget(cb)
            self.card_check = cb
        for entry in buttons:
            if isinstance(entry, QAction):
                button = CommandButton(entry)
            else:
                label, run, tip = entry
                button = QPushButton(label)
                button.setToolTip(tip)
                button.clicked.connect(lambda _=False, invoke=run: self.window.guard(invoke))
            self.card_buttons.addWidget(button)
            self.card_button[button.text()] = button
        self.card_box.setVisible(bool(text or table is not None or self.card_buttons.count()))

    def _present_card_rows(self, content):
        table = self.card_table
        table.clearSelection()
        if content is None:
            table.hide()
            table.records.present_records(())
            self._card_table_fn = None
            return
        headers, rows, command, colours = (list(content) + [None])[:4]
        for column, heading in enumerate(headers):
            table.records.describe_column(column, heading)
        records = []
        for index, row in enumerate(rows):
            colour = QColor(colours[index]) if colours is not None and colours[index] else None
            cells = tuple(RecordCell(str(value), str(value), colour=colour if column == 0 else None)
                          for column, value in enumerate(row))
            records.append(RecordRow(index, cells))
        table.records.present_records(records)
        table.resizeColumnsToContents()
        table.show()
        self._card_table_fn = command

    def _card_row_chosen(self) -> None:
        rows = self.card_table.selectionModel().selectedRows()
        if rows and self._card_table_fn is not None and not self.card_table.records.presenting:
            index = rows[0].data(KEY_ROLE)
            overlap = self.window.project_state.selection.first(OverlapKey)
            if overlap is None or overlap.face != index:
                self._card_table_fn(index)
