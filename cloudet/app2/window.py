"""The new window's frame (layout design 2026-12-01): the top row (Mark / Register / Measure, the solution in use, the
frame) and, in Register, its panes as docks with a title (12-02 noon, :mod:`cloudet.app2.docks`): on the left the
tabs (Objects / Scans / Solutions) with the selected thing's card below, the 3D view, below it OBSERVATIONS, a
face's Review, the Pre-check's table and Compare (tabbed), on the right REGISTRATION; the status line at the bottom.
The View menu opens a closed dock again and resets the layout; each workspace keeps its own.

Register has its own docks and 3D view. Mark uses the shared editing panels.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QDockWidget,
    QInputDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from cloudet.data.presence import ProjectPresence
from cloudet.data.project_state import ProjectState
from cloudet.mark.sticker_export import pending_export_message
from cloudet.gui.common.frame import (
    CARD_STYLE, DOCK_SEPARATOR_STYLE, WORKSPACES, ViewMenu, WindowToolbar, WorkspaceLayout, WorkspaceNavigation,
    WorkspacePages,
)
from cloudet.gui.common.messages import WindowActions, show_status
from cloudet.gui.common.viewport import View3D
from cloudet.ui.errors import UserError, report_exception

__all__ = ["NewWindow", "run"]

class _WorkspacePages(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.currentChanged.connect(self.updateGeometry)

    def minimumSizeHint(self):  # noqa: N802 (Qt)
        page = self.currentWidget()
        return super().minimumSizeHint() if page is None else page.minimumSizeHint().expandedTo(page.minimumSize())


class NewWindow(QMainWindow):
    def __init__(self, project_dir: str | Path):
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            # Offscreen Qt cannot reparent native siblings when a dock floats.
            QCoreApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
        super().__init__()
        self.closed = False
        self.workspace = "register"
        self.mark_host = None
        self.name_rules_dialog = None
        self.actions = WindowActions(self, self.status, self._mark_action_in_progress)
        self.reference_frame = os.environ.get("CLOUDET_WINDOW_FRAME") == "reference"
        self.project_state = ProjectState()
        self.project_state.subscribe(self._project_changed)
        self._project_presence = ProjectPresence()
        self.precheck_result = None  # the last Pre-check (cloudet.registration.precheck.PreCheck)
        self.precheck_key = None  # what it was computed for (settings and inputs)
        self.precheck_before = None  # the Pre-check before it (for other settings or inputs)
        self.jobs: dict = {}  # "precheck" | "adjust" | "check" -> its running worker
        self._deferred_finishes = []
        self._mark_commands = 0
        self.face_cache: dict = {}  # the overlaps' faces found by Pre-check (they depend on the ICP result only)
        self.face_d_cache: dict = {}  # a face's d from the ICP's 2 mm points, per ICP result, face and placement
        self._queued: dict = {}  # a job asked again while it ran: (fn, done) run after it
        self.setWindowTitle("cloudet (new window)")
        self.resize(1240, 700)
        self.setStyleSheet(CARD_STYLE + DOCK_SEPARATOR_STYLE)

        from cloudet.app2.docks import DockSet

        if self.reference_frame:
            from cloudet.app2.reference_view import View3D as ReferenceView
            self._build_reference_toolbar()
            self.view3d = ReferenceView(self)
            self.pages = _WorkspacePages()
        else:
            toolbar = WindowToolbar(self, self._select_workspace)
            self.ws_group, self.ws_buttons = toolbar.group, toolbar.buttons
            self.mark_path, self.run_label, self.frame_label = toolbar.mark_path, toolbar.solution, toolbar.frame
            self.view3d = View3D(self)
            self.pages = WorkspacePages()
        self.other_page = QLabel("")
        self.other_page.setAlignment(Qt.AlignCenter)
        self.other_page.setWordWrap(True)
        self.pages.addWidget(self.view3d)
        self.pages.addWidget(self.other_page)
        self.setCentralWidget(self.pages)
        self.dockset = DockSet(self)
        self._build_register()
        self.layout_states = WorkspaceLayout(self, self.dockset, self.REGISTER_LAYOUT)
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
            {"mark": self._enter_mark, "register": self._enter_register, "measure": self._enter_measure},
        )
        self._build_view_menu()
        if self.reference_frame:
            for number, workspace in enumerate(WORKSPACES, 1):
                QShortcut(QKeySequence(f"Ctrl+{number}"), self,
                          lambda workspace=workspace: self._select_workspace(workspace))
        self.statusBar().showMessage("Ready")
        self._layout_ready = False
        self.open_project(project_dir)
        if self.reference_frame:
            self._sizes_pending = not self.dockset.restore("register")
            if self._sizes_pending:
                self.reset_layout()
            self.dockset.show_workspace(self.workspace)
        else:
            self.layout_states.initialize(self.workspace)
        self._layout_ready = True
        self.set_workspace(self.workspace)

    def _select_workspace(self, workspace):
        self.guard(lambda: self.set_workspace(workspace))

    def _build_reference_toolbar(self):
        top = QToolBar("Workspace")
        top.setObjectName("n2_top")
        top.setMovable(False)
        top.setFloatable(False)
        top.toggleViewAction().setVisible(False)
        row_widget = QWidget()
        row_widget.setLayout(self._build_top())
        top.addWidget(row_widget)
        self.addToolBar(Qt.TopToolBarArea, top)

    # ---------------------------------------------------------------- frame

    def _build_top(self) -> QHBoxLayout:
        row = QHBoxLayout()
        title = QLabel("<b>Workspace</b>")
        row.addWidget(title)
        self.ws_group = QButtonGroup(self)
        self.ws_buttons = {}
        for ws in WORKSPACES:
            b = QPushButton(ws.capitalize())
            b.setCheckable(True)
            b.setFlat(True)
            b.clicked.connect(lambda _=False, w=ws: self.guard(lambda: self.set_workspace(w)))
            self.ws_group.addButton(b)
            self.ws_buttons[ws] = b
            row.addWidget(b)
        self.ws_buttons["register"].setChecked(True)
        row.addStretch()
        self.mark_path = QLabel("")
        self.mark_path.setObjectName("muted")
        self.mark_path.hide()
        row.addWidget(self.mark_path)
        self.run_label = QLabel("")
        row.addWidget(self.run_label)
        self.frame_label = QLabel("")
        self.frame_label.hide()
        self.frame_label.setObjectName("muted")
        row.addWidget(self.frame_label)
        return row

    REGISTER_LAYOUT = {
        "areas": {"left": ["browser"], "right": ["registration"],
                  "bottom": ["observations", "review", "precheck", "compare"]},
        "sizes": {"browser": (300, None), "registration": (300, None), "observations": (None, 300)},
    }

    def _build_register(self) -> None:
        """Register's panes, each a dock (:mod:`cloudet.app2.docks`)."""
        from cloudet.app2.inputs import Inputs
        from cloudet.app2.objects_tab import ObjectsTab
        from cloudet.app2.panels import ObservationsTable
        from cloudet.app2.precheck_view import PrecheckView
        from cloudet.app2.solutions_tab import CompareView
        from cloudet.app2.summary import SummaryPanel
        from cloudet.gui.register.positions import Positions
        from cloudet.app2.register_settings import RegisterSettings

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.inputs = Inputs(self)
        self.objects_tab = ObjectsTab(self)
        self.scans_tab = Positions(self)
        from cloudet.app2.solutions_tab import SolutionsTab

        self.solutions_tab = SolutionsTab(self)
        self.register_settings = RegisterSettings(self)
        self.tabs.addTab(self.objects_tab.page, "Objects")
        self.tabs.addTab(self.scans_tab.page, "Positions")
        self.tabs.addTab(self.solutions_tab.page, "Solutions")
        self.tabs.addTab(self.register_settings.page, "Settings")
        self.tabs.currentChanged.connect(lambda _i: self.guard(self.on_tab))
        ll.addWidget(self.tabs, 1)
        self.card = QLabel("")
        self.card.setObjectName("card")
        self.card.setWordWrap(True)
        self.card.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.card_box = QWidget()
        cb = QVBoxLayout(self.card_box)
        cb.setContentsMargins(0, 0, 0, 0)
        cb.addWidget(self.card)
        from PySide6.QtWidgets import QAbstractItemView, QTableWidget

        self.card_table = QTableWidget(0, 0)  # a table on the card (R3: an overlap's faces), shown when given
        self.card_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.card_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.card_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.card_table.verticalHeader().setVisible(False)
        self.card_table.horizontalHeader().setStretchLastSection(True)
        self.card_table.setMaximumHeight(150)
        self.card_table.setVisible(False)
        self.card_table.itemSelectionChanged.connect(lambda: self.guard(self._card_row_chosen))
        self._card_table_fn = None
        cb.addWidget(self.card_table)
        self.card_buttons = QHBoxLayout()
        cb.addLayout(self.card_buttons)
        ll.addWidget(self.card_box)

        from cloudet.gui.register.face_review import FaceReviewView

        self.face_review = FaceReviewView(self)  # R3: a face's Review
        self.table = ObservationsTable(self)
        self.summary = SummaryPanel(self)
        for text, fn in (("Pre-check", self.show_precheck), ("Adjust", self.adjust), ("Check", self.check),
                         ("Save solution…", self.save_solution)):
            self.summary.buttons[text].clicked.connect(lambda _=False, f=fn: self.guard(f))
        self.precheck_view = PrecheckView(self)
        self.compare_view = CompareView(self)
        ds = self.dockset
        ds.add("browser", "Browser", left)
        ds.add("observations", "Observations", self.table.widget)
        # The old window keeps this VTK dock open. Closing it in the new window
        # has crashed on macOS, so keep the same restriction here.
        self.review_dock = ds.add("review", "Review", self.face_review, scroll=False, closable=False)
        self.face_review.attach_dock(self.review_dock)
        ds.add("precheck", "Pre-check", self.precheck_view)
        ds.add("compare", "Compare", self.compare_view)
        self.register_right = QStackedWidget()
        self.register_right.addWidget(self.summary.widget)
        self.register_right.addWidget(self.scans_tab.position_card)
        ds.add("registration", "Registration", self.register_right, scroll=False)
        ds.mark("review", "Choose a face of an overlap in the Positions tab.")
        ds.mark("compare", "Choose two solutions in the Solutions tab.")
        ds.mark("precheck", "Run Pre-check to see how the scans are linked.")
        self.precheck_dock = ds.docks["precheck"]
        self.compare_dock = ds.docks["compare"]

    MENU_TITLES = {"browser": "Browser", "observations": "Observations", "review": "Review",
                   "precheck": "Pre-check", "compare": "Compare", "registration": "Registration"}

    def _build_view_menu(self) -> None:
        self.project_menu = self.menuBar().addMenu("Project")
        self.rules_action = self.project_menu.addAction("Name rules…")
        self.rules_action.triggered.connect(lambda: self.guard(self.edit_name_rules))
        self.mark_menu_actions = []
        if not self.reference_frame:
            controls = ViewMenu(self, self.dockset, self.MENU_TITLES, lambda: self.guard(self.reset_layout))
            self.view_menu, self.menu_actions = controls.menu, controls.actions
            self.layout_separator, self.reset_layout_action = controls.separator, controls.reset_action
            return
        menu = self.menuBar().addMenu("View")
        self.view_menu = menu
        self.menu_actions: dict = {}
        for name, title in self.MENU_TITLES.items():
            dock = self.dockset.docks[name]
            if dock.features() & QDockWidget.DockWidgetClosable:
                act = dock.toggleViewAction()
                act.setText(title)
                menu.addAction(act)
            else:
                act = menu.addAction(title)
                act.triggered.connect(lambda _checked=False, n=name: self.dockset.raise_(n))
            self.menu_actions[name] = act
        self.layout_separator = menu.addSeparator()
        self.mark_menu_actions = []
        self.reset_layout_action = menu.addAction("Reset layout")
        self.reset_layout_action.setToolTip("Restore the panes to the default layout (this workspace's layout "
                                            "forgotten)")
        self.reset_layout_action.triggered.connect(lambda: self.guard(self.reset_layout))

    def reset_layout(self) -> None:
        """View › Reset layout: the workspace's docks as the layout design has them, its saved layout forgotten."""
        if self.workspace == "mark" and self.mark_host is not None:
            self.mark_host.workspace_panel.reset_layout()
            return
        ws = "register"
        if not self.reference_frame:
            self.layout_states.reset(ws)
            self.dockset.show_workspace(self.workspace)
            return
        self.dockset.forget(ws)
        self._arrange(ws)
        self.dockset.show_workspace(self.workspace if getattr(self, "_layout_ready", False) else ws)

    def _arrange(self, ws: str) -> None:
        if not self.reference_frame:
            self.layout_states.arrange(ws)
            return
        size = self.size()
        self.dockset.arrange(self.REGISTER_LAYOUT)
        self.dockset.show_workspace(ws)
        self.resize(size)

    def showEvent(self, ev):  # noqa: N802 (Qt's name)
        super().showEvent(ev)
        if not self.reference_frame:
            self.layout_states.shown()
            return
        QTimer.singleShot(0, self.dockset.bring_back_lost)  # floating docks placed once shown: on a screen?
        if getattr(self, "_sizes_pending", False):  # the layout design's sizes, now that the window has its own
            self._sizes_pending = False
            QTimer.singleShot(0, lambda: self.dockset.apply_sizes(self.REGISTER_LAYOUT))

    def set_card(self, text: str, buttons=(), *, check=None, table=None, tip: str = "") -> None:
        """The card below the tabs: ``text`` (rich text allowed), its buttons [(label, fn, tip)], for an
        observation its use check box ``check`` = (checked, fn(on)) — the same switch as the table's — and a table
        ``table`` = (headers, rows of texts, fn(row index) when a row is chosen, colours per row or None)."""
        from PySide6.QtGui import QBrush, QColor
        from PySide6.QtWidgets import QCheckBox, QTableWidgetItem

        self.card.setText(text)
        self.card.setToolTip(tip)  # settings and reasons: on hovering (the card says the conclusions)
        t = self.card_table
        t.blockSignals(True)
        if table is None:
            t.setVisible(False)
            t.setRowCount(0)
            self._card_table_fn = None
        else:
            headers, rows, fn, colours = (list(table) + [None])[:4]
            t.setColumnCount(len(headers))
            t.setHorizontalHeaderLabels(list(headers))
            t.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    it = QTableWidgetItem(str(v))
                    it.setToolTip(str(v))
                    if j == 0 and colours is not None and colours[i]:
                        it.setForeground(QBrush(QColor(colours[i])))
                    t.setItem(i, j, it)
            t.resizeColumnsToContents()
            t.setVisible(True)
            self._card_table_fn = fn
        t.blockSignals(False)
        while self.card_buttons.count():
            w = self.card_buttons.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.card_button = {}
        self.card_check = None
        if check is not None:
            cb = QCheckBox("use")
            cb.setChecked(bool(check[0]))
            cb.setEnabled(not self.read_only)
            cb.setToolTip("The use check of the OBSERVATIONS table: applies at the next Adjust (a note, the optional "
                          "reason, is written in the table's note column)")
            cb.toggled.connect(lambda on, f=check[1]: self.guard(lambda: f(on)))
            self.card_buttons.addWidget(cb)
            self.card_check = cb
        for label, fn, tip in buttons:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.guard(f))
            self.card_buttons.addWidget(b)
            self.card_button[label] = b

    def _card_row_chosen(self) -> None:
        rows = self.card_table.selectionModel().selectedRows()
        if rows and self._card_table_fn is not None:
            self._card_table_fn(rows[0].row())

    def set_workspace(self, workspace: str) -> None:
        """Show a workspace if the current page can be left."""
        if self.reference_frame:
            self._set_reference_workspace(workspace)
            return
        self.navigation.select(self.workspace, workspace)
        self._update_workspace_menu(workspace=self.workspace)

    def _highlight_workspace(self, workspace):
        self.ws_buttons[workspace].setChecked(True)

    def _may_enter_workspace(self, workspace):
        return workspace != "mark" or not self.read_only

    def _leave_workspace(self, workspace):
        if workspace == "mark" and self.mark_host is not None:
            if not self.mark_host.confirm_leave():
                return False
            self.mark_host.workspace_panel.save_current_layout()
            self.mark_host.workspace_panel.hide_floating()
            self.mark_host.activate_shortcuts(False)
        if workspace == "register" and self.layout_states.ready:
            self.dockset.save(workspace)
        return True

    def _activate_workspace(self, workspace, *, changed):
        if workspace != "mark":
            self.mark_path.hide()
        self.workspace = workspace
        self.frame_label.setVisible(workspace == "mark")
        if changed:
            self.statusBar().clearMessage()
        self._highlight_workspace(workspace)

    def _enter_register(self, *, changed):
        self.pages.setCurrentWidget(self.view3d)
        if not self.layout_states.ready:
            return
        if changed and not self.dockset.restore("register"):
            self.layout_states.arrange("register")
        self.dockset.show_workspace("register")
        if changed:
            self.on_tab()

    def _enter_mark(self, *, changed):
        self.dockset.show_all(False)
        self._show_mark(changed)
        self.mark_path.show()

    def _enter_measure(self, *, changed):
        self.dockset.show_all(False)
        self.pages.setCurrentWidget(self.other_page)
        self.other_page.setText("Measure is not available in the window yet.")
        if changed:
            self.reload_registration()

    def _update_workspace_menu(self, workspace):
        for name, action in self.menu_actions.items():
            action.setVisible(self.dockset.workspace_of[name] == workspace)
        self.view_menu.setEnabled(workspace in ("mark", "register"))
        for action in self.mark_menu_actions:
            action.setVisible(workspace == "mark")
        if self.mark_host is not None:
            for action in self.mark_host.project_menu.actions():
                action.setVisible(workspace == "mark")

    def _set_reference_workspace(self, ws):
        ready = getattr(self, "_layout_ready", False)
        changed = ws != self.workspace
        self.ws_buttons[self.workspace].setChecked(True)  # a refused switch leaves the former button checked
        if ws == "mark" and self.read_only:
            return
        if changed and self.workspace == "mark" and self.mark_host is not None:
            if not self.mark_host.confirm_leave():
                return
            self.mark_host.workspace_panel.save_current_layout()
            self.mark_host.workspace_panel.hide_floating()
            self.mark_host.activate_shortcuts(False)
        if ready and self.workspace == "register" and changed:
            self.dockset.save(self.workspace)  # the layout of the workspace left, kept
        # Hide the outgoing label or button before the docks measure the new layout.
        if ws != "mark":
            self.mark_path.hide()
        self.workspace = ws
        self.frame_label.setVisible(ws == "mark")
        if changed:
            self.statusBar().clearMessage()
        self.ws_buttons[ws].setChecked(True)
        for name, act in getattr(self, "menu_actions", {}).items():  # the View menu: this workspace's docks
            act.setVisible(self.dockset.workspace_of.get(name, "register") == ws)
        if ws == "register":
            self.pages.setCurrentWidget(self.view3d)
            if ready and changed and not self.dockset.restore(ws):
                self._arrange(ws)  # no layout kept for it: the layout design's
            if ready:
                self.dockset.show_workspace(ws)
            if ready and changed:
                self.on_tab()
        elif ws == "mark":
            self.dockset.show_all(False)
            self._show_mark(changed)
            self.mark_path.show()
        else:
            self.dockset.show_all(False)
            self.pages.setCurrentWidget(self.other_page)
            self.other_page.setText("Measure is not available in the window yet.")
            if changed:
                self.reload_registration()
        self.view_menu.setEnabled(ws in ("mark", "register"))
        for action in self.mark_menu_actions:
            action.setVisible(ws == "mark")
        if self.mark_host is not None:
            for action in self.mark_host.project_menu.actions():
                action.setVisible(ws == "mark")

    def _show_mark(self, changed: bool) -> None:
        first = self.mark_host is None
        if first:
            from cloudet.app2.mark_part import MarkHost

            self.mark_host = MarkHost(self)
            self.pages.addWidget(self.mark_host)
            self.pages.setCurrentWidget(self.mark_host)
            self.layout().activate()
            self.pages.layout().activate()
            self.mark_host.build()
            for action in self.mark_host.project_menu.actions():
                self.project_menu.addAction(action)
            for dock in self.mark_host.workspace_panel.docks:
                action = dock.toggleViewAction()
                self.view_menu.insertAction(self.layout_separator, action)
                self.mark_menu_actions.append(action)
        host = self.mark_host
        self.pages.setCurrentWidget(host)
        if first or changed:
            self.layout().activate()
            self.pages.layout().activate()
            host.layout().activate()
            default_layout = not host.workspace_panel.restore_workspace_layout("mark")
            if default_layout:
                host.workspace_panel.arrange_workspace()
            host.workspace_panel.bring_back_lost()
            if first:
                host.workspace_panel.settle_layout(restore=not default_layout)
            else:
                host.layout().activate()
            self.reload_registration()
            if first:
                host.start_project()
                host.workspace_panel.settle_layout(restore=not default_layout)
            else:
                host.registration_panel.reload_registration()
                host.scans_panel.refresh_marker_rows(reload_disk=True, clouds=False)
        host.activate_shortcuts(True)
        self._show_mark_path()
        self.frame_label.setText("frame: the scan's own (as exported)")

    def _show_mark_path(self) -> None:
        sid = self.mark_host.open_scan or "<id>"
        self.mark_path.setText(f"Mark · scans/{sid}/ · registration/markers.json")

    def on_tab(self) -> None:
        if self.project_root is None:  # the tabs being built
            return
        self.refresh_from_disk()
        page = self.tabs.currentWidget()
        self.review_left_behind()
        self.view3d.show_focus(None)
        self.set_card("")
        self.register_right.setCurrentWidget(self.summary.widget)
        self.table.set_position(None)
        for tab in (self.objects_tab, self.scans_tab, self.solutions_tab, self.register_settings):
            if tab.page is page:
                tab.shown()
                return

    def show_centre(self, widget) -> None:
        """A pane brought forward: the Pre-check's or Compare's dock (None: nothing to bring)."""
        if widget is self.precheck_view:
            self.dockset.raise_("precheck")
        elif widget is self.compare_view:
            self.dockset.raise_("compare")

    def review_left_behind(self) -> None:
        """The face's Review no longer of the current selection (another row or tab chosen): its dock says what it
        shows is not the current selection, greyed; its section lines leave the 3D view."""
        fr = self.face_review
        if fr.look is not None and fr.current:
            fr.current = False
            self.dockset.mark("review", fr.what(), current=False)
            self.view3d.set_overlay_lines([])

    # ---------------------------------------------------------------- project

    def _project_changed(self, fields) -> None:
        if "mark" in fields and self.workspace == "mark" and self.mark_host is not None:
            self._show_mark_path()

    @property
    def project_root(self):
        return self.project_state.view.root

    @property
    def scans(self):
        return self.project_state.view.scans

    @property
    def settings(self):
        return self.project_state.view.settings

    @settings.setter
    def settings(self, value):
        self.project_state.update(settings=value)

    @property
    def transforms(self):
        return self.project_state.view.transforms

    @property
    def registration_doc(self):
        return self.project_state.view.registration

    @property
    def selected_solution(self):
        return self.project_state.view.solution

    @property
    def pending(self):
        return self.project_state.view.pending

    def open_project(self, project_dir) -> None:
        if self.name_rules_dialog is not None:
            self.name_rules_dialog.reject()
        self.project_state.open(Path(project_dir))
        from cloudet.data.project_updates import InterruptedProjectUpdate
        from cloudet.register.results import recover_registration_on_open

        self._project_presence.open(self.project_root, self._warn_project_open)
        try:
            recover_registration_on_open(self.project_root, editable=not self.read_only)
        except InterruptedProjectUpdate as error:
            self.project_state.open(None)
            self._project_presence.read_only = True
            self.ws_buttons["mark"].setEnabled(False)
            self.rules_action.setEnabled(False)
            self.status(str(error))
            return
        self.ws_buttons["mark"].setEnabled(not self.read_only)
        self.rules_action.setEnabled(not self.read_only)
        if self.workspace == "mark" and self.read_only:
            self.workspace = "register"
        self.setWindowTitle(f"cloudet (new window) - {self.project_root.name}")
        self.view3d.clear_project()
        self.set_workspace(self.workspace)
        self.on_tab()

    @property
    def read_only(self) -> bool:
        return self._project_presence.read_only

    def require_editable(self) -> None:
        if self.read_only:
            raise UserError("This project is open read-only.")

    def _warn_project_open(self, text):
        box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    def refresh_from_disk(self, *, precheck: bool = True) -> None:
        """scans.json, the settings and the registration in use read again: the old window may have changed
        them (both windows open one project). Called when a tab is shown and before each action that uses them;
        nothing of them is kept between actions otherwise."""
        from cloudet.data.store import load_settings
        from cloudet.data.scans import ScanSet

        from cloudet.data.position_migration import load_position_catalog

        scans = load_position_catalog(self.project_root)
        current = scans if scans is not None else ScanSet()
        settings = load_settings(self.project_root, warn=self.status)
        self.reload_registration(scans=current, settings=settings)
        if precheck and self.precheck_stale():
            if self.reference_frame:
                self.run_precheck()
            elif self._prepare_precheck():
                self._start_precheck()

    def reload_registration(self, **values) -> None:
        """The registration in use read again (after Adjust in either window, a change of the overlaps)."""
        from cloudet.data.registration_files import load_registration
        from cloudet.register.adjustment_inputs import reference_text

        try:
            registration = load_registration(self.project_root)
        except (OSError, ValueError) as e:
            registration = None
            self.status(f"the registration cannot be read: {e}")
        doc = registration or {}
        import numpy as np

        transforms = {scan: np.asarray(matrix, float) for scan, matrix in (doc.get("transforms") or {}).items()}
        self.project_state.update(registration=registration, transforms=transforms, **values)
        self.run_label.setText(f"Solution: <b>{self.run_name()}</b>")
        frame = reference_text(doc) if doc else "—"
        self.run_label.setToolTip(f"Measure uses this solution. Frame: {frame}. Choose another in the Solutions tab.")
        self.frame_label.setText("frame: the scan's own (as exported)" if self.workspace == "mark" else
                                 f"  frame: {reference_text(doc) if doc else '—'}")
        self.summary.fill()
        self.table.fill()

    # ---------------------------------------------------------------- the solution shown

    def shown_doc(self) -> tuple[dict | None, str]:
        """The solution the summary and the table show, and what to call it: an adjustment made here and not
        saved, else the solution chosen in the Solutions tab, else the one in use."""
        from cloudet.register.solution_store import solution_doc, solution_label, solution_names

        if self.pending is not None:
            return self.pending[1], "adjusted, not saved"
        if self.selected_solution:
            try:
                return (solution_doc(self.project_root, self.selected_solution),
                        f"solution {solution_label(self.selected_solution, solution_names(self.project_root))}")
            except (OSError, ValueError) as e:
                self.status(f"solution {self.selected_solution} cannot be shown ({e}): the one in use is shown")
                self.project_state.update(solution=None)
        return self.registration_doc, f"solution {self.run_name()}"

    def select_solution(self, sid: str | None) -> None:
        """A solution chosen in the Solutions tab: the summary and the table show it ("" or None: the one in use)."""
        if self.pending is not None and sid is not None:
            self.status("an adjustment not saved is shown: Save solution… first, or Adjust again")
        self.project_state.update(solution=sid or None)
        self.summary.fill()
        self.table.fill()

    def save_solution(self) -> None:
        """The adjustment made here saved as a solution: kept apart (not the one in use), its record with its
        inputs' versions; only its name is asked. Measure is unchanged."""
        self.require_editable()
        from cloudet.register.solution_store import keep_solution, solution_label, solution_names

        if self.pending is None:
            raise UserError("Adjust first: there is no adjustment to save")
        res, _doc, versions = self.pending
        dlg = QInputDialog(self)
        dlg.setWindowTitle("Save solution")
        dlg.setLabelText("Name of the solution (empty: its id):")
        if self.run_dialog(dlg) != QDialog.Accepted:
            return
        try:
            sol, name_failed = keep_solution(self.project_root, res, versions, name=dlg.textValue().strip())
        except (OSError, ValueError) as e:
            raise UserError(f"not saved: {e}") from e
        self.project_state.update(pending=None, solution=sol.id)
        self.solutions_tab.refresh(select=sol.id)
        self.summary.fill()
        self.table.fill()
        if name_failed:
            raise UserError(f"saved as solution {sol.id}, without a name: {name_failed} (double-click its name in the Solutions tab)")
        self.status(f"saved solution {solution_label(sol.id, solution_names(self.project_root))}; Measure unchanged "
                    "— the Measure column of the Solutions tab switches it")

    def busy(self) -> bool:
        return any(k in self.jobs for k in ("adjust", "check", "compare"))

    # ---------------------------------------------------------------- settings, Pre-check (R4, R5)

    def _name_rules_context(self):
        from cloudet.data.objects import load_objects
        from cloudet.data.photogrammetry import load_photogrammetry

        photo = load_photogrammetry(self.project_root)
        return [p.name for p in photo.points] if photo else [], load_objects(self.project_root)

    def refresh_name_rules(self):
        if self.name_rules_dialog is not None:
            names, objects = self._name_rules_context()
            self.name_rules_dialog.refresh_context(names, objects)

    def edit_name_rules(self) -> None:
        self.require_editable()
        from cloudet.app2.name_rules_dialog import NameRulesDialog
        from cloudet.data.store import load_settings

        if self.project_root is None:
            raise UserError("Open a project to edit its rules.")
        if self.name_rules_dialog is not None:
            self.refresh_name_rules()
            self.name_rules_dialog.showNormal()
            self.name_rules_dialog.raise_()
            self.name_rules_dialog.activateWindow()
            return
        before = load_settings(self.project_root, warn=self.status)
        names, objects = self._name_rules_context()
        dlg = self.name_rules_dialog = NameRulesDialog(
            self, before, names, objects=objects,
            apply_rules=lambda old, new: self.guard(lambda: self._apply_name_rules(old, new)))
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda _: setattr(self, "name_rules_dialog", None))
        dlg.show()

    def _apply_name_rules(self, before, after):
        from cloudet.app2.objects_ops import marker_rows
        from cloudet.register.object_edits import apply_marker_rows
        from cloudet.data.objects import Objects
        from cloudet.data.store import load_settings, save_settings_changes

        names, objects = self._name_rules_context()
        current = load_settings(self.project_root, warn=self.status)
        if before.name_rules != after.name_rules:
            if current.name_rules not in (before.name_rules, after.name_rules):
                raise UserError("Name rules were changed in another window. Close and reopen Name rules…")
            current = save_settings_changes(self.project_root, before, after, warn=self.status)
        rows = marker_rows(current.name_rules, names, objects or Objects())
        count = apply_marker_rows(self.project_root, rows)
        self.inputs_changed()
        self.objects_tab.update_create_button()
        self.status(f"{count} empty marker rows filled · existing assignments kept")

    def set_registration_settings(self, changes: dict) -> None:
        """The settings row changed: only the fields it changed (``changes``) are put on settings.json as it is
        now (read again just before: the old window may have changed others, which are kept), then the
        Pre-check runs again."""
        self.require_editable()
        from dataclasses import replace

        from cloudet.data.store import save_settings_changes, with_registration_changes

        settings = self.settings
        params = with_registration_changes(settings.registration, changes)
        if params == settings.registration:
            return
        save_settings_changes(self.project_root, settings, replace(settings, registration=params), warn=self.status)
        self.refresh_from_disk()
        self.status("settings of the next Adjust saved (settings.json): "
                    + ", ".join(f"{k} {v}" for k, v in changes.items()) + "; Pre-check runs again")
        self.run_precheck()

    def _precheck_key(self):
        from dataclasses import asdict

        return (repr(sorted(asdict(self.settings.registration).items())),
                self.project_state.registration_versions())

    def precheck_stale(self) -> bool:
        return "precheck" in self.jobs or self.precheck_result is None or self.precheck_key != self._precheck_key()

    def run_precheck(self) -> None:
        """Read the current settings and inputs before a manual Pre-check."""
        if self._prepare_precheck():
            self.refresh_from_disk(precheck=False)
            self._start_precheck()

    def _prepare_precheck(self):
        if self.project_root is None:
            return False
        if message := pending_export_message(self.project_root):
            self.precheck_key = None
            self.summary.set_blocker(message)
            self.status(message)
            return False
        if "precheck" in self.jobs:
            self._precheck_again = True
            return False
        self._precheck_again = False
        self.status_now("Pre-check: running …")
        return True

    def _start_precheck(self):
        from cloudet.register.precheck import precheck

        root, params, key = self.project_root, self.settings.registration, self._precheck_key()
        self.summary.set_blocker()
        if self.precheck_result is not None:  # the table shown is of the settings or inputs before
            self.dockset.mark("precheck", "of the settings or inputs before, computing again", current=False)
        cache = self.face_cache
        self._start("precheck", lambda c: precheck(root, params, face_cache=cache, cancelled=c),
                    lambda r: self._prechecked(r, key), inputs=self.project_state.request("precheck", versions=key))

    def _prechecked(self, result, key) -> None:
        if key != self._precheck_key():
            self.run_precheck()
            return
        if self.precheck_result is not None and key != self.precheck_key:
            self.precheck_before = self.precheck_result  # what the change column compares with
        self.precheck_result, self.precheck_key = result, key
        self.scans_tab.update_pose()
        self.status(result.summary(), 10000)
        self.summary.set_blocker("" if result.ok else result.reason)
        self.precheck_view.show_result(result, self.settings.registration)
        again = getattr(self, "_precheck_again", False)
        self.dockset.mark("precheck", "before adjusting" if not again else "computing again", current=not again)
        if again:
            self.run_precheck()
        self.summary.fill()

    def show_precheck(self) -> None:
        """Pre-check pressed: its table in the middle (R4), computed again."""
        self.show_centre(self.precheck_view)
        if self.precheck_result is not None:
            self.precheck_view.show_result(self.precheck_result, self.settings.registration)
        self.run_precheck()

    # ---------------------------------------------------------------- Adjust, Check

    def adjust(self) -> None:
        """The joint adjustment with the settings row's settings: the current computation as it is
        (:func:`adjust_project`, nothing saved here); the window stays usable while it runs."""
        self.require_editable()
        from cloudet.register.adjustment_job import adjustment_with_inputs

        if message := pending_export_message(self.project_root):
            raise UserError(message)
        self.status_now("Adjusting …")
        self.refresh_from_disk()
        if self.precheck_stale() or not self.precheck_result.ok:
            raise UserError("Pre-check first: " + ("the settings or the inputs changed since" if self.precheck_stale()
                                                   else self.precheck_result.reason))
        root, params = self.project_root, self.settings.registration
        key = self.precheck_key
        def done(result):
            if key != self._precheck_key():
                self.status("Adjustment inputs changed. Run Pre-check before Adjusting again.")
                return
            res, versions = result
            from datetime import datetime, timezone

            from cloudet.register.results import registration_doc

            doc = registration_doc(res)
            self.project_state.update(pending=(res, doc, versions))
            self.status(f"adjusted (not saved) · {len(res.adjustment.scans)} scans · "
                        f"{doc['used_observations']}".replace("'", ""))
            self.pending_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.summary.fill()
            self.table.fill()

        self._start("adjust", lambda _: adjustment_with_inputs(root, params), done,
                    inputs=self.project_state.request("adjust", versions=key))

    def check_target(self):
        """What Check checks: the run shown (its id), or the registration in use (""); None for an adjustment not
        saved or none."""
        if self.pending is not None:
            return None
        if self.selected_solution:
            return self.selected_solution
        return "" if self.registration_doc is not None else None

    def check(self) -> None:
        """The exact leave-one-out diagnosis (each observation left out, adjusted again, VCE again) of the solution
        shown; the solution is unchanged; saved with its id (leave_one_out.json). Cancelled by closing."""
        self.require_editable()
        from cloudet.register.loo import leave_one_out

        name = self.check_target()
        if name is None:
            raise UserError("Check checks a saved solution: save the adjustment first (Save solution…)")
        self.status_now("Checking the solution …")
        self.refresh_from_disk()
        root, params = self.project_root, self.settings.registration
        key = self._precheck_key()

        def done(res):
            if res is None:
                self.status("check cancelled: nothing saved")
                return
            threshold = self.settings.rules.suspect_p
            n = sum(1 for k in ("photogrammetry", "observations", "edges") for t in res[k].values()
                    if t["p"] < threshold)
            from cloudet.register.loo import leave_one_out_path

            self.status(f"checked (each observation left out, adjusted again, VCE again): {n} with p < {threshold:g} · saved "
                        f"in {leave_one_out_path(root, name).name} with the solution's id; the solution unchanged")
            self.reload_registration()

        self._start("check", lambda cancelled: leave_one_out(root, params, cancelled=cancelled, name=name,
                                                             progress=lambda m, f: None), done,
                    inputs=self.project_state.request("check", (name,), key))

    def compare_pair(self):
        """The two solutions Compare solutions compares: the two chosen in the Solutions tab, or the one chosen and
        the one Measure uses; None when there are not two."""
        from cloudet.register.solution_store import measure_solution

        if self.pending is not None:
            return None
        chosen = self.solutions_tab.chosen()
        if len(chosen) >= 2:
            return chosen[0], chosen[1]
        one = chosen[0] if chosen else self.selected_solution
        if one is None:
            return None
        used = measure_solution(self.project_root, self.solutions_tab.sols or None)
        if used is None or used == one:
            return None
        return used, one

    def can_compare(self) -> bool:
        return self.compare_pair() is not None

    def sync_compare(self) -> None:
        """Compare's dock: of the solutions chosen now, or said not to be (greyed)."""
        shown = getattr(self.compare_view, "pair", None)
        if shown is None:
            return
        labels = getattr(self.compare_view, "labels", ("?", "?"))
        now = self.compare_pair()
        self.dockset.mark("compare", f"{labels[0]} and {labels[1]}", current=now is not None and set(now) == set(shown))

    def compare(self) -> None:
        """Compare solutions… (R8) in the middle (a re-adjustment of each solution leaving something out: off the UI
        thread)."""
        from cloudet.register.solution_store import compare_solutions, solution_label, solution_names

        pair = self.compare_pair()
        if pair is None:
            raise UserError("choose two solutions in the Solutions tab (one: it is compared with the one in use)")
        names = solution_names(self.project_root)
        labels = tuple(solution_label(x, names) for x in pair)
        self.status_now(f"Comparing {labels[0]} and {labels[1]} …")
        self.refresh_from_disk(precheck=False)
        root, params = self.project_root, self.settings.registration
        key = self._precheck_key()

        def done(res):
            if self._precheck_key() != key:
                return
            self.status_now(f"Drawing the comparison of {labels[0]} and {labels[1]} …")
            self.compare_view.show_result(res, *labels)
            self.compare_view.pair = tuple(pair)
            self.sync_compare()  # current or not: the one judge
            self.show_centre(self.compare_view)
            if self.view3d.worker is None:
                self.status(f"Compared {labels[0]} and {labels[1]}")

        self._start("compare", lambda cancelled: compare_solutions(root, params, pair[0], pair[1],
                                                                   cancelled=cancelled), done,
                    inputs=self.project_state.request("compare", pair, key))

    def start_job(self, name, calculate, done, *, inputs=None, on_finished=None):
        """Run the latest request for each kind of work."""
        if name in self.jobs:
            self._queued[name] = calculate, done, inputs, on_finished
            return
        options = {"inputs": inputs}
        if on_finished is not None:
            options["on_finished"] = on_finished
        self._start(name, calculate, done, **options)

    def _start(self, name, calculate, done, *, inputs=None, on_finished=None):
        """Compute without widgets and apply only a current result on the UI thread."""
        if name in self.jobs and self.jobs[name].isRunning():
            raise UserError(f"{name} is running already")
        inputs = inputs if inputs is not None else self.project_state.request(name)
        from cloudet.app2.jobs import Job

        job = Job(calculate, self)
        self.jobs[name] = job

        def finished():
            if self.jobs.get(name) is not job:
                return
            del self.jobs[name]
            try:
                self._deliver_job(name, job, inputs, done)
            finally:
                if on_finished is not None:
                    on_finished()
                self.summary.sync_buttons()

        job.finished.connect(lambda: self.finish_job(job, finished))
        job.start()
        self.summary.sync_buttons()

    def _deliver_job(self, name, job, inputs, done):
        if job.error is not None and not isinstance(job.error, (OSError, ValueError, MemoryError)):
            report_exception(job.error, name)
        queued = self._queued.pop(name, None)
        if queued is not None and not self.closed:
            calculate, show, request, on_finished = queued
            self.start_job(name, calculate, show, inputs=request, on_finished=on_finished)
            return
        if self.closed or not self.project_state.accepts(inputs):
            return
        if job.error is None:
            done(job.result)
            return
        if name == "precheck":
            self.summary.set_blocker(f"Pre-check failed: {job.error}")
            if self.precheck_result is not None:
                self.dockset.mark("precheck", "of the settings or inputs before: Pre-check failed now", current=False)
        failure = "overlaps not computed" if name == "overlaps" else name
        raise UserError(f"{failure}: {job.error}") from job.error

    def run_name(self) -> str:
        """The name of the solution Measure uses (the top row)."""
        from cloudet.register.solution_store import IN_USE, measure_solution, solution_label, solution_names

        doc = self.registration_doc
        if doc is None:
            return "none (not adjusted)"
        try:
            sid = measure_solution(self.project_root)
            if sid not in (None, IN_USE):
                return solution_label(sid, solution_names(self.project_root))
        except (OSError, ValueError, KeyError):
            pass
        return f"adjustment of {str(doc.get('created', '?'))[:16]}"

    # ---------------------------------------------------------------- services the parts use

    def status(self, msg: str, timeout: int = 0) -> None:
        # Register jobs can finish after the user has switched to another page.
        if self.workspace == "register":
            show_status(self.statusBar(), msg, timeout)

    def status_now(self, msg: str) -> None:
        self.status(msg)
        if self.workspace == "register":
            self.statusBar().repaint()

    @property
    def errors(self):
        """Errors issued by window commands."""
        return self.actions.errors

    @property
    def raise_errors(self):
        """Whether to raise command failures after reporting them."""
        return self.actions.raise_errors

    @raise_errors.setter
    def raise_errors(self, enabled):
        self.actions.raise_errors = enabled

    def _mark_action_in_progress(self):
        host = self.mark_host
        return host is not None and (host.pumping or host.background_operation_pending())

    def guard(self, fn, *, busy: bool = False) -> bool:
        """Run a user command through the window's shared error reporter."""
        return self.actions.run(fn)

    @contextmanager
    def mark_command(self):
        """Deliver results once the outermost Mark action has left its edit boundary."""
        self._mark_commands += 1
        try:
            yield
        finally:
            self._mark_commands -= 1
            self.flush_completed_jobs()

    def flush_completed_jobs(self) -> None:
        """Deliver queued results once Mark is between editing operations."""
        if self._mark_commands or self._mark_action_in_progress():
            return
        finishes, self._deferred_finishes = self._deferred_finishes, []
        for worker, done in finishes:
            self.finish_job(worker, done)

    def finish_job(self, worker, done) -> None:
        """Let Mark's edit complete before applying a queued Register result."""
        if not self.closed and (self._mark_commands or self._mark_action_in_progress()):
            self._deferred_finishes.append((worker, done))
            return
        try:
            if not self.closed:
                self.guard(done)
        finally:
            worker.deleteLater()

    def inputs_changed(self) -> None:
        """An input saved (the cones, the photogrammetry, the objects, the matches): everything that shows it is
        read again."""
        self.refresh_from_disk()
        if self.tabs.currentWidget() is self.objects_tab.page:
            self.objects_tab.refresh()
        elif self.tabs.currentWidget() is self.scans_tab.page:
            self.scans_tab.refresh()
        if self.tabs.currentWidget() is not self.objects_tab.page:
            self.refresh_name_rules()

    def ask_open_file(self, title: str, filters: str) -> str:
        """A file to read ("" when none is chosen); tests answer it."""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, title, str(self.project_root or ""), filters)
        return path

    def ask_open_files(self, title: str, filters: str) -> list[str]:
        from PySide6.QtWidgets import QFileDialog

        paths, _ = QFileDialog.getOpenFileNames(self, title, str(self.project_root or ""), filters)
        return paths

    def run_dialog(self, dlg) -> int:
        """Every dialog of the new window goes through here (tests answer it)."""
        return dlg.exec()

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        """As the old window closes: no result is wanted any more, every worker (a child of the window) is
        asked to stop, then waited for — a QThread destroyed while running aborts the process. Compute overlaps
        stops after the pair it is on (the pairs done are kept, as its Cancel does)."""
        from cloudet.ui.workers import Worker

        if self.mark_host is not None and not self.closed:
            accepted = False

            def confirm():
                nonlocal accepted
                accepted = self.mark_host.confirm_leave(closing=True)

            if not self.guard(confirm) or not accepted:
                ev.ignore()
                return
        if self.workspace == "register" and getattr(self, "_layout_ready", False):
            self.dockset.save(self.workspace)  # the next window opens with this layout (floating docks' places too)
        if self.workspace == "mark" and self.mark_host is not None:
            self.mark_host.workspace_panel.save_current_layout()
        if self.name_rules_dialog is not None:
            self.name_rules_dialog.reject()
        self.closed = True
        workers = self.findChildren(Worker)  # the jobs (Pre-check, Adjust, Check) among them
        for w in workers:
            w.stop()
        if self.mark_host is not None:
            self.mark_host.finish_background()
        for w in workers:
            w.wait()
        if self.mark_host is not None:
            self.mark_host.plotter.close()
            self.mark_host.workspace_panel.hide_floating()
        self.face_review.review.zoom.close()
        if self.view3d.plotter is not None:
            self.view3d.plotter.close()
        self.dockset.close_floating()
        self._project_presence.close()
        super().closeEvent(ev)


def run(project_dir: str, *, cloud_path: str | None = None) -> int:
    from cloudet.ui.icons import app_icon
    from cloudet.gui.common.qt_helpers import install_qt_message_filter

    app = QApplication.instance() or QApplication(sys.argv[:1])
    install_qt_message_filter()
    Path(project_dir).mkdir(parents=True, exist_ok=True)
    icon = app_icon()
    app.setWindowIcon(icon)
    w = NewWindow(project_dir)
    w.setWindowIcon(icon)
    if cloud_path is not None and not w.read_only:
        w.set_workspace("mark")
        w.guard(lambda: w.mark_host.add_cloud_at_startup(Path(cloud_path).expanduser()))
    w.show()
    try:
        return app.exec()
    finally:
        w._project_presence.close()
