"""Show and coordinate the workspaces of a single project."""

from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMainWindow

from cloudet.data.project_state import ProjectState
from cloudet.gui.common.frame import (
    CARD_STYLE, DOCK_SEPARATOR_STYLE, ViewMenu, WindowToolbar, WorkspaceLayout, WorkspaceNavigation,
    WorkspaceEntry, WorkspaceKeys, WorkspacePages,
)
from cloudet.gui.common.messages import WindowActions, WindowStatus
from cloudet.gui.common.position_visibility import PositionVisibility
from cloudet.gui.common.viewport import View3D
from cloudet.gui.common.viewport_sessions import ViewPresentation, ViewportSessions
from cloudet.gui.mark.scene import MarkScene
from cloudet.gui.common.job_queue import JobQueue
from cloudet.gui.common.input_gate import BUSY_MESSAGE
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.project_windows import ProjectWindows, add_project_actions
from cloudet.gui.register.commands import RegistrationCommands
from cloudet.gui.register.name_rules import NameRules
from cloudet.gui.register.panes import RegisterPanes

__all__ = ["NewWindow", "run"]

class NewWindow(QMainWindow):
    # Side length in Qt pixels of the placed view's orientation marker.
    SCAN_AXES_SIZE = 120

    def __init__(self, project_dir: str | Path, *, projects=None, register_layout=None):
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            # Offscreen Qt cannot reparent native siblings when a dock floats.
            QCoreApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
        super().__init__()
        self.closed = False
        self.status_line = WindowStatus(self.statusBar())
        self.projects = projects if projects is not None else ProjectWindows(type(self), current=self)
        self.workspace = "register"
        self.mark_page = None
        self.measure_page = None
        self._workspace_entries = {}
        self.actions = WindowActions(self, self.status, lambda: self.job_queue.sequence.busy)
        self.project_state = ProjectState()
        self.project_state.subscribe(self._project_changed)
        self.files = ProjectFiles(self)
        self.name_rules = NameRules(self)
        self.registration = RegistrationCommands(self)
        self.register_panes = RegisterPanes(self)
        self.job_queue = JobQueue(
            self, self.project_state, deliver=partial(self.guard, completing=True),
            closed=lambda: self.closed, changed=lambda: self.register_panes.summary.sync_buttons(),
            on_input_blocked=self._show_busy,
        )
        self.setWindowTitle("cloudet (new window)")
        self.resize(1240, 700)
        self.setStyleSheet(CARD_STYLE + DOCK_SEPARATOR_STYLE)

        from cloudet.gui.common.docks import DockSet

        toolbar = WindowToolbar(self, self._select_workspace)
        self.ws_group, self.ws_buttons = toolbar.group, toolbar.buttons
        self.mark_path, self.run_label, self.frame_label = toolbar.mark_path, toolbar.solution, toolbar.frame
        self._assemble_viewport()
        self.keys = WorkspaceKeys(self)
        self.pages = WorkspacePages()
        self.pages.addWidget(self.view3d)
        self.setCentralWidget(self.pages)
        self.dockset = DockSet(self)
        self.position_visibility = PositionVisibility(lambda: self.dockset.settings())
        self.register_panes.build()
        self.layout_states = WorkspaceLayout(self, self.dockset, self.WORKSPACE_LAYOUTS)
        self._workspace_entries = {
            "mark": WorkspaceEntry(self.view3d, prepare=self._prepare_mark, leaving=self._leave_mark,
                                   command_scope=self._display_edit),
            "register": WorkspaceEntry(self.view3d, shown=self.register_panes.on_tab),
            "measure": WorkspaceEntry(self.view3d, prepare=self._prepare_measure, leaving=self._leave_measure),
        }
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
        )
        self._build_view_menu()
        self.status_line.show("Ready")
        self._layout_ready = False
        try:
            self._open_project(project_dir)
            self.layout_states.initialize(self.workspace, captured=register_layout)
            self._layout_ready = True
            self.set_workspace(self.workspace)
        except Exception:
            self.finish_project_close(keep_layout=False)
            raise

    def _open_project(self, project_dir):
        if not self.files.open_project(project_dir):
            self.ws_buttons["mark"].setEnabled(False)
            self.rules_action.setEnabled(False)
            return
        editable = not self.files.read_only
        self.ws_buttons["mark"].setEnabled(editable)
        self.rules_action.setEnabled(editable)
        if self.workspace == "mark" and not editable:
            self.workspace = "register"
        self.setWindowTitle(f"cloudet (new window) - {self.project_state.view.root.name}")
        self.placed_view.clear_project()
        self.set_workspace(self.workspace)
        self.register_panes.on_tab()

    def _assemble_viewport(self):
        placed = ViewPresentation(show_caption=True, axes_options={"interactive": False, "label_size": (0.32, 0.14)},
                                  axes_size=self.SCAN_AXES_SIZE, receive_mark=self._receive_mark)
        self.view3d = View3D(axes_options=placed.axes_options, axes_size=placed.axes_size,
                             receive_mark=placed.receive_mark)
        self.view_sessions = ViewportSessions(self.view3d, placed)
        self.mark_view = MarkScene(self.view3d, self.view_sessions)
        self._presentations = {"register": placed, "mark": self.mark_view.presentation, "measure": replace(placed)}
        self.placed_view = self._bind_placed("register")

    def _bind_placed(self, workspace, *, cache=True):
        return self.view_sessions.bind_placed(
            self._presentations[workspace], self.project_state, self.job_queue, workspace=workspace,
            can_cache=lambda: cache and not self.files.read_only,
            status=partial(self.status, workspace=workspace), status_now=partial(self.status_now, workspace=workspace),
        )

    def _receive_mark(self, command):
        if not self.closed:
            self.guard(command)

    def _select_workspace(self, workspace):
        self.guard(lambda: self.set_workspace(workspace))

    WORKSPACE_LAYOUTS = {
        "register": {
            "areas": {"left": ["browser"], "right": ["registration"],
                      "bottom": ["observations", "review", "precheck", "compare"]},
            "sizes": {"browser": (300, None), "registration": (300, None), "observations": (None, 300)},
        },
        "mark": {
            "areas": {"left": ["mark_browser"], "right": ["mark_face"], "bottom": ["mark_markers"]},
            "sizes": {"mark_browser": (380, None), "mark_face": (390, None), "mark_markers": (None, 0.30)},
        },
        "measure": {
            "areas": {"left": ["measure_browser"], "right": ["measure_card"],
                      "bottom": ["measure_residuals", "measure_review", "measure_build", "measure_dimensions"]},
            "sizes": {"measure_browser": (300, None), "measure_card": (300, None), "measure_residuals": (None, 220)},
        },
    }

    MENU_TITLES = {"browser": "Browser", "observations": "Observations", "review": "Review",
                   "precheck": "Pre-check", "compare": "Compare", "registration": "Registration"}

    def _build_view_menu(self) -> None:
        self.project_menu = self.menuBar().addMenu("Project")
        self.project_actions = add_project_actions(self.project_menu, self.projects.choose)
        self.project_menu.addSeparator()
        self.rules_action = self.project_menu.addAction("Name rules…")
        self.rules_action.triggered.connect(lambda: self.guard(self.name_rules.edit))
        self.mark_project_actions = ()
        self.view_controls = ViewMenu(self, self.dockset, self.MENU_TITLES, lambda: self.guard(self.reset_layout))
        self.view_menu, self.menu_actions = self.view_controls.menu, self.view_controls.actions
        self.reset_layout_action = self.view_controls.reset_action

    def reset_layout(self) -> None:
        """Restore the active workspace’s default dock arrangement."""
        if self.dockset.names_of(self.workspace):
            self.layout_states.reset(self.workspace)

    def showEvent(self, event):  # noqa: N802 (Qt)
        super().showEvent(event)
        self.layout_states.shown(self.workspace)

    def set_workspace(self, workspace: str) -> None:
        """Show a workspace if the current page can be left."""
        with self.view3d.rendering_held():
            self.navigation.select(self.workspace, workspace)
        self._update_workspace_menu(workspace=self.workspace)

    def _highlight_workspace(self, workspace):
        self.ws_buttons[workspace].setChecked(True)

    def _may_enter_workspace(self, workspace):
        return workspace != "mark" or not self.files.read_only

    def _leave_workspace(self, workspace):
        leaving = self._workspace_entries[workspace].leaving
        if leaving is not None and not leaving():
            return False
        if self.layout_states.ready and self.dockset.names_of(workspace):
            self.dockset.save(workspace)
        return True

    def _activate_workspace(self, workspace, *, changed):
        self.layout_states.activate(workspace)
        if workspace != "mark":
            self.mark_path.hide()
        self.workspace = workspace
        self.keys.select(workspace)
        self.view_sessions.select(self._presentations.get(workspace))
        self.frame_label.setVisible(workspace == "mark")
        if changed:
            self.status_line.clear()
        self._highlight_workspace(workspace)
        self._show_workspace(self._workspace_entries[workspace], changed=changed)

    def _show_workspace(self, entry, *, changed):
        shown = entry.shown
        if changed:
            self.dockset.show_workspace(self.workspace)
            if entry.prepare is not None:
                shown = entry.prepare()
        self.pages.setCurrentWidget(entry.widget)
        if changed and self.layout_states.ready:
            if self.dockset.names_of(self.workspace):
                self.layout_states.enter(self.workspace)
            if shown is not None:
                shown()

    def _update_workspace_menu(self, workspace):
        self.view_controls.select(workspace)
        for action in self.mark_project_actions:
            action.setVisible(workspace == "mark")

    def _prepare_mark(self):
        self.files.refresh_from_disk(precheck=False)
        first = self.mark_page is None
        if first:
            self._build_mark_page()
        return partial(self._show_mark, first)

    def _prepare_measure(self):
        if self.measure_page is None:
            # Load the survey operations and its plots when this page is first opened.
            from cloudet.gui.measure.page import MeasurePage

            self.measure_page = MeasurePage(self, self._bind_placed("measure", cache=False))
        return self.measure_page.enter

    def _leave_mark(self):
        return self.mark_page is None or self.mark_page.confirm_leave()

    def _leave_measure(self):
        if self.measure_page is not None:
            self.measure_page.leave()
        return True

    def _show_mark(self, first: bool) -> None:
        host = self.mark_page
        self.layout().activate()
        self.pages.layout().activate()
        if first:
            host.start_project()
        else:
            host.stickers.refresh_marker_rows(reload_disk=True)
        self._show_mark_path()
        self.frame_label.setText("frame: the scan's own (as exported)")
        self.mark_path.show()

    def _build_mark_page(self):
        from cloudet.gui.mark.page import MarkPage

        page = MarkPage(self)
        page.build()
        for name, dock in (("mark_browser", page.groups_panel.dock), ("mark_face", page.uv_panel.dock),
                           ("mark_markers", page.stickers.dock)):
            self.dockset.attach(name, dock, workspace="mark", required=True)
            self.view_controls.add_dock(name, dock.windowTitle())
        self.mark_project_actions = page.scan_import.add_project_actions(self.project_menu)
        self.mark_page = page

    def _show_mark_path(self) -> None:
        sid = self.mark_page.state.open_scan or "<id>"
        self.mark_path.setText(f"Mark · scans/{sid}/ · registration/markers.json")

    def _project_changed(self, fields) -> None:
        if "mark" in fields and self.workspace == "mark" and self.mark_page is not None:
            self._show_mark_path()
        if "registration" in fields:
            self._show_registration()

    def _show_registration(self):
        from cloudet.register.adjustment_inputs import reference_text

        doc = self.project_state.view.registration
        self.run_label.setText(f"Solution: <b>{self.files.run_name()}</b>")
        frame = reference_text(doc) if doc else "—"
        self.run_label.setToolTip(f"Measure uses this solution. Frame: {frame}. Choose another in the Solutions tab.")
        self.frame_label.setText("frame: the scan's own (as exported)" if self.workspace == "mark" else
                                 f"  frame: {frame}")

    def status(self, msg: str, timeout: int = 0, *, workspace="register", owner=None, after=None) -> bool:
        """Show a workspace's message while it is the active page."""
        if not self.closed and self.workspace == workspace:
            return self.status_line.show(msg, timeout, owner=owner, after=after)
        return False

    def status_now(self, msg: str, *, workspace="register", owner=None, after=None) -> None:
        """Paint immediate feedback without starting another event loop."""
        if self.status(msg, workspace=workspace, owner=owner, after=after):
            self.statusBar().repaint()

    def status_message(self, *, workspace="register") -> str:
        """Read the active workspace's status without taking ownership of the bar."""
        return self.statusBar().currentMessage() if self.workspace == workspace else ""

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

    def guard(self, fn, *, workspace=None, completing=False) -> bool:
        """Run a user command through the window's shared error reporter."""
        entry = self._workspace_entries.get(workspace)
        status = partial(self.status, workspace=workspace) if entry is not None else None
        scope = entry.command_scope if entry is not None else nullcontext
        return self.actions.run(fn, status_line=status, scope=scope, completing=completing, on_blocked=self._show_busy)

    def run_steps(self, name, steps, *, workspace, snapshot=None):
        """Start a window operation with the page's guard and input revision."""
        if snapshot is None:
            snapshot = lambda: self.project_state.view.input_revision
        self.job_queue.sequence.start(name, steps, snapshot=snapshot,
                                      apply=partial(self.guard, workspace=workspace, completing=True))

    @contextmanager
    def _display_edit(self):
        with self.job_queue.editing(), self.view3d.rendering_held():
            yield

    def _show_busy(self):
        self.status_now(BUSY_MESSAGE, workspace=self.workspace)

    def ask_open_file(self, title: str, filters: str) -> str:
        """A file to read ("" when none is chosen); tests answer it."""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, title, str(self.project_state.view.root or ""), filters)
        return path

    def ask_open_files(self, title: str, filters: str) -> list[str]:
        from PySide6.QtWidgets import QFileDialog

        paths, _ = QFileDialog.getOpenFileNames(self, title, str(self.project_state.view.root or ""), filters)
        return paths

    def ask_save_file(self, title: str, destination, filters: str) -> str:
        """Ask where to write an export (empty when the user cancels)."""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getSaveFileName(self, title, str(destination), filters)
        return path

    def run_dialog(self, dlg) -> int:
        """Every dialog of the new window goes through here (tests answer it)."""
        return dlg.exec()

    def prepare_project_close(self) -> Callable[[], None] | None:
        """Ask how to handle edits, leaving them intact until the decision is applied."""
        return (lambda: None) if self.mark_page is None else self.mark_page.prepare_leave(closing=True)

    def capture_register_layout(self):
        """Carry the active Register arrangement to a successor window."""
        if self.workspace == "register":
            return self.dockset.capture()
        return None

    def closeEvent(self, event):  # noqa: N802 (Qt's name)
        """Confirm edits before ending the current window's work."""
        if not self.closed and self.mark_page is not None:
            accepted = False

            def confirm():
                nonlocal accepted
                accepted = self.mark_page.confirm_leave(closing=True)

            if not self.guard(confirm) or not accepted:
                event.ignore()
                return
        self.finish_project_close()
        super().closeEvent(event)

    def finish_project_close(self, *, keep_layout: bool = True) -> None:
        """Stop all workers, close the views, and release the open project."""
        if self.closed:
            return
        if keep_layout and self._layout_ready and self.dockset.names_of(self.workspace):
            self.dockset.save(self.workspace)
        self.name_rules.close()
        self.closed = True
        self.keys.select(None)
        if self.mark_page is not None:
            self.mark_page.finish_background()
        self.job_queue.close()
        self.register_panes.face_review.review.close()
        if self.view3d.plotter is not None:
            self.view3d.plotter.close()
        self.dockset.close_floating()
        self.files.presence.close()


def run(project_dir: str | None, *, cloud_path: str | None = None) -> int:
    from cloudet.gui.common.icons import app_icon
    from cloudet.gui.common.qt_helpers import install_qt_message_filter

    app = QApplication.instance() or QApplication(sys.argv[:1])
    install_qt_message_filter()
    app.setWindowIcon(app_icon())
    projects = ProjectWindows(NewWindow)
    projects.start(project_dir, cloud_path=cloud_path)
    try:
        return app.exec()
    finally:
        if projects.current.project_state.view.root is not None:
            projects.current.files.presence.close()
